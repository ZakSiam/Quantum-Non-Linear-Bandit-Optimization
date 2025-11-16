import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import random
import numpy as np
import pickle
import math
import time
import sys

import torch
import torch.nn as nn
import torch.optim as optim
from math import log, ceil, sqrt

from botorch.test_functions import Rastrigin, Ackley, StyblinskiTang
from torch.quasirandom import SobolEngine

# Qiskit imports
from qiskit import QuantumCircuit
from qiskit.algorithms import IterativeAmplitudeEstimation, EstimationProblem
from qiskit_aer.primitives import Sampler
from qiskit_finance.circuit.library import NormalDistribution
from qiskit.circuit.library import LinearAmplitudeFunction
from qiskit_aer.noise import NoiseModel
from qiskit.providers.fake_provider import FakeWashington

# Configuration
device = FakeWashington()
coupling_map = device.configuration().coupling_map
noise_model = NoiseModel.from_backend(device)
quantum_noise = False

# Problem parameters (30D Rastrigin)
dim = 30
lower_bound = -5.0
upper_bound = 5.0
obs_noise = 0.01
global_max = 0.0  # Known optimum for negated Rastrigin
grid_step = 0.1

# Experiment settings
n_phase1 = 18
T = 300
C = 1.0
lamb = T
hidden_dim = 25

# 2-layer MLP
class Net(nn.Module):
    def __init__(self, d_in, d_hidden=25):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, 1)

    def forward(self, x):
        x = torch.sigmoid(self.fc1(x))
        return self.fc2(x)

# Phase I functions
def eval_objective_continuous(x):
    x_snap = np.round(x, decimals=1)
    x_t = torch.tensor(x_snap, dtype=torch.double)
    return Rastrigin(dim=dim, negate=True)(x_t).item()

def get_initial_points_phase1(dim, n_pts, lower=-5.0, upper=5.0, seed=0):
    sobol = SobolEngine(dimension=dim, scramble=True, seed=seed)
    X_init = sobol.draw(n=n_pts).double().cpu().detach().numpy()
    X_init = lower + X_init*(upper - lower)
    return np.round(X_init, decimals=1)

def oracle_phase1_nlbucb(X_data, Y_data, lr=1e-3, n_opt=2000):
    net = Net(d_in=dim, d_hidden=hidden_dim).double()
    optimizer = optim.SGD(net.parameters(), lr=lr)
    criterion = nn.MSELoss()

    x_torch = torch.tensor(X_data, dtype=torch.double)
    y_torch = torch.tensor(Y_data, dtype=torch.double)

    for _ in range(n_opt):
        optimizer.zero_grad()
        out = net(x_torch).squeeze()
        loss = criterion(out, y_torch)
        loss.backward()
        optimizer.step()

    p1 = net.fc1.weight.detach().numpy().reshape(-1)
    p2 = net.fc1.bias.detach().numpy().reshape(-1)
    p3 = net.fc2.weight.detach().numpy().reshape(-1)
    p4 = net.fc2.bias.detach().numpy().reshape(-1)
    return np.concatenate([p1, p2, p3, p4])

class QNLBUCB:
    def __init__(self, n_phase1, T, delta, hidden_dim, C, lamb, global_max):
        self.n_phase1 = n_phase1
        self.T = T
        self.delta = delta
        self.hidden_dim = hidden_dim
        self.C = C
        self.lamb = lamb
        self.best = global_max
        self.dimension = dim
        self.fun = Rastrigin(dim=dim, negate=True)

        self.regret_phase2 = []
        self.cum_reg = 0.0

    def phase1(self):
        X_init = get_initial_points_phase1(self.dimension, self.n_phase1)
        Y_init = [eval_objective_continuous(x) for x in X_init]
        self.X_phase1 = np.array(X_init)
        self.Y_phase1 = np.array(Y_init)
        return oracle_phase1_nlbucb(self.X_phase1, self.Y_phase1, lr=1e-3, n_opt=2000)

    def unflatten_parameters(self, w):
        hd = self.hidden_dim
        d_in = self.dimension
        size_w1 = hd * d_in
        w1 = w[:size_w1].reshape(hd, d_in)
        b1 = w[size_w1 : size_w1+hd]
        w2 = w[size_w1+hd : size_w1+hd+hd]
        b2 = w[size_w1+hd+hd]
        return w1, b1, w2, b2

    def f_hat(self, x, w):
        w1, b1, w2, b2 = self.unflatten_parameters(w)
        net = Net(d_in=self.dimension, d_hidden=self.hidden_dim).double()
        with torch.no_grad():
            net.fc1.weight.copy_(torch.from_numpy(w1))
            net.fc1.bias.copy_(torch.from_numpy(b1))
            net.fc2.weight.copy_(torch.from_numpy(w2.reshape(1,self.hidden_dim)))
            net.fc2.bias.copy_(torch.from_numpy(np.array([b2])))

        x_t = torch.tensor(x, dtype=torch.double).reshape(1, self.dimension)
        return net(x_t).item()

    def get_grad_wrt_x_and_w(self, w, x):
        w1, b1, w2, b2 = self.unflatten_parameters(w)
        net = Net(d_in=self.dimension, d_hidden=self.hidden_dim).double()
        with torch.no_grad():
            net.fc1.weight.copy_(torch.from_numpy(w1))
            net.fc1.bias.copy_(torch.from_numpy(b1))
            net.fc2.weight.copy_(torch.from_numpy(w2.reshape(1,self.hidden_dim)))
            net.fc2.bias.copy_(torch.from_numpy(np.array([b2])))

        x_t = torch.tensor(x, dtype=torch.double, requires_grad=True).reshape(1, self.dimension)
        out = net(x_t).squeeze()

        params = list(net.parameters())
        grad_w_tensors = torch.autograd.grad(out, params, create_graph=False, retain_graph=True)
        grad_x_t = torch.autograd.grad(out, x_t, create_graph=False, retain_graph=False)[0]

        g_w1 = grad_w_tensors[0].detach().numpy().reshape(-1)
        g_b1 = grad_w_tensors[1].detach().numpy().reshape(-1)
        g_w2 = grad_w_tensors[2].detach().numpy().reshape(-1)
        g_b2 = grad_w_tensors[3].detach().numpy().reshape(-1)
        grad_w_np = np.concatenate([g_w1, g_b1, g_w2, g_b2])

        grad_x_np = grad_x_t.detach().numpy().reshape(-1)
        return grad_w_np, grad_x_np

    def run_qme_1(self, x_s, eps_s, alpha_val):
        x_s_snap = np.round(x_s, decimals=1)
        mean_val = self.fun(torch.tensor(x_s_snap, dtype=torch.double)).item()
        
        variance = obs_noise
        stddev = np.sqrt(variance)

        num_uncertainty_qubits = 6
        low = mean_val - 3*stddev
        high= mean_val + 3*stddev
        if abs(high - low) < 1e-14:
            low -= 1e-6
            high += 1e-6

        uncertainty_model = NormalDistribution(
            num_qubits=num_uncertainty_qubits,
            mu=mean_val,
            sigma=stddev,
            bounds=(low, high)
        )

        c_approx = 1.0
        slopes = 1.0
        offsets = 0.0
        f_min = low
        f_max = high

        linear_payoff = LinearAmplitudeFunction(
            num_uncertainty_qubits,
            slopes,
            offsets,
            domain=(low, high),
            image=(f_min, f_max),
            rescaling_factor=c_approx
        )

        num_qubits = linear_payoff.num_qubits
        oracle_x_s = QuantumCircuit(num_qubits)
        oracle_x_s.append(uncertainty_model, range(num_uncertainty_qubits))
        oracle_x_s.append(linear_payoff, range(num_qubits))

        alpha_val = max(alpha_val, 1e-12)
        eps_s = min(max(eps_s, 1e-12), 0.5)

        try:
            max_shots = 32*np.log((2.0/alpha_val)*np.log2(np.pi/(4.0*eps_s)))
        except ValueError:
            max_shots = 1024.0
        if not np.isfinite(max_shots) or max_shots < 1.0:
            max_shots = 1024.0

        seed = 0
        if quantum_noise:
            sampler = Sampler(
                backend_options={
                    "method": "density_matrix",
                    "coupling_map": coupling_map,
                    "noise_model": noise_model,
                },
                run_options={
                    "shots": int(np.ceil(max_shots)),
                    "seed_simulator": seed
                },
                transpile_options={"seed_transpiler": seed},
            )
        else:
            sampler = Sampler(
                run_options={
                    "shots": int(np.ceil(max_shots)),
                    "seed_simulator": seed
                }
            )

        problem = EstimationProblem(
            state_preparation=oracle_x_s,
            objective_qubits=[0],
            post_processing=linear_payoff.post_processing
        )

        ae = IterativeAmplitudeEstimation(
            epsilon_target=eps_s,
            alpha=alpha_val,
            sampler=sampler
        )
        result = ae.estimate(problem)
        est_val = result.estimation_processed
        q_used = result.num_oracle_queries
        
        if q_used == 0:
            q_used = int(
                np.ceil(
                    (0.8/eps_s)*np.log((2.0/alpha_val)*np.log2(np.pi/(4.0*eps_s)))
                )
            )
            if (not np.isfinite(q_used)) or (q_used < 1):
                q_used = 1

        return est_val, q_used

    def select_action(self, w_s, Sigma_s, s):
        if s == 1:
            x_current = self.x_best_phase1.copy()
        else:
            x_current = self.x_prev.copy()

        w_current = w_s.copy()
        beta_s = self.C*math.log(s+1.0)
        lr_x = 1e-3  
        lr_w = 1e-3

        for _ in range(2000):
            grad_w, grad_x = self.get_grad_wrt_x_and_w(w_current, x_current)
            x_current += lr_x*grad_x
            x_current = np.clip(x_current, -5.0, 5.0)

            w_new = w_current + lr_w*grad_w
            diff_ = w_new - w_s
            tmp_ = diff_.dot(Sigma_s).dot(diff_)
            if tmp_>beta_s:
                alpha_ = beta_s/tmp_
                w_new = w_s + alpha_*(w_new - w_s)
            w_current = w_new

        x_snap = np.round(x_current, decimals=1)
        self.x_prev = x_snap.copy()
        return x_snap

    def closed_form_ws(self, Sigma_s_inv, w0, data_list):
        summation = self.lamb*w0
        for (eps_i, g_i, w0_dot_g, y_i, f_pred_i) in data_list:
            diff_ = w0_dot_g + y_i - f_pred_i
            summation += (1.0/(eps_i**2))*diff_*g_i
        return Sigma_s_inv.dot(summation)

    def run(self):
        self.regret_phase2 = []
        cum_reg = 0.0
        round_count = 0

        w0 = self.phase1()
        i_best = np.argmax(self.Y_phase1)
        self.x_best_phase1 = self.X_phase1[i_best].copy()

        for i in range(self.n_phase1):
            true_f = self.Y_phase1[i]
            cum_reg += (self.best - true_f)

        cum_reg = 0.0
        round_count = 0
        c_g = 18.0 
        m_val = int(
            max(2.0, self.dimension*math.log(c_g**2*(self.T**2)/(self.dimension*self.lamb)+1))
        )
        phase2_queries = 0

        dim_w = len(w0)
        Sigma_prev = self.lamb*np.eye(dim_w)
        w_s = w0.copy()
        data_list = []

        for s_i in range(1, m_val+1):
            if phase2_queries >= self.T:
                break

            Sigma_s = Sigma_prev.copy()
            if s_i > 1:
                eps_last, g_last, _, _, _ = data_list[-1]
                Sigma_s += (1.0/(eps_last**2))*np.outer(g_last, g_last)

            Sigma_s_inv = np.linalg.inv(Sigma_s)
            w_s = self.closed_form_ws(Sigma_s_inv, w0, data_list)

            x_s_ = self.select_action(w_s, Sigma_s, s_i)
            g_w, _ = self.get_grad_wrt_x_and_w(w0, x_s_)
            var_ = g_w.dot(Sigma_s_inv).dot(g_w)
            eps_s= math.sqrt(max(var_,1e-15))

            c1 = 1.0
            rep_raw = c1/eps_s*math.log(m_val/self.delta)
            rep = max(1,int(math.ceil(rep_raw)))
            alpha_val = self.delta/m_val

            y_s_est = None
            for _ in range(rep):
                if phase2_queries >= self.T:
                    break

                est_val, q_used = self.run_qme_1(x_s_, eps_s, alpha_val)
                y_s_est = est_val
                true_reward = self.fun(torch.tensor(x_s_, dtype=torch.double)).item()
                cum_reg += (self.best - true_reward)
                phase2_queries += 1
                round_count += 1

                print(f"Round {round_count}: f(x)={true_reward:.4f}, cum_reg={cum_reg:.4f}")
                self.regret_phase2.append(cum_reg)

            if y_s_est is None:
                break

            w0_dot_g = w0.dot(g_w)
            net_pred = self.f_hat(x_s_, w0)
            data_list.append((eps_s, g_w, w0_dot_g, y_s_est, net_pred))
            Sigma_prev = Sigma_s.copy()

        return self.regret_phase2

def main():
    os.makedirs("results_quantum_qnlbucb", exist_ok=True)
    run_list = [0,1,2,3,4]
    for seed in run_list:
        print(f"\n=== Q-NLB-UCB (30D Rastrigin) seed={seed} ===")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        algo = QNLBUCB(
            n_phase1=n_phase1,
            T=T,
            delta=0.01,
            hidden_dim=hidden_dim,
            C=C,
            lamb=lamb,
            global_max=global_max
        )
        regrets = algo.run()
        out_fname = f"results_quantum_qnlbucb/res_qnlbucb_iter_{seed}.pkl"
        with open(out_fname, "wb") as f:
            pickle.dump(regrets, f)

if __name__ == "__main__":
    start_time = time.perf_counter()
    main()
    print(f"Total runtime of Q-NLB-UCB: {time.perf_counter()-start_time:.4f}s")