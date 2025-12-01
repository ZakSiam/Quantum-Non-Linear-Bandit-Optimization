# Q‑NLB‑UCB ‑‑ 30‑Dimensional Rastrigin Benchmark (Anonymous Release)

This archive contains a reference implementation of **Q‑NLB‑UCB** together with the exact script (`synth_qnlbucb_30D_rastrigin.py`) used in the experiments reported in our AAAI 2026 paper [arXiv:2503.03023 (https://arxiv.org/abs/2503.03023).

##  Quick start

```bash
# create a fresh environment (example: conda)
conda create -n qnlb python=3.10 -y
conda activate qnlb

# install required packages
pip install -r requirements.txt

# run the script
python synth_qnlbucb_30D_rastrigin.py

The script writes cumulative‑regret trajectories to (one file per seed):

results_quantum_qnlbucb/res_qnlbucb_iter_{seed}.pkl

The script automatically creates a sub‑directory results_quantum_qnlbucb/ in the current working folder and writes the five .pkl files there.
