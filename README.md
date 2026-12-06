# QAOA-MIMO: Quantum Approximate Optimization for MIMO Signal Detection

> Midterm demo – 6G Wireless Research Project

## Overview

This project explores the **Quantum Approximate Optimization Algorithm (QAOA)**
applied to **MIMO uplink signal detection** under Rayleigh fading and AWGN.
In a BPSK MIMO system ($x \in \{-1, +1\}^N$), the receiver observes:

    y = H x + n    (equivalently, real-valued  y_r = H_r x + n_r)

Maximum-Likelihood (ML) detection minimizes $\|y_r - H_r s\|^2$ over
$s \in \{-1, +1\}^N$, which is NP-hard in general. We map this objective onto
an Ising spin Hamiltonian ($|0\rangle \leftrightarrow +1$, $|1\rangle \leftrightarrow -1$,
Qiskit little-endian ordering) and evaluate QAOA ($p=1$ and $p=2$) against
classical Zero-Forcing (ZF), Linear MMSE, and brute-force ML detectors.

## Project Structure

```
qmimo/
├── requirements.txt                # Pinned Python dependencies
├── README.md                       # Project documentation
├── src/
│   ├── __init__.py                 # Package marker
│   ├── check_setup.py              # Verify Python, Qiskit, and V2 primitive imports
│   ├── channel.py                  # Real-valued BPSK Rayleigh MIMO channel model
│   ├── qubo.py                     # Ising/QUBO mapping, SparsePauliOp builder, brute-force ML
│   ├── baselines.py                # Classical ZF, MMSE (sigma2_real = sigma^2/2), and ML detectors
│   ├── run_baselines.py            # Classical Monte Carlo BER sweeps (paired & --trials-high unpaired)
│   ├── qaoa_run.py                 # Single-instance N=4 QAOA demo (p=1 circuit, histogram, p=1 vs p=2 convergence)
│   └── run_qaoa_ber.py             # Paired QAOA (p=1, p=2) vs ZF/MMSE/ML BER sweep & oracle analysis
├── tests/
│   └── test_qubo.py                # 200-trial exhaustive check: Ising energy + offset == ML cost
└── results/                        # Generated plots (PNG, 200 dpi) and baseline cache
    ├── .gitkeep
    ├── baselines_data.npz          # Cached classical baseline BER arrays (M=8, N=4)
    ├── ber_baselines.png           # Classical ZF/MMSE/ML BER vs SNR (M=8, N=4)
    ├── ber_baselines_highstat.png  # High-stat unpaired ZF/MMSE/ML (20,000 trials/SNR, M=8, N=4)
    ├── qaoa_circuit.png            # Decomposed p=1 QAOA circuit (H, Rz, Rzz, Rx)
    ├── qaoa_histogram.png          # Exact statevector measurement distribution (N=4, p=1)
    ├── qaoa_convergence.png        # COBYLA cost vs iteration (p=1 vs p=2 against E_min)
    ├── ber_with_qaoa_untuned.png   # Historical pre-tuning snapshot (15 trials/SNR, sampled p=1, unscaled H_C)
    ├── ber_with_qaoa.png           # Tuned QAOA (p=1, p=2) vs baselines (200 paired trials/SNR, M=8, N=4)
    └── ber_with_qaoa_M4N4.png      # Tuned QAOA (p=1, p=2) vs baselines (200 paired trials/SNR, M=4, N=4)
```

## Quick Start

```bash
# 1. Create and activate virtual environment (Python 3.10+)
py -3.12 -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS

# 2. Install dependencies
pip install -r requirements.txt

# 3. Verify installed versions and Qiskit V2 primitives
python src/check_setup.py

# 4. Run tests and module self-checks
python tests/test_qubo.py
python src/channel.py
python src/qubo.py
python src/baselines.py
```

## Reproducing Every Result & Figure

Run all commands from the `qmimo/` project root with the virtual environment activated:

| Output File(s) in `results/` | Command | Description |
|---|---|---|
| `qaoa_circuit.png`, `qaoa_histogram.png`, `qaoa_convergence.png` | `python src/qaoa_run.py` | Single 4-qubit MIMO snapshot ($M=4, N=4, \text{SNR}=10\text{ dB}$): decomposed $p=1$ circuit, exact basis probabilities, and $p=1$ vs $p=2$ COBYLA convergence. |
| `ber_baselines.png`, `baselines_data.npz` | `python src/run_baselines.py` | Classical ZF, MMSE, and ML BER sweep ($M=8, N=4$, $\text{SNR}=0\text{–}20\text{ dB}$ step $2\text{ dB}$, early stop at 100 errors, cap 25,000 trials). |
| `ber_baselines_highstat.png` | `python src/run_baselines.py --trials-high` | Unpaired high-statistics classical baselines ($M=8, N=4$, fixed 20,000 trials/SNR = 80,000 bits/SNR), with downward-arrow $1/(\text{total bits})$ upper-bound markers at zero-error SNRs. |
| `ber_with_qaoa.png` | `python src/run_qaoa_ber.py --trials 200` | Tuned paired QAOA ($p=1$ and $p=2$) vs `baselines_data.npz` ($M=8, N=4$, $\text{SNR} \in \{0, 5, 10, 15\}\text{ dB}$, 200 paired trials/SNR) + oracle ML-match panel. |
| `ber_with_qaoa_M4N4.png` | `python src/run_qaoa_ber.py --M 4 --trials 200 --output ber_with_qaoa_M4N4.png` | Tuned paired QAOA ($p=1$ and $p=2$) vs paired ZF/MMSE/ML for square $4 \times 4$ MIMO ($M=4, N=4$, 200 paired trials/SNR). |
| `ber_with_qaoa_untuned.png` | *(Historical pre-tuning snapshot)* | Preserved output of the initial untuned `StatevectorSampler` (`COBYLA maxiter=35`, unscaled $H_C$, 15 trials/SNR) configuration prior to Step 6b tuning. |

## Fast-Simulator Verification

To execute 200+ paired instances for both $p=1$ and $p=2$ in under a minute,
`src/run_qaoa_ber.py` uses a vectorized NumPy Walsh-Hadamard exact statevector
evaluator inside the COBYLA loop via the identity:

$$U_B(\beta) = \exp\left(-i \beta \sum_{j=0}^{N-1} X_j\right) = H^{\otimes N} \exp\left(-i \beta \sum_{j=0}^{N-1} Z_j\right) H^{\otimes N}$$

Before running any Monte Carlo sweep, `verify_qiskit_ansatz_equivalence` in
`src/run_qaoa_ber.py` constructs `qiskit.circuit.library.QAOAAnsatz(cost_operator=H_scaled, reps=p)`
for both $p=1$ and $p=2$ and asserts that both $\langle H_{\text{scaled}} \rangle$
(via `Statevector.expectation_value`) and the full $2^N$ probability vector match
the fast simulator to within `atol=1e-12` (observed difference $\le 8.33 \times 10^{-16}$).

## Dependencies & API Notes

| Package | Version | Purpose |
|---|---|---|
| `qiskit` | $\ge 2.6, < 3.0$ | Quantum circuits (`QAOAAnsatz`), `SparsePauliOp`, `Statevector`, V2 `StatevectorSampler` |
| `qiskit-algorithms` | $\ge 0.4, < 0.5$ | `QAOA` solver and `COBYLA` wrapper |
| `numpy` | $\ge 1.26$ | Linear algebra & vectorized statevector evolution |
| `scipy` | $\ge 1.11$ | `scipy.optimize.minimize(..., method="COBYLA")` |
| `matplotlib` | $\ge 3.8$ | 200 dpi PNG plotting |
| `pylatexenc` | $\ge 2.10$ | Required by Qiskit's matplotlib circuit drawer |

All scripts use fixed seeds (`seed=42`) for reproducibility and save plots at 200 dpi without smoothing or interpolation.

## Limitations

- **Simulation only (no quantum hardware data):** All quantum results are obtained from classical exact statevector simulation (and `StatevectorSampler` in the single-instance / untuned runs). No real QPU runs, hardware noise models, connectivity transpilation overheads, or readout/gate errors are captured.
- **No quantum advantage claimed:** QAOA is **not** claimed to outperform classical MIMO detectors. Even after Hamiltonian normalization, exact expectation evaluation, and smart multi-start initialization, shallow-depth QAOA ($p=1$ and $p=2$) yields higher BER than ZF, MMSE, and ML in our tested configurations.
- **Small problem sizes only:** Experiments are restricted to tiny systems ($N \in \{2, 3, 4\}$ users/qubits) so that exact statevector simulation and brute-force ML verification run in seconds. Scaling behavior to realistic massive-MIMO dimensions ($N \gg 10$) is not evaluated here.

## License

Internal research project – not for redistribution.
