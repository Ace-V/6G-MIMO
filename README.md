# QAOA-MIMO: Quantum Approximate Optimization for MIMO Signal Detection

> Midterm Research & Interactive Demo — 6G Wireless Communications Project

## Overview

This project investigates the **Quantum Approximate Optimization Algorithm (QAOA)** applied to **MIMO uplink signal detection** under Rayleigh fading and additive white Gaussian noise (AWGN). For BPSK transmission ($x \in \{-1, +1\}^N$ across $N$ users and $M$ receive antennas), the real-valued baseband model is:

$$y_r = H_r x + n_r$$

Maximum-Likelihood (ML) detection minimizes $\|y_r - H_r s\|^2$ over $s \in \{-1, +1\}^N$ (NP-hard in general). We map this objective onto an Ising spin Hamiltonian ($|0\rangle \leftrightarrow +1$, $|1\rangle \leftrightarrow -1$, Qiskit little-endian ordering) and benchmark classically simulated QAOA ($p \in \{1, 2, 3\}$) against classical Zero-Forcing (ZF), Linear MMSE, Bit-Flip Simulated Annealing (SA), and brute-force ML.

---

## Project Structure

### Top-Level Files
- `demo.py` — Thin single-instance CLI demo calling `src/demo_core.py` (`M=4, N=4, SNR=10 dB, p=2`, default `--seed 7`), printing all detector decisions and saving `results/demo_histogram.png`.
- `README.md` — Project overview, script/file inventory, reproduction commands, summary metrics, limitations, and scope status.
- `requirements.txt` — Python dependency specifications (`qiskit>=2.6,<3.0`, `qiskit-algorithms>=0.4,<0.5`, `numpy>=1.26`, `scipy>=1.11`, `matplotlib>=3.8`, `pylatexenc>=2.10`, `streamlit>=1.35`).

### `app/`
- `app/dashboard.py` — Multi-tab Streamlit interactive demo (`Live detection`, `Saved results`, `Seed scan`, `Circuit`, `Status and limitations`), reusing `src/demo_core.py` and loading artifacts from `results/`.

### `src/`
- `src/__init__.py` — Package marker for `src`.
- `src/check_setup.py` — Environment verification script printing installed package versions and confirming Qiskit V2 primitives (`StatevectorSampler`, `QAOA`, `COBYLA`, `SparsePauliOp`).
- `src/channel.py` — Complex-to-real Rayleigh fading BPSK MIMO channel generator (`simulate`, `snr_db_to_sigma2`) with unit self-test.
- `src/qubo.py` — Ising/QUBO coefficient derivation ($h, J, \text{offset}$), `SparsePauliOp` Hamiltonian builder, brute-force ML solver, and bitstring/spin conversions.
- `src/baselines.py` — Classical MIMO detectors (`zf_detect`, `mmse_detect` using $\sigma^2_{\text{real}} = \sigma^2 / 2$) and sanity checks.
- `src/run_baselines.py` — Classical ZF/MMSE/ML BER vs SNR Monte Carlo sweeps (early-stop mode and `--trials-high` unpaired high-statistics mode).
- `src/qaoa_run.py` — Single-instance $N=4$ QAOA demonstration comparing $p=1$ and $p=2$ COBYLA convergence, saving circuit schematic, probability histogram, convergence plot, and JSON metrics.
- `src/run_qaoa_ber.py` — Paired Monte Carlo QAOA ($p \in \{1, 2\}$ or `--include-p3`) vs classical detectors using normalized Ising Hamiltonians, exact statevector expectation evaluation (verified against `QAOAAnsatz` to `atol=1e-12`), and smart multi-start initialization.
- `src/run_sa.py` — Discrete Metropolis bit-flip Simulated Annealing benchmark ($200$ sweeps $\times$ $5$ restarts) paired against ZF, MMSE, ML, and QAOA ($p=1, 2$) at $M=4, N=4$.
- `src/demo_core.py` — Reusable single-instance execution backend (`run_instance`) shared by `demo.py`, `app/dashboard.py`, `src/scan_seeds.py`, and `src/inspect_seed_candidates.py`.
- `src/scan_seeds.py` — 100-seed diagnostic scan (`seeds=0..99` at `M=4, N=4, SNR=5 dB, p=2`) categorizing ML, ZF, MMSE, SA, and QAOA outcomes into `results/seed_scan.json`.
- `src/inspect_seed_candidates.py` — Detailed evaluation of Category `(a)` seeds and the first 6 Category `(b)` seeds from `results/seed_scan.json`, saving `results/demo_seed_candidates.json`.
- `src/run_circuit_scaling.py` — Transpiler-only scaling benchmark (`N=2..16`, dense all-to-all Ising, basis gates `['rz', 'sx', 'x', 'cx']`, `optimization_level=1`, no simulation) recording two-qubit gate counts, depth, and $2^N$.
- `src/make_summary.py` — Aggregates installed package versions and saved `results/*.npz` / `results/*.json` artifacts into `results/summary.md` with zero hand-typed numbers.

### `tests/`
- `tests/test_qubo.py` — Exhaustive verification over `200` random instances (`N in {2, 3, 4}`, `seed=42`) confirming $\text{energy}(b) + \text{offset} = \|y_r - H_r s\|^2$ for all $2^N$ bitstrings; saves `results/qubo_test_summary.json`.

---

## Quick Start

```bash
# 1. Create and activate virtual environment (Python 3.12+)
py -3.12 -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS

# 2. Install dependencies
pip install -r requirements.txt

# 3. Verify environment and Qiskit V2 primitives
python src/check_setup.py

# 4. Run unit verification & module self-checks
python tests/test_qubo.py
python src/channel.py
python src/qubo.py
python src/baselines.py
```

### Launching the Interactive Dashboard

```bash
streamlit run app/dashboard.py
```

---

## Reproducing Every Figure, Benchmark, and Summary Artifact

Run all commands from the `qmimo/` project root inside the active virtual environment.

### Exact Commands for Every Figure in `results/`

| Figure in `results/` | Exact Command | Description |
|---|---|---|
| `results/qaoa_circuit.png` | `python src/qaoa_run.py` | Decomposed $p=1$ QAOA quantum circuit (`M=4 Rx, N=4 Qubits`, `H`, `Rz`, `ZZ`, `Rx`). |
| `results/qaoa_histogram.png` | `python src/qaoa_run.py` | Exact $p=1$ statevector measurement probabilities (`M=4, N=4, SNR=10.0 dB, seed=42`). |
| `results/qaoa_convergence.png` | `python src/qaoa_run.py` | COBYLA cost convergence overlay for $p=1$ (`46` evals) vs $p=2$ (`48` evals) against $E_{\min}$. |
| `results/ber_baselines.png` | `python src/run_baselines.py` | Classical ZF/MMSE/ML BER vs SNR (`M=8, N=4`, `SNR=0..20 dB`, early stop at `100` errors / cap `25,000` trials). |
| `results/ber_baselines_highstat.png` | `python src/run_baselines.py --trials-high` | Unpaired high-statistics ZF/MMSE/ML BER (`M=8, N=4`, `20,000` trials/SNR = `80,000` bits/SNR, seeds `43, 44, 45`). |
| `results/ber_with_qaoa.png` | `python src/run_qaoa_ber.py --trials 200` | Tuned paired QAOA ($p=1, 2$) vs `baselines_data.npz` (`M=8, N=4`, `200` trials/SNR) + oracle ML-match panel. |
| `results/ber_with_qaoa_M4N4.png` | `python src/run_qaoa_ber.py --M 4 --trials 200 --output ber_with_qaoa_M4N4.png` | Tuned paired QAOA ($p=1, 2$) vs paired ZF/MMSE/ML for $M=4, N=4$ (`200` trials/SNR). |
| `results/ber_with_qaoa_M4N4_p123.png` | `python src/run_qaoa_ber.py --M 4 --trials 200 --include-p3 --output ber_with_qaoa_M4N4_p123.png` | Tuned paired QAOA depth comparison ($p=1, 2, 3$) for $M=4, N=4$ (`200` trials/SNR) + oracle panel. |
| `results/ber_M4N4_with_sa.png` | `python src/run_sa.py` | Paired Bit-Flip SA (`200` sweeps $\times$ `5` restarts) vs QAOA ($p=1, 2$) and ZF/MMSE/ML (`M=4, N=4`, `200` trials/SNR). |
| `results/circuit_scaling.png` | `python src/run_circuit_scaling.py` | Two-panel plot *"Circuit size vs N (not runtime)"* showing `cx` count/depth (`p=1, 2`, `N=2..16`) and $2^N$. |
| `results/demo_histogram.png` | `python demo.py` *(or `python demo.py --seed 27` for scan-selected seed `27`)* | Single-instance QAOA $p=2$ exact probability histogram highlighting true and ML bitstrings (`M=4, N=4, SNR=10 dB`). |
| `results/ber_with_qaoa_untuned.png` | *(Legacy pre-tuning artifact — no script regenerates this)* | Preserved historical snapshot from initial untuned `StatevectorSampler` (`COBYLA maxiter=35`, unscaled $H_C$, `15` trials/SNR). |

### Exact Commands for Data / Scan / Summary Artifacts

| Output File in `results/` | Exact Command | Description |
|---|---|---|
| `results/qubo_test_summary.json` | `python tests/test_qubo.py` | Verification summary (`200/200` passed at `seed=42`). |
| `results/seed_scan.json` | `python src/scan_seeds.py` | 100-seed scan (`M=4, N=4, SNR=5.0 dB, p=2, seeds=0..99`). |
| `results/demo_seed_candidates.json` | `python src/inspect_seed_candidates.py` | Candidate breakdown for Group `(a)` seeds and first 6 Group `(b)` seeds. |
| `results/summary.md` | `python src/make_summary.py` | Rebuilds full quantitative summary markdown from `results/*.npz` and `results/*.json`. |

### Complete Inventory of Files in `results/`

1. `results/.gitkeep` — Tracked directory placeholder.
2. `results/baselines_data.npz` — Saved classical ZF/MMSE/ML early-stop sweep arrays (`M=8, N=4`).
3. `results/baselines_highstat_data.npz` — Saved unpaired high-statistics classical baseline arrays (`M=8, N=4`, `20,000` trials/SNR).
4. `results/ber_baselines.png` — Early-stop classical BER plot (`M=8, N=4`).
5. `results/ber_baselines_highstat.png` — Unpaired `80,000`-bit/SNR classical BER plot with $1/(\text{total bits})$ upper-bound arrows.
6. `results/ber_M4N4_with_sa.png` — Paired Bit-Flip SA vs QAOA ($p=1, 2$) and classical baselines BER plot (`M=4, N=4`).
7. `results/ber_with_qaoa.png` — Paired QAOA ($p=1, 2$) vs baselines BER & oracle ML-match plot (`M=8, N=4`).
8. `results/ber_with_qaoa_data.npz` — Saved paired `M=8, N=4` QAOA ($p=1, 2$) and baseline BER/oracle/timing arrays.
9. `results/ber_with_qaoa_M4N4.png` — Paired QAOA ($p=1, 2$) vs baselines BER & oracle ML-match plot (`M=4, N=4`).
10. `results/ber_with_qaoa_M4N4_p123.png` — Paired QAOA ($p=1, 2, 3$) vs baselines BER & oracle ML-match plot (`M=4, N=4`).
11. `results/ber_with_qaoa_M4N4_p123_data.npz` — Saved paired `M=4, N=4` QAOA ($p=1, 2, 3$) BER/oracle/timing arrays.
12. `results/ber_with_qaoa_untuned.png` — Historical untuned `StatevectorSampler` (`p=1`, `15` trials/SNR) snapshot.
13. `results/circuit_scaling.png` — Transpiled QAOA circuit size (`cx` count and depth, `p=1, 2`, `N=2..16`) vs $2^N$.
14. `results/circuit_scaling_data.json` — Raw circuit scaling metrics for $N=2..16$.
15. `results/demo_histogram.png` — Single-instance demo probability distribution generated by `demo.py`.
16. `results/demo_seed_candidates.json` — Detailed detector decisions and QAOA top-3 probabilities for Group `(a)` and first 6 Group `(b)` seeds.
17. `results/qaoa_circuit.png` — Decomposed `p=1` QAOA circuit schematic (`M=4 Rx, N=4 Qubits`).
18. `results/qaoa_convergence.png` — COBYLA optimization trajectory (`p=1` vs `p=2`, `M=4, N=4, SNR=10 dB`).
19. `results/qaoa_histogram.png` — Exact `p=1` statevector probabilities from `src/qaoa_run.py`.
20. `results/qaoa_single_instance.json` — Saved single-instance QAOA optimization metrics (`src/qaoa_run.py`).
21. `results/qubo_test_summary.json` — Saved QUBO-to-ML cost unit test counts (`200/200` passed).
22. `results/sa_M4N4_data.npz` — Saved Bit-Flip SA (`M=4, N=4`) BER, oracle match, and runtime arrays.
23. `results/seed_scan.json` — Saved 100-seed scan categories, fractions, and per-seed records (`M=4, N=4, SNR=5 dB, p=2`).
24. `results/summary.md` — Auto-generated quantitative summary generated by `src/make_summary.py`.

---

## Snapshot of Verified Quantitative Results (`results/summary.md`)

All metrics below are taken directly from [`results/summary.md`](results/summary.md) (environment: Python `3.12.10`, `qiskit 2.6.1`, `qiskit-algorithms 0.4.0`, `numpy 2.5.4`, `scipy 1.18.1`, `matplotlib 3.11.2`, `pylatexenc 2.11`):

- **QUBO vs ML Exactness (`tests/test_qubo.py`):** `200/200` random trials passed (`0` failed) across $N \in \{2, 3, 4\}$.
- **Paired QAOA vs Baselines (`M=8, N=4`, `200` trials / `800` bits per SNR, `67.98 s` total):** At `10 dB`, ZF/MMSE/ML reach `0.0000e+00` (`0` errors), whereas QAOA gives `1.1250e-01` (`90` errors, `71.50%` oracle ML-match) at `p=1` (`0.2297 s/trial`) and `7.5000e-03` (`6` errors, `97.00%` oracle ML-match) at `p=2` (`0.6232 s/trial`).
- **Paired Depth Study (`M=4, N=4`, `200` trials / `800` bits per SNR, `140.56 s` total):** At `5 dB`, ML achieves `3.5000e-02` (`28` errors), while QAOA achieves `1.7125e-01` (`57.50%` oracle match) at `p=1` (`0.2282 s/trial`), `8.2500e-02` (`77.00%` oracle match) at `p=2` (`0.6173 s/trial`), and `7.6250e-02` (`81.00%` oracle match) at `p=3` (`1.0317 s/trial`, rising to `95.00%` oracle match at `15 dB`).
- **Bit-Flip SA (`M=4, N=4`, `200` sweeps $\times$ `5` restarts):** Matches ML (`100.00%` SA oracle ML-match at all four SNRs `0, 5, 10, 15 dB`) in `0.01613 s` average time per instance.
- **100-Seed Scan (`M=4, N=4, SNR=5.0 dB, p=2, seeds=0..99`, `13.42 s`):** QAOA matches the ML bitstring in `72/100` (`72.00%`) seeds — `66/100` (`66.00%`) all error-free, `4/100` (`4.00%`) Category `(a)` (`[12, 27, 53, 78]`: ZF/MMSE error while QAOA & ML succeed), `24/100` (`24.00%`) Category `(b)` (QAOA error while ML succeeds), and `6/100` (`6.00%`) where ML itself makes errors. From Group `(a)`, `seed=27` had `>=1` ZF error (`1` ZF error, `0` MMSE errors) and the largest QAOA top-vs-2nd probability gap (`0.7314`, top prob `85.96%`).
- **Circuit Size Scaling (`N=2..16`, `basis_gates=['rz', 'sx', 'x', 'cx']`, `optimization_level=1`, `0.571 s`, transpilation only):** Two-qubit `cx` count grows quadratically from `2` (`p=1`) / `4` (`p=2`) at `N=2` ($2^N=4$) to `240` (`p=1`, depth `96`) / `480` (`p=2`, depth `150`) at `N=16` ($2^N=65,536$).

---

## Limitations

- **Simulation only:** Every channel realization, Ising optimization, and probability distribution in this repository is computed in classical software simulation.
- **QAOA simulated classically on 2 to 6 qubits:** Exact statevector expectations and basis probabilities are evaluated classically at small problem sizes ($N \in \{2, 3, 4\}$ in `tests/test_qubo.py`, $N=4$ in saved BER sweeps, and interactive QAOA capped at $N \le 5$ in `app/dashboard.py`; overall small-qubit regime 2 to 6 qubits). The $N=2..16$ scaling study only counts transpiled gates and depth without simulating circuits.
- **No quantum hardware used:** No real QPU execution, gate/readout error modeling, decoherence, or physical qubit routing/SWAP overhead is included, and no real-time quantum execution occurs anywhere in `demo.py` or `app/dashboard.py`.
- **No RTL-SDR noise captured (planned future work):** All noise is synthetic AWGN over i.i.d. Rayleigh fading channels; capturing real RF noise/interference via RTL-SDR hardware is deferred to future work.
- **No claim of quantum advantage:** Across all saved paired benchmarks, shallow-depth QAOA ($p \in \{1, 2, 3\}$) does not outperform classical ZF, MMSE, brute-force ML, or Bit-Flip Simulated Annealing (`0.01613 s/instance`) in BER or runtime.
- **QAOA $p=2$ misses ML in about a quarter of $M=N=4$ instances at `5 dB`:** In the `200`-trial `M=4, N=4` benchmark (`ber_with_qaoa_M4N4_p123_data.npz`), QAOA $p=2$ achieves `77.00%` oracle ML-match at `5.0 dB` (missing ML in `23.00%` of instances), and in the `100`-seed scan at `5.0 dB`, QAOA $p=2$ misses the ML bitstring in `28/100` instances (`72.00%` oracle match, with `24/100` or `24.00%` in Category `(b)` where ML is error-free and QAOA makes errors).
- **Demo seeds were selected from a scan:** Representative Category `(a)` / `(b)` demo seeds (including `seed=27`) were chosen deliberately from the `0..99` scan (`results/seed_scan.json`, `results/demo_seed_candidates.json`) rather than cherry-picked blindly, and do not represent typical performance over all channel realizations.

---

## Not Completed

The following items are out of scope for the current midterm milestone and remain unimplemented:

- **QPSK (and higher-order QAM):** Multi-bit-per-symbol Ising/QUBO encodings beyond binary BPSK.
- **Optimizer comparison:** Systematic evaluation of classical/variational optimizers (e.g., SPSA, Nelder-Mead, Powell, L-BFGS-B, Adam/parameter-shift) beyond COBYLA and Bit-Flip SA.
- **Hardware noise capture:** Real RF receiver noise capture (e.g., RTL-SDR) and real QPU / noisy backend execution.
- **Public deployment:** Hosting or deploying the Streamlit dashboard (`app/dashboard.py`) or detector backend on public infrastructure.

---

## License

Internal research project — not for redistribution.
