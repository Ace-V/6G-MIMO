# End-Term Evaluation Slide Deck Content
**Project:** Quantum-Enhanced Massive MIMO Signal Detection using QAOA
**Group 28** | **Supervisor:** Dr. Jasbir Kaur | **Members:** Krrish Bhandari, Varun Gupta, Aryamann Vij

---

## Slide 1: Title & Core Scope
- **Title:** Quantum-Enhanced Massive MIMO Signal Detection using QAOA
- **Bullets:**
  - Group 28; Dr. Jasbir Kaur; Krrish Bhandari, Varun Gupta, Aryamann Vij.
  - MIMO detection formulated as QUBO, solved with QAOA, benchmarked against ZF, MMSE, ML, SA.
  - Classical simulation only; QAOA simulated on `2` to `6` qubits [summary.md s2; prompt constraint].
  - No quantum hardware used; no RTL-SDR RF noise captured (planned future work).
  - Demo seeds selected from `100`-seed scan; no speedup over classical baselines claimed [seed_scan.json].
- **Figure to place:** none
- **Speaker notes:**
  Point at the project title and team roster at the center of the slide. Say aloud: "We are Group 28, supervised by Dr. Jasbir Kaur. Our project evaluates BPSK MIMO signal detection mapped to a QUBO Ising problem and solved using QAOA, compared directly against Zero-Forcing, MMSE, brute-force ML, and bit-flip simulated annealing. Every quantum result here comes from classical exact statevector simulation on 2 to 6 qubits; no quantum hardware was executed and no RTL-SDR noise was captured. Demo seeds were selected from a 100-seed scan."

---

## Slide 2: Problem & Motivation
- **Title:** Problem & Motivation: Exponential ML vs Linear Loss
- **Bullets:**
  - Brute-force ML search space grows exponentially as $2^N$ candidate states [circuit_scaling_data.json].
  - At `N=16` users, exhaustive ML checks `65,536` combinations per channel snapshot [summary.md s10].
  - Paired `5 dB` (`N=4`): MMSE degrades from `3.7500e-03` (`M=8`) to `5.3750e-02` (`M=4`) [summary.md s6,s7].
  - Similarly, `5 dB` ZF degrades from `5.0000e-03` (`M=8`) to `6.3750e-02` (`M=4`) [summary.md s6, s7].
  - We test QAOA on `4`-qubit problems before attempting larger MIMO systems [summary.md s6, s7].
- **Figure to place:** none
- **Speaker notes:**
  Point to the comparison between the overdetermined 8x4 system and the square 4x4 system. Say aloud: "Optimal maximum-likelihood detection evaluates all 2^N spin assignments, reaching 65,536 candidates by N=16. Fast linear filters like Zero-Forcing and MMSE avoid this scaling but degrade sharply when the antenna ratio shrinks: at 5 dB with 4 users, MMSE BER jumps over fourteenfold when reducing receive antennas from 8 to 4. This motivates mapping ML detection onto an Ising Hamiltonian and testing whether shallow QAOA helps."

---

## Slide 3: System Model & QUBO / Ising Derivation
- **Title:** System Model & Exact Ising Hamiltonian Mapping
- **Bullets:**
  - Complex $y=Hx+n$ becomes real BPSK form $y_r=H_rx+n_r$ [README.md].
  - ML minimizes quadratic cost $\|y_r-H_rs\|^2$ over spins $s\in\{-1,+1\}^N$ [README.md].
  - Expanding yields fields $h=-2H_r^Ty_r$ and couplings $J=2H_r^TH_r$ [src/qubo.py].
  - Basis mapping sets qubit state $|0\rangle=+1$ and $|1\rangle=-1$ [README.md].
  - Constant offset restores ML cost: $E_{\min}+\text{offset}=\text{ML cost}$ [summary.md s3].
- **Figure to place:** none
- **Speaker notes:**
  Point sequentially from the channel equation at the top to the Ising coefficient formulas below. Say aloud: "For real BPSK modulation, complex MIMO reception becomes y_r = H_r x + n_r. Expanding the squared Euclidean distance objective yields linear Z terms h = -2 H_r^T y_r, quadratic ZZ interactions J_{ij} = 2 (H_r^T H_r)_{ij} for i < j, plus a constant energy offset. Under the computational basis rule |0> = +1 and |1> = -1 in Qiskit little-endian order, minimizing Ising expectation minimizes ML squared error."

---

## Slide 4: Verification Against Brute-Force ML
- **Title:** Verification: Exhaustive QUBO & Single-Instance ML Checks
- **Bullets:**
  - Unit suite `test_qubo.py` passed `200/200` random trials (`0` failed, `seed=42`) [qubo_test_summary.json].
  - Exhaustive $2^N$-bitstring check covers $N\in\{2,3,4\}$ against brute-force ML [summary.md s2].
  - Single-instance check (`M=4, N=4, SNR=10.0 dB, seed=42`): ML cost `0.864668` [qaoa_single_instance.json].
  - Ising ground energy `-14.505284` plus offset `15.369952` equals exact `0.864668` ML cost [summary.md s3].
  - Single-instance `p=1` hits `'1001'` (`22.27%`, ML match), while `p=2` hits `'1111'` (`False`) [qaoa_single_instance.json].
- **Figure to place:** none
- **Speaker notes:**
  Point first to the 200/200 unit test metric, then to the single-instance numerical equality check. Say aloud: "Before simulating any BER curves, we verified our Hamiltonian builder exhaustively across 200 random channels spanning 2 to 4 users, checking all 2^N basis states with zero failures. For the seed 42 reference instance, adding the 15.369952 offset to E_min = -14.505284 recovers the exact brute-force ML cost of 0.864668. Notice honestly that on this single COBYLA trace, p=1 finds ML state '1001' while untuned p=2 gets trapped in '1111'."

---

## Slide 5: QAOA Circuit & Output Distribution
- **Title:** QAOA Stage Breakdown (`M=4, N=4, SNR=10.0 dB, p=1`)
- **Bullets:**
  - Stage 1 (`H` gates): prepares equal $2^N$ superposition across `4` qubits [summary.md s3].
  - Stage 2 (`Rz`, `ZZ` gates): applies phase separator $\exp(-i \gamma H_C)$ across couplings.
  - Stage 3 (`Rx` gates): applies transverse-field mixer $\exp(-i \beta \sum X_j)$.
  - Stage 4 (measurement): samples computational basis (`qaoa_histogram.png`, classical exact statevector).
  - Single-instance `p=1` assigns `22.27%` to ML bitstring `'1001'` (`True`) [qaoa_single_instance.json].
- **Figure to place:** `results/qaoa_circuit.png` and `results/qaoa_histogram.png` (single-instance snapshot, `seed=42`)
- **Speaker notes:**
  Point from left to right across the circuit diagram first, then move to the orange/blue bar chart. Say aloud: "On the left is the decomposed p=1 QAOA circuit for four qubits. Hadamards initialize uniform superposition; single-qubit Rz and two-qubit ZZ gates encode the MIMO Ising cost; Rx gates apply the mixer before measurement. On the right, classical exact statevector probabilities show the single-instance p=1 distribution for seed 42 at 10 dB, where the optimal ML bitstring '1001' holds the highest probability mass at 22.27%."

---

## Slide 6: QAOA Tuning & Convergence Analysis
- **Title:** Tuning & Convergence: Normalized Ising, Exact Cost & Multi-Start
- **Bullets:**
  - Note: 15-trial diagnostic table is absent from `summary.md`; showing convergence trace instead [summary.md s3].
  - Scaling `h, J` stabilizes angles across SNR jumps; COBYLA evaluates exact expectation directly.
  - Linear ramp plus `3` random starts replaces single-start COBYLA in `run_qaoa_ber.py` [README.md].
  - Single-instance COBYLA (`maxiter=100`): `p=1` reaches `-6.921148` (`77.38%` span) in `46` evals [summary.md s3].
  - Without multi-start ramp, single-instance `p=2` stalls at `-3.874653` (`68.30%` span, `48` evals) [qaoa_single_instance.json].
- **Figure to place:** `results/qaoa_convergence.png` (single-instance paired `p=1` vs `p=2` trace, `seed=42`)
- **Speaker notes:**
  Point to the solid and dashed energy curves dropping relative to the horizontal E_min line, and explicitly note the missing table. Say aloud: "Because summary.md does not include the legacy 15-trial untuned table, this slide uses the convergence overlay instead. On this single-start seed 42 trace, p=1 drops smoothly to 77.38% energy span in 46 evaluations, whereas 4-parameter p=2 stalls at 68.30% in 48 evaluations. This motivated our tuned benchmark pipeline: Hamiltonian normalization, exact statevector expectation, and linear-ramp plus multi-start COBYLA."

---

## Slide 7: Classical Baselines (`M=8, N=4` Unpaired High-Statistics)
- **Title:** Classical Baselines (`M=8, N=4`, Unpaired High-Statistics)
- **Bullets:**
  - Unpaired sweep uses `20,000` trials/SNR (`80,000` bits/SNR), seeds `43, 44, 45` [summary.md s5].
  - At `0.0 dB`: ML commits `2947` errors (`3.6838e-02`), MMSE `3356`, ZF `3694` [summary.md s5].
  - At `8.0 dB`: ML drops to `5` errors (`6.2500e-05`), MMSE `17`, ZF `21` [summary.md s5].
  - At `10.0 dB`: ML achieves BER below `1/80,000` (`80,000` bits); ZF/MMSE `1` error [summary.md s5].
  - For `14.0–20.0 dB`, all detectors stay BER below `1/80,000` (`80,000` bits) [summary.md s5].
- **Figure to place:** `results/ber_baselines_highstat.png` (unpaired high-statistics, `20,000` trials/SNR)
- **Speaker notes:**
  Point to the green ML curve and the downward grey sensitivity-floor arrows along the bottom line. Say aloud: "This unpaired high-statistics plot establishes our classical baselines across 20,000 trials or 80,000 bits per SNR point at M=8, N=4 using separate seeds 43, 44, and 45. ZF and MMSE track closely, while brute-force ML gains nearly 1.5 dB over them around 8 dB. At 10 dB and above for ML—and 14 to 20 dB for all detectors—zero bit errors occurred, meaning BER is below 1/80,000 over 80,000 transmitted bits."

---

## Slide 8: `M=8, N=4` Paired QAOA (`p=1` vs `p=2`) Results
- **Title:** `M=8, N=4` Paired Evaluation: Tuned QAOA (`p=1, 2`)
- **Bullets:**
  - Same `200` instances/SNR (`800` bits/SNR, `seed=42`) paired across all five detectors [summary.md s6].
  - Depth `p=2` improves `5 dB` BER from `1.3875e-01` (`p=1`) to `2.1250e-02` (`17` errors) [summary.md s6].
  - Oracle ML-match climbs from `65.00%` (`p=1`) to `92.00%` (`p=2`) at `5 dB` [summary.md s6].
  - At `10 dB`, `p=2` hits `97.00%` oracle (`7.5000e-03`); `15 dB` is `1.0000e-02` [summary.md s6].
  - Paired ZF, MMSE, ML reach BER below `1/800` (`800` bits) at `10,15 dB` [summary.md s6].
- **Figure to place:** `results/ber_with_qaoa.png` (paired `200` trials/SNR for QAOA `p=1, 2` & Panel 2; Panel 1 overlays early-stop `baselines_data.npz`)
- **Speaker notes:**
  Point first to the purple diamond and orange star curves on the left panel, then to the dotted oracle-match lines on the right panel. Say aloud: "This plot evaluates 200 paired instances per SNR at M=8, N=4. Note that Panel 1 overlays our early-stop baseline curves while Panel 2 reports strictly paired 200-trial results. Increasing QAOA depth from p=1 to p=2 cuts 10 dB errors from 90 down to 6 and lifts ML oracle match to 97.00%. However, paired ZF, MMSE, and ML already achieve zero errors—BER below 1/800 over 800 bits—at 10 and 15 dB."

---

## Slide 9: `M=N=4` Paired Depth Study (`p=1,2,3`) & Simulated Annealing
- **Title:** Square `M=N=4` Paired Results (`p=1, 2, 3` & Bit-Flip SA)
- **Bullets:**
  - `200` paired trials/SNR (`800` bits/SNR); QAOA remains worse than ZF and MMSE throughout [summary.md s7].
  - At `5 dB`: ML `3.5000e-02`, MMSE `5.3750e-02`, ZF `6.3750e-02`, QAOA `p=3` `7.6250e-02` [summary.md s7].
  - Increasing depth `p=1, 2, 3` cuts `15 dB` BER from `1.5500e-01` to `1.7500e-02` [summary.md s7].
  - At `15 dB`, classical detectors reach BER below `1/800` (`800` bits) [summary.md s7,s8].
  - SA (`200` sweeps $\times$ `5` restarts) hits `100.00%` oracle in `0.01613 s/inst` [summary.md s8].
- **Figure to place:** `results/ber_with_qaoa_M4N4_p123.png` and `results/ber_M4N4_with_sa.png` (paired, `200` trials/SNR)
- **Speaker notes:**
  Point to the teal p=3 curve sitting above ZF and MMSE on the left chart, and the black SA crosses coinciding with green ML triangles on the SA plot. Say aloud: "Across 200 paired 4x4 trials per SNR, QAOA improves with depth: 15 dB oracle match rises from 58.50% at p=1 to 95.00% at p=3. Yet even p=3 shows higher BER than ZF and MMSE at 5 to 15 dB, where classical detectors hit BER below 1/800 over 800 bits. Classical bit-flip SA matches ML 100.00% in 16.13 milliseconds."

---

## Slide 10: Demo Seed Selection & Circuit Scaling
- **Title:** 100-Seed Honesty Scan & Circuit Size Scaling (`N=2..16`)
- **Bullets:**
  - `100`-seed scan (`M=4, N=4, 5.0 dB, p=2`): `72/100` (`72.00%`) match ML [seed_scan.json, summary.md s9].
  - Categories: `66.00%` all clear, `6.00%` ML error, `4.00%` Cat `(a)`, `24.00%` Cat `(b)` [summary.md s9].
  - Chosen `(a)` `seed=27`: ZF `1` err, MMSE/ML/SA/QAOA `0` err, top `85.96%` [demo_seed_candidates.json, summary.md s11].
  - Typical `(b)` failure `seed=5`: ML/ZF/MMSE clear (`'0100'`), QAOA misses (`'0101'`, `40.59%`) [demo_seed_candidates.json].
  - Transpiled `N=16` dense circuit: `240` (`p=1`) / `480` (`p=2`) `cx` gates vs `65,536` [summary.md s10].
- **Figure to place:** `results/circuit_scaling.png` — Caption: *"Circuit size, not runtime; idealized connectivity"* (also show `results/demo_histogram.png` for live demo)
- **Speaker notes:**
  Point first to the scan statistics, then to the scaling figure noting its caption explicitly. Say aloud: "Our demo seeds were chosen from a 100-seed scan at M=4, N=4, 5 dB, p=2. QAOA matches ML on 72% of seeds but misses 24% where ML succeeds—for example seed 5, where QAOA puts 40.59% on '0101' instead of ML '0100'. Only 4% fall in Category (a) like seed 27, where ZF errs once and QAOA gets '1101' right at 85.96%. Right: transpiled cx count scales quadratically to 480 at N=16 under idealized all-to-all connectivity—circuit size, not runtime."

---

## Slide 11: Conclusions & Future Work
- **Title:** Conclusions, Limitations & Future Work
- **Bullets:**
  - Built QUBO/Ising pipeline, exact statevector solver, `5`-tab dashboard, `100`-seed scan, scaling analyzer [README.md].
  - Verified exact QUBO-ML equivalence (`200/200`) and exact Qiskit `QAOAAnsatz` consistency [summary.md s2].
  - Higher depth improves accuracy; QAOA fails to beat classical baselines at `N=4` [summary.md s7].
  - Classical `2`-to-`6`-qubit simulation only; `p=2` misses ML in ~quarter of `5 dB` trials [summary.md s7,s9].
  - Not completed: RTL-SDR noise capture, QPSK, optimizer comparison, noise models, deployment, larger `N`.
- **Figure to place:** none
- **Speaker notes:**
  Point between the verified conclusions above and the uncompleted roadmap below. Say aloud: "We built and verified an end-to-end BPSK MIMO QUBO/Ising suite and dashboard, passing 200/200 checks. Paired benchmarks show deeper QAOA (p=1 to 3) raises oracle match, yet shallow QAOA never beats ZF, MMSE, SA, or ML at N=4 and p=2 misses ML in roughly a quarter of 5 dB 4x4 trials. All runs used classical simulation on 2 to 6 qubits; RTL-SDR noise capture, QPSK, optimizer comparisons, noise models, public deployment, and larger N remain uncompleted."

---

## Appendix A: Technical Q&A (Maximum 3 Sentences Each)

1. **Does QAOA beat ZF/MMSE?**
   No: in paired `200`-trial evaluation at `M=8, N=4` (`10 dB`), ZF and MMSE achieve `BER below 1/800` (`0` errors over `800` bits) while tuned QAOA has `1.1250e-01` BER at `p=1` and `7.5000e-03` at `p=2` `[summary.md s6]`. Even in square `M=4, N=4` at `5 dB`, ZF (`6.3750e-02`) and MMSE (`5.3750e-02`) yield lower BER than QAOA `p=1` (`1.7125e-01`), `p=2` (`8.2500e-02`), and `p=3` (`7.6250e-02`) `[summary.md s7]`.

2. **Where is the benefit over classical solvers?**
   No speedup or BER benefit over classical detectors is claimed or observed in our `N=4` benchmarks `[summary.md s6, s7, s8]`. Bit-Flip Simulated Annealing matches brute-force ML `100.00%` of the time in `0.01613 s/instance` compared to `0.6173 s/trial` for QAOA `p=2` (`M=4, N=4`) `[summary.md s7, s8]`. Our value is an exact QUBO/Ising benchmark baseline quantifying depth scaling (`p=1` to `3`) and transpiled gate growth (`N=2..16`) `[summary.md s7, s10]`.

3. **Why no quantum hardware?**
   Midterm scope focused strictly on exact mathematical verification (`200/200` QUBO checks) and noise-free classical statevector benchmarking before introducing hardware noise `[summary.md s2, README.md]`. Running on physical QPUs would add device queue latency, gate/readout errors, and SWAP routing overhead beyond our dense all-to-all Ising assumptions `[summary.md s10, README.md]`. Real hardware execution and RTL-SDR RF noise capture remain uncompleted future work `[README.md]`.

4. **Why does `p=2` flatten at higher SNR?**
   In `M=8, N=4`, `p=2` BER drops to `7.5000e-03` (`6` errors) at `10 dB` and ticks slightly up to `1.0000e-02` (`8` errors) at `15 dB`, while in `M=4, N=4` it stays near `4.8750e-02` (`10 dB`) and `5.0000e-02` (`15 dB`) `[summary.md s6, s7]`. The exact root cause of this `p=2` high-SNR plateau was not isolated in a dedicated ablation experiment. Plausible contributors—such as finite `COBYLA maxiter=100` convergence limits or shallow `p=2` expressivity, given `p=3` continues dropping to `1.7500e-02` at `15 dB` `[summary.md s7]`—remain unverified hypotheses.

5. **Is your simulator correct?**
   Yes: `verify_qiskit_ansatz_equivalence` in `src/run_qaoa_ber.py` compares the fast vectorized statevector evaluator directly against Qiskit's `QAOAAnsatz.decompose().decompose(['PauliEvolution'])` and `Statevector.expectation_value` across `p in {1, 2, 3}`, asserting both expectation and $2^N$ probability agreement within `atol=1e-12` `[src/run_qaoa_ber.py]`. Separately, `tests/test_qubo.py` passes `200/200` random trials (`0` failures) verifying exact Ising energy + offset equivalence against brute-force ML `[qubo_test_summary.json, summary.md s2]`. *(Note: the runtime assertion tolerance `atol=1e-12` comes from `src/run_qaoa_ber.py` rather than `summary.md`.)*

6. **Why is the QUBO exact for BPSK?**
   For binary symbols $s \in \{-1, +1\}^N$, the identity $s_i^2 = 1$ collapses all quadratic diagonal terms into a constant scalar offset alongside $(y_r^T y_r)$ `[src/qubo.py, README.md]`. The remaining squared-error objective $\|y_r - H_r s\|^2$ consists solely of linear single-spin $Z_i$ terms and pairwise $Z_i Z_j$ couplings with no multi-bit encoding penalties `[src/qubo.py]`. Mapping $|0\rangle \leftrightarrow +1$ and $|1\rangle \leftrightarrow -1$ makes Ising ground energy plus offset match ML cost across all $2^N$ states, verified `200/200` times `[summary.md s2, s3]`.

7. **Why those demo seeds?**
   All `100` seeds (`0..99`) were systematically scanned at `M=4, N=4, SNR=5.0 dB, p=2`, yielding `4/100` (`4.00%`) Category `(a)` seeds (`[12, 27, 53, 78]`) and `24/100` (`24.00%`) Category `(b)` failure seeds `[seed_scan.json, summary.md s9]`. Candidate `seed=27` was selected objectively from Group `(a)` because it has `>=1` ZF error (`1` error) and the largest QAOA top-vs-second probability gap (`0.7314`, top probability `85.96%`) `[demo_seed_candidates.json, summary.md s11]`. Pairing Group `(a)` examples like `seed=27` with Group `(b)` examples like `seed=5` shows both where QAOA matches ML and where it fails `[summary.md s11]`.

8. **What is the runtime comparison and what does it not mean?**
   On classical simulation at `M=4, N=4`, Bit-Flip SA averages `0.01613 s/instance` versus `0.2282 s` (`p=1`), `0.6173 s` (`p=2`), and `1.0317 s` (`p=3`) per QAOA trial (`COBYLA` statevector optimization), while brute-force ML at `N=4` checks only `16` states `[summary.md s7, s8, s10]`. Meanwhile, `src/run_circuit_scaling.py` runs `0.571 s` total only to transpile circuits for `N=2..16` (`2` to `480` `cx` gates) without simulating them `[summary.md s10, circuit_scaling_data.json]`. Those timings measure classical CPU simulation and transpilation overhead on small `N`—they do **not** measure physical QPU execution runtime or predict hardware wall-clock speed.

---

## Appendix B: Claim -> Supporting File -> Section Table

| Claim / Data Point | Supporting File | Section / Key |
|---|---|---|
| Real-valued BPSK MIMO model, QUBO/Ising derivation, $|0\rangle \leftrightarrow +1$, $|1\rangle \leftrightarrow -1$ | `README.md`, `src/qubo.py` | `Overview`, `ising_coefficients` / `build_hamiltonian` |
| QUBO == ML cost verified `200/200` (`0` failed, $N \in \{2,3,4\}$, `seed=42`) | `results/summary.md`, `results/qubo_test_summary.json` | Section 2 (`## 2. QUBO / Ising Hamiltonian Verification`); `n_trials`, `n_pass`, `n_fail` |
| Single-instance `M=4, N=4, SNR=10 dB, seed=42` ML cost `0.864668`, `E_min=-14.505284`, `offset=15.369952`, `p=1` vs `p=2` | `results/summary.md`, `results/qaoa_single_instance.json` | Section 3 (`## 3. Single-Instance QAOA Demo`); `runs["1"]`, `runs["2"]` |
| QAOA `p=1` circuit diagram, histogram, and convergence figure (`M=4, N=4`) | `results/qaoa_circuit.png`, `results/qaoa_histogram.png`, `results/qaoa_convergence.png` | Generated by `src/qaoa_run.py` |
| Fast statevector simulator verified against Qiskit `QAOAAnsatz` (`atol=1e-12`, `p=1,2,3`) | `src/run_qaoa_ber.py` | `verify_qiskit_ansatz_equivalence` (lines 254–295) |
| High-statistics unpaired classical baselines (`20,000` trials/SNR, `80,000` bits/SNR, seeds `43,44,45`) | `results/summary.md`, `results/baselines_highstat_data.npz`, `results/ber_baselines_highstat.png` | Section 5 (`## 5. Classical Baselines — High-Statistics Unpaired`) |
| `M=8, N=4` paired QAOA `p=1,2` vs baselines (`200` trials/SNR, oracle `61.50%–97.00%`, `0` classical errs at `10,15 dB`) | `results/summary.md`, `results/ber_with_qaoa_data.npz`, `results/ber_with_qaoa.png` | Section 6 (`## 6. Paired QAOA (p=1, 2) vs Baselines — M=8, N=4`) |
| `M=4, N=4` paired QAOA `p=1,2,3` vs baselines (`5 dB` `p=2` oracle `77.00%`, QAOA worse than ZF/MMSE) | `results/summary.md`, `results/ber_with_qaoa_M4N4_p123_data.npz`, `results/ber_with_qaoa_M4N4_p123.png` | Section 7 (`## 7. Paired QAOA (p=1, 2, 3) vs Baselines — M=4, N=4`) |
| Bit-Flip SA (`200` sweeps $\times$ `5` restarts): `100.00%` oracle ML-match, `0.01613 s/inst` | `results/summary.md`, `results/sa_M4N4_data.npz`, `results/ber_M4N4_with_sa.png` | Section 8 (`## 8. Bit-Flip Simulated Annealing vs Baselines & QAOA`) |
| `100`-seed scan (`seeds=0..99, 5 dB, p=2`): `72/100` oracle, `4/100` Cat `(a)`, `24/100` Cat `(b)`, `6/100` ML err | `results/summary.md`, `results/seed_scan.json` | Section 9 (`## 9. Seed Scan`); `categories`, `fractions` |
| Group `(a)` `seed=27` (`gap=0.7314`, `85.96%`) & Group `(b)` `seed=5` (`'0101'` `40.59%` vs `'0100'`) | `results/summary.md`, `results/demo_seed_candidates.json` | Section 11 (`## 11. Demo Seed Candidates`); `group_a`, `group_b_first6` |
| Transpiled circuit scaling (`N=2..16`, `240`/`480` `cx` at `N=16`, `65,536` $2^N$, `0.571 s` no simulation) | `results/summary.md`, `results/circuit_scaling_data.json`, `results/circuit_scaling.png` | Section 10 (`## 10. Circuit Size Scaling`); `records`, `elapsed_sec` |
| Uncompleted roadmap items & simulation-only limitations | `README.md`, `app/dashboard.py` | `Limitations`, `Not Completed`; Tab 5 (`Status and limitations`) |

---

## Appendix C: Numbers or Claims Not Sourced from `results/` Files

The following items requested in the deck prompt do **not** appear in `results/summary.md` or `results/*.json` (listed explicitly so you can remove or adjust them if strict `results/`-only sourcing is desired):

1. **Slide 1 project metadata:** `"Quantum-Enhanced Massive MIMO Signal Detection using QAOA"`, `"Group 28"`, `"Dr. Jasbir Kaur"`, `"Krrish Bhandari"`, `"Varun Gupta"`, `"Aryamann Vij"` come from your prompt, not from `results/`.
2. **"2 to 6 qubits" (`6` qubits upper bound for QAOA simulation):** `results/summary.md` and `results/*.json` verify QUBO at `N in {2, 3, 4}` (`summary.md s2`) and simulate QAOA BER/instances at `N=4` (`summary.md s3, s6–s9, s11`); `app/dashboard.py` allows interactive QAOA up to `N=5`; `circuit_scaling_data.json` includes `N=6` (and up to `N=16`) only for circuit **transpilation**, with zero QAOA simulation at `N=5` or `N=6` in `results/`.
3. **15-trial untuned diagnostic table:** Absent from `results/summary.md` and `results/*.json` (only the legacy plot `results/ber_with_qaoa_untuned.png` exists in `results/`). Slide 6 uses `results/qaoa_convergence.png` and notes this explicitly in speaker notes.
4. **Qiskit equivalence assertion tolerance (`atol=1e-12`) in Q&A #5:** Defined in `src/run_qaoa_ber.py` lines `289` and `292` (executed at runtime), not recorded in `results/summary.md` or any `results/*.json`.
5. **"Idealized connectivity" caption wording on Slide 10:** `results/circuit_scaling_data.json` records `topology: "dense all-to-all Ising"` and `basis_gates: ["rz", "sx", "x", "cx"]` with no physical coupling map passed to `transpile()`, which implements idealized all-to-all connectivity implicitly; the exact caption text itself comes from your prompt.
6. **"No RTL-SDR noise captured (planned future work)" and roadmap items (`QPSK`, `optimizer comparison`, `noise models`, `public deployment`, `larger N`):** Negative scope statements documented in `README.md` and `app/dashboard.py` Tab 5, not output metrics in `results/summary.md` or `results/*.json`.
