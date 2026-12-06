"""
run_qaoa_ber.py -- Paired BER evaluation of QAOA (p=1 and p=2) vs ZF, MMSE, and ML.

System Configuration:
---------------------
- N = 4 transmit users (4 qubits)
- M = 8 receive antennas
- Modulation: BPSK (x in {-1, +1}^N)
- Channel: Rayleigh fading H ~ CN(0, 1)
- SNR points evaluated: {0, 5, 10, 15} dB
- Classical Baselines (paired on the exact same channel snapshots):
    * Zero-Forcing (ZF)
    * Linear MMSE (with real-valued noise variance sigma2_real = sigma^2 / 2)
    * Brute-force Maximum-Likelihood (ML)
- Quantum Solver (QAOA, p=1 and p=2):
    1. Normalize Ising coefficients (h, J) by max(|h|, |J|) for circuit conditioning;
       decode using the original unscaled problem so bitstring-to-symbol mapping is unchanged.
    2. Build circuit with QAOAAnsatz(cost_operator=H_scaled, reps=p) and evaluate exact
       expectation value <H_scaled> via Statevector.expectation_value (verified to 1e-12
       against vectorized exact Walsh-Hadamard statevector simulation for fast 200+ trials),
       optimized with scipy.optimize.minimize(method="COBYLA").
    3. Smart initialization:
         - p=1: coarse 15x15 grid scan over gamma in [0, pi], beta in [0, pi/2],
                refined with COBYLA, plus 3 extra random starts.
         - p=2: linear-ramp (adiabatic-inspired) initialization + 3 extra random starts.
    4. Exact decoding (no shots): extract exact output statevector probabilities and pick
       the highest-probability bitstring; track "oracle fraction" (matches with ML).
    5. Paired Monte Carlo statistics: >= 200 trials per SNR point on the same snapshots.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
import sys
import time
import warnings
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

# Project imports (keep top-level free of Qiskit so worker processes spawn in <0.5s)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from baselines import get_bpsk_candidates, ml_detect, mmse_detect, zf_detect
from channel import simulate, snr_db_to_sigma2

# Precomputed N=4 Walsh-Hadamard transform and mixer eigenvalues for exact statevector simulation:
#   U_B(beta) = exp(-i * beta * sum_j X_j) = H^{otimes N} exp(-i * beta * sum_j Z_j) H^{otimes N}
_GAMMA_GRID = np.linspace(0.0, np.pi, 15)
_BETA_GRID = np.linspace(0.0, np.pi / 2.0, 15)


@lru_cache(maxsize=8)
def _get_walsh_ops(n_qubits: int):
    """Cached Walsh-Hadamard transform and mixer eigenvalues for arbitrary N qubits."""
    h1 = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)
    hn = h1
    for _ in range(n_qubits - 1):
        hn = np.kron(hn, h1)
    z_sum = np.array([n_qubits - 2 * bin(k).count("1") for k in range(1 << n_qubits)], dtype=float)
    psi0 = np.full(1 << n_qubits, 1.0 / np.sqrt(1 << n_qubits), dtype=np.complex128)
    exp_b_grid = np.exp(-1j * _BETA_GRID[:, None] * z_sum[None, :])
    return hn, z_sum, psi0, exp_b_grid


def _fast_ising_diag_and_spins(H_r: np.ndarray, y_r: np.ndarray):
    """Compute unscaled/scaled Ising diagonal energies and bitstrings cleanly in NumPy."""
    A = H_r.T @ H_r
    b = H_r.T @ y_r
    N = A.shape[0]
    h = -2.0 * b
    J = np.zeros((N, N))
    for i in range(N):
        for j in range(i + 1, N):
            J[i, j] = 2.0 * A[i, j]

    # Why normalize (h, J) by scale = max(|h|, |J|)?
    # -------------------------------------------------
    # With M=8 antennas, raw h and J entries reach magnitudes of 10-50, causing rapid
    # phase wrapping in exp(-i * gamma * H_C) and trapping COBYLA. Scaling by max(|h|, |J|)
    # keeps Pauli weights in [-1, 1] without changing eigenstates or energy ordering;
    # decoding uses the original bitstring-to-symbol mapping so BER semantics are unchanged.
    scale = max(float(np.max(np.abs(h))), float(np.max(np.abs(J))), 1e-12)
    h_s = h / scale
    J_s = J / scale

    # Exact diagonal <k| H_scaled |k> for Qiskit little-endian computational basis k in 0..2^N-1
    # Bit i of k is qubit i: |0> -> +1, |1> -> -1 => s_i = 1 - 2 * ((k >> i) & 1)
    dim = 1 << N
    H_diag = np.zeros(dim, dtype=float)
    for k in range(dim):
        s = np.array([1.0 - 2.0 * ((k >> i) & 1) for i in range(N)], dtype=float)
        val = float(np.dot(h_s, s))
        for i in range(N):
            for j in range(i + 1, N):
                val += J_s[i, j] * s[i] * s[j]
        H_diag[k] = val
    return h_s, J_s, scale, H_diag


def _exact_qaoa_state_probs(H_diag: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Exact statevector probabilities for QAOAAnsatz parameter order [betas, gammas]."""
    n_qubits = int(round(np.log2(len(H_diag))))
    hn, z_sum, psi0, _ = _get_walsh_ops(n_qubits)
    p = len(theta) // 2
    betas = theta[:p]
    gammas = theta[p:]
    psi = psi0
    for b, g in zip(betas, gammas):
        psi = psi * np.exp(-1j * g * H_diag)
        psi = hn @ (np.exp(-1j * b * z_sum) * (hn @ psi))
    return np.abs(psi) ** 2


def _optimize_fast_qaoa(
    H_diag: np.ndarray,
    reps: int,
    maxiter: int,
    opt_rng: np.random.Generator,
    n_random_starts: int = 3,
):
    """Exact statevector QAOA optimization with smart init + multi-start COBYLA."""
    n_qubits = int(round(np.log2(len(H_diag))))
    hn, _, psi0, exp_b_grid = _get_walsh_ops(n_qubits)
    initial_points = []

    if reps == 1:
        # Coarse 15x15 grid scan over gamma in [0, pi], beta in [0, pi/2]
        psi_g = np.exp(-1j * _GAMMA_GRID[:, None] * H_diag[None, :]) * psi0[None, :]
        phi_g = psi_g @ hn.T
        psi_bg = np.einsum("bi,gi,ij->bgj", exp_b_grid, phi_g, hn)
        costs_bg = np.sum((np.abs(psi_bg) ** 2) * H_diag[None, None, :], axis=-1)
        bi, gi = np.unravel_index(np.argmin(costs_bg), costs_bg.shape)
        initial_points.append(np.array([_BETA_GRID[bi], _GAMMA_GRID[gi]]))
    else:
        # Linear-ramp (adiabatic-inspired) initialization for p >= 2
        dt = 0.8
        s_mid = (np.arange(reps) + 0.5) / reps
        betas_ramp = dt * (1.0 - s_mid)
        gammas_ramp = dt * s_mid
        initial_points.append(np.concatenate([betas_ramp, gammas_ramp]))

    # Multi-start: add 3 extra random initializations
    for _ in range(n_random_starts):
        betas_rand = opt_rng.uniform(0.0, np.pi, size=reps)
        gammas_rand = opt_rng.uniform(0.0, 2.0 * np.pi, size=reps)
        initial_points.append(np.concatenate([betas_rand, gammas_rand]))

    def exact_cost(theta):
        probs = _exact_qaoa_state_probs(H_diag, theta)
        return float(np.dot(probs, H_diag))

    best_cost = np.inf
    best_theta = initial_points[0]
    for x0 in initial_points:
        opt_res = minimize(
            exact_cost,
            x0,
            method="COBYLA",
            options={"maxiter": maxiter},
        )
        if opt_res.fun < best_cost:
            best_cost = float(opt_res.fun)
            best_theta = opt_res.x

    probs = _exact_qaoa_state_probs(H_diag, best_theta)
    return best_theta, best_cost, probs


def _idx_to_spins(idx: int, N: int) -> np.ndarray:
    """Convert little-endian basis index (qubit 0 = LSB) to BPSK spins in {-1, +1}."""
    return np.array([1.0 - 2.0 * ((idx >> i) & 1) for i in range(N)], dtype=float)


def _solve_paired_trial(args):
    """Worker solving one paired MIMO snapshot across ZF, MMSE, ML, and QAOA p=1,2(,3)."""
    (
        H_r,
        y_r,
        x_true,
        sigma2_real,
        candidates,
        maxiter_p1,
        maxiter_p2,
        maxiter_p3,
        include_p3,
        opt_seed,
    ) = args
    N = H_r.shape[1]
    opt_rng = np.random.default_rng(opt_seed)

    # Classical paired baselines on the exact same (H_r, y_r)
    x_zf = zf_detect(H_r, y_r)
    x_mmse = mmse_detect(H_r, y_r, sigma2_real)
    x_ml = ml_detect(H_r, y_r, candidates)

    err_zf = int(np.sum(x_zf != x_true))
    err_mmse = int(np.sum(x_mmse != x_true))
    err_ml = int(np.sum(x_ml != x_true))

    _, _, _, H_diag = _fast_ising_diag_and_spins(H_r, y_r)

    # QAOA p=1
    t0 = time.perf_counter()
    _, _, probs_p1 = _optimize_fast_qaoa(
        H_diag, reps=1, maxiter=maxiter_p1, opt_rng=opt_rng, n_random_starts=3
    )
    t_p1 = time.perf_counter() - t0
    top_idx_p1 = int(np.argmax(probs_p1))
    x_p1 = _idx_to_spins(top_idx_p1, N)
    err_p1 = int(np.sum(x_p1 != x_true))
    oracle_p1 = int(np.array_equal(x_p1, x_ml))

    # QAOA p=2
    t0 = time.perf_counter()
    _, _, probs_p2 = _optimize_fast_qaoa(
        H_diag, reps=2, maxiter=maxiter_p2, opt_rng=opt_rng, n_random_starts=3
    )
    t_p2 = time.perf_counter() - t0
    top_idx_p2 = int(np.argmax(probs_p2))
    x_p2 = _idx_to_spins(top_idx_p2, N)
    err_p2 = int(np.sum(x_p2 != x_true))
    oracle_p2 = int(np.array_equal(x_p2, x_ml))

    # Optional QAOA p=3 (runs after p=1 and p=2 so opt_rng draws for p=1,2 are identical)
    err_p3, oracle_p3, t_p3 = 0, 0, 0.0
    if include_p3:
        t0 = time.perf_counter()
        _, _, probs_p3 = _optimize_fast_qaoa(
            H_diag, reps=3, maxiter=maxiter_p3, opt_rng=opt_rng, n_random_starts=3
        )
        t_p3 = time.perf_counter() - t0
        top_idx_p3 = int(np.argmax(probs_p3))
        x_p3 = _idx_to_spins(top_idx_p3, N)
        err_p3 = int(np.sum(x_p3 != x_true))
        oracle_p3 = int(np.array_equal(x_p3, x_ml))

    return (
        err_zf,
        err_mmse,
        err_ml,
        err_p1,
        oracle_p1,
        t_p1,
        err_p2,
        oracle_p2,
        t_p2,
        err_p3,
        oracle_p3,
        t_p3,
    )


def verify_qiskit_ansatz_equivalence(H_r: np.ndarray, y_r: np.ndarray):
    """Verify exact equivalence between Qiskit QAOAAnsatz + Statevector and fast simulator."""
    from scipy.sparse import SparseEfficiencyWarning

    warnings.filterwarnings("ignore", category=SparseEfficiencyWarning)
    from qiskit.circuit.library import QAOAAnsatz
    from qiskit.quantum_info import SparsePauliOp, Statevector
    from qubo import _pauli_z_label, _pauli_zz_label

    h_s, J_s, _, H_diag = _fast_ising_diag_and_spins(H_r, y_r)
    N = len(h_s)
    terms = [(_pauli_z_label(i, N), float(h_s[i])) for i in range(N) if h_s[i] != 0.0]
    terms += [
        (_pauli_zz_label(i, j, N), float(J_s[i, j]))
        for i in range(N)
        for j in range(i + 1, N)
        if J_s[i, j] != 0.0
    ]
    H_scaled = SparsePauliOp.from_list(terms)

    test_cases = [
        (1, np.array([0.4, 1.2])),
        (2, np.array([0.6, 0.2, 0.3, 0.8])),
        (3, np.array([0.65, 0.40, 0.15, 0.20, 0.45, 0.70])),
    ]
    for p, theta in test_cases:
        ansatz = QAOAAnsatz(cost_operator=H_scaled, reps=p)
        dec_ansatz = ansatz.decompose().decompose(["PauliEvolution"])
        sv = Statevector(dec_ansatz.assign_parameters(theta))
        qiskit_ev = float(sv.expectation_value(H_scaled).real)
        qiskit_probs = sv.probabilities()

        fast_probs = _exact_qaoa_state_probs(H_diag, theta)
        fast_ev = float(np.dot(fast_probs, H_diag))

        assert np.isclose(qiskit_ev, fast_ev, atol=1e-12), (
            f"Expectation mismatch for p={p}: {qiskit_ev} vs {fast_ev}"
        )
        assert np.allclose(qiskit_probs, fast_probs, atol=1e-12), (
            f"Probability mismatch for p={p}"
        )


def run_qaoa_ber_simulation(
    M: int = 8,
    N: int = 4,
    snr_list: tuple[int, ...] = (0, 5, 10, 15),
    trials_per_snr: int = 200,
    maxiter_p1: int = 80,
    maxiter_p2: int = 100,
    maxiter_p3: int = 150,
    include_p3: bool = False,
    seed: int = 42,
    results_dir: str | None = None,
    output_filename: str = "ber_with_qaoa.png",
    save_plot: bool = True,
) -> dict:
    """Run paired BER evaluation over SNR points for QAOA p=1, p=2 (, p=3) and baselines."""
    if include_p3:
        assert M == 4 and N == 4, "p=3 mode is enabled only for M=4, N=4"

    t_global_start = time.perf_counter()
    rng = np.random.default_rng(seed)

    if results_dir is None:
        results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
    os.makedirs(results_dir, exist_ok=True)

    # Sanity-check exact Qiskit QAOAAnsatz + Statevector.expectation_value equivalence (p=1,2,3)
    H_chk, y_chk, _ = simulate(M, N, 10.0, np.random.default_rng(seed + 999))
    verify_qiskit_ansatz_equivalence(H_chk, y_chk)

    candidates = get_bpsk_candidates(N)
    n_workers = min(16, os.cpu_count() or 4)

    depths_str = "p=1, p=2 & p=3" if include_p3 else "p=1 & p=2"
    print("=" * 134 if include_p3 else "=" * 108)
    print(f" Paired QAOA ({depths_str}) vs Classical Baselines MIMO Detection Evaluation")
    print(f" System: M={M} Rx Antennas, N={N} Users (Qubits), BPSK Modulation")
    print(f" SNR points: {list(snr_list)} dB | Paired trials per SNR: {trials_per_snr} ({trials_per_snr * N} bits/SNR)")
    print(" Solver: Normalized Ising + QAOAAnsatz exact expectation value (verified <1e-12) + COBYLA")
    p3_desc = f" | p=3: linear ramp + 3 random starts (maxiter={maxiter_p3})" if include_p3 else ""
    print(f"         p=1: 15x15 grid + 3 random starts (maxiter={maxiter_p1}) | p=2: linear ramp + 3 random starts (maxiter={maxiter_p2}){p3_desc}")
    print(f" Parallel workers: {n_workers}")
    print("=" * 134 if include_p3 else "=" * 108)

    results = {
        "snr_db": list(snr_list),
        "trials": [],
        "total_bits": [],
        "err_zf": [],
        "err_mmse": [],
        "err_ml": [],
        "err_p1": [],
        "err_p2": [],
        "err_p3": [],
        "ber_zf": [],
        "ber_mmse": [],
        "ber_ml": [],
        "ber_p1": [],
        "ber_p2": [],
        "ber_p3": [],
        "oracle_p1": [],
        "oracle_p2": [],
        "oracle_p3": [],
        "avg_time_p1": [],
        "avg_time_p2": [],
        "avg_time_p3": [],
    }

    if include_p3:
        header = (
            f"{'SNR':>4} | {'Bits':>5} | "
            f"{'ZF BER (Err)':>16} | {'MMSE BER (Err)':>16} | {'ML BER (Err)':>16} | "
            f"{'p=1 BER (Err)':>16} | {'p=1 Orcl':>8} | "
            f"{'p=2 BER (Err)':>16} | {'p=2 Orcl':>8} | "
            f"{'p=3 BER (Err)':>16} | {'p=3 Orcl':>8}"
        )
    else:
        header = (
            f"{'SNR':>4} | {'Bits':>5} | "
            f"{'ZF BER (Err)':>16} | {'MMSE BER (Err)':>16} | {'ML BER (Err)':>16} | "
            f"{'p=1 BER (Err)':>16} | {'p=1 Orcl':>8} | "
            f"{'p=2 BER (Err)':>16} | {'p=2 Orcl':>8}"
        )
    print(header)
    print("-" * len(header))

    all_t_p1 = []
    all_t_p2 = []
    all_t_p3 = []

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        for snr_idx, snr_db in enumerate(snr_list):
            sigma2_real = snr_db_to_sigma2(snr_db, N) / 2.0
            bits_count = trials_per_snr * N

            tasks = []
            for trial_idx in range(trials_per_snr):
                H_r, y_r, x_true = simulate(M, N, snr_db, rng)
                opt_seed = seed + 100000 + snr_idx * 10000 + trial_idx
                tasks.append(
                    (
                        H_r,
                        y_r,
                        x_true,
                        sigma2_real,
                        candidates,
                        maxiter_p1,
                        maxiter_p2,
                        maxiter_p3,
                        include_p3,
                        opt_seed,
                    )
                )

            outputs = list(executor.map(_solve_paired_trial, tasks, chunksize=10))

            err_zf = sum(o[0] for o in outputs)
            err_mmse = sum(o[1] for o in outputs)
            err_ml = sum(o[2] for o in outputs)
            err_p1 = sum(o[3] for o in outputs)
            orcl_p1_cnt = sum(o[4] for o in outputs)
            t_p1_list = [o[5] for o in outputs]
            err_p2 = sum(o[6] for o in outputs)
            orcl_p2_cnt = sum(o[7] for o in outputs)
            t_p2_list = [o[8] for o in outputs]
            err_p3 = sum(o[9] for o in outputs)
            orcl_p3_cnt = sum(o[10] for o in outputs)
            t_p3_list = [o[11] for o in outputs]

            all_t_p1.extend(t_p1_list)
            all_t_p2.extend(t_p2_list)
            if include_p3:
                all_t_p3.extend(t_p3_list)

            ber_zf = err_zf / bits_count
            ber_mmse = err_mmse / bits_count
            ber_ml = err_ml / bits_count
            ber_p1 = err_p1 / bits_count
            ber_p2 = err_p2 / bits_count
            ber_p3 = err_p3 / bits_count
            orcl_p1 = orcl_p1_cnt / trials_per_snr
            orcl_p2 = orcl_p2_cnt / trials_per_snr
            orcl_p3 = orcl_p3_cnt / trials_per_snr

            results["trials"].append(trials_per_snr)
            results["total_bits"].append(bits_count)
            results["err_zf"].append(err_zf)
            results["err_mmse"].append(err_mmse)
            results["err_ml"].append(err_ml)
            results["err_p1"].append(err_p1)
            results["err_p2"].append(err_p2)
            results["err_p3"].append(err_p3)
            results["ber_zf"].append(ber_zf)
            results["ber_mmse"].append(ber_mmse)
            results["ber_ml"].append(ber_ml)
            results["ber_p1"].append(ber_p1)
            results["ber_p2"].append(ber_p2)
            results["ber_p3"].append(ber_p3)
            results["oracle_p1"].append(orcl_p1)
            results["oracle_p2"].append(orcl_p2)
            results["oracle_p3"].append(orcl_p3)
            results["avg_time_p1"].append(float(np.mean(t_p1_list)))
            results["avg_time_p2"].append(float(np.mean(t_p2_list)))
            results["avg_time_p3"].append(float(np.mean(t_p3_list)))

            row = (
                f"{snr_db:>4.0f} | {bits_count:>5d} | "
                f"{ber_zf:>9.3e} ({err_zf:>3d}) | "
                f"{ber_mmse:>9.3e} ({err_mmse:>3d}) | "
                f"{ber_ml:>9.3e} ({err_ml:>3d}) | "
                f"{ber_p1:>9.3e} ({err_p1:>3d}) | {orcl_p1:>7.2%} | "
                f"{ber_p2:>9.3e} ({err_p2:>3d}) | {orcl_p2:>7.2%}"
            )
            if include_p3:
                row += f" | {ber_p3:>9.3e} ({err_p3:>3d}) | {orcl_p3:>7.2%}"
            print(row, flush=True)

    avg_t_p1 = float(np.mean(all_t_p1))
    avg_t_p2 = float(np.mean(all_t_p2))
    avg_t_p3 = float(np.mean(all_t_p3)) if include_p3 else 0.0
    total_wall = time.perf_counter() - t_global_start

    print("-" * len(header))
    print(f"Average trial compute time (p=1): {avg_t_p1:.4f} s/trial")
    print(f"Average trial compute time (p=2): {avg_t_p2:.4f} s/trial")
    if include_p3:
        print(f"Average trial compute time (p=3): {avg_t_p3:.4f} s/trial")
    print(f"Total wall-clock runtime        : {total_wall:.2f} s")

    # Save structured metrics (.npz) when writing a plot so make_summary.py reads exact values
    if save_plot:
        stem = os.path.splitext(output_filename)[0]
        npz_path = os.path.join(results_dir, f"{stem}_data.npz")
        np.savez(
            npz_path,
            M=M,
            N=N,
            seed=seed,
            include_p3=include_p3,
            maxiter_p1=maxiter_p1,
            maxiter_p2=maxiter_p2,
            maxiter_p3=maxiter_p3,
            total_wall_sec=total_wall,
            avg_time_p1_overall=avg_t_p1,
            avg_time_p2_overall=avg_t_p2,
            avg_time_p3_overall=avg_t_p3,
            **results,
        )
        print(f"[Saved] QAOA BER metrics data saved to {npz_path}")

    if not save_plot:
        return results

    # -----------------------------------------------------------------------
    # Step 3: Load high-statistics baseline curves (if M=8, N=4) or use paired baselines
    # -----------------------------------------------------------------------
    baselines_path = os.path.join(results_dir, "baselines_data.npz")
    if M == 8 and N == 4 and os.path.exists(baselines_path):
        print(f"\n[Loading] Loading baseline curves from {baselines_path} ...")
        base_data = np.load(baselines_path)
        base_snr = base_data["snr_db"]
        base_zf = base_data["ber_zf"]
        base_mmse = base_data["ber_mmse"]
        base_ml = base_data["ber_ml"]
        base_bits = int(np.max(base_data["total_bits"]))
        base_tag = "baselines_data"
    else:
        print(f"\n[Paired] Using paired ZF/MMSE/ML baselines for M={M}, N={N} ...")
        base_snr = np.array(results["snr_db"])
        base_zf = np.array(results["ber_zf"])
        base_mmse = np.array(results["ber_mmse"])
        base_ml = np.array(results["ber_ml"])
        base_bits = int(trials_per_snr * N)
        base_tag = f"paired, {trials_per_snr} trials"

    # -----------------------------------------------------------------------
    # Step 4: Save Two-Panel Figure to results/<output_filename> (200 dpi)
    # -----------------------------------------------------------------------
    overlay_path = os.path.join(results_dir, output_filename)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # --- Panel 1: Tuned QAOA (p=1 & p=2) overlaid on baselines ---
    ax1.semilogy(
        base_snr[base_zf > 0],
        base_zf[base_zf > 0],
        marker="o",
        color="#D32F2F",
        linewidth=1.8,
        markersize=5,
        alpha=0.85,
        label=f"Zero-Forcing (ZF, {base_tag})",
    )
    ax1.semilogy(
        base_snr[base_mmse > 0],
        base_mmse[base_mmse > 0],
        marker="s",
        linestyle="--",
        color="#1976D2",
        linewidth=1.8,
        markersize=5,
        alpha=0.85,
        label=f"Linear MMSE ({base_tag})",
    )
    ax1.semilogy(
        base_snr[base_ml > 0],
        base_ml[base_ml > 0],
        marker="^",
        linestyle="-.",
        color="#388E3C",
        linewidth=2.0,
        markersize=6,
        alpha=0.85,
        label=f"Optimal ML ({base_tag})",
    )

    q_snr = np.array(results["snr_db"])
    q_ber_p1 = np.array(results["ber_p1"])
    q_ber_p2 = np.array(results["ber_p2"])
    q_ber_p3 = np.array(results["ber_p3"])

    ax1.semilogy(
        q_snr[q_ber_p1 > 0],
        q_ber_p1[q_ber_p1 > 0],
        marker="D",
        linestyle="-",
        color="#8E24AA",
        linewidth=1.8,
        markersize=8,
        markeredgecolor="black",
        markeredgewidth=1.0,
        label=f"QAOA p=1 (Tuned, {trials_per_snr} trials/pt)",
        zorder=5,
    )
    if np.any(q_ber_p2 > 0):
        ax1.semilogy(
            q_snr[q_ber_p2 > 0],
            q_ber_p2[q_ber_p2 > 0],
            marker="*",
            linestyle="-",
            color="#E65100",
            linewidth=2.0,
            markersize=11,
            markeredgecolor="black",
            markeredgewidth=0.9,
            label=f"QAOA p=2 (Tuned, {trials_per_snr} trials/pt)",
            zorder=6,
        )
    if include_p3 and np.any(q_ber_p3 > 0):
        ax1.semilogy(
            q_snr[q_ber_p3 > 0],
            q_ber_p3[q_ber_p3 > 0],
            marker="P",
            linestyle="-",
            color="#00838F",
            linewidth=2.0,
            markersize=9,
            markeredgecolor="black",
            markeredgewidth=0.9,
            label=f"QAOA p=3 (Tuned, {trials_per_snr} trials/pt)",
            zorder=7,
        )

    meas_limit = 1.0 / base_bits
    ax1.axhline(
        meas_limit,
        color="gray",
        linestyle=":",
        alpha=0.6,
        label=f"Baseline Floor (1/{base_bits:,} bits)",
    )

    ax1.set_xlabel("Receive SNR (dB)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Bit Error Rate (BER)", fontsize=11, fontweight="bold")
    ax1.set_title(
        f"Tuned QAOA vs Classical Baselines ({trials_per_snr} Paired Trials/SNR)\n"
        f"M={M} Rx Antennas, N={N} Users (BPSK, Rayleigh Fading)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax1.grid(True, which="both", linestyle="--", alpha=0.5)
    ax1.set_xlim(-0.5, max(float(np.max(base_snr)), float(np.max(q_snr))) + 0.5)
    ax1.set_ylim(meas_limit * 0.5, 0.5)
    ax1.legend(loc="lower left", fontsize=8.5, framealpha=0.92)

    # --- Panel 2: Oracle ML-Match Fractions (or dual-axis p=1 vs p=2 when include_p3=False) ---
    orcl_p1_pct = 100.0 * np.array(results["oracle_p1"])
    orcl_p2_pct = 100.0 * np.array(results["oracle_p2"])
    orcl_p3_pct = 100.0 * np.array(results["oracle_p3"])

    if include_p3:
        ax2.plot(
            q_snr,
            orcl_p1_pct,
            marker="D",
            linestyle="-",
            color="#8E24AA",
            linewidth=2.0,
            markersize=7,
            markeredgecolor="black",
            label=f"QAOA p=1 (avg {avg_t_p1:.3f}s/trial)",
        )
        ax2.plot(
            q_snr,
            orcl_p2_pct,
            marker="*",
            linestyle="-",
            color="#E65100",
            linewidth=2.0,
            markersize=10,
            markeredgecolor="black",
            label=f"QAOA p=2 (avg {avg_t_p2:.3f}s/trial)",
        )
        ax2.plot(
            q_snr,
            orcl_p3_pct,
            marker="P",
            linestyle="-",
            color="#00838F",
            linewidth=2.0,
            markersize=8,
            markeredgecolor="black",
            label=f"QAOA p=3 (avg {avg_t_p3:.3f}s/trial)",
        )
        ax2.set_xlabel("Receive SNR (dB)", fontsize=11, fontweight="bold")
        ax2.set_ylabel("Oracle ML-Match Fraction (%)", fontsize=11, fontweight="bold")
        ax2.set_title(
            f"Oracle ML-Match Fraction: QAOA p=1 vs p=2 vs p=3 ({trials_per_snr} Trials/SNR)\n"
            f"M={M}, N={N} | Avg Time: p1={avg_t_p1:.3f}s, p2={avg_t_p2:.3f}s, p3={avg_t_p3:.3f}s",
            fontsize=11.2,
            fontweight="bold",
        )
        ax2.grid(True, linestyle="--", alpha=0.5)
        ax2.set_xlim(-1.0, 16.0)
        ax2.set_ylim(0, 105)
        ax2.legend(loc="lower right", fontsize=9.5, framealpha=0.92)
    else:
        ax2_oracle = ax2.twinx()

        l1 = ax2.semilogy(
            q_snr[q_ber_p1 > 0],
            q_ber_p1[q_ber_p1 > 0],
            marker="D",
            linestyle="-",
            color="#8E24AA",
            linewidth=2.0,
            markersize=8,
            markeredgecolor="black",
            label="BER: QAOA p=1",
        )
        l2 = []
        if np.any(q_ber_p2 > 0):
            l2 = ax2.semilogy(
                q_snr[q_ber_p2 > 0],
                q_ber_p2[q_ber_p2 > 0],
                marker="*",
                linestyle="-",
                color="#E65100",
                linewidth=2.0,
                markersize=11,
                markeredgecolor="black",
                label="BER: QAOA p=2",
            )

        paired_ml = np.array(results["ber_ml"])
        l_ml = []
        if np.any(paired_ml > 0):
            l_ml = ax2.semilogy(
                q_snr[paired_ml > 0],
                paired_ml[paired_ml > 0],
                marker="^",
                linestyle="-.",
                color="#388E3C",
                linewidth=1.8,
                markersize=7,
                label=f"BER: Paired ML ({trials_per_snr} trials)",
            )

        l3 = ax2_oracle.plot(
            q_snr,
            orcl_p1_pct,
            marker="o",
            linestyle=":",
            color="#6A1B9A",
            linewidth=1.6,
            markersize=6,
            label="Oracle ML Match %: p=1",
        )
        l4 = ax2_oracle.plot(
            q_snr,
            orcl_p2_pct,
            marker="s",
            linestyle=":",
            color="#BF360C",
            linewidth=1.6,
            markersize=6,
            label="Oracle ML Match %: p=2",
        )

        ax2.set_xlabel("Receive SNR (dB)", fontsize=11, fontweight="bold")
        ax2.set_ylabel("Bit Error Rate (BER)", fontsize=11, fontweight="bold")
        ax2_oracle.set_ylabel("Oracle ML-Match Fraction (%)", fontsize=11, fontweight="bold")
        ax2.set_title(
            f"QAOA p=1 vs p=2: Paired BER & ML Oracle Match ({trials_per_snr} Trials/SNR)\n"
            f"Avg Trial Time: p=1 ({avg_t_p1:.4f}s), p=2 ({avg_t_p2:.4f}s)",
            fontsize=11.5,
            fontweight="bold",
        )
        ax2.grid(True, which="both", linestyle="--", alpha=0.5)
        ax2.set_xlim(-1.0, 16.0)
        ax2.set_ylim(1e-3, 0.5)
        ax2_oracle.set_ylim(0, 108)

        lines = l1 + l2 + l_ml + l3 + l4
        labels = [line.get_label() for line in lines]
        ax2.legend(lines, labels, loc="center right", fontsize=8.8, framealpha=0.92)

    plt.tight_layout()
    fig.savefig(overlay_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[Saved] Two-panel BER + QAOA plot saved to {overlay_path}")
    print("=" * 134 if include_p3 else "=" * 108)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Paired QAOA MIMO BER Simulation")
    parser.add_argument(
        "--M",
        type=int,
        default=8,
        help="Number of receive antennas (default: 8)",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=200,
        help="Number of paired random instances per SNR point (default: 200)",
    )
    parser.add_argument(
        "--include-p3",
        action="store_true",
        help="Also evaluate QAOA p=3 (linear ramp + 3 random starts, maxiter=150) for M=4, N=4",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="ber_with_qaoa.png",
        help="Output PNG filename inside results/ (default: ber_with_qaoa.png)",
    )
    args = parser.parse_args()

    run_qaoa_ber_simulation(
        M=args.M,
        trials_per_snr=args.trials,
        include_p3=args.include_p3,
        output_filename=args.output,
    )
