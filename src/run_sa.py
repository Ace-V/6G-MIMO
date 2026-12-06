"""
run_sa.py -- Bit-flip Simulated Annealing (SA) MIMO detector vs ZF, MMSE, ML, and QAOA.

Why Bit-Flip SA Instead of scipy.optimize.dual_annealing?
---------------------------------------------------------
`scipy.optimize.dual_annealing` is designed for continuous, box-constrained real
variables x in [l, u]^N: its visiting distribution (generalized Cauchy) and local
search (L-BFGS-B / Nelder-Mead) take continuous steps in R^N. Applying it to binary
spins s in {-1, +1}^N via rounding or penalty terms introduces flat piecewise-constant
plateaus where gradients vanish and wastes continuous evaluations.

Instead, we implement discrete Metropolis bit-flip (spin-flip) Simulated Annealing
directly on the binary spin space s in {-1, +1}^N using the exact same Ising energy
E(s) = sum_i h_i s_i + sum_{i<j} J_ij s_i s_j + offset from `qubo.ising_coefficients`:
  - Each sweep proposes flipping each spin i in random order (N proposals per sweep).
  - Exact energy change for flipping s_i -> -s_i is O(N):
        dE = -2 * s_i * (h_i + sum_{j != i} J_sym[i, j] * s_j)
  - Proposals with dE <= 0 are accepted unconditionally; uphill moves (dE > 0) are
    accepted with Metropolis probability exp(-dE / T).
  - Temperature follows a geometric cooling schedule T_k = T_start * alpha^k over
    200 sweeps, repeated across 5 independent random restarts, tracking the best
    Ising energy (and corresponding ML cost) seen across all restarts.
"""

import os
import sys
import time
import matplotlib.pyplot as plt
import numpy as np

# Project imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from channel import simulate
from qubo import brute_force_ml, ising_coefficients
from run_qaoa_ber import run_qaoa_ber_simulation


def sa_ising_detect(
    h: np.ndarray,
    J: np.ndarray,
    offset: float,
    rng: np.random.Generator,
    n_sweeps: int = 200,
    n_restarts: int = 5,
) -> tuple[np.ndarray, float]:
    """Solve Ising minimization via bit-flip Simulated Annealing with geometric cooling.

    Parameters
    ----------
    h : ndarray (N,)
        Ising linear coefficients from `ising_coefficients`.
    J : ndarray (N, N)
        Upper-triangular Ising coupling matrix from `ising_coefficients`.
    offset : float
        Constant energy offset (tr(A) + c) so E(s) + offset == ||y_r - H_r s||^2.
    rng : np.random.Generator
        Seeded RNG for reproducibility.
    n_sweeps : int
        Number of full-spin sweeps per restart (default 200).
    n_restarts : int
        Number of independent random initializations (default 5).

    Returns
    -------
    best_s : ndarray (N,)
        Lowest-energy BPSK spin vector in {-1, +1}^N found across all restarts.
    best_cost : float
        Corresponding ML cost E(best_s) + offset.
    """
    N = len(h)
    # Symmetrize couplings so J_sym[i, j] gives the exact interaction weight for all j != i
    J_sym = J + J.T

    # Scale temperature endpoints to the instance's Ising coefficient magnitude
    coeff_scale = max(float(np.max(np.abs(h))), float(np.max(np.abs(J))), 1e-6)
    t_start = 2.0 * coeff_scale
    t_end = 1e-3 * coeff_scale
    cooling_rate = (t_end / t_start) ** (1.0 / max(1, n_sweeps - 1))

    best_s = None
    best_energy = np.inf

    for _ in range(n_restarts):
        # Random initial spin state s in {-1, +1}^N
        s = (2 * rng.integers(0, 2, size=N) - 1).astype(float)

        # Initial Ising energy: sum_i h_i s_i + sum_{i<j} J_ij s_i s_j
        energy = float(np.dot(h, s) + 0.5 * (s @ J_sym @ s))

        if energy < best_energy:
            best_energy = energy
            best_s = s.copy()

        temp = t_start
        for _ in range(n_sweeps):
            # Randomize spin-update order each sweep
            for i in rng.permutation(N):
                # Local field acting on spin i: h_i + sum_{j != i} J_sym[i, j] s_j
                local_field = h[i] + float(np.dot(J_sym[i], s))
                # Energy delta for flipping s_i -> -s_i
                delta_e = -2.0 * s[i] * local_field

                if delta_e <= 0.0 or rng.random() < np.exp(-delta_e / temp):
                    s[i] = -s[i]
                    energy += delta_e
                    if energy < best_energy:
                        best_energy = energy
                        best_s = s.copy()

            # Geometric cooling step
            temp *= cooling_rate

    return best_s, float(best_energy + offset)


def run_sa_comparison(
    M: int = 4,
    N: int = 4,
    snr_list: tuple[int, ...] = (0, 5, 10, 15),
    trials_per_snr: int = 200,
    n_sweeps: int = 200,
    n_restarts: int = 5,
    seed: int = 42,
    results_dir: str | None = None,
) -> dict:
    """Run bit-flip SA on the exact 200 paired instances and overlay with ZF/MMSE/ML/QAOA."""
    if results_dir is None:
        results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
    os.makedirs(results_dir, exist_ok=True)

    # 1. Run paired ZF, MMSE, ML, QAOA p=1, QAOA p=2 using identical seed & channel snapshots
    qaoa_res = run_qaoa_ber_simulation(
        M=M,
        N=N,
        snr_list=snr_list,
        trials_per_snr=trials_per_snr,
        seed=seed,
        results_dir=results_dir,
        save_plot=False,
    )

    # 2. Replay the exact same channel RNG stream (seed=42) to evaluate bit-flip SA paired
    chan_rng = np.random.default_rng(seed)
    sa_rng = np.random.default_rng(seed + 500000)

    sa_results = {
        "snr_db": list(snr_list),
        "err_sa": [],
        "ber_sa": [],
        "oracle_sa": [],
        "avg_time_sa": [],
    }
    all_sa_times = []

    print("\n" + "=" * 124)
    print(f" Bit-Flip Simulated Annealing (SA) vs Classical Baselines & QAOA (M={M}, N={N}, {trials_per_snr} Paired Trials/SNR)")
    print(f" SA Config: Geometric cooling, {n_sweeps} sweeps, {n_restarts} restarts, fixed seed={seed}")
    print("=" * 124)
    header = (
        f"{'SNR':>4} | {'Bits':>5} | "
        f"{'ZF BER (Err)':>16} | {'MMSE BER (Err)':>16} | {'ML BER (Err)':>16} | "
        f"{'p=1 BER (Err)':>16} | {'p=2 BER (Err)':>16} | "
        f"{'SA BER (Err)':>16} | {'SA Orcl':>8} | {'SA s/inst':>9}"
    )
    print(header)
    print("-" * len(header))

    for idx, snr_db in enumerate(snr_list):
        err_sa = 0
        oracle_sa_cnt = 0
        t_list = []
        bits_count = trials_per_snr * N

        for _ in range(trials_per_snr):
            # Exact same snapshot (H_r, y_r, x_true) as run_qaoa_ber_simulation
            H_r, y_r, x_true = simulate(M, N, snr_db, chan_rng)
            s_ml, _ = brute_force_ml(H_r, y_r)
            h, J, offset = ising_coefficients(H_r, y_r)

            t0 = time.perf_counter()
            x_sa, _ = sa_ising_detect(
                h, J, offset, sa_rng, n_sweeps=n_sweeps, n_restarts=n_restarts
            )
            t_list.append(time.perf_counter() - t0)

            err_sa += int(np.sum(x_sa != x_true))
            oracle_sa_cnt += int(np.array_equal(x_sa, s_ml))

        all_sa_times.extend(t_list)
        ber_sa = err_sa / bits_count
        oracle_sa = oracle_sa_cnt / trials_per_snr
        avg_t_snr = float(np.mean(t_list))

        sa_results["err_sa"].append(err_sa)
        sa_results["ber_sa"].append(ber_sa)
        sa_results["oracle_sa"].append(oracle_sa)
        sa_results["avg_time_sa"].append(avg_t_snr)

        print(
            f"{snr_db:>4.0f} | {bits_count:>5d} | "
            f"{qaoa_res['ber_zf'][idx]:>9.3e} ({qaoa_res['err_zf'][idx]:>3d}) | "
            f"{qaoa_res['ber_mmse'][idx]:>9.3e} ({qaoa_res['err_mmse'][idx]:>3d}) | "
            f"{qaoa_res['ber_ml'][idx]:>9.3e} ({qaoa_res['err_ml'][idx]:>3d}) | "
            f"{qaoa_res['ber_p1'][idx]:>9.3e} ({qaoa_res['err_p1'][idx]:>3d}) | "
            f"{qaoa_res['ber_p2'][idx]:>9.3e} ({qaoa_res['err_p2'][idx]:>3d}) | "
            f"{ber_sa:>9.3e} ({err_sa:>3d}) | {oracle_sa:>7.2%} | {avg_t_snr:>9.5f}",
            flush=True,
        )

    avg_t_sa = float(np.mean(all_sa_times))
    print("-" * len(header))
    print(f"Average SA runtime per instance : {avg_t_sa:.5f} s/instance")
    print(f"Oracle ML-Match (QAOA p=1)      : {[f'{v:.2%}' for v in qaoa_res['oracle_p1']]}")
    print(f"Oracle ML-Match (QAOA p=2)      : {[f'{v:.2%}' for v in qaoa_res['oracle_p2']]}")
    print(f"Oracle ML-Match (Bit-Flip SA)   : {[f'{v:.2%}' for v in sa_results['oracle_sa']]}")

    sa_npz_path = os.path.join(results_dir, "sa_M4N4_data.npz")
    np.savez(
        sa_npz_path,
        M=M,
        N=N,
        seed=seed,
        sa_rng_seed=seed + 500000,
        n_sweeps=n_sweeps,
        n_restarts=n_restarts,
        trials_per_snr=trials_per_snr,
        avg_time_sa_overall=avg_t_sa,
        snr_db=sa_results["snr_db"],
        err_sa=sa_results["err_sa"],
        ber_sa=sa_results["ber_sa"],
        oracle_sa=sa_results["oracle_sa"],
        avg_time_sa=sa_results["avg_time_sa"],
        err_zf=qaoa_res["err_zf"],
        err_mmse=qaoa_res["err_mmse"],
        err_ml=qaoa_res["err_ml"],
        err_p1=qaoa_res["err_p1"],
        err_p2=qaoa_res["err_p2"],
        ber_zf=qaoa_res["ber_zf"],
        ber_mmse=qaoa_res["ber_mmse"],
        ber_ml=qaoa_res["ber_ml"],
        ber_p1=qaoa_res["ber_p1"],
        ber_p2=qaoa_res["ber_p2"],
        oracle_p1=qaoa_res["oracle_p1"],
        oracle_p2=qaoa_res["oracle_p2"],
    )
    print(f"[Saved] SA comparison metrics saved to {sa_npz_path}")

    # 3. Save plot results/ber_M4N4_with_sa.png (200 dpi)
    plot_path = os.path.join(results_dir, "ber_M4N4_with_sa.png")
    fig, ax = plt.subplots(figsize=(9.5, 6))

    snrs = np.array(snr_list, dtype=float)
    b_zf = np.array(qaoa_res["ber_zf"], dtype=float)
    b_mmse = np.array(qaoa_res["ber_mmse"], dtype=float)
    b_ml = np.array(qaoa_res["ber_ml"], dtype=float)
    b_p1 = np.array(qaoa_res["ber_p1"], dtype=float)
    b_p2 = np.array(qaoa_res["ber_p2"], dtype=float)
    b_sa = np.array(sa_results["ber_sa"], dtype=float)

    ax.semilogy(
        snrs[b_zf > 0],
        b_zf[b_zf > 0],
        marker="o",
        color="#D32F2F",
        linewidth=1.8,
        markersize=6,
        label="Zero-Forcing (ZF, paired)",
    )
    ax.semilogy(
        snrs[b_mmse > 0],
        b_mmse[b_mmse > 0],
        marker="s",
        linestyle="--",
        color="#1976D2",
        linewidth=1.8,
        markersize=6,
        label="Linear MMSE (paired)",
    )
    ax.semilogy(
        snrs[b_ml > 0],
        b_ml[b_ml > 0],
        marker="^",
        linestyle="-.",
        color="#388E3C",
        linewidth=2.0,
        markersize=7,
        label="Optimal ML (paired)",
    )
    ax.semilogy(
        snrs[b_p1 > 0],
        b_p1[b_p1 > 0],
        marker="D",
        linestyle="-",
        color="#8E24AA",
        linewidth=1.8,
        markersize=8,
        markeredgecolor="black",
        label="QAOA p=1 (Tuned)",
    )
    ax.semilogy(
        snrs[b_p2 > 0],
        b_p2[b_p2 > 0],
        marker="*",
        linestyle="-",
        color="#E65100",
        linewidth=2.0,
        markersize=11,
        markeredgecolor="black",
        label="QAOA p=2 (Tuned)",
    )
    ax.semilogy(
        snrs[b_sa > 0],
        b_sa[b_sa > 0],
        marker="X",
        linestyle=":",
        color="#111111",
        linewidth=2.2,
        markersize=9,
        label=f"Bit-Flip SA ({n_sweeps} sweeps x {n_restarts} restarts)",
        zorder=7,
    )

    floor = 1.0 / (trials_per_snr * N)
    ax.axhline(
        floor,
        color="gray",
        linestyle=":",
        alpha=0.6,
        label=f"Sensitivity Floor (1/{trials_per_snr * N} bits)",
    )

    ax.set_xlabel("Receive SNR (dB)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Bit Error Rate (BER)", fontsize=11, fontweight="bold")
    ax.set_title(
        f"MIMO Detection BER: Bit-Flip SA vs QAOA (p=1,2) & Classical Baselines\n"
        f"M={M} Rx Antennas, N={N} Users, {trials_per_snr} Paired Trials/SNR (avg SA: {avg_t_sa*1e3:.2f} ms/inst)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.set_xlim(-0.5, 15.5)
    ax.set_ylim(floor * 0.5, 0.5)
    ax.legend(loc="lower left", fontsize=9.0, framealpha=0.92)

    plt.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[Saved] SA comparison plot saved to {plot_path}")
    print("=" * 124)

    return {"qaoa": qaoa_res, "sa": sa_results}


if __name__ == "__main__":
    run_sa_comparison()
