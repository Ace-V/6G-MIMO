"""
run_baselines.py -- Monte Carlo BER simulation of MIMO baselines: ZF, MMSE, and ML.

System Configuration:
---------------------
- Modulation: BPSK (x in {-1, +1}^N)
- Channel: Rayleigh fading H ~ CN(0, 1), M=8 receive antennas, N=4 transmit users (M >= N)
- Noise: Complex AWGN n ~ CN(0, sigma^2 I), where sigma^2 = N / SNR_linear
  Real-valued equivalent noise variance: sigma2_real = sigma^2 / 2
- Detection methods:
    1. Zero-Forcing (ZF):      x_hat = sign(pinv(H_r) @ y_r)
    2. Linear MMSE:            x_hat = sign((H_r^T H_r + sigma2_real * I)^(-1) H_r^T y_r)
    3. Maximum-Likelihood (ML): x_hat = argmin_{s in {-1, +1}^N} ||y_r - H_r s||^2
- Stopping rule:
  Simulate up to `max_trials` (25,000 snapshots, i.e., 100,000 bits) or until
  at least `min_errors` (100 bit errors) are observed in all detectors.
- Verification:
  At every SNR, ML is theoretically optimal and must satisfy BER_ML <= BER_MMSE.
  If not, a bug is flagged.
"""

import argparse
import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt

# Ensure src/ is on the path regardless of invocation directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from channel import simulate, snr_db_to_sigma2
from baselines import zf_detect, mmse_detect, ml_detect, get_bpsk_candidates


def run_monte_carlo_baselines(
    M: int = 8,
    N: int = 4,
    snr_db_range: tuple[int, int, int] = (0, 20, 2),
    min_errors: int = 100,
    max_trials: int = 25000,
    seed: int = 42,
    results_dir: str | None = None,
) -> dict:
    """Run Monte Carlo BER simulation over a range of SNRs and plot results.

    Parameters
    ----------
    M : int
        Number of receive antennas (default 8).
    N : int
        Number of single-antenna users (default 4).
    snr_db_range : tuple of (start, stop, step)
        SNR values in dB (default 0 to 20 dB in steps of 2 dB).
    min_errors : int
        Target minimum bit errors before early exit (default 100).
    max_trials : int
        Maximum number of channel snapshots per SNR point (default 25000).
    seed : int
        Fixed random seed for reproducibility (default 42).
    results_dir : str, optional
        Directory to save results plots (default '<project_root>/results').

    Returns
    -------
    results : dict
        Dictionary of simulated SNR points, trials, bit errors, and BERs.
    """
    if results_dir is None:
        results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
    t_start = time.time()
    rng = np.random.default_rng(seed)
    os.makedirs(results_dir, exist_ok=True)

    # Precompute all 2^N BPSK candidate vectors once for fast vectorized ML
    candidates = get_bpsk_candidates(N)

    snr_values = list(range(snr_db_range[0], snr_db_range[1] + 1, snr_db_range[2]))

    results = {
        "snr_db": snr_values,
        "trials": [],
        "total_bits": [],
        "err_zf": [],
        "err_mmse": [],
        "err_ml": [],
        "ber_zf": [],
        "ber_mmse": [],
        "ber_ml": [],
    }

    print("=" * 80)
    print(f" MIMO Baselines Monte Carlo BER Simulation (M={M} Rx, N={N} Users, BPSK)")
    print(f" Target min errors: {min_errors} | Max trials per SNR: {max_trials}")
    print("=" * 80)

    # Header for table output
    table_header = (
        f"{'SNR (dB)':>8} | {'Trials':>7} | {'Total Bits':>10} | "
        f"{'ZF Errors':>9} | {'MMSE Errs':>9} | {'ML Errors':>9} | "
        f"{'BER ZF':>11} | {'BER MMSE':>11} | {'BER ML':>11} | {'ML<=MMSE?':>9}"
    )
    print(table_header)
    print("-" * len(table_header))

    for snr_db in snr_values:
        # Step 1: Compute noise variance for the complex model and real-valued equivalent
        # Complex noise variance: sigma^2 = N / SNR_linear
        sigma2_complex = snr_db_to_sigma2(snr_db, N)
        # Real-valued equivalent noise variance: sigma2_real = sigma^2 / 2
        sigma2_real = sigma2_complex / 2.0

        err_zf = 0
        err_mmse = 0
        err_ml = 0
        total_bits = 0
        num_trials = 0

        # Step 2: Monte Carlo trial loop
        for trial in range(1, max_trials + 1):
            num_trials = trial
            # Generate real-valued MIMO channel snapshot: H_r (2M, N), y_r (2M,), x_true (N,)
            H_r, y_r, x_true = simulate(M, N, snr_db, rng)

            # Detector decisions
            x_zf = zf_detect(H_r, y_r)
            x_mmse = mmse_detect(H_r, y_r, sigma2_real)
            x_ml = ml_detect(H_r, y_r, candidates)

            # Accumulate bit errors
            err_zf += int(np.sum(x_zf != x_true))
            err_mmse += int(np.sum(x_mmse != x_true))
            err_ml += int(np.sum(x_ml != x_true))
            total_bits += N

            # Early stopping check: if all detectors have observed at least min_errors
            if err_zf >= min_errors and err_mmse >= min_errors and err_ml >= min_errors:
                break

        # Compute empirical Bit Error Rates
        ber_zf = err_zf / total_bits
        ber_mmse = err_mmse / total_bits
        ber_ml = err_ml / total_bits

        # Verification: ML is optimal; its BER must be <= MMSE BER (within statistical tie tolerance)
        ml_le_mmse = ber_ml <= (ber_mmse + 1e-12)
        if not ml_le_mmse:
            print(
                f"\n[!] BUG DETECTED at SNR={snr_db} dB: "
                f"ML BER ({ber_ml:.6e}) exceeds MMSE BER ({ber_mmse:.6e})!"
            )
            raise AssertionError(f"ML BER exceeded MMSE BER at SNR={snr_db} dB")

        # Record metrics
        results["trials"].append(num_trials)
        results["total_bits"].append(total_bits)
        results["err_zf"].append(err_zf)
        results["err_mmse"].append(err_mmse)
        results["err_ml"].append(err_ml)
        results["ber_zf"].append(ber_zf)
        results["ber_mmse"].append(ber_mmse)
        results["ber_ml"].append(ber_ml)

        # Print table row
        check_str = "PASS" if ml_le_mmse else "FAIL"
        print(
            f"{snr_db:>8.1f} | {num_trials:>7d} | {total_bits:>10d} | "
            f"{err_zf:>9d} | {err_mmse:>9d} | {err_ml:>9d} | "
            f"{ber_zf:>11.4e} | {ber_mmse:>11.4e} | {ber_ml:>11.4e} | {check_str:>9}"
        )

    print("-" * len(table_header))
    elapsed_time = time.time() - t_start
    print(f"Simulation completed in {elapsed_time:.2f} seconds.")

    # -----------------------------------------------------------------------
    # Step 3: Plot Semilog BER vs SNR
    # -----------------------------------------------------------------------
    plot_path = os.path.join(results_dir, "ber_baselines.png")
    fig, ax = plt.subplots(figsize=(9, 6))

    # Mask zero-error points for semilog plotting to avoid log(0) warnings
    snrs = np.array(results["snr_db"])
    b_zf = np.array(results["ber_zf"])
    b_mmse = np.array(results["ber_mmse"])
    b_ml = np.array(results["ber_ml"])

    # Plot detector curves with distinctive markers and styling
    ax.semilogy(
        snrs[b_zf > 0],
        b_zf[b_zf > 0],
        marker="o",
        color="#D32F2F",
        linewidth=1.8,
        markersize=6,
        label="Zero-Forcing (ZF)",
    )
    ax.semilogy(
        snrs[b_mmse > 0],
        b_mmse[b_mmse > 0],
        marker="s",
        linestyle="--",
        color="#1976D2",
        linewidth=1.8,
        markersize=6,
        label="Linear MMSE",
    )
    ax.semilogy(
        snrs[b_ml > 0],
        b_ml[b_ml > 0],
        marker="^",
        linestyle="-.",
        color="#388E3C",
        linewidth=2.0,
        markersize=7,
        label="Maximum-Likelihood (ML) - Optimal",
    )

    # Plot empirical sensitivity threshold line: 1 / max_total_bits
    max_bits = max(results["total_bits"])
    meas_limit = 1.0 / max_bits
    ax.axhline(
        meas_limit,
        color="gray",
        linestyle=":",
        alpha=0.7,
        label=f"Sensitivity Floor (1/{max_bits:,} bits)",
    )

    ax.set_xlabel("Receive SNR (dB)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Bit Error Rate (BER)", fontsize=11, fontweight="bold")
    ax.set_title(
        f"MIMO Detection BER vs SNR (M={M} Rx Antennas, N={N} Users, BPSK)\n"
        f"Rayleigh Fading Channel (Zero-Forcing vs Linear MMSE vs Brute-Force ML)",
        fontsize=12,
        fontweight="bold",
    )

    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.set_xlim(min(snrs) - 0.5, max(snrs) + 0.5)
    ax.set_ylim(meas_limit * 0.5, 0.2)
    ax.legend(loc="lower left", fontsize=10, framealpha=0.9)

    plt.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[Saved] BER performance plot saved to {plot_path}")

    # Save numeric results for reuse in downstream scripts (e.g., run_qaoa_ber.py, make_summary.py)
    data_path = os.path.join(results_dir, "baselines_data.npz")
    np.savez(
        data_path,
        M=M,
        N=N,
        seed=seed,
        min_errors=min_errors,
        max_trials=max_trials,
        elapsed_sec=elapsed_time,
        **results,
    )
    print(f"[Saved] Baseline metrics data saved to {data_path}")

    return results


def run_high_stat_unpaired_baselines(
    M: int = 8,
    N: int = 4,
    snr_db_range: tuple[int, int, int] = (0, 20, 2),
    trials_per_snr: int = 20000,
    seed: int = 42,
    results_dir: str | None = None,
) -> dict:
    """Run high-statistics unpaired Monte Carlo BER simulation for ZF, MMSE, and ML.

    Each detector is evaluated on its own independent RNG stream (unpaired),
    running a fixed `trials_per_snr` (>= 20,000) snapshots per SNR point.
    Zero-error points are plotted as downward-arrow markers at 1 / (total_bits).
    Does NOT overwrite existing ber_baselines.png or baselines_data.npz.
    """
    assert trials_per_snr >= 20000, f"High-stat mode requires >= 20000 trials, got {trials_per_snr}"
    if results_dir is None:
        results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
    os.makedirs(results_dir, exist_ok=True)

    t_start = time.time()
    rng_zf = np.random.default_rng(seed + 1)
    rng_mmse = np.random.default_rng(seed + 2)
    rng_ml = np.random.default_rng(seed + 3)

    candidates = get_bpsk_candidates(N)
    snr_values = list(range(snr_db_range[0], snr_db_range[1] + 1, snr_db_range[2]))
    total_bits = trials_per_snr * N

    results = {
        "snr_db": snr_values,
        "trials": trials_per_snr,
        "total_bits": total_bits,
        "err_zf": [],
        "err_mmse": [],
        "err_ml": [],
        "ber_zf": [],
        "ber_mmse": [],
        "ber_ml": [],
    }

    print("=" * 102)
    print(f" High-Statistics Unpaired MIMO Baselines (M={M} Rx, N={N} Users, BPSK)")
    print(f" Mode: UNPAIRED (independent channels per detector) | {trials_per_snr:,} trials/SNR ({total_bits:,} bits/SNR)")
    print("=" * 102)
    header = (
        f"{'SNR (dB)':>8} | {'Trials':>7} | {'Total Bits':>10} | "
        f"{'ZF Errs':>8} | {'MMSE Errs':>9} | {'ML Errs':>8} | "
        f"{'BER ZF':>11} | {'BER MMSE':>11} | {'BER ML':>11}"
    )
    print(header)
    print("-" * len(header))

    for snr_db in snr_values:
        sigma2_real = snr_db_to_sigma2(snr_db, N) / 2.0

        err_zf = 0
        err_mmse = 0
        err_ml = 0

        for _ in range(trials_per_snr):
            # Independent (unpaired) channel & noise draws per detector
            H_zf, y_zf, x_zf_true = simulate(M, N, snr_db, rng_zf)
            err_zf += int(np.sum(zf_detect(H_zf, y_zf) != x_zf_true))

            H_mm, y_mm, x_mm_true = simulate(M, N, snr_db, rng_mmse)
            err_mmse += int(np.sum(mmse_detect(H_mm, y_mm, sigma2_real) != x_mm_true))

            H_ml, y_ml, x_ml_true = simulate(M, N, snr_db, rng_ml)
            err_ml += int(np.sum(ml_detect(H_ml, y_ml, candidates) != x_ml_true))

        ber_zf = err_zf / total_bits
        ber_mmse = err_mmse / total_bits
        ber_ml = err_ml / total_bits

        results["err_zf"].append(err_zf)
        results["err_mmse"].append(err_mmse)
        results["err_ml"].append(err_ml)
        results["ber_zf"].append(ber_zf)
        results["ber_mmse"].append(ber_mmse)
        results["ber_ml"].append(ber_ml)

        print(
            f"{snr_db:>8.1f} | {trials_per_snr:>7d} | {total_bits:>10d} | "
            f"{err_zf:>8d} | {err_mmse:>9d} | {err_ml:>8d} | "
            f"{ber_zf:>11.4e} | {ber_mmse:>11.4e} | {ber_ml:>11.4e}",
            flush=True,
        )

    elapsed = time.time() - t_start
    print("-" * len(header))
    print(f"High-stat unpaired simulation completed in {elapsed:.2f} seconds.")

    # Save numeric results for make_summary.py
    highstat_data_path = os.path.join(results_dir, "baselines_highstat_data.npz")
    np.savez(
        highstat_data_path,
        M=M,
        N=N,
        seed=seed,
        seed_zf=seed + 1,
        seed_mmse=seed + 2,
        seed_ml=seed + 3,
        elapsed_sec=elapsed,
        **results,
    )
    print(f"[Saved] High-stat baseline metrics saved to {highstat_data_path}")

    # Plot to results/ber_baselines_highstat.png (200 dpi)
    plot_path = os.path.join(results_dir, "ber_baselines_highstat.png")
    fig, ax = plt.subplots(figsize=(9.5, 6))

    snrs = np.array(results["snr_db"], dtype=float)
    b_zf = np.array(results["ber_zf"], dtype=float)
    b_mmse = np.array(results["ber_mmse"], dtype=float)
    b_ml = np.array(results["ber_ml"], dtype=float)
    upper_bound = 1.0 / total_bits

    # Simulated nonzero BER curves (unpaired)
    ax.semilogy(
        snrs[b_zf > 0],
        b_zf[b_zf > 0],
        marker="o",
        color="#D32F2F",
        linewidth=1.8,
        markersize=6,
        label="Zero-Forcing (ZF, unpaired)",
    )
    ax.semilogy(
        snrs[b_mmse > 0],
        b_mmse[b_mmse > 0],
        marker="s",
        linestyle="--",
        color="#1976D2",
        linewidth=1.8,
        markersize=6,
        label="Linear MMSE (unpaired)",
    )
    ax.semilogy(
        snrs[b_ml > 0],
        b_ml[b_ml > 0],
        marker="^",
        linestyle="-.",
        color="#388E3C",
        linewidth=2.0,
        markersize=7,
        label="Maximum-Likelihood (ML, unpaired)",
    )

    # Zero-error upper bound markers (downward arrows at 1 / total_bits)
    # Slight horizontal offsets (-0.18, 0.0, +0.18 dB) keep all three colors visible when overlapping
    zero_configs = [
        (b_zf, "#D32F2F", -0.18),
        (b_mmse, "#1976D2", 0.0),
        (b_ml, "#388E3C", 0.18),
    ]
    any_zero = False
    for b_arr, col, dx in zero_configs:
        z_mask = b_arr == 0
        if np.any(z_mask):
            any_zero = True
            ax.semilogy(
                snrs[z_mask] + dx,
                np.full(np.sum(z_mask), upper_bound),
                marker="v",
                linestyle="None",
                color=col,
                markersize=8,
                markeredgecolor="black",
                markeredgewidth=0.7,
            )

    if any_zero:
        # Legend proxy entry explaining the downward-arrow upper bound markers
        ax.semilogy(
            [],
            [],
            marker="v",
            linestyle="None",
            color="gray",
            markersize=8,
            markeredgecolor="black",
            markeredgewidth=0.7,
            label=f"0 errors: 1/(total bits) = {upper_bound:.2e} upper bound",
        )

    ax.axhline(
        upper_bound,
        color="gray",
        linestyle=":",
        alpha=0.6,
        label=f"1/{total_bits:,} bits sensitivity floor",
    )

    ax.set_xlabel("Receive SNR (dB)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Bit Error Rate (BER)", fontsize=11, fontweight="bold")
    ax.set_title(
        f"High-Statistics Unpaired MIMO Baselines (M={M} Rx, N={N} Users, BPSK)\n"
        f"{trials_per_snr:,} Unpaired Trials/SNR ({total_bits:,} bits/SNR) — No QAOA",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.set_xlim(-0.6, 20.6)
    ax.set_ylim(upper_bound * 0.4, 0.2)
    ax.legend(loc="lower left", fontsize=9.5, framealpha=0.92)

    plt.tight_layout()
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[Saved] High-stat unpaired plot saved to {plot_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MIMO Classical Baselines BER Simulation")
    parser.add_argument(
        "--trials-high",
        nargs="?",
        const=20000,
        type=int,
        default=None,
        help="Run high-statistics unpaired mode (ZF/MMSE/ML only) with >=20000 trials/SNR",
    )
    args = parser.parse_args()

    if args.trials_high is not None:
        run_high_stat_unpaired_baselines(trials_per_snr=args.trials_high)
    else:
        run_monte_carlo_baselines()
