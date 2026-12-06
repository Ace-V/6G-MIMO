"""
scan_seeds.py -- Scan seeds 0..99 at M=4, N=4, SNR=5 dB, p=2 via demo_core.run_instance.

Prints per-seed table (seed, true symbols, bit errors for ML, ZF, MMSE, SA, QAOA),
summarizes outcome categories (a), (b), (c), and saves results/seed_scan.json.
"""

from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from demo_core import run_instance


def _eval_seed(args):
    """Evaluate a single deterministic seed via run_instance (unmodified settings)."""
    M, N, snr_db, seed, p = args
    r = run_instance(M=M, N=N, snr_db=snr_db, seed=seed, p=p)
    return {
        "seed": int(seed),
        "x_true": r["x_true"].astype(int).tolist(),
        "true_bitstring": r["true_bitstring"],
        "ml_bitstring": r["ml_bitstring"],
        "qaoa_bitstring": r["qaoa_bitstring"],
        "bit_errors": r["bit_errors"],
        "timings_sec": r["timings_sec"],
    }


def main(
    M: int = 4,
    N: int = 4,
    snr_db: float = 5.0,
    p: int = 2,
    n_seeds: int = 100,
    results_dir: str | None = None,
):
    t_start = time.perf_counter()
    if results_dir is None:
        results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
    os.makedirs(results_dir, exist_ok=True)

    tasks = [(M, N, snr_db, s, p) for s in range(n_seeds)]
    n_workers = min(8, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        records = list(executor.map(_eval_seed, tasks, chunksize=5))

    print("=" * 84)
    print(f" Seed Scan: seeds 0..{n_seeds - 1} | M={M}, N={N}, SNR={snr_db:.1f} dB, QAOA p={p}")
    print("=" * 84)
    print(f"{'Seed':>4} | {'True Symbols':<16} | {'ML':>4} | {'ZF':>4} | {'MMSE':>4} | {'SA':>4} | {'QAOA':>4}")
    print("-" * 58)

    cat_a_seeds = []  # ZF or MMSE make errors, while QAOA and ML are correct
    cat_b_seeds = []  # QAOA makes errors, while ML is correct
    cat_all_ok = []   # ML, ZF, MMSE, SA, QAOA all have 0 errors
    cat_ml_err = []   # ML itself makes errors
    cat_qaoa_eq_ml = []  # QAOA bitstring == ML bitstring

    for rec in records:
        be = rec["bit_errors"]
        s = rec["seed"]
        print(
            f"{s:>4d} | {str(rec['x_true']):<16} | "
            f"{be['ml']:>4d} | {be['zf']:>4d} | {be['mmse']:>4d} | {be['sa']:>4d} | {be['qaoa']:>4d}"
        )

        if (be["zf"] > 0 or be["mmse"] > 0) and be["qaoa"] == 0 and be["ml"] == 0:
            cat_a_seeds.append(s)
        if be["qaoa"] > 0 and be["ml"] == 0:
            cat_b_seeds.append(s)
        if be["ml"] == 0 and be["zf"] == 0 and be["mmse"] == 0 and be["sa"] == 0 and be["qaoa"] == 0:
            cat_all_ok.append(s)
        if be["ml"] > 0:
            cat_ml_err.append(s)
        if rec["qaoa_bitstring"] == rec["ml_bitstring"]:
            cat_qaoa_eq_ml.append(s)

    # Category (c): fractions across the 100 seeds
    # Also compute mutually-exclusive partition of the 100 seeds for complete clarity:
    #   1) ML error (ml > 0)
    #   2) ML ok & QAOA error (ml == 0, qaoa > 0)  [== category (b)]
    #   3) ML ok, QAOA ok, ZF or MMSE error       [== category (a)]
    #   4) All detectors (ML, ZF, MMSE, QAOA) ok  [ml==0, zf==0, mmse==0, qaoa==0]
    cat_all_ml_zf_mmse_qaoa_ok = [
        rec["seed"]
        for rec in records
        if rec["bit_errors"]["ml"] == 0
        and rec["bit_errors"]["zf"] == 0
        and rec["bit_errors"]["mmse"] == 0
        and rec["bit_errors"]["qaoa"] == 0
    ]

    fractions = {
        "cat_a_zf_or_mmse_err_qaoa_ml_ok": len(cat_a_seeds) / n_seeds,
        "cat_b_qaoa_err_ml_ok": len(cat_b_seeds) / n_seeds,
        "ml_err": len(cat_ml_err) / n_seeds,
        "all_ml_zf_mmse_qaoa_ok": len(cat_all_ml_zf_mmse_qaoa_ok) / n_seeds,
        "all_detectors_ok": len(cat_all_ok) / n_seeds,
        "qaoa_matches_ml_bitstring": len(cat_qaoa_eq_ml) / n_seeds,
    }

    elapsed = time.perf_counter() - t_start

    print("-" * 58)
    print(f"\n(a) Seeds where ZF or MMSE make errors, but QAOA and ML are correct ({len(cat_a_seeds)}/{n_seeds}):")
    print(f"    {cat_a_seeds}")
    print(f"\n(b) Seeds where QAOA makes errors, while ML is correct ({len(cat_b_seeds)}/{n_seeds}):")
    print(f"    {cat_b_seeds}")
    print(f"\n(c) Outcome category fractions (out of {n_seeds} seeds):")
    print(f"    - Category (a) ZF/MMSE err, QAOA & ML ok : {len(cat_a_seeds):>3d}/{n_seeds} ({fractions['cat_a_zf_or_mmse_err_qaoa_ml_ok']:.2%})")
    print(f"    - Category (b) QAOA err, ML ok           : {len(cat_b_seeds):>3d}/{n_seeds} ({fractions['cat_b_qaoa_err_ml_ok']:.2%})")
    print(f"    - ML makes error(s)                      : {len(cat_ml_err):>3d}/{n_seeds} ({fractions['ml_err']:.2%})")
    print(f"    - All (ML, ZF, MMSE, QAOA) ok            : {len(cat_all_ml_zf_mmse_qaoa_ok):>3d}/{n_seeds} ({fractions['all_ml_zf_mmse_qaoa_ok']:.2%})")
    print(f"    - QAOA matches ML bitstring (oracle)     : {len(cat_qaoa_eq_ml):>3d}/{n_seeds} ({fractions['qaoa_matches_ml_bitstring']:.2%})")
    print(f"\nTotal scan runtime: {elapsed:.2f} s")

    out_payload = {
        "config": {"M": M, "N": N, "snr_db": snr_db, "p": p, "n_seeds": n_seeds},
        "elapsed_sec": elapsed,
        "categories": {
            "a_zf_or_mmse_err_qaoa_ml_ok_seeds": cat_a_seeds,
            "b_qaoa_err_ml_ok_seeds": cat_b_seeds,
            "ml_err_seeds": cat_ml_err,
            "all_ml_zf_mmse_qaoa_ok_seeds": cat_all_ml_zf_mmse_qaoa_ok,
        },
        "fractions": fractions,
        "records": records,
    }
    out_path = os.path.join(results_dir, "seed_scan.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"[Saved] Seed scan results saved to {out_path}")
    print("=" * 84)


if __name__ == "__main__":
    main()
