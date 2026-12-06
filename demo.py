"""
demo.py -- Thin midterm demo wrapper calling src/demo_core.run_instance.

Usage:
    python demo.py [--seed 7]
"""

import argparse
import os
import sys
import time
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from demo_core import run_instance


def main(seed: int = 7, M: int = 4, N: int = 4, snr_db: float = 10.0, p: int = 2):
    t_start = time.perf_counter()
    res = run_instance(M=M, N=N, snr_db=snr_db, seed=seed, p=p)

    print("=" * 78)
    print(f" QAOA-MIMO Live Demo  (M={M}, N={N}, SNR={snr_db:.1f} dB, p={p}, seed={seed})")
    print("=" * 78)
    print(f"Transmitted symbols x_true   : {res['x_true'].astype(int)}  (bitstring '{res['true_bitstring']}')")
    print(f"Ising h                      : {np.round(res['h'], 4)}")
    print(f"Ising J (upper-tri)          :\n{np.round(res['J'], 4)}")
    print(f"Ising offset                 : {res['offset']:.6f}")

    print("\n--- Detector Decisions ---")
    print(
        f"  {'Detector':<10} | {'Symbols':<18} | {'Bit Errors':>10} | {'Time (ms)':>10}"
    )
    print("  " + "-" * 58)
    rows = [
        ("ML (Opt)", res["s_ml"], res["bit_errors"]["ml"], res["timings_sec"]["ml"]),
        ("ZF", res["s_zf"], res["bit_errors"]["zf"], res["timings_sec"]["zf"]),
        ("MMSE", res["s_mmse"], res["bit_errors"]["mmse"], res["timings_sec"]["mmse"]),
        ("SA", res["s_sa"], res["bit_errors"]["sa"], res["timings_sec"]["sa"]),
        (f"QAOA p={p}", res["s_qaoa"], res["bit_errors"]["qaoa"], res["timings_sec"]["qaoa"]),
    ]
    for name, syms, errs, dt in rows:
        print(f"  {name:<10} | {str(syms.astype(int).tolist()):<18} | {errs:>10d} | {dt*1e3:>10.3f}")

    print("\n--- QAOA Output Summary ---")
    print(f"Optimal parameters [betas, gammas] : {np.round(res['qaoa_optimal_params'], 4)}")
    print(f"Brute-force ML bitstring & cost    : '{res['ml_bitstring']}' (cost={res['ml_cost']:.6f})")
    print(f"QAOA top bitstring & ML cost       : '{res['qaoa_bitstring']}' (cost={res['qaoa_ml_cost']:.6f})")
    print(f"Top bitstring matches ML?          : {res['qaoa_bitstring'] == res['ml_bitstring']}")

    sorted_probs = sorted(res["prob_vector"].items(), key=lambda kv: kv[1], reverse=True)
    print("Top-5 bitstring probabilities:")
    for bs, prob in sorted_probs[:5]:
        tags = []
        if bs == res["true_bitstring"]:
            tags.append("TRUE")
        if bs == res["ml_bitstring"]:
            tags.append("ML")
        tag_str = f"  [{', '.join(tags)}]" if tags else ""
        print(f"  '{bs}': {prob * 100:6.2f}%{tag_str}")

    # Plot results/demo_histogram.png highlighting both ML and true bitstrings
    results_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, "demo_histogram.png")

    bitstrings = list(res["prob_vector"].keys())
    probs = [res["prob_vector"][bs] for bs in bitstrings]
    ml_bs = res["ml_bitstring"]
    true_bs = res["true_bitstring"]

    colors = []
    hatches = []
    for bs in bitstrings:
        if bs == ml_bs and bs == true_bs:
            colors.append("#2E7D32")
            hatches.append("//")
        elif bs == ml_bs:
            colors.append("#E65100")
            hatches.append("")
        elif bs == true_bs:
            colors.append("#2E7D32")
            hatches.append("")
        else:
            colors.append("#1976D2")
            hatches.append("")

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    bars = ax.bar(bitstrings, probs, color=colors, edgecolor="black", linewidth=0.9)
    for bar, h_pat in zip(bars, hatches):
        if h_pat:
            bar.set_hatch(h_pat)

    legend_handles = []
    if ml_bs == true_bs:
        legend_handles.append(
            Patch(
                facecolor="#2E7D32",
                edgecolor="black",
                hatch="//",
                label=f"True & ML Optimal ('{ml_bs}')",
            )
        )
    else:
        legend_handles.append(
            Patch(facecolor="#E65100", edgecolor="black", label=f"Brute-Force ML ('{ml_bs}')")
        )
        legend_handles.append(
            Patch(facecolor="#2E7D32", edgecolor="black", label=f"True Transmitted ('{true_bs}')")
        )
    legend_handles.append(Patch(facecolor="#1976D2", edgecolor="black", label="Other Basis States"))
    ax.legend(handles=legend_handles, loc="upper right", fontsize=9.5, framealpha=0.92)

    ax.set_xlabel("Basis State Bitstring (little-endian: qubit N-1 ... qubit 0)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Exact Statevector Probability |<b|psi>|^2", fontsize=11, fontweight="bold")
    ax.set_title(
        f"QAOA (p={p}) Demo Measurement Distribution (M={M}, N={N}, SNR={snr_db:.0f} dB, seed={seed})\n"
        f"QAOA Top: '{res['qaoa_bitstring']}' ({res['prob_vector'][res['qaoa_bitstring']]*100:.1f}%)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_ylim(0, max(probs) * 1.22)
    plt.xticks(rotation=45, ha="right", fontsize=9)

    top_i = int(np.argmax(probs))
    ax.annotate(
        f"{probs[top_i]*100:.1f}%",
        xy=(top_i, probs[top_i]),
        xytext=(0, 4),
        textcoords="offset points",
        ha="center",
        fontweight="bold",
        fontsize=9,
    )

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    total_elapsed = time.perf_counter() - t_start
    print(f"\n[Saved] Demo histogram saved to {out_path}")
    print(f"Total demo.py wall time: {total_elapsed:.3f} s")
    print("=" * 78)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QAOA-MIMO Single-Instance Demo")
    parser.add_argument("--seed", type=int, default=7, help="Random seed (default: 7)")
    args = parser.parse_args()
    main(seed=args.seed)
