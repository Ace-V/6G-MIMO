"""
inspect_seed_candidates.py -- Inspect category (a) and first 6 category (b) seeds
from results/seed_scan.json using demo_core.run_instance (unmodified settings).
Saves results/demo_seed_candidates.json.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from demo_core import run_instance
from qubo import bitstring_to_spins, spins_to_bitstring


def main():
    results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
    scan_path = os.path.join(results_dir, "seed_scan.json")
    with open(scan_path, "r", encoding="utf-8") as f:
        scan_data = json.load(f)

    cfg = scan_data["config"]
    seeds_a = [12, 27, 53, 78]
    seeds_b = scan_data["categories"]["b_qaoa_err_ml_ok_seeds"][:6]

    candidates_out = {
        "config": cfg,
        "group_a": [],
        "group_b_first6": [],
    }

    def evaluate_group(label: str, seed_list: list[int], is_group_a: bool):
        print("\n" + "=" * 90)
        print(f" {label}: seeds = {seed_list}")
        print("=" * 90)
        entries = []
        for s in seed_list:
            r = run_instance(
                M=cfg["M"], N=cfg["N"], snr_db=cfg["snr_db"], seed=s, p=cfg["p"]
            )
            sorted_top3 = sorted(
                r["prob_vector"].items(), key=lambda kv: kv[1], reverse=True
            )[:3]
            top_bs, top_prob = sorted_top3[0]
            second_prob = sorted_top3[1][1]
            top_vs_second_gap = float(top_prob - second_prob)

            be = r["bit_errors"]
            print(f"\n--- Seed {s} ---")
            print(f"  True symbols : {r['x_true'].astype(int).tolist()}  (bs '{r['true_bitstring']}')")
            print(f"  ML   decision: {r['s_ml'].astype(int).tolist()}  (bs '{r['ml_bitstring']}') | errors = {be['ml']}")
            print(f"  ZF   decision: {r['s_zf'].astype(int).tolist()}  (bs '{spins_to_bitstring(r['s_zf'])}') | errors = {be['zf']}")
            print(f"  MMSE decision: {r['s_mmse'].astype(int).tolist()}  (bs '{spins_to_bitstring(r['s_mmse'])}') | errors = {be['mmse']}")
            print(f"  SA   decision: {r['s_sa'].astype(int).tolist()}  (bs '{r['sa_bitstring']}') | errors = {be['sa']}")
            print(f"  QAOA decision: {r['s_qaoa'].astype(int).tolist()}  (bs '{r['qaoa_bitstring']}') | errors = {be['qaoa']}")
            if is_group_a:
                print(
                    f"  [Group (a) Highlight] ZF errors={be['zf']}, MMSE errors={be['mmse']}, "
                    f"QAOA top prob={top_prob:.4f} ({top_prob * 100:.2f}%), "
                    f"top-vs-second gap={top_vs_second_gap:.4f} ({top_vs_second_gap * 100:.2f} pp)"
                )
            print("  QAOA Top-3 bitstrings:")
            top3_records = []
            for rank, (bs, prob) in enumerate(sorted_top3, start=1):
                syms = bitstring_to_spins(bs).astype(int).tolist()
                tags = []
                if bs == r["true_bitstring"]:
                    tags.append("TRUE")
                if bs == r["ml_bitstring"]:
                    tags.append("ML")
                tag_str = f" [{'/'.join(tags)}]" if tags else ""
                print(f"    #{rank}: '{bs}' (symbols={syms}) -> prob = {prob:.4f} ({prob * 100:.2f}%){tag_str}")
                top3_records.append(
                    {"rank": rank, "bitstring": bs, "symbols": syms, "probability": float(prob)}
                )

            entries.append(
                {
                    "seed": int(s),
                    "x_true": r["x_true"].astype(int).tolist(),
                    "true_bitstring": r["true_bitstring"],
                    "decisions": {
                        "ml": {"symbols": r["s_ml"].astype(int).tolist(), "bitstring": r["ml_bitstring"], "bit_errors": be["ml"]},
                        "zf": {"symbols": r["s_zf"].astype(int).tolist(), "bitstring": spins_to_bitstring(r["s_zf"]), "bit_errors": be["zf"]},
                        "mmse": {"symbols": r["s_mmse"].astype(int).tolist(), "bitstring": spins_to_bitstring(r["s_mmse"]), "bit_errors": be["mmse"]},
                        "sa": {"symbols": r["s_sa"].astype(int).tolist(), "bitstring": r["sa_bitstring"], "bit_errors": be["sa"]},
                        "qaoa": {"symbols": r["s_qaoa"].astype(int).tolist(), "bitstring": r["qaoa_bitstring"], "bit_errors": be["qaoa"]},
                    },
                    "qaoa_top_probability": float(top_prob),
                    "qaoa_top_vs_second_gap": top_vs_second_gap,
                    "qaoa_top3": top3_records,
                }
            )
        return entries

    candidates_out["group_a"] = evaluate_group(
        "Group (a): ZF or MMSE error, QAOA and ML correct", seeds_a, is_group_a=True
    )
    candidates_out["group_b_first6"] = evaluate_group(
        "Group (b) (first 6): QAOA error, ML correct", seeds_b, is_group_a=False
    )

    zf_err_a = [
        e for e in candidates_out["group_a"] if e["decisions"]["zf"]["bit_errors"] >= 1
    ]
    best_a = max(zf_err_a, key=lambda e: e["qaoa_top_vs_second_gap"])
    candidates_out["best_group_a_zf_error_largest_gap"] = {
        "seed": best_a["seed"],
        "zf_bit_errors": best_a["decisions"]["zf"]["bit_errors"],
        "mmse_bit_errors": best_a["decisions"]["mmse"]["bit_errors"],
        "qaoa_top_probability": best_a["qaoa_top_probability"],
        "qaoa_top_vs_second_gap": best_a["qaoa_top_vs_second_gap"],
    }

    out_path = os.path.join(results_dir, "demo_seed_candidates.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(candidates_out, f, indent=2)
    print(f"\n[Saved] Candidate inspection saved to {out_path}")
    print(
        f"\n[Winner] Group (a) seed with >= 1 ZF error and largest QAOA top-vs-second gap: "
        f"seed={best_a['seed']} "
        f"(ZF errors={best_a['decisions']['zf']['bit_errors']}, "
        f"MMSE errors={best_a['decisions']['mmse']['bit_errors']}, "
        f"gap={best_a['qaoa_top_vs_second_gap']:.4f} / {best_a['qaoa_top_vs_second_gap']*100:.2f} pp)"
    )


if __name__ == "__main__":
    main()
