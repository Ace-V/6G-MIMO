"""
qaoa_run.py -- Run QAOA (p=1 and p=2) for 4-qubit MIMO ML signal detection.

Mathematical Background
------------------------
1. MIMO ML Problem Formulation:
   We want to detect BPSK symbols s in {-1, +1}^N from y_r = H_r s + n.
   ML detection minimises:
       f(s) = ||y_r - H_r s||^2 = s^T A s - 2 b^T s + c
   which maps to an Ising Hamiltonian H_C = sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j
   such that <b| H_C |b> + offset == f(s).

2. QAOA (Quantum Approximate Optimization Algorithm):
   - Initial state: equal superposition |+>^N = H^{otimes N} |0>^N.
   - For depth p:
       |psi(gamma, beta)> = prod_{l=1}^p [ U(B, beta_l) U(C, gamma_l) ] |+>^N
     where:
       U(C, gamma_l) = exp(-i * gamma_l * H_C)    (cost unitary: Rz and Rzz gates)
       U(B, beta_l)  = exp(-i * beta_l * H_M)    (mixer unitary: Rx(2*beta_l) gates)
   - Classical optimizer (COBYLA) tunes 2p variational angles (gamma, beta)
     to minimise the expectation value <psi| H_C |psi>.

3. Exact Statevector Simulation:
   Using StatevectorSampler / Statevector evaluation gives exact quantum state
   amplitudes and measurement probabilities P(b) = |<b|psi>|^2 without shot noise.

4. Approximation Ratio:
   Evaluated using two standard definitions:
   a) Normalized Energy Span Ratio (Hamiltonian scale):
          r_span = (E_max - <H_C>) / (E_max - E_min) in [0, 1]
      where E_min is the true ground state energy from brute-force ML,
      and E_max is the worst-case energy.
   b) Objective Cost Ratio (ML residual scale):
          r_cost = C_opt / <C> = cost_ml / (<H_C> + offset) in (0, 1]
"""

import os
import sys
import warnings
import numpy as np
import matplotlib.pyplot as plt

# Filter non-critical SciPy sparse matrix conversion warnings from Qiskit
from scipy.sparse import SparseEfficiencyWarning
warnings.filterwarnings("ignore", category=SparseEfficiencyWarning)

# Qiskit imports
from qiskit.primitives import StatevectorSampler
from qiskit_algorithms import QAOA
from qiskit_algorithms.optimizers import COBYLA
from qiskit.quantum_info import Statevector

# Project imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from channel import simulate
from qubo import (
    build_hamiltonian,
    brute_force_ml,
    energy_of_bitstring,
    spins_to_bitstring,
    bitstring_to_spins,
)


def run_qaoa_mimo(
    M: int = 4,
    N: int = 4,
    snr_db: float = 10.0,
    seed: int = 42,
    reps_list: list[int] = (1, 2),
    maxiter: int = 100,
    results_dir: str | None = None,
):
    """Run QAOA for p in reps_list, record convergence, and generate demo artifacts."""
    rng = np.random.default_rng(seed)

    if results_dir is None:
        results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
    os.makedirs(results_dir, exist_ok=True)

    print("=" * 72)
    print(f" QAOA MIMO Signal Detection (N={N} qubits, M={M} rx antennas, SNR={snr_db:.0f} dB)")
    print(f" Layers evaluated: p in {list(reps_list)} | COBYLA maxiter={maxiter}")
    print("=" * 72)

    # -----------------------------------------------------------------------
    # Step 1: Generate MIMO Channel Snapshot and Reference ML Solution
    # -----------------------------------------------------------------------
    # Real-valued equivalent channel: H_r has shape (2M, N), y_r has shape (2M,)
    H_r, y_r, x_true = simulate(M, N, snr_db, rng)

    # Classical ground truth via exhaustive brute-force search over all 2^N states
    s_ml, cost_ml = brute_force_ml(H_r, y_r)
    ml_bitstring = spins_to_bitstring(s_ml)

    print(f"Transmitted symbols x_true   : {x_true.astype(int)}")
    print(f"Brute-force ML symbol s_ml   : {s_ml.astype(int)}  (cost = {cost_ml:.6f})")
    print(f"ML bitstring (little-endian) : '{ml_bitstring}'")

    # -----------------------------------------------------------------------
    # Step 2: Build Ising Problem Hamiltonian and Bounds
    # -----------------------------------------------------------------------
    # H_C encodes the ML cost function: <b| H_C |b> + offset = ||y_r - H_r s||^2
    hamiltonian, offset = build_hamiltonian(H_r, y_r)
    print(f"Ising Hamiltonian offset      : {offset:.6f}")
    print(f"Number of Hamiltonian terms   : {len(hamiltonian)}")

    # Ground state and maximum energy from brute force enumeration
    e_min = energy_of_bitstring(ml_bitstring, hamiltonian)
    all_energies = [
        energy_of_bitstring(format(i, f"0{N}b"), hamiltonian) for i in range(2 ** N)
    ]
    e_max = max(all_energies)
    print(f"True minimum energy (E_min)   : {e_min:.6f}")
    print(f"Maximum basis energy (E_max)  : {e_max:.6f}")

    # Verify relation: E_min + offset == cost_ml
    assert np.isclose(e_min + offset, cost_ml, atol=1e-8), "E_min + offset != cost_ml"

    # Store results for each depth p
    qaoa_results = {}

    # -----------------------------------------------------------------------
    # Step 3: Run QAOA for each depth p (p=1 and p=2)
    # -----------------------------------------------------------------------
    for p in reps_list:
        print("\n" + "-" * 55)
        print(f" Running QAOA with depth p = {p}")
        print("-" * 55)

        # Track cost/energy at every COBYLA iteration using callback
        cost_history = []

        def cobyla_callback(eval_count, params, value, meta, p_val=p):
            cost_history.append((eval_count, float(value)))

        # StatevectorSampler provides exact statevector execution
        sampler = StatevectorSampler(seed=seed)
        optimizer = COBYLA(maxiter=maxiter)

        qaoa = QAOA(
            sampler=sampler,
            optimizer=optimizer,
            reps=p,
            callback=cobyla_callback,
        )
        result = qaoa.compute_minimum_eigenvalue(hamiltonian)

        opt_params = result.optimal_point
        min_eigenvalue = float(result.eigenvalue.real)
        final_expected_cost = min_eigenvalue + offset

        # Calculate Approximation Ratios:
        # 1. Normalized energy span ratio: r_span in [0, 1]
        r_span = (e_max - min_eigenvalue) / (e_max - e_min)
        # 2. Direct ML cost ratio: r_cost in (0, 1]
        r_cost = cost_ml / final_expected_cost

        print(f"COBYLA iterations completed      : {len(cost_history)}")
        print(f"Optimal parameters [gamma, beta] : {np.round(opt_params, 4)}")
        print(f"Final ground energy (<H_C>)      : {min_eigenvalue:.6f}")
        print(f"Final expected ML cost (<H_C>+c) : {final_expected_cost:.6f}")
        print(f"Approximation ratio (Energy span): {r_span:.4f} ({r_span * 100:.2f}%)")
        print(f"Approximation ratio (ML cost)    : {r_cost:.4f} ({r_cost * 100:.2f}%)")

        # -------------------------------------------------------------------
        # Step 4: Extract Exact Statevector and Probabilities
        # -------------------------------------------------------------------
        bound_circuit = result.optimal_circuit.assign_parameters(result.optimal_parameters)
        circuit_no_meas = bound_circuit.remove_final_measurements(inplace=False)
        statevec = Statevector(circuit_no_meas)
        prob_dict = statevec.probabilities_dict()

        sorted_candidates = sorted(prob_dict.items(), key=lambda item: item[1], reverse=True)
        top_bitstring = sorted_candidates[0][0]
        top_prob = sorted_candidates[0][1]
        top_equals_ml = (top_bitstring == ml_bitstring)

        print(f"Top detected bitstring           : '{top_bitstring}' (prob = {top_prob*100:.2f}%)")
        print(f"Does top bitstring match ML?     : {top_equals_ml}")

        print("Top-3 candidates:")
        for rank, (bs, prob) in enumerate(sorted_candidates[:3], start=1):
            s_cand = bitstring_to_spins(bs)
            cand_cost = float(np.sum((y_r - H_r @ s_cand) ** 2))
            is_match = " (ML OPTIMAL)" if bs == ml_bitstring else ""
            print(
                f"  #{rank}: '{bs}' -> {s_cand.astype(int)} | "
                f"prob={prob * 100:.2f}% | cost={cand_cost:.4f}{is_match}"
            )

        qaoa_results[p] = {
            "result": result,
            "bound_circuit": bound_circuit,
            "cost_history": cost_history,
            "min_eigenvalue": min_eigenvalue,
            "final_expected_cost": final_expected_cost,
            "r_span": r_span,
            "r_cost": r_cost,
            "prob_dict": prob_dict,
            "top_bitstring": top_bitstring,
            "top_equals_ml": top_equals_ml,
            "sorted_candidates": sorted_candidates,
        }

        # For p=1: Save circuit diagram and probability histogram as demo artifacts
        if p == 1:
            # Save decomposed circuit diagram
            decomposed_circuit = bound_circuit.decompose().decompose(["PauliEvolution"])
            fig_circuit = decomposed_circuit.draw(output="mpl", style="iqp")
            fig_circuit.suptitle(
                f"QAOA (p=1) Decomposed Quantum Circuit (M={M} Rx, N={N} Qubits)",
                fontsize=12,
                fontweight="bold",
            )
            circuit_path = os.path.join(results_dir, "qaoa_circuit.png")
            fig_circuit.savefig(circuit_path, dpi=200, bbox_inches="tight")
            plt.close(fig_circuit)
            print(f"[Saved] p=1 circuit diagram saved to {circuit_path}")

            # Save probability histogram
            all_bitstrings = [format(i, f"0{N}b") for i in range(2 ** N)]
            probabilities = [prob_dict.get(bs, 0.0) for bs in all_bitstrings]

            fig_hist, ax_h = plt.subplots(figsize=(10, 5))
            bar_colors = [
                "#E65100" if bs == ml_bitstring else "#1976D2" for bs in all_bitstrings
            ]
            ax_h.bar(all_bitstrings, probabilities, color=bar_colors, edgecolor="black", linewidth=0.8)

            from matplotlib.patches import Patch
            legend_elements = [
                Patch(facecolor="#E65100", edgecolor="black", label=f"Brute-Force ML Optimal ('{ml_bitstring}')"),
                Patch(facecolor="#1976D2", edgecolor="black", label="Other Candidate States"),
            ]
            ax_h.legend(handles=legend_elements, loc="upper right", framealpha=0.9, fontsize=10)
            ax_h.set_xlabel("Basis State Bitstring (qubit N-1 ... qubit 0)", fontsize=11, fontweight="bold")
            ax_h.set_ylabel("Measurement Probability |<b|psi>|^2", fontsize=11, fontweight="bold")
            ax_h.set_title(
                f"QAOA (p=1) MIMO Detection Probability Distribution\n"
                f"N={N} Users, M={M} Antennas, SNR={snr_db:.0f} dB",
                fontsize=12,
                fontweight="bold",
            )
            ax_h.grid(axis="y", linestyle="--", alpha=0.5)
            ax_h.set_ylim(0, max(probabilities) * 1.25)
            plt.xticks(rotation=45, ha="right", fontsize=9)

            max_idx = np.argmax(probabilities)
            ax_h.annotate(
                f"{probabilities[max_idx]*100:.1f}%",
                xy=(max_idx, probabilities[max_idx]),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontweight="bold",
                fontsize=9,
            )
            histogram_path = os.path.join(results_dir, "qaoa_histogram.png")
            fig_hist.savefig(histogram_path, dpi=200, bbox_inches="tight")
            plt.close(fig_hist)
            print(f"[Saved] p=1 probability histogram saved to {histogram_path}")

    # -----------------------------------------------------------------------
    # Step 5: Plot Convergence vs COBYLA Iteration (Overlay p=1 and p=2)
    # -----------------------------------------------------------------------
    conv_path = os.path.join(results_dir, "qaoa_convergence.png")
    fig_conv, ax_c = plt.subplots(figsize=(9, 5.5))

    curve_styles = {
        1: {"color": "#1976D2", "marker": "o", "label": "QAOA p=1"},
        2: {"color": "#E65100", "marker": "s", "label": "QAOA p=2"},
    }

    for p in reps_list:
        hist = qaoa_results[p]["cost_history"]
        iters = [entry[0] for entry in hist]
        costs = [entry[1] for entry in hist]
        style = curve_styles.get(p, {"color": "gray", "marker": "^", "label": f"QAOA p={p}"})

        ax_c.plot(
            iters,
            costs,
            linestyle="-",
            marker=style["marker"],
            color=style["color"],
            markersize=5,
            linewidth=1.8,
            label=f"{style['label']} (Final = {qaoa_results[p]['min_eigenvalue']:.3f})",
        )

    # Horizontal dashed line at the true minimum energy from brute force
    ax_c.axhline(
        e_min,
        color="#2E7D32",
        linestyle="--",
        linewidth=2.0,
        label=f"Brute-Force True Minimum Energy (E_min = {e_min:.3f})",
    )

    ax_c.set_xlabel("COBYLA Evaluation / Iteration Count", fontsize=11, fontweight="bold")
    ax_c.set_ylabel("Hamiltonian Cost / Energy <H_C>", fontsize=11, fontweight="bold")
    ax_c.set_title(
        f"QAOA Optimization Convergence vs COBYLA Iteration (N={N} Qubits, M={M} Rx)\n"
        f"Comparison of Depth p=1 vs Depth p=2 (True Minimum E_min = {e_min:.3f})",
        fontsize=12,
        fontweight="bold",
    )
    ax_c.grid(True, linestyle="--", alpha=0.5)
    ax_c.legend(loc="upper right", fontsize=10, framealpha=0.9)

    plt.tight_layout()
    fig_conv.savefig(conv_path, dpi=200, bbox_inches="tight")
    plt.close(fig_conv)
    print(f"\n[Saved] Convergence plot overlay saved to {conv_path}")

    # -----------------------------------------------------------------------
    # Step 6: Summary Table of Approximation Ratios
    # -----------------------------------------------------------------------
    print("\n" + "=" * 72)
    print(" QAOA Final Approximation Ratio Comparison")
    print("=" * 72)
    print(
        f"{'Layer (p)':>9} | {'Final Energy':>13} | {'Expected Cost':>14} | "
        f"{'r_span (Energy)':>16} | {'r_cost (ML Cost)':>16} | {'Top Bitstring':>14}"
    )
    print("-" * 92)
    for p in reps_list:
        res_p = qaoa_results[p]
        print(
            f"{p:>9d} | {res_p['min_eigenvalue']:>13.4f} | {res_p['final_expected_cost']:>14.4f} | "
            f"{res_p['r_span']:>15.2%} | {res_p['r_cost']:>15.2%} | "
            f"'{res_p['top_bitstring']}' ({res_p['top_equals_ml']})"
        )
    print("-" * 92)
    print(
        f"Ground Truth (ML): E_min = {e_min:.4f} | ML Cost = {cost_ml:.4f} | "
        f"Bitstring = '{ml_bitstring}'"
    )
    print("=" * 72)

    # Save structured metrics for make_summary.py
    import json
    summary_payload = {
        "M": M,
        "N": N,
        "snr_db": snr_db,
        "seed": seed,
        "maxiter": maxiter,
        "x_true": x_true.astype(int).tolist(),
        "s_ml": s_ml.astype(int).tolist(),
        "ml_bitstring": ml_bitstring,
        "cost_ml": float(cost_ml),
        "e_min": float(e_min),
        "e_max": float(e_max),
        "offset": float(offset),
        "runs": {
            str(p): {
                "p": int(p),
                "iterations": len(qaoa_results[p]["cost_history"]),
                "optimal_point": [float(v) for v in qaoa_results[p]["result"].optimal_point],
                "final_energy": float(qaoa_results[p]["min_eigenvalue"]),
                "final_expected_cost": float(qaoa_results[p]["final_expected_cost"]),
                "r_span": float(qaoa_results[p]["r_span"]),
                "r_cost": float(qaoa_results[p]["r_cost"]),
                "top_bitstring": qaoa_results[p]["top_bitstring"],
                "top_prob": float(qaoa_results[p]["sorted_candidates"][0][1]),
                "top_equals_ml": bool(qaoa_results[p]["top_equals_ml"]),
            }
            for p in reps_list
        },
    }
    json_path = os.path.join(results_dir, "qaoa_single_instance.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    print(f"[Saved] Single-instance QAOA metrics saved to {json_path}")

    return qaoa_results


if __name__ == "__main__":
    run_qaoa_mimo()
