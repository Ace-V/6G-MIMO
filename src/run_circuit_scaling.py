"""
run_circuit_scaling.py -- Transpiled QAOA circuit size vs qubit count N=2..16.

For each N in 2..16:
  1. Construct a dense random Ising Hamiltonian H_C with N single-Z terms and
     all N*(N-1)/2 all-to-all ZZ coupling terms.
  2. Build QAOAAnsatz(cost_operator=H_C, reps=p) for p in {1, 2}.
  3. Transpile to basis gates ['rz', 'sx', 'x', 'cx'] at optimization_level=1
     (without simulating the circuits).
  4. Record two-qubit gate count (cx) and transpiled circuit depth, alongside
     the classical brute-force search space size 2^N.

Saves:
  - results/circuit_scaling.png (200 dpi)
  - results/circuit_scaling_data.json
"""

import json
import os
import sys
import time
import matplotlib.pyplot as plt
import numpy as np
from qiskit import transpile
from qiskit.circuit.library import QAOAAnsatz
from qiskit.quantum_info import SparsePauliOp

sys.path.insert(0, os.path.dirname(__file__))
from qubo import _pauli_z_label, _pauli_zz_label


def build_dense_random_ising(N: int, rng: np.random.Generator) -> SparsePauliOp:
    """Build a dense N-qubit Ising Hamiltonian with all-to-all ZZ couplings."""
    terms = []
    # Single-qubit Z fields h_i Z_i (avoid exact 0.0 so all terms are retained)
    for i in range(N):
        coeff = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.1, 1.0))
        terms.append((_pauli_z_label(i, N), coeff))

    # All-to-all two-qubit couplings J_ij Z_i Z_j (i < j)
    for i in range(N):
        for j in range(i + 1, N):
            coeff = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.1, 1.0))
            terms.append((_pauli_zz_label(i, j, N), coeff))

    return SparsePauliOp.from_list(terms)


def run_scaling(
    n_min: int = 2,
    n_max: int = 16,
    seed: int = 42,
    basis_gates: tuple[str, ...] = ("rz", "sx", "x", "cx"),
    optimization_level: int = 1,
    results_dir: str | None = None,
) -> dict:
    """Transpile dense QAOAAnsatz (p=1, 2) for N=n_min..n_max and plot scaling."""
    t_start = time.perf_counter()
    rng = np.random.default_rng(seed)

    if results_dir is None:
        results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
    os.makedirs(results_dir, exist_ok=True)

    n_values = list(range(n_min, n_max + 1))
    records = []

    print("=" * 84)
    print(f" Dense All-to-All Ising QAOA Circuit Scaling (N={n_min}..{n_max}, p=1 & p=2)")
    print(f" Basis gates: {list(basis_gates)} | optimization_level={optimization_level} | seed={seed}")
    print("=" * 84)
    print(
        f"{'N':>3} | {'ZZ Terms':>8} | {'2^N':>8} | "
        f"{'p=1 2Q Gates':>12} | {'p=1 Depth':>9} | "
        f"{'p=2 2Q Gates':>12} | {'p=2 Depth':>9}"
    )
    print("-" * 78)

    for N in n_values:
        ham = build_dense_random_ising(N, rng)
        n_zz = N * (N - 1) // 2
        search_space = 1 << N

        metrics_by_p = {}
        for p in (1, 2):
            # Build QAOAAnsatz and transpile without simulating
            ansatz = QAOAAnsatz(cost_operator=ham, reps=p)
            t_qc = transpile(
                ansatz,
                basis_gates=list(basis_gates),
                optimization_level=optimization_level,
                seed_transpiler=seed,
            )
            two_q_gates = sum(1 for inst in t_qc.data if inst.operation.num_qubits == 2)
            depth = int(t_qc.depth())
            metrics_by_p[p] = {"two_qubit_gates": two_q_gates, "depth": depth}

        rec = {
            "N": N,
            "num_zz_terms": n_zz,
            "search_space_2_pow_N": search_space,
            "p1_two_qubit_gates": metrics_by_p[1]["two_qubit_gates"],
            "p1_depth": metrics_by_p[1]["depth"],
            "p2_two_qubit_gates": metrics_by_p[2]["two_qubit_gates"],
            "p2_depth": metrics_by_p[2]["depth"],
        }
        records.append(rec)

        print(
            f"{N:>3d} | {n_zz:>8d} | {search_space:>8d} | "
            f"{rec['p1_two_qubit_gates']:>12d} | {rec['p1_depth']:>9d} | "
            f"{rec['p2_two_qubit_gates']:>12d} | {rec['p2_depth']:>9d}"
        )

    elapsed = time.perf_counter() - t_start
    print("-" * 78)
    print(f"Completed transpilation sweep in {elapsed:.3f} s.")

    # Save structured JSON for make_summary.py
    json_path = os.path.join(results_dir, "circuit_scaling_data.json")
    payload = {
        "config": {
            "n_min": n_min,
            "n_max": n_max,
            "seed": seed,
            "basis_gates": list(basis_gates),
            "optimization_level": optimization_level,
            "topology": "dense all-to-all Ising (h_i Z_i + J_ij Z_i Z_j)",
        },
        "elapsed_sec": elapsed,
        "records": records,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[Saved] Scaling data saved to {json_path}")

    # Plot results/circuit_scaling.png (200 dpi)
    ns = np.array([r["N"] for r in records])
    p1_2q = np.array([r["p1_two_qubit_gates"] for r in records])
    p1_dep = np.array([r["p1_depth"] for r in records])
    p2_2q = np.array([r["p2_two_qubit_gates"] for r in records])
    p2_dep = np.array([r["p2_depth"] for r in records])
    space = np.array([r["search_space_2_pow_N"] for r in records])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Panel 1: Two-qubit gate count and transpiled circuit depth on one axis
    ax1.plot(ns, p1_2q, marker="o", linestyle="-", color="#1976D2", linewidth=2.0, label="p=1 Two-Qubit (CX) Gates")
    ax1.plot(ns, p1_dep, marker="s", linestyle="--", color="#64B5F6", linewidth=1.8, label="p=1 Circuit Depth")
    ax1.plot(ns, p2_2q, marker="^", linestyle="-", color="#E65100", linewidth=2.0, label="p=2 Two-Qubit (CX) Gates")
    ax1.plot(ns, p2_dep, marker="v", linestyle="--", color="#FFB74D", linewidth=1.8, label="p=2 Circuit Depth")

    ax1.set_xlabel("Number of Users / Qubits (N)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Gate Count / Transpiled Depth", fontsize=11, fontweight="bold")
    ax1.set_title("Transpiled QAOA Circuit Metrics (Polynomial O(N^2))", fontsize=11, fontweight="bold")
    ax1.set_xticks(ns)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=9, framealpha=0.92)

    # Panel 2: Classical brute-force search space 2^N on log-y axis
    ax2.semilogy(ns, space, marker="D", linestyle="-", color="#2E7D32", linewidth=2.0, markersize=6, label=r"Brute-Force Search Space $2^N$")
    ax2.set_xlabel("Number of Users / Qubits (N)", fontsize=11, fontweight="bold")
    ax2.set_ylabel(r"Candidate States $2^N$ (log scale)", fontsize=11, fontweight="bold")
    ax2.set_title(r"Classical Exhaustive Search Space ($2^N$, Exponential)", fontsize=11, fontweight="bold")
    ax2.set_xticks(ns)
    ax2.grid(True, which="both", linestyle="--", alpha=0.5)
    ax2.legend(loc="upper left", fontsize=9.5, framealpha=0.92)

    fig.suptitle("Circuit size vs N (not runtime)", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plot_path = os.path.join(results_dir, "circuit_scaling.png")
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] Scaling plot saved to {plot_path}")
    print("=" * 84)
    return payload


if __name__ == "__main__":
    run_scaling()
