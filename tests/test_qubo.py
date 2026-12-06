"""
test_qubo.py -- Exhaustive verification that the Ising Hamiltonian exactly
reproduces the ML cost function for random MIMO instances.

For each random instance the test checks:
  1. energy_of_bitstring(bs, H_op) + offset == f(s)  for ALL 2^N bitstrings
  2. The bitstring minimising the Hamiltonian energy has the same ML cost
     as brute_force_ml (handles possible ties / degenerate solutions).

Usage:
    python tests/test_qubo.py          (from the qmimo/ root)
"""

import sys
import os
import itertools

import numpy as np

# ---------------------------------------------------------------------------
# Make src/ importable when running from qmimo/ root
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from channel import simulate                           # noqa: E402
from qubo import (brute_force_ml, build_hamiltonian,    # noqa: E402
                  energy_of_bitstring,
                  bitstring_to_spins, spins_to_bitstring)


def run_tests(n_trials: int = 200, seed: int = 42):
    """Run n_trials random MIMO instances and verify Ising == ML cost."""
    rng = np.random.default_rng(seed)

    n_pass = 0
    n_fail = 0
    fail_details = []

    for trial in range(n_trials):
        # Random problem size:  N in {2, 3, 4},  M >= N
        N = int(rng.integers(2, 5))        # 2, 3, or 4
        M = N + int(rng.integers(0, 3))    # M in {N, N+1, N+2}
        snr_db = float(rng.uniform(0, 20))

        # Generate channel snapshot
        H_r, y_r, x_true = simulate(M, N, snr_db, rng)

        # --- Reference: brute-force ML ---
        s_ml, cost_ml = brute_force_ml(H_r, y_r)

        # --- Build Ising Hamiltonian ---
        hamiltonian, offset = build_hamiltonian(H_r, y_r)

        # --- Check every bitstring ---
        all_energies_ok = True
        min_energy = np.inf
        min_cost_from_ham = np.inf

        for bits in itertools.product([0, 1], repeat=N):
            # Spin vector from bit tuple
            s = np.array([1.0 - 2.0 * b for b in bits])
            bs = spins_to_bitstring(s)

            # Direct ML cost
            f_s = float(np.sum((y_r - H_r @ s) ** 2))

            # Hamiltonian energy
            e = energy_of_bitstring(bs, hamiltonian)

            # ---- CHECK 1: energy + offset == f(s) ----
            if not np.isclose(e + offset, f_s, atol=1e-8):
                all_energies_ok = False
                break

            # Track the minimum-energy bitstring
            if e < min_energy:
                min_energy = e
                min_cost_from_ham = f_s      # ML cost of this bitstring

        # ---- CHECK 2: min-energy bitstring achieves the same ML cost ----
        #  (we compare costs, not vectors, because ties are possible)
        ml_match = np.isclose(min_cost_from_ham, cost_ml, atol=1e-8)

        if all_energies_ok and ml_match:
            n_pass += 1
        else:
            n_fail += 1
            fail_details.append(
                f"  trial {trial}: M={M} N={N} SNR={snr_db:.1f} dB  "
                f"energies_ok={all_energies_ok}  ml_match={ml_match}"
            )

    # ----- Summary -----
    print(f"QUBO / Ising verification:  {n_pass}/{n_trials} passed,  "
          f"{n_fail}/{n_trials} failed")
    if fail_details:
        print("Failures:")
        for line in fail_details:
            print(line)
    else:
        print("[OK] All trials passed -- Hamiltonian exactly matches ML cost.")

    import json
    results_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results'))
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, 'qubo_test_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(
            {'n_trials': n_trials, 'n_pass': n_pass, 'n_fail': n_fail, 'seed': seed},
            f,
            indent=2,
        )

    return n_fail == 0


if __name__ == "__main__":
    success = run_tests(n_trials=200, seed=42)
    sys.exit(0 if success else 1)
