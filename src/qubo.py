"""
qubo.py -- QUBO / Ising formulation of MIMO ML detection.

ML detection cost
-----------------
Given the real-valued system  y_r = H_r s + noise,  ML detection minimises:

    f(s) = ||y_r - H_r s||^2       with s in {-1, +1}^N

Expanding:
    f(s) = s^T A s  -  2 b^T s  +  c

where
    A = H_r^T H_r        (N x N, symmetric positive semi-definite)
    b = H_r^T y_r        (N,)
    c = y_r^T y_r        (scalar)

Ising mapping
-------------
Since s_i^2 = 1, the quadratic form becomes:

    s^T A s = tr(A)  +  2 sum_{i<j} A_ij s_i s_j

so
    f(s) = sum_i h_i s_i  +  sum_{i<j} J_ij s_i s_j  +  offset

with
    h_i    = -2 b_i              (linear / "field" terms)
    J_ij   = 2 A_ij   for i < j  (quadratic / "coupling" terms)
    offset = tr(A) + c           (constant, irrelevant for optimisation)

Qubit-spin mapping (used throughout the project)
-------------------------------------------------
    |0>  <-->  s = +1
    |1>  <-->  s = -1

so  s_i = 1 - 2 * bit_i  =  (-1)^{bit_i}.

Qiskit bit ordering (little-endian)
------------------------------------
In a Qiskit bitstring of length N, the RIGHTMOST character is qubit 0.
Example with N = 3:

    bitstring "101"
        qubit 2  qubit 1  qubit 0
          '1'      '0'      '1'
        s_2=-1   s_1=+1   s_0=-1

Pauli label strings follow the same convention: in "IZI" qubit 0 = I,
qubit 1 = Z, qubit 2 = I.
"""

import itertools
import numpy as np
from qiskit.quantum_info import SparsePauliOp


# ---------------------------------------------------------------------------
# Helpers: bitstring  <-->  spin vector
# ---------------------------------------------------------------------------

def bitstring_to_spins(bitstring: str) -> np.ndarray:
    """Convert a Qiskit little-endian bitstring to a spin vector s in {-1,+1}^N.

    Qubit i is at string position  N - 1 - i  (rightmost = qubit 0).
    Mapping: '0' -> +1,  '1' -> -1.
    """
    N = len(bitstring)
    s = np.empty(N, dtype=float)
    for i in range(N):
        bit_i = int(bitstring[N - 1 - i])   # qubit i  (little-endian)
        s[i] = 1.0 - 2.0 * bit_i            # |0> -> +1, |1> -> -1
    return s


def spins_to_bitstring(s: np.ndarray) -> str:
    """Convert a spin vector s in {-1,+1}^N to a Qiskit little-endian bitstring.

    qubit 0 (s[0]) goes to the RIGHTMOST position in the string.
    """
    N = len(s)
    # bit_i = 0 if s_i == +1, else 1
    bits = ['0' if si > 0 else '1' for si in s]
    # Qiskit convention: qubit N-1 on the left, qubit 0 on the right
    return ''.join(bits[::-1])


# ---------------------------------------------------------------------------
# 1.  Brute-force ML detector
# ---------------------------------------------------------------------------

def brute_force_ml(H_r: np.ndarray, y_r: np.ndarray):
    """Enumerate all 2^N BPSK vectors and return the ML solution.

    Parameters
    ----------
    H_r : ndarray (2M, N)
    y_r : ndarray (2M,)

    Returns
    -------
    s_best : ndarray (N,)   ML symbol vector in {-1, +1}^N
    cost   : float          minimum ||y_r - H_r s||^2
    """
    N = H_r.shape[1]
    best_cost = np.inf
    best_s = None

    # Iterate over all 2^N candidates
    for bits in itertools.product([0, 1], repeat=N):
        s = np.array([1.0 - 2.0 * b for b in bits])   # 0 -> +1, 1 -> -1
        cost = float(np.sum((y_r - H_r @ s) ** 2))
        if cost < best_cost:
            best_cost = cost
            best_s = s.copy()

    return best_s, best_cost


# ---------------------------------------------------------------------------
# 2.  Ising coefficients
# ---------------------------------------------------------------------------

def ising_coefficients(H_r: np.ndarray, y_r: np.ndarray):
    """Compute Ising linear terms, couplings, and constant offset.

    Returns
    -------
    h      : ndarray (N,)     linear coefficients   h_i = -2 b_i
    J      : ndarray (N, N)   upper-triangular coupling matrix
                              J[i,j] = 2 A[i,j]  for i < j,  0 otherwise
    offset : float            tr(A) + c  (constant energy shift)
    """
    # A = H_r^T H_r  (Gram matrix, N x N)
    A = H_r.T @ H_r

    # b = H_r^T y_r  (matched-filter output)
    b = H_r.T @ y_r

    # c = ||y_r||^2
    c = float(y_r @ y_r)

    N = A.shape[0]

    # Linear terms:  h_i = -2 b_i
    h = -2.0 * b

    # Couplings:  J_ij = 2 A_ij  for i < j  (upper triangle only)
    J = np.zeros((N, N))
    for i in range(N):
        for j in range(i + 1, N):
            J[i, j] = 2.0 * A[i, j]

    # Constant offset:  tr(A) + c
    offset = float(np.trace(A) + c)

    return h, J, offset


# ---------------------------------------------------------------------------
# 3.  Build Qiskit Hamiltonian (SparsePauliOp)
# ---------------------------------------------------------------------------

def _pauli_z_label(qubit: int, N: int) -> str:
    """Build an N-qubit Pauli label with Z on `qubit` and I elsewhere.

    Qiskit convention: label[0] = qubit N-1, label[N-1] = qubit 0.
    """
    label = ['I'] * N
    label[N - 1 - qubit] = 'Z'
    return ''.join(label)


def _pauli_zz_label(qi: int, qj: int, N: int) -> str:
    """Build an N-qubit Pauli label with Z on qubits qi and qj."""
    label = ['I'] * N
    label[N - 1 - qi] = 'Z'
    label[N - 1 - qj] = 'Z'
    return ''.join(label)


def build_hamiltonian(H_r: np.ndarray, y_r: np.ndarray):
    """Build a SparsePauliOp encoding the ML cost as an Ising Hamiltonian.

    The returned operator satisfies:

        <bitstring| H_op |bitstring>  +  offset  ==  f(s)

    where f(s) = ||y_r - H_r s||^2  and s is the spin vector corresponding
    to the bitstring (|0> -> +1, |1> -> -1).

    The offset is a classical constant that does not affect QAOA optimisation
    and is returned separately.

    Parameters
    ----------
    H_r : ndarray (2M, N)
    y_r : ndarray (2M,)

    Returns
    -------
    hamiltonian : SparsePauliOp   (Z-only, diagonal)
    offset      : float           constant energy shift  (tr(A) + c)
    """
    h, J, offset = ising_coefficients(H_r, y_r)
    N = len(h)

    pauli_terms = []   # list of (label_str, coefficient)

    # Single-Z terms:  h_i Z_i
    for i in range(N):
        if h[i] != 0.0:
            pauli_terms.append((_pauli_z_label(i, N), float(h[i])))

    # Two-body ZZ terms:  J_ij Z_i Z_j   (i < j)
    for i in range(N):
        for j in range(i + 1, N):
            if J[i, j] != 0.0:
                pauli_terms.append((_pauli_zz_label(i, j, N), float(J[i, j])))

    hamiltonian = SparsePauliOp.from_list(pauli_terms)
    return hamiltonian, offset


# ---------------------------------------------------------------------------
# 4.  Evaluate Hamiltonian energy for a given bitstring
# ---------------------------------------------------------------------------

def energy_of_bitstring(bitstring: str, hamiltonian: SparsePauliOp) -> float:
    """Compute <bitstring| H_op |bitstring> for a diagonal (Z-only) Hamiltonian.

    Parameters
    ----------
    bitstring   : str              Qiskit little-endian (qubit 0 = rightmost)
    hamiltonian : SparsePauliOp    must be diagonal (only I and Z operators)

    Returns
    -------
    energy : float

    Notes
    -----
    For a computational-basis eigenstate |b>,  Z_i |b> = (-1)^{b_i} |b>.
    The eigenvalue of a multi-Z term is the product of the individual ±1 values.

    Both the Pauli label and the bitstring follow the same left-to-right
    ordering (qubit N-1 … qubit 0), so we can zip them directly.
    """
    energy = 0.0
    for label, coeff in hamiltonian.to_list():
        # Eigenvalue of this Pauli term on |bitstring>
        eigenvalue = 1.0
        for p_char, b_char in zip(label, bitstring):
            if p_char == 'Z':
                # Z|0> = +|0>,  Z|1> = -|1>
                eigenvalue *= (1 - 2 * int(b_char))
            # 'I' contributes factor 1 -- nothing to do
        energy += float(coeff.real) * eigenvalue
    return energy


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src")
    from channel import simulate

    SEED = 42
    rng = np.random.default_rng(SEED)

    M, N, snr_db = 4, 3, 10.0
    H_r, y_r, x_true = simulate(M, N, snr_db, rng)

    # Brute force
    s_ml, cost_ml = brute_force_ml(H_r, y_r)
    print(f"Brute-force ML solution : {s_ml}  (cost = {cost_ml:.6f})")
    print(f"True transmitted vector : {x_true}")

    # Ising coefficients
    h, J, offset = ising_coefficients(H_r, y_r)
    print(f"\nIsing h  : {h}")
    print(f"Ising J  :\n{J}")
    print(f"Offset   : {offset:.6f}")

    # Hamiltonian
    ham, off = build_hamiltonian(H_r, y_r)
    print(f"\nHamiltonian:\n{ham}")

    # Verify energy for ML bitstring
    bs_ml = spins_to_bitstring(s_ml)
    e_ml = energy_of_bitstring(bs_ml, ham)
    print(f"\nML bitstring : '{bs_ml}'  ->  energy = {e_ml:.6f}")
    print(f"energy + offset = {e_ml + off:.6f}  (should equal cost = {cost_ml:.6f})")

    # Check all bitstrings
    print(f"\nAll {2**N} bitstrings:")
    for k in range(2 ** N):
        bits = [(k >> i) & 1 for i in range(N)]
        s = np.array([1.0 - 2.0 * b for b in bits])
        bs = spins_to_bitstring(s)
        e = energy_of_bitstring(bs, ham)
        f_s = float(np.sum((y_r - H_r @ s) ** 2))
        ok = "OK" if np.isclose(e + off, f_s, atol=1e-10) else "FAIL"
        print(f"  {bs}  s={s}  energy={e:+.4f}  f(s)={f_s:.4f}  e+off={e+off:.4f}  [{ok}]")

    print("\n[OK] qubo.py self-test complete.")
