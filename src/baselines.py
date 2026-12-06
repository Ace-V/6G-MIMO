"""
baselines.py -- Classical MIMO detection baselines on the real-valued model.

System Model (Real-valued equivalent):
    y_r = H_r x + n_r

where:
    H_r : shape (2M, N)   stacked real channel [Re(H); Im(H)]
    y_r : shape (2M,)     stacked real observation [Re(y); Im(y)]
    x   : shape (N,)      transmitted BPSK symbols in {-1, +1}^N
    n_r : shape (2M,)     stacked real AWGN [Re(n); Im(n)]

Noise Variance in the Real-Valued Model:
----------------------------------------
In the complex MIMO model:
    n ~ CN(0, sigma^2 I_M)
where sigma^2 = N / SNR_linear.
Since the complex noise components have independent real and imaginary parts:
    Re(n) ~ N(0, (sigma^2 / 2) I_M)
    Im(n) ~ N(0, (sigma^2 / 2) I_M)
the stacked real noise vector n_r has covariance:
    E[n_r n_r^T] = (sigma^2 / 2) I_{2M} = sigma2_real * I_{2M}.

Therefore, the noise variance applying to each entry of the real-valued model is:
    sigma2_real = sigma^2 / 2 = (N / SNR_linear) / 2.

Detectors:
----------
1. Zero-Forcing (ZF):
       W_ZF  = pinv(H_r) = (H_r^T H_r)^(-1) H_r^T
       x_hat = sign(W_ZF @ y_r)

2. Linear Minimum Mean-Square Error (MMSE):
       Since E[x x^T] = I_N (unit symbol energy for BPSK),
       W_MMSE = (H_r^T H_r + sigma2_real * I_N)^(-1) H_r^T
       x_hat  = sign(W_MMSE @ y_r)

3. Maximum-Likelihood (ML):
       x_hat = argmin_{s in {-1, +1}^N} ||y_r - H_r s||^2
       Optimal detection benchmark (brute force search for N <= 6).
"""

import numpy as np


def get_bpsk_candidates(N: int) -> np.ndarray:
    """Precompute all 2^N candidate BPSK vectors in {-1, +1}^N.

    Parameters
    ----------
    N : int
        Number of users (dimension of x).

    Returns
    -------
    candidates : ndarray of shape (2^N, N)
        Candidate symbol vectors with entries in {-1.0, +1.0}.
    """
    assert N <= 10, f"Candidate precomputation too large for N={N} (max supported: 10)"
    # Generate all binary permutations: bit 0 -> +1, bit 1 -> -1
    return np.array([[1.0 - 2.0 * b for b in bits] for bits in np.ndindex(*(2,) * N)])


def zf_detect(H_r: np.ndarray, y_r: np.ndarray) -> np.ndarray:
    """Zero-Forcing (ZF) detector for real-valued MIMO.

    Computes:
        x_hat = sign(pinv(H_r) @ y_r)
    where pinv(H_r) is the Moore-Penrose pseudoinverse.

    Parameters
    ----------
    H_r : ndarray of shape (2M, N)
        Real-valued equivalent channel matrix.
    y_r : ndarray of shape (2M,)
        Real-valued observation vector.

    Returns
    -------
    x_hat : ndarray of shape (N,)
        Detected BPSK symbols in {-1.0, +1.0}.
    """
    # Soft linear estimate: W_ZF @ y_r = pinv(H_r) @ y_r
    x_soft = np.linalg.pinv(H_r) @ y_r
    # Hard-decision slicing (map 0 to +1 for determinism)
    return np.where(x_soft >= 0.0, 1.0, -1.0)


def mmse_detect(H_r: np.ndarray, y_r: np.ndarray, sigma2_real: float) -> np.ndarray:
    """Linear MMSE detector for real-valued MIMO.

    Computes:
        x_hat = sign((H_r^T H_r + sigma2_real * I_N)^(-1) H_r^T y_r)

    Note on noise variance:
    The parameter `sigma2_real` must be the noise variance per real dimension,
    which is sigma^2 / 2 for complex noise n ~ CN(0, sigma^2 I).

    Parameters
    ----------
    H_r : ndarray of shape (2M, N)
        Real-valued equivalent channel matrix.
    y_r : ndarray of shape (2M,)
        Real-valued observation vector.
    sigma2_real : float
        Noise variance of the real-valued model (sigma^2 / 2).

    Returns
    -------
    x_hat : ndarray of shape (N,)
        Detected BPSK symbols in {-1.0, +1.0}.
    """
    N = H_r.shape[1]
    # Form the regularized Gram matrix: H_r^T H_r + sigma2_real * I_N
    A = H_r.T @ H_r + sigma2_real * np.eye(N)
    b = H_r.T @ y_r

    # Solve A @ x_soft = b using stable Cholesky / LU solver
    x_soft = np.linalg.solve(A, b)
    # Hard-decision slicing (map 0 to +1 for determinism)
    return np.where(x_soft >= 0.0, 1.0, -1.0)


def ml_detect(
    H_r: np.ndarray,
    y_r: np.ndarray,
    candidates: np.ndarray | None = None,
) -> np.ndarray:
    """Maximum-Likelihood (ML) exhaustive brute-force detector.

    Solves:
        x_hat = argmin_{s in {-1, +1}^N} ||y_r - H_r s||^2

    Parameters
    ----------
    H_r : ndarray of shape (2M, N)
        Real-valued equivalent channel matrix.
    y_r : ndarray of shape (2M,)
        Real-valued observation vector.
    candidates : ndarray of shape (2^N, N), optional
        Precomputed candidate symbol vectors. Generated if None.

    Returns
    -------
    x_hat : ndarray of shape (N,)
        Optimal ML BPSK symbol vector in {-1.0, +1.0}.
    """
    N = H_r.shape[1]
    assert N <= 6, f"Brute force ML is intended for N <= 6, got N={N}"

    if candidates is None:
        candidates = get_bpsk_candidates(N)

    # Compute Euclidean distance squared for all candidates:
    # diff shape: (2M, 2^N)
    diff = y_r[:, None] - H_r @ candidates.T
    # Residual norms squared: shape (2^N,)
    costs = np.sum(diff ** 2, axis=0)

    # Return the candidate that minimizes the residual norm
    return candidates[np.argmin(costs)].copy()


if __name__ == "__main__":
    # Self-test verifying basic shapes and execution
    import sys
    sys.path.insert(0, "src")
    from channel import simulate, snr_db_to_sigma2

    rng = np.random.default_rng(42)
    M, N, snr_db = 8, 4, 10.0

    H_r, y_r, x_true = simulate(M, N, snr_db, rng)
    sigma2_complex = snr_db_to_sigma2(snr_db, N)
    sigma2_real = sigma2_complex / 2.0

    x_zf = zf_detect(H_r, y_r)
    x_mmse = mmse_detect(H_r, y_r, sigma2_real)
    x_ml = ml_detect(H_r, y_r)

    print("--- Baselines Self-Test ---")
    print(f"True symbols : {x_true.astype(int)}")
    print(f"ZF detected  : {x_zf.astype(int)} (errors: {np.sum(x_zf != x_true)})")
    print(f"MMSE detected: {x_mmse.astype(int)} (errors: {np.sum(x_mmse != x_true)})")
    print(f"ML detected  : {x_ml.astype(int)} (errors: {np.sum(x_ml != x_true)})")

    assert x_zf.shape == (N,)
    assert x_mmse.shape == (N,)
    assert x_ml.shape == (N,)
    assert set(np.unique(x_zf)).issubset({-1.0, 1.0})
    assert set(np.unique(x_mmse)).issubset({-1.0, 1.0})
    assert set(np.unique(x_ml)).issubset({-1.0, 1.0})
    print("\n[OK] baselines.py self-test passed successfully.")

