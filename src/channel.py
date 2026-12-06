"""
channel.py -- Real-valued MIMO uplink channel model for BPSK signalling.

System model (complex):
    y = H x + n

where
    H : M x N  complex channel matrix, i.i.d. CN(0, 1) entries  (Rayleigh fading)
    x : N x 1  BPSK symbol vector, entries in {-1, +1}
    n : M x 1  complex AWGN, n ~ CN(0, sigma^2 I)

SNR definition (stated once, used everywhere):
    SNR_linear = N / sigma^2
    i.e.  sigma^2 = N * 10^(-snr_db / 10)

    Rationale: E[||Hx||^2] = M * N  (unit-variance H, unit-energy BPSK).
    Per-receive-antenna signal power is N, noise power is sigma^2,
    so receive SNR = N / sigma^2.

Real-valued decomposition (BPSK shortcut):
    Since x is already real, we simply stack the real and imaginary parts:

        H_r = [ Re(H) ]      shape (2M, N)
              [ Im(H) ]

        y_r = [ Re(y) ]  =  H_r @ x  +  [ Re(n) ]      shape (2M,)
              [ Im(y) ]                  [ Im(n) ]

    This avoids the full 2Mx2N block-matrix form needed for QAM and keeps
    the QUBO dimension equal to N (the number of users).

Noise in real form:
    n ~ CN(0, sigma^2 I)  =>  Re(n), Im(n) ~ N(0, sigma^2/2  I)
    so each entry of the stacked real noise has variance sigma^2 / 2.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def generate_symbols(N: int, rng: np.random.Generator) -> np.ndarray:
    """Random BPSK symbols x in {-1, +1}^N."""
    # Map uniform {0,1} -> {-1, +1}:  x = 2*b - 1
    bits = rng.integers(0, 2, size=N)
    return 2 * bits - 1  # shape (N,), dtype int


def generate_channel(M: int, N: int, rng: np.random.Generator) -> np.ndarray:
    """Rayleigh channel H with i.i.d. CN(0,1) entries, shape (M, N).

    CN(0,1) = N(0, 1/2) + j N(0, 1/2)  so each component has variance 1/2.
    """
    return (rng.standard_normal((M, N)) + 1j * rng.standard_normal((M, N))) / np.sqrt(2)


def generate_noise(M: int, sigma2: float, rng: np.random.Generator) -> np.ndarray:
    """Complex AWGN  n ~ CN(0, sigma^2 I), shape (M,).

    Each real / imaginary part is drawn from N(0, sigma^2 / 2).
    """
    std_per_part = np.sqrt(sigma2 / 2)  # std-dev of each real component
    return (rng.standard_normal(M) * std_per_part
            + 1j * rng.standard_normal(M) * std_per_part)


def snr_db_to_sigma2(snr_db: float, N: int) -> float:
    """Convert SNR (dB) to noise variance sigma^2.

    SNR_linear = N / sigma^2   =>   sigma^2 = N / 10^(snr_db/10)
    """
    snr_linear = 10.0 ** (snr_db / 10.0)
    return N / snr_linear


# ---------------------------------------------------------------------------
# Real-valued decomposition
# ---------------------------------------------------------------------------

def complex_to_real(H: np.ndarray, y: np.ndarray):
    """Convert complex (M,N) channel and (M,) observation to real form.

    Returns
    -------
    H_r : ndarray, shape (2M, N)
        [ Re(H) ; Im(H) ]
    y_r : ndarray, shape (2M,)
        [ Re(y) ; Im(y) ]
    """
    H_r = np.vstack([H.real, H.imag])  # (2M, N)
    y_r = np.concatenate([y.real, y.imag])  # (2M,)
    return H_r, y_r


# ---------------------------------------------------------------------------
# Full simulation helper
# ---------------------------------------------------------------------------

def simulate(M: int, N: int, snr_db: float, rng: np.random.Generator):
    """Generate one MIMO snapshot and return the real-valued system.

    Parameters
    ----------
    M : int   -- number of receive antennas  (M >= N)
    N : int   -- number of single-antenna users
    snr_db : float -- receive SNR in dB
    rng : np.random.Generator -- seeded RNG for reproducibility

    Returns
    -------
    H_r    : ndarray (2M, N)  real channel matrix
    y_r    : ndarray (2M,)    real observation vector
    x_true : ndarray (N,)     transmitted BPSK symbols in {-1, +1}
    """
    assert M >= N, f"Need M >= N for well-posed detection (got M={M}, N={N})"

    # 1. Transmitted symbols
    x_true = generate_symbols(N, rng).astype(float)

    # 2. Channel
    H = generate_channel(M, N, rng)

    # 3. Noise
    sigma2 = snr_db_to_sigma2(snr_db, N)
    n = generate_noise(M, sigma2, rng)

    # 4. Received signal  y = H x + n
    y = H @ x_true + n

    # 5. Real-valued form
    H_r, y_r = complex_to_real(H, y)

    return H_r, y_r, x_true


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    SEED = 42
    rng = np.random.default_rng(SEED)

    M, N, snr_db = 4, 3, 10.0
    H_r, y_r, x_true = simulate(M, N, snr_db, rng)

    print(f"System parameters : M={M} rx antennas, N={N} users, SNR={snr_db} dB")
    print(f"sigma^2           : {snr_db_to_sigma2(snr_db, N):.6f}")
    print(f"H_r shape         : {H_r.shape}   (expected ({2*M}, {N}))")
    print(f"y_r shape         : {y_r.shape}   (expected ({2*M},))")
    print(f"x_true            : {x_true}")

    # Sanity check: residual = y_r - H_r @ x_true  should be the real noise
    residual = y_r - H_r @ x_true
    noise_power = np.mean(residual ** 2)
    sigma2 = snr_db_to_sigma2(snr_db, N)
    expected_noise_power = sigma2 / 2  # each real component has variance sigma^2/2
    print(f"\nResidual check:")
    print(f"  ||y_r - H_r @ x||^2 / (2M) = {noise_power:.6f}")
    print(f"  Expected (sigma^2 / 2)      = {expected_noise_power:.6f}")
    print(f"  Ratio                       = {noise_power / expected_noise_power:.4f}"
          f"  (should be ~1.0 for large M)")

    # Hard pass/fail (loose tolerance -- small vector)
    assert H_r.shape == (2 * M, N), "H_r shape mismatch!"
    assert y_r.shape == (2 * M,), "y_r shape mismatch!"
    assert set(x_true.astype(int)).issubset({-1, 1}), "x not in {-1,+1}!"
    print("\n[OK] All channel-model checks passed.")
