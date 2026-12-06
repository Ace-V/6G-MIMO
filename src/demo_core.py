"""
demo_core.py -- Single-instance MIMO detection benchmark across ML, ZF, MMSE,
Bit-Flip Simulated Annealing, and tuned QAOA (reusing existing project modules).
"""

import os
import sys
import time
import numpy as np

# Ensure src/ modules are importable regardless of working directory
sys.path.insert(0, os.path.dirname(__file__))
from baselines import mmse_detect, zf_detect
from channel import simulate, snr_db_to_sigma2
from qubo import brute_force_ml, ising_coefficients, spins_to_bitstring
from run_qaoa_ber import (
    _fast_ising_diag_and_spins,
    _idx_to_spins,
    _optimize_fast_qaoa,
)
from run_sa import sa_ising_detect


def run_instance(
    M: int = 4,
    N: int = 4,
    snr_db: float = 10.0,
    seed: int = 7,
    p: int = 2,
) -> dict:
    """Generate one BPSK Rayleigh MIMO instance and evaluate all detectors.

    Returns a dictionary containing:
      - true symbols and little-endian bitstring
      - Ising coefficients (h, J, offset) from qubo.py
      - decisions for ML, ZF, MMSE, bit-flip SA, and tuned QAOA
      - full exact QAOA probability vector over all 2^N little-endian bitstrings
      - bit error counts vs true symbols for every detector
      - wall-clock seconds taken by each detector
    """
    assert M >= N, f"Need M >= N, got M={M}, N={N}"
    assert 2 <= N <= 6, f"Project supports N in 2..6 qubits, got N={N}"
    assert p >= 1, f"QAOA depth p must be >= 1, got p={p}"

    chan_rng = np.random.default_rng(seed)
    sa_rng = np.random.default_rng(seed + 500000)
    qaoa_rng = np.random.default_rng(seed + 100000)

    # 1. Generate MIMO channel snapshot and real-valued equivalent system
    H_r, y_r, x_true = simulate(M, N, snr_db, chan_rng)
    sigma2_real = snr_db_to_sigma2(snr_db, N) / 2.0
    true_bitstring = spins_to_bitstring(x_true)

    # 2. Ising / QUBO coefficients from qubo.py
    h, J, offset = ising_coefficients(H_r, y_r)

    # 3. Brute-force ML detector
    t0 = time.perf_counter()
    s_ml, ml_cost = brute_force_ml(H_r, y_r)
    t_ml = time.perf_counter() - t0
    ml_bitstring = spins_to_bitstring(s_ml)

    # 4. Classical linear detectors: ZF and MMSE
    t0 = time.perf_counter()
    s_zf = zf_detect(H_r, y_r)
    t_zf = time.perf_counter() - t0

    t0 = time.perf_counter()
    s_mmse = mmse_detect(H_r, y_r, sigma2_real)
    t_mmse = time.perf_counter() - t0

    # 5. Bit-flip Simulated Annealing (200 sweeps x 5 restarts, geometric cooling)
    t0 = time.perf_counter()
    s_sa, sa_cost = sa_ising_detect(h, J, offset, sa_rng, n_sweeps=200, n_restarts=5)
    t_sa = time.perf_counter() - t0
    sa_bitstring = spins_to_bitstring(s_sa)

    # 6. Tuned QAOA (same settings as run_qaoa_ber.py: normalized H_C, smart init + 3 starts)
    maxiter = {1: 80, 2: 100}.get(p, 150)
    t0 = time.perf_counter()
    _, _, _, H_diag = _fast_ising_diag_and_spins(H_r, y_r)
    opt_theta, _, probs_idx = _optimize_fast_qaoa(
        H_diag, reps=p, maxiter=maxiter, opt_rng=qaoa_rng, n_random_starts=3
    )
    t_qaoa = time.perf_counter() - t0

    top_idx = int(np.argmax(probs_idx))
    s_qaoa = _idx_to_spins(top_idx, N)
    qaoa_bitstring = spins_to_bitstring(s_qaoa)
    qaoa_ml_cost = float(np.sum((y_r - H_r @ s_qaoa) ** 2))

    # Map basis-index probabilities to lexicographic little-endian bitstrings '0..0'..'1..1'
    idx_by_bs = {}
    for k in range(1 << N):
        bs = spins_to_bitstring(_idx_to_spins(k, N))
        idx_by_bs[bs] = float(probs_idx[k])
    prob_vector = {
        format(i, f"0{N}b"): idx_by_bs[format(i, f"0{N}b")] for i in range(1 << N)
    }

    bit_errors = {
        "ml": int(np.sum(s_ml != x_true)),
        "zf": int(np.sum(s_zf != x_true)),
        "mmse": int(np.sum(s_mmse != x_true)),
        "sa": int(np.sum(s_sa != x_true)),
        "qaoa": int(np.sum(s_qaoa != x_true)),
    }
    timings_sec = {
        "ml": t_ml,
        "zf": t_zf,
        "mmse": t_mmse,
        "sa": t_sa,
        "qaoa": t_qaoa,
    }

    return {
        "M": M,
        "N": N,
        "snr_db": snr_db,
        "seed": seed,
        "p": p,
        "x_true": x_true,
        "true_bitstring": true_bitstring,
        "h": h,
        "J": J,
        "offset": offset,
        "s_ml": s_ml,
        "ml_cost": float(ml_cost),
        "ml_bitstring": ml_bitstring,
        "s_zf": s_zf,
        "s_mmse": s_mmse,
        "s_sa": s_sa,
        "sa_cost": float(sa_cost),
        "sa_bitstring": sa_bitstring,
        "s_qaoa": s_qaoa,
        "qaoa_bitstring": qaoa_bitstring,
        "qaoa_ml_cost": qaoa_ml_cost,
        "qaoa_optimal_params": opt_theta,
        "prob_vector": prob_vector,
        "bit_errors": bit_errors,
        "timings_sec": timings_sec,
    }
