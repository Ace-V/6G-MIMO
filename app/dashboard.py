"""
dashboard.py -- Streamlit Midterm Demo Dashboard for QAOA-MIMO Signal Detection.

Run from the qmimo/ root:
    streamlit run app/dashboard.py

All quantum results shown here come from classical exact statevector simulation
or saved classical simulation artifacts in results/. No real-time quantum hardware
execution is claimed or performed.
"""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from functools import lru_cache
from importlib import metadata
import json
import os
import sys
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import streamlit as st

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(ROOT_DIR, "src")
RESULTS_DIR = os.path.join(ROOT_DIR, "results")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from demo_core import run_instance
from qubo import bitstring_to_spins, spins_to_bitstring


# ---------------------------------------------------------------------------
# Live Package Metadata & Footer Helper (Zero Hardcoded Versions/Numbers)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _get_package_versions() -> dict[str, str]:
    pkgs = ["qiskit", "qiskit-algorithms", "numpy", "scipy", "matplotlib", "streamlit", "pandas"]
    versions = {"python": sys.version.split()[0]}
    for pkg in pkgs:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "not installed"
    return versions


def _render_tab_footer(current_settings: str, source_files: list[str] | None = None):
    st.divider()
    versions = _get_package_versions()
    ver_str = " | ".join(f"{k}=={v}" for k, v in versions.items())
    st.caption(f"**Current settings:** {current_settings}")
    if source_files:
        st.caption("**Saved source files:** " + ", ".join(f"`{sf}`" for sf in source_files))
    st.caption(f"**Environment:** {ver_str}")


# ---------------------------------------------------------------------------
# Cached Live Runners with 60-Second Timeout Guard
# ---------------------------------------------------------------------------

def _run_with_timeout(M: int, N: int, snr_db: float, seed: int, p: int, timeout_sec: float = 60.0) -> dict:
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run_instance, M=M, N=N, snr_db=snr_db, seed=seed, p=p)
        return future.result(timeout=timeout_sec)


@st.cache_data(show_spinner=False)
def cached_run_instance(M: int, N: int, snr_db: float, seed: int, p: int) -> dict:
    return _run_with_timeout(M=M, N=N, snr_db=snr_db, seed=seed, p=p, timeout_sec=60.0)


def _compare_depths_worker(M: int, N: int, snr_db: float, seed: int) -> list[dict]:
    rows = []
    for p_val in (1, 2, 3):
        r = run_instance(M=M, N=N, snr_db=snr_db, seed=seed, p=p_val)
        top_bs = r["qaoa_bitstring"]
        top_prob = float(r["prob_vector"][top_bs])
        rows.append(
            {
                "p": int(p_val),
                "QAOA top bitstring": top_bs,
                "Probability": round(top_prob, 6),
                "Matches ML": "yes" if top_bs == r["ml_bitstring"] else "no",
                "Bit errors": int(r["bit_errors"]["qaoa"]),
                "Seconds": round(float(r["timings_sec"]["qaoa"]), 6),
            }
        )
    return rows


@st.cache_data(show_spinner=False)
def cached_compare_depths(M: int, N: int, snr_db: float, seed: int) -> list[dict]:
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_compare_depths_worker, M=M, N=N, snr_db=snr_db, seed=seed)
        return future.result(timeout=60.0)


def _build_export_json(res: dict) -> str:
    payload = {
        "settings": {
            "M": int(res["M"]),
            "N": int(res["N"]),
            "snr_db": float(res["snr_db"]),
            "seed": int(res["seed"]),
            "p": int(res["p"]),
        },
        "symbols": {
            "x_true": res["x_true"].astype(int).tolist(),
            "true_bitstring": res["true_bitstring"],
        },
        "qubo_ising": {
            "h": [float(v) for v in res["h"]],
            "J": [[float(x) for x in row] for row in res["J"]],
            "offset": float(res["offset"]),
        },
        "decisions": {
            "ml": {
                "symbols": res["s_ml"].astype(int).tolist(),
                "bitstring": res["ml_bitstring"],
                "ml_cost": float(res["ml_cost"]),
            },
            "zf": {
                "symbols": res["s_zf"].astype(int).tolist(),
                "bitstring": spins_to_bitstring(res["s_zf"]),
            },
            "mmse": {
                "symbols": res["s_mmse"].astype(int).tolist(),
                "bitstring": spins_to_bitstring(res["s_mmse"]),
            },
            "sa": {
                "symbols": res["s_sa"].astype(int).tolist(),
                "bitstring": res["sa_bitstring"],
                "sa_cost": float(res["sa_cost"]),
            },
            "qaoa": {
                "symbols": res["s_qaoa"].astype(int).tolist(),
                "bitstring": res["qaoa_bitstring"],
                "qaoa_ml_cost": float(res["qaoa_ml_cost"]),
                "optimal_params": [float(v) for v in res["qaoa_optimal_params"]],
            },
        },
        "probabilities": {bs: float(p) for bs, p in res["prob_vector"].items()},
        "bit_errors": {k: int(v) for k, v in res["bit_errors"].items()},
        "timings_sec": {k: float(v) for k, v in res["timings_sec"].items()},
    }
    return json.dumps(payload, indent=2)


# ---------------------------------------------------------------------------
# Plotting Helpers
# ---------------------------------------------------------------------------

def _plot_qubo_coefficients(h: np.ndarray, J: np.ndarray, offset: float):
    N = len(h)
    fig, (ax_h, ax_j) = plt.subplots(1, 2, figsize=(11, 4.0))

    qubit_labels = [f"q{i}" for i in range(N)]
    colors_h = ["#1976D2" if val >= 0 else "#D32F2F" for val in h]
    ax_h.bar(qubit_labels, h, color=colors_h, edgecolor="black", linewidth=0.8)
    ax_h.axhline(0.0, color="black", linewidth=0.8)
    ax_h.set_xlabel("Qubit / User Index", fontsize=10, fontweight="bold")
    ax_h.set_ylabel("Linear Field $h_i$", fontsize=10, fontweight="bold")
    ax_h.set_title(f"Ising Linear Terms $h_i$ (offset = {offset:.2f})", fontsize=11, fontweight="bold")
    ax_h.grid(axis="y", linestyle="--", alpha=0.5)

    J_sym = J + J.T
    vmax = max(float(np.max(np.abs(J_sym))), 1e-6)
    im = ax_j.imshow(J_sym, cmap="coolwarm", vmin=-vmax, vmax=vmax)
    ax_j.set_xticks(range(N))
    ax_j.set_yticks(range(N))
    ax_j.set_xticklabels(qubit_labels)
    ax_j.set_yticklabels(qubit_labels)
    ax_j.set_title("Ising Coupling Matrix $J_{ij}$", fontsize=11, fontweight="bold")
    for i in range(N):
        for j in range(N):
            ax_j.text(j, i, f"{J_sym[i, j]:.1f}", ha="center", va="center", color="black", fontsize=8.5)
    fig.colorbar(im, ax=ax_j, fraction=0.046, pad=0.04)

    plt.tight_layout()
    return fig


def _bar_styles(bitstrings: list[str], ml_bs: str, true_bs: str):
    colors, hatches = [], []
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

    legend_handles = []
    if ml_bs == true_bs:
        legend_handles.append(
            Patch(facecolor="#2E7D32", edgecolor="black", hatch="//", label=f"True & ML Optimal ('{ml_bs}')")
        )
    else:
        legend_handles.append(Patch(facecolor="#E65100", edgecolor="black", label=f"Brute-Force ML ('{ml_bs}')"))
        legend_handles.append(Patch(facecolor="#2E7D32", edgecolor="black", label=f"True Transmitted ('{true_bs}')"))
    legend_handles.append(Patch(facecolor="#1976D2", edgecolor="black", label="Other Basis States"))
    return colors, hatches, legend_handles


def _plot_live_histogram(res: dict):
    prob_vec = res["prob_vector"]
    bitstrings = list(prob_vec.keys())
    probs = [prob_vec[bs] for bs in bitstrings]
    ml_bs = res["ml_bitstring"]
    true_bs = res["true_bitstring"]

    colors, hatches, legend_handles = _bar_styles(bitstrings, ml_bs, true_bs)
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    bars = ax.bar(bitstrings, probs, color=colors, edgecolor="black", linewidth=0.8)
    for bar, h_pat in zip(bars, hatches):
        if h_pat:
            bar.set_hatch(h_pat)

    ax.legend(handles=legend_handles, loc="upper right", fontsize=9, framealpha=0.92)
    ax.set_xlabel("Basis State Bitstring (little-endian: qubit N-1 ... qubit 0)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Exact Statevector Probability", fontsize=10, fontweight="bold")
    ax.set_title(
        f"QAOA (p={res['p']}) Exact Output Distribution | Top: '{res['qaoa_bitstring']}' "
        f"({prob_vec[res['qaoa_bitstring']]*100:.1f}%)",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_ylim(0, max(probs) * 1.24 if probs else 1.0)
    plt.xticks(rotation=45, ha="right", fontsize=8.5)
    plt.tight_layout()
    return fig


def _plot_energy_landscape(res: dict):
    """Plot bitstrings sorted by Ising energy (lowest first): bars=prob, line=energy."""
    h = res["h"]
    J = res["J"]
    J_sym = J + J.T
    prob_vec = res["prob_vector"]
    N = int(res["N"])
    max_bars = 1 << N

    items = []
    for bs, prob in prob_vec.items():
        s = bitstring_to_spins(bs)
        ising_e = float(np.dot(h, s) + 0.5 * (s @ J_sym @ s))
        items.append((ising_e, bs, float(prob)))

    items.sort(key=lambda t: (t[0], t[1]))
    items = items[:max_bars]

    energies = [t[0] for t in items]
    bitstrings = [t[1] for t in items]
    probs = [t[2] for t in items]
    ml_bs = res["ml_bitstring"]
    true_bs = res["true_bitstring"]

    colors, hatches, legend_handles = _bar_styles(bitstrings, ml_bs, true_bs)
    fig, ax1 = plt.subplots(figsize=(11.5, 4.5))
    x_pos = np.arange(len(bitstrings))

    bars = ax1.bar(x_pos, probs, color=colors, edgecolor="black", linewidth=0.8, alpha=0.9)
    for bar, h_pat in zip(bars, hatches):
        if h_pat:
            bar.set_hatch(h_pat)

    ax2 = ax1.twinx()
    line_e = ax2.plot(
        x_pos,
        energies,
        color="#111111",
        marker="o",
        markersize=4.5,
        linewidth=1.8,
        label="Ising Energy E(s)",
    )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(bitstrings, rotation=45, ha="right", fontsize=8.5)
    ax1.set_xlabel("bitstrings sorted by energy", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("QAOA Probability", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Ising Energy E(s)", fontsize=10.5, fontweight="bold")
    ax1.set_title(
        f"Energy Landscape (M={res['M']}, N={res['N']}, SNR={res['snr_db']:.1f} dB, seed={res['seed']}, p={res['p']})",
        fontsize=11.5,
        fontweight="bold",
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.set_ylim(0, max(probs) * 1.25 if probs else 1.0)

    all_handles = legend_handles + line_e
    ax1.legend(handles=all_handles, loc="upper center", ncol=min(4, len(all_handles)), fontsize=8.8, framealpha=0.92)
    plt.tight_layout()
    return fig


def _plot_saved_ber(snrs: np.ndarray, total_bits_arr: np.ndarray, series: list[tuple], title: str):
    """Plot semilog BER vs SNR with zero-error points drawn as upper-bound arrows."""
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    any_zero = False

    n_series = len(series)
    offsets = np.linspace(-0.22, 0.22, max(1, n_series)) if n_series > 1 else [0.0]

    for idx, (label, ber_arr, err_arr, color, marker, linestyle) in enumerate(series):
        pos_mask = err_arr > 0
        zero_mask = err_arr == 0

        if np.any(pos_mask):
            ax.semilogy(
                snrs[pos_mask],
                ber_arr[pos_mask],
                marker=marker,
                linestyle=linestyle,
                color=color,
                linewidth=1.9,
                markersize=7,
                label=label,
            )
        else:
            ax.semilogy([], [], marker=marker, linestyle=linestyle, color=color, label=f"{label} (all 0 errs)")

        if np.any(zero_mask):
            any_zero = True
            upper_bounds = 1.0 / total_bits_arr[zero_mask]
            ax.semilogy(
                snrs[zero_mask] + offsets[idx],
                upper_bounds,
                marker="v",
                linestyle="None",
                color=color,
                markersize=8,
                markeredgecolor="black",
                markeredgewidth=0.7,
            )

    if any_zero:
        ax.semilogy(
            [],
            [],
            marker="v",
            linestyle="None",
            color="gray",
            markersize=8,
            markeredgecolor="black",
            markeredgewidth=0.7,
            label="0 errors: 1/(total bits) upper bound",
        )

    min_floor = float(np.min(1.0 / total_bits_arr))
    ax.set_xlabel("Receive SNR (dB)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Bit Error Rate (BER)", fontsize=10.5, fontweight="bold")
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.set_ylim(min_floor * 0.4, 0.6)
    ax.legend(loc="lower left", fontsize=8.8, framealpha=0.92)
    plt.tight_layout()
    return fig


def _plot_seed_scan_categories(ss: dict):
    cats = ss["categories"]
    fracs = ss["fractions"]
    n_seeds = int(ss["config"]["n_seeds"])
    recs = ss["records"]
    oracle_cnt = sum(1 for r in recs if r["qaoa_bitstring"] == r["ml_bitstring"])

    labels = [
        "Cat (a): ZF/MMSE err,\nQAOA & ML ok",
        "Cat (b): QAOA err,\nML ok",
        "ML makes\nerror(s)",
        "All (ML,ZF,MMSE,\nQAOA) ok",
        "QAOA matches ML\n(oracle match)",
    ]
    counts = [
        len(cats["a_zf_or_mmse_err_qaoa_ml_ok_seeds"]),
        len(cats["b_qaoa_err_ml_ok_seeds"]),
        len(cats["ml_err_seeds"]),
        len(cats["all_ml_zf_mmse_qaoa_ok_seeds"]),
        oracle_cnt,
    ]
    pcts = [
        100.0 * float(fracs["cat_a_zf_or_mmse_err_qaoa_ml_ok"]),
        100.0 * float(fracs["cat_b_qaoa_err_ml_ok"]),
        100.0 * float(fracs["ml_err"]),
        100.0 * float(fracs["all_ml_zf_mmse_qaoa_ok"]),
        100.0 * float(fracs["qaoa_matches_ml_bitstring"]),
    ]
    bar_colors = ["#2E7D32", "#E65100", "#D32F2F", "#1976D2", "#6A1B9A"]

    fig, ax = plt.subplots(figsize=(10.0, 4.4))
    bars = ax.bar(labels, pcts, color=bar_colors, edgecolor="black", linewidth=0.9)
    for bar, cnt, pct in zip(bars, counts, pcts):
        ax.annotate(
            f"{cnt}/{n_seeds} ({pct:.1f}%)",
            xy=(bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_ylabel("Percentage of Scanned Seeds (%)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        f"Outcome Categories Across {n_seeds} Seeds (M={int(ss['config']['M'])}, "
        f"N={int(ss['config']['N'])}, SNR={float(ss['config']['snr_db']):.0f} dB, p={int(ss['config']['p'])})",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Main Streamlit Application
# ---------------------------------------------------------------------------

def _set_seed_scan_params(seed_val: int):
    st.session_state["sidebar_M"] = 4
    st.session_state["sidebar_N"] = 4
    st.session_state["sidebar_snr"] = 5
    st.session_state["sidebar_p"] = 2
    st.session_state["sidebar_seed"] = int(seed_val)
    st.session_state["seed_scan_notice"] = (
        "Parameters set to the seed-scan configuration (M=4, N=4, SNR=5 dB, p=2). Click Run."
    )


def main():
    st.set_page_config(page_title="QAOA-MIMO Midterm Demo", layout="wide")
    st.title("QAOA-Based MIMO Signal Detection")
    st.caption(
        "Interactive midterm research dashboard (classical exact statevector simulation & saved experiment artifacts)."
    )

    defaults = {
        "sidebar_M": 4,
        "sidebar_N": 4,
        "sidebar_snr": 5,
        "sidebar_seed": 27,
        "sidebar_p": 2,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Sidebar controls for Tab 1 (Live detection)
    with st.sidebar:
        st.header("Live Detection Parameters")
        M = st.slider("Receive antennas (M)", min_value=4, max_value=8, step=1, key="sidebar_M")
        N = st.slider("Users / Qubits (N, hard cap = 5)", min_value=2, max_value=5, step=1, key="sidebar_N")
        st.warning(f"Qubit count equals N = {N} (Hilbert space dimension = 2^{N} = {1 << N}).")
        snr_db = st.slider("SNR (dB)", min_value=0, max_value=20, step=1, key="sidebar_snr")
        seed = st.number_input("Random seed", min_value=0, max_value=1000000, step=1, key="sidebar_seed")
        p = st.radio("QAOA depth (p)", options=[1, 2], horizontal=True, key="sidebar_p")
        run_clicked = st.button("Run", type="primary", width="stretch")

    current_settings_str = f"M={M}, N={N}, SNR={snr_db} dB, seed={int(seed)}, p={p}"

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Live detection", "Saved results", "Seed scan", "Circuit"]
    )

    # -----------------------------------------------------------------------
    # TAB 1: Live detection
    # -----------------------------------------------------------------------
    with tab1:
        st.subheader("Live Single-Instance Detection (Classical Statevector Simulation)")
        if (int(M), int(N), int(snr_db), int(p)) != (4, 4, 5, 2):
            st.warning(
                "These settings differ from the seed scan; seed-scan outcomes do not apply to this instance."
            )
        if M < N:
            st.error(f"Well-posed MIMO detection requires M >= N (currently M={M}, N={N}). Increase M or decrease N.")
        else:
            if run_clicked:
                st.session_state.pop("seed_scan_notice", None)
                params = (int(M), int(N), float(snr_db), int(seed), int(p))
                try:
                    with st.spinner(
                        f"Simulating M={M}, N={N}, SNR={snr_db} dB, seed={seed}, QAOA p={p}..."
                    ):
                        res = cached_run_instance(*params)
                    st.session_state["live_result"] = res
                except FuturesTimeoutError:
                    st.error("Execution stopped: live run exceeded the 60-second time limit.")
                except Exception as exc:
                    st.error(f"Simulation error: {exc}")

            if "live_result" not in st.session_state:
                st.info("Configure M, N, SNR, seed, and p in the sidebar, then click **Run**.")
            else:
                res = st.session_state["live_result"]
                st.markdown(
                    f"**Instance:** `M={res['M']}`, `N={res['N']}`, `SNR={res['snr_db']:.1f} dB`, "
                    f"`seed={res['seed']}`, `QAOA p={res['p']}`  |  "
                    f"**True symbols:** `{res['x_true'].astype(int).tolist()}` "
                    f"(bitstring `'{res['true_bitstring']}'`)"
                )

                col_q, col_h = st.columns(2)
                with col_q:
                    st.markdown("**QUBO / Ising Coefficients ($h$ and $J$)**")
                    fig_qubo = _plot_qubo_coefficients(res["h"], res["J"], res["offset"])
                    st.pyplot(fig_qubo)
                    plt.close(fig_qubo)

                with col_h:
                    st.markdown("**QAOA Exact Output Probability Distribution**")
                    fig_hist = _plot_live_histogram(res)
                    st.pyplot(fig_hist)
                    plt.close(fig_hist)

                st.markdown("**Energy Landscape**")
                fig_land = _plot_energy_landscape(res)
                st.pyplot(fig_land)
                plt.close(fig_land)

                st.markdown("**Detector Comparison Table**")
                table_rows = [
                    {
                        "Detector": "Brute-Force ML",
                        "Decision (Symbols)": str(res["s_ml"].astype(int).tolist()),
                        "Bitstring": res["ml_bitstring"],
                        "Bit Errors vs True": res["bit_errors"]["ml"],
                        "Time (s)": round(res["timings_sec"]["ml"], 6),
                    },
                    {
                        "Detector": "Zero-Forcing (ZF)",
                        "Decision (Symbols)": str(res["s_zf"].astype(int).tolist()),
                        "Bitstring": spins_to_bitstring(res["s_zf"]),
                        "Bit Errors vs True": res["bit_errors"]["zf"],
                        "Time (s)": round(res["timings_sec"]["zf"], 6),
                    },
                    {
                        "Detector": "Linear MMSE",
                        "Decision (Symbols)": str(res["s_mmse"].astype(int).tolist()),
                        "Bitstring": spins_to_bitstring(res["s_mmse"]),
                        "Bit Errors vs True": res["bit_errors"]["mmse"],
                        "Time (s)": round(res["timings_sec"]["mmse"], 6),
                    },
                    {
                        "Detector": "Bit-Flip SA",
                        "Decision (Symbols)": str(res["s_sa"].astype(int).tolist()),
                        "Bitstring": res["sa_bitstring"],
                        "Bit Errors vs True": res["bit_errors"]["sa"],
                        "Time (s)": round(res["timings_sec"]["sa"], 6),
                    },
                    {
                        "Detector": f"QAOA (p={res['p']})",
                        "Decision (Symbols)": str(res["s_qaoa"].astype(int).tolist()),
                        "Bitstring": res["qaoa_bitstring"],
                        "Bit Errors vs True": res["bit_errors"]["qaoa"],
                        "Time (s)": round(res["timings_sec"]["qaoa"], 6),
                    },
                ]
                st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

                # JSON Export Button
                export_str = _build_export_json(res)
                st.download_button(
                    label="Download current run as JSON",
                    data=export_str,
                    file_name=f"qmimo_M{res['M']}_N{res['N']}_snr{int(res['snr_db'])}_seed{res['seed']}_p{res['p']}.json",
                    mime="application/json",
                )

            st.divider()
            st.markdown("**Compare QAOA Depths ($p = 1, 2, 3$)**")
            if N > 4:
                st.caption("Depth comparison is enabled only when N <= 4.")
            compare_clicked = st.button("Compare depths", disabled=(N > 4))
            if compare_clicked:
                try:
                    with st.spinner(f"Comparing QAOA p=1, 2, 3 on M={M}, N={N}, SNR={snr_db} dB, seed={seed}..."):
                        depth_rows = cached_compare_depths(int(M), int(N), float(snr_db), int(seed))
                    st.session_state["depth_compare_rows"] = depth_rows
                    st.session_state["depth_compare_meta"] = (int(M), int(N), float(snr_db), int(seed))
                except FuturesTimeoutError:
                    st.error("Execution stopped: depth comparison exceeded the 60-second time limit.")
                except Exception as exc:
                    st.error(f"Depth comparison error: {exc}")

            if "depth_compare_rows" in st.session_state:
                meta = st.session_state["depth_compare_meta"]
                st.caption(f"Depth comparison for M={meta[0]}, N={meta[1]}, SNR={meta[2]:.1f} dB, seed={meta[3]}:")
                st.dataframe(
                    pd.DataFrame(st.session_state["depth_compare_rows"]),
                    width="stretch",
                    hide_index=True,
                )

        _render_tab_footer(current_settings_str)

    # -----------------------------------------------------------------------
    # TAB 2: Saved results
    # -----------------------------------------------------------------------
    with tab2:
        st.subheader("Saved Monte Carlo Benchmark Results (`results/*.npz`)")
        dataset_options = {
            "M=8, N=4 paired (QAOA p=1,2 vs Baselines)": "ber_with_qaoa_data.npz",
            "M=4, N=4 p=1-3 paired (QAOA p=1,2,3 vs Baselines)": "ber_with_qaoa_M4N4_p123_data.npz",
            "High-statistics baselines (M=8, N=4, unpaired)": "baselines_highstat_data.npz",
            "SA vs QAOA & Baselines (M=4, N=4, paired)": "sa_M4N4_data.npz",
        }
        selected_label = st.selectbox("Select saved dataset", list(dataset_options.keys()))
        npz_rel = os.path.join("results", dataset_options[selected_label])
        npz_file = os.path.join(RESULTS_DIR, dataset_options[selected_label])

        if not os.path.exists(npz_file):
            st.warning(
                f"Result file `{npz_file}` is missing. Run the corresponding script in `src/` to generate it."
            )
        else:
            d = np.load(npz_file)
            snrs = d["snr_db"].astype(float)

            if "highstat" in dataset_options[selected_label]:
                trials_val = int(d["trials"])
                bits_val = int(d["total_bits"])
                total_bits_arr = np.full(len(snrs), bits_val, dtype=int)
                st.info(
                    f"**UNPAIRED comparison** (independent channel snapshots per detector) | "
                    f"`M={int(d['M'])}`, `N={int(d['N'])}`, "
                    f"`{trials_val:,}` trials/SNR (`{bits_val:,}` bits/SNR) | "
                    f"Seeds: ZF={int(d['seed_zf'])}, MMSE={int(d['seed_mmse'])}, ML={int(d['seed_ml'])}"
                )
                series = [
                    ("Zero-Forcing (ZF, unpaired)", d["ber_zf"], d["err_zf"], "#D32F2F", "o", "-"),
                    ("Linear MMSE (unpaired)", d["ber_mmse"], d["err_mmse"], "#1976D2", "s", "--"),
                    ("Optimal ML (unpaired)", d["ber_ml"], d["err_ml"], "#388E3C", "^", "-."),
                ]
                fig_ber = _plot_saved_ber(
                    snrs,
                    total_bits_arr,
                    series,
                    f"Unpaired High-Stat Baselines (M={int(d['M'])}, N={int(d['N'])}, {trials_val:,} trials/SNR)",
                )
                st.pyplot(fig_ber)
                plt.close(fig_ber)

                rows = []
                for i in range(len(snrs)):
                    rows.append(
                        {
                            "SNR (dB)": float(snrs[i]),
                            "Trials": trials_val,
                            "Total Bits": bits_val,
                            "ZF BER": float(d["ber_zf"][i]),
                            "ZF Errors": int(d["err_zf"][i]),
                            "MMSE BER": float(d["ber_mmse"][i]),
                            "MMSE Errors": int(d["err_mmse"][i]),
                            "ML BER": float(d["ber_ml"][i]),
                            "ML Errors": int(d["err_ml"][i]),
                        }
                    )
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

            elif "sa_M4N4" in dataset_options[selected_label]:
                trials_val = int(d["trials_per_snr"])
                bits_val = trials_val * int(d["N"])
                total_bits_arr = np.full(len(snrs), bits_val, dtype=int)
                st.success(
                    f"**PAIRED comparison** (identical snapshots across all detectors) | "
                    f"`M={int(d['M'])}`, `N={int(d['N'])}`, "
                    f"`{trials_val}` trials/SNR (`{bits_val}` bits/SNR) | "
                    f"SA config: `{int(d['n_sweeps'])}` sweeps x `{int(d['n_restarts'])}` restarts | "
                    f"Avg SA time: `{float(d['avg_time_sa_overall']):.5f} s/inst`"
                )
                series = [
                    ("Zero-Forcing (ZF, paired)", d["ber_zf"], d["err_zf"], "#D32F2F", "o", "-"),
                    ("Linear MMSE (paired)", d["ber_mmse"], d["err_mmse"], "#1976D2", "s", "--"),
                    ("Optimal ML (paired)", d["ber_ml"], d["err_ml"], "#388E3C", "^", "-."),
                    ("QAOA p=1 (paired)", d["ber_p1"], d["err_p1"], "#8E24AA", "D", "-"),
                    ("QAOA p=2 (paired)", d["ber_p2"], d["err_p2"], "#E65100", "*", "-"),
                    ("Bit-Flip SA (paired)", d["ber_sa"], d["err_sa"], "#111111", "X", ":"),
                ]
                fig_ber = _plot_saved_ber(
                    snrs,
                    total_bits_arr,
                    series,
                    f"Paired SA vs QAOA & Baselines (M={int(d['M'])}, N={int(d['N'])}, {trials_val} trials/SNR)",
                )
                st.pyplot(fig_ber)
                plt.close(fig_ber)

                rows = []
                for i in range(len(snrs)):
                    rows.append(
                        {
                            "SNR (dB)": float(snrs[i]),
                            "Trials": trials_val,
                            "Total Bits": bits_val,
                            "ZF BER (Err)": f"{float(d['ber_zf'][i]):.3e} ({int(d['err_zf'][i])})",
                            "MMSE BER (Err)": f"{float(d['ber_mmse'][i]):.3e} ({int(d['err_mmse'][i])})",
                            "ML BER (Err)": f"{float(d['ber_ml'][i]):.3e} ({int(d['err_ml'][i])})",
                            "QAOA p=1 BER (Err)": f"{float(d['ber_p1'][i]):.3e} ({int(d['err_p1'][i])})",
                            "p=1 Oracle": f"{100.0 * float(d['oracle_p1'][i]):.2f}%",
                            "QAOA p=2 BER (Err)": f"{float(d['ber_p2'][i]):.3e} ({int(d['err_p2'][i])})",
                            "p=2 Oracle": f"{100.0 * float(d['oracle_p2'][i]):.2f}%",
                            "SA BER (Err)": f"{float(d['ber_sa'][i]):.3e} ({int(d['err_sa'][i])})",
                            "SA Oracle": f"{100.0 * float(d['oracle_sa'][i]):.2f}%",
                        }
                    )
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

            else:
                inc_p3 = bool(d["include_p3"])
                trials_arr = d["trials"].astype(int)
                total_bits_arr = d["total_bits"].astype(int)
                st.success(
                    f"**PAIRED comparison** (identical snapshots across all detectors) | "
                    f"`M={int(d['M'])}`, `N={int(d['N'])}`, "
                    f"`{int(trials_arr[0])}` trials/SNR (`{int(total_bits_arr[0])}` bits/SNR) | "
                    f"Wall time: `{float(d['total_wall_sec']):.2f} s`"
                )
                series = [
                    ("Zero-Forcing (ZF, paired)", d["ber_zf"], d["err_zf"], "#D32F2F", "o", "-"),
                    ("Linear MMSE (paired)", d["ber_mmse"], d["err_mmse"], "#1976D2", "s", "--"),
                    ("Optimal ML (paired)", d["ber_ml"], d["err_ml"], "#388E3C", "^", "-."),
                    ("QAOA p=1 (paired)", d["ber_p1"], d["err_p1"], "#8E24AA", "D", "-"),
                    ("QAOA p=2 (paired)", d["ber_p2"], d["err_p2"], "#E65100", "*", "-"),
                ]
                if inc_p3:
                    series.append(("QAOA p=3 (paired)", d["ber_p3"], d["err_p3"], "#00838F", "P", "-"))

                fig_ber = _plot_saved_ber(
                    snrs,
                    total_bits_arr,
                    series,
                    f"Paired QAOA vs Baselines (M={int(d['M'])}, N={int(d['N'])}, {int(trials_arr[0])} trials/SNR)",
                )
                st.pyplot(fig_ber)
                plt.close(fig_ber)

                rows = []
                for i in range(len(snrs)):
                    row = {
                        "SNR (dB)": float(snrs[i]),
                        "Trials": int(trials_arr[i]),
                        "Total Bits": int(total_bits_arr[i]),
                        "ZF BER (Err)": f"{float(d['ber_zf'][i]):.3e} ({int(d['err_zf'][i])})",
                        "MMSE BER (Err)": f"{float(d['ber_mmse'][i]):.3e} ({int(d['err_mmse'][i])})",
                        "ML BER (Err)": f"{float(d['ber_ml'][i]):.3e} ({int(d['err_ml'][i])})",
                        "QAOA p=1 BER (Err)": f"{float(d['ber_p1'][i]):.3e} ({int(d['err_p1'][i])})",
                        "p=1 Oracle": f"{100.0 * float(d['oracle_p1'][i]):.2f}%",
                        "QAOA p=2 BER (Err)": f"{float(d['ber_p2'][i]):.3e} ({int(d['err_p2'][i])})",
                        "p=2 Oracle": f"{100.0 * float(d['oracle_p2'][i]):.2f}%",
                    }
                    if inc_p3:
                        row["QAOA p=3 BER (Err)"] = f"{float(d['ber_p3'][i]):.3e} ({int(d['err_p3'][i])})"
                        row["p=3 Oracle"] = f"{100.0 * float(d['oracle_p3'][i]):.2f}%"
                    rows.append(row)
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        _render_tab_footer(current_settings_str, [npz_rel])

    # -----------------------------------------------------------------------
    # TAB 3: Seed scan
    # -----------------------------------------------------------------------
    with tab3:
        st.subheader("100-Seed Outcome Scan (`results/seed_scan.json`)")
        seed_scan_path = os.path.join(RESULTS_DIR, "seed_scan.json")
        cand_path = os.path.join(RESULTS_DIR, "demo_seed_candidates.json")
        used_sources = []

        if not os.path.exists(seed_scan_path):
            st.warning(
                f"Missing `{seed_scan_path}`. Run `python src/scan_seeds.py` to generate it."
            )
        else:
            used_sources.append("results/seed_scan.json")
            with open(seed_scan_path, "r", encoding="utf-8") as f:
                ss = json.load(f)

            st.info(
                "Seeds were scanned (0..99) at M=4, N=4, SNR=5 dB, p=2; the demo seed was selected from this scan."
            )

            fig_ss = _plot_seed_scan_categories(ss)
            st.pyplot(fig_ss)
            plt.close(fig_ss)

            cats = ss["categories"]
            cat_a_seeds = cats["a_zf_or_mmse_err_qaoa_ml_ok_seeds"]
            cat_b_seeds = cats["b_qaoa_err_ml_ok_seeds"]

            chosen_a_seed = cat_a_seeds[0] if cat_a_seeds else 0
            if os.path.exists(cand_path):
                used_sources.append("results/demo_seed_candidates.json")
                with open(cand_path, "r", encoding="utf-8") as f:
                    dc = json.load(f)
                if "best_group_a_zf_error_largest_gap" in dc:
                    chosen_a_seed = int(dc["best_group_a_zf_error_largest_gap"]["seed"])

            first_b_seed = int(cat_b_seeds[0]) if cat_b_seeds else 0

            st.markdown("**Outcome Seed Lists**")
            st.markdown(f"- **Category (a) — ZF/MMSE error, QAOA & ML correct ({len(cat_a_seeds)}):** `{cat_a_seeds}`")
            st.markdown(f"- **Category (b) — QAOA error, ML correct ({len(cat_b_seeds)}):** `{cat_b_seeds}`")
            st.markdown(f"- **ML error seeds ({len(cats['ml_err_seeds'])}):** `{cats['ml_err_seeds']}`")

            col_b1, col_b2 = st.columns(2)
            with col_b1:
                st.button(
                    f"Load chosen (a) seed ({chosen_a_seed}) into sidebar",
                    on_click=_set_seed_scan_params,
                    args=(chosen_a_seed,),
                    width="stretch",
                )
                st.caption(
                    f"Seed {chosen_a_seed}: Group (a) showcase where ZF makes an error while QAOA and ML recover the exact transmitted symbols."
                )

            with col_b2:
                st.button(
                    f"Load first (b) seed ({first_b_seed}) into sidebar",
                    on_click=_set_seed_scan_params,
                    args=(first_b_seed,),
                    width="stretch",
                )
                st.caption(
                    f"Seed {first_b_seed}: Group (b) counterexample where ML succeeds but shallow QAOA (p=2) makes a bit error."
                )

            if st.session_state.get("seed_scan_notice"):
                st.success(st.session_state["seed_scan_notice"])

        _render_tab_footer(current_settings_str, used_sources or ["results/seed_scan.json"])

    # -----------------------------------------------------------------------
    # TAB 4: Circuit
    # -----------------------------------------------------------------------
    with tab4:
        st.subheader("QAOA Circuit Structure & Transpiled Size Scaling")
        circuit_img = os.path.join(RESULTS_DIR, "qaoa_circuit.png")
        scaling_img = os.path.join(RESULTS_DIR, "circuit_scaling.png")
        scaling_json = os.path.join(RESULTS_DIR, "circuit_scaling_data.json")
        circuit_sources = []

        if os.path.exists(circuit_img):
            circuit_sources.append("results/qaoa_circuit.png")
            st.markdown("**Decomposed QAOA ($p=1$) Circuit (`results/qaoa_circuit.png`)**")
            st.image(circuit_img, width="stretch")
        else:
            st.warning(f"Missing `{circuit_img}`. Run `python src/qaoa_run.py` to generate it.")

        st.divider()

        if os.path.exists(scaling_img):
            circuit_sources.append("results/circuit_scaling.png")
            st.markdown("**Dense All-to-All Ising Circuit Scaling (`results/circuit_scaling.png`)**")
            st.info(
                "Note: This scaling plot measures transpiled **circuit size** (two-qubit `cx` gate count "
                "and circuit depth vs $N$) — **not** classical simulation runtime or quantum hardware runtime."
            )
            st.image(scaling_img, width="stretch")
        else:
            st.warning(f"Missing `{scaling_img}`. Run `python src/run_circuit_scaling.py` to generate it.")

        if os.path.exists(scaling_json):
            circuit_sources.append("results/circuit_scaling_data.json")
            with open(scaling_json, "r", encoding="utf-8") as f:
                sc_data = json.load(f)
            st.dataframe(pd.DataFrame(sc_data["records"]), width="stretch", hide_index=True)

        _render_tab_footer(current_settings_str, circuit_sources or ["results/qaoa_circuit.png", "results/circuit_scaling.png"])


if __name__ == "__main__":
    main()
