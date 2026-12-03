"""
DeepVAG publication figures synchronized with the finalized Table 2 in deepVAGrevise_front_revised.pdf.
Requires: numpy, matplotlib. Run: python plot_ieee_deepvag_figures_revised_4.py
Outputs vector EPS files (ps.fonttype=3 for reliable Windows/LaTeX text rendering,
and solid EPS-safe colors with zero alpha transparency):
  1. fig1_main_grouped_bars.eps        (Paper Fig. 3: Synchronized with finalized Table 2)
  2. fig2_runtime_scalability.eps      (Paper Fig. 5: Synchronized with finalized Table 2)
  3. fig3_final_quality_comparison.eps (Paper Fig. 4: Expanded to 2x3 covering all 6 event logs)
  4. fig4_ablation_study.eps           (Paper Fig. 6: Synchronized with Table 3)
  5. fig5_mechanism_schematic.eps      (Conceptual Mechanism Schematic)
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon, Rectangle
from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm
import matplotlib.gridspec as gridspec

OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def set_ieee_style() -> None:
    """Configure Matplotlib for clean, publication-grade IEEE / Nature-style EPS figures."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10.5,
        "axes.titlesize": 12.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.0,
        "axes.labelweight": "bold",
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "legend.fontsize": 9.2,
        "legend.framealpha": 1.0,
        "axes.linewidth": 0.85,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
        "ps.fonttype": 3,   # Fixes missing text labels in Windows EPS / epstopdf
        "pdf.fonttype": 42,
        "savefig.dpi": 600,
    })


set_ieee_style()

# =============================================================================
# Experimental data synchronized with finalized Table 2 (10 methods x 6 event logs)
# =============================================================================

DATASETS = [
    "Sepsis\nCases",
    "Domestic\nDecl.",
    "BPI\n2012",
    "Road\nTraffic",
    "BPI\n2013",
    "BPI\n2019",
]

METHODS = [
    "DeepVAG (Ours)",
    "Split Miner",
    "IMopt",
    "Frequency DFG",
    "Genetic Miner",
    "Inductive Miner",
    "Inductive Miner (IMd)",
    "ILP Miner",
    "Heuristics Miner",
    "Alpha Miner",
]

METHOD_COLORS = {
    "DeepVAG (Ours)":        "#C82423",  # Deep Academic Crimson (Focal Point)
    "Split Miner":           "#224B8F",  # Deep Royal Navy
    "IMopt":                 "#1B8A6B",  # Academic Jade Teal
    "Frequency DFG":         "#E07A22",  # Warm Burnt Orange
    "Genetic Miner":         "#D4A017",  # Rich Ochre Gold
    "Inductive Miner":       "#4A90D9",  # Crisp Cerulean Blue
    "Inductive Miner (IMd)": "#7B52AB",  # Academic Amethyst Purple
    "ILP Miner":             "#5F9E52",  # Academic Sage Green
    "Heuristics Miner":      "#A65628",  # Warm Terracotta Brown
    "Alpha Miner":           "#7F8C8D",  # Neutral Slate Grey
}

METHOD_HATCHES = {
    "DeepVAG (Ours)":        "",
    "Split Miner":           "///",
    "IMopt":                 "\\\\\\",
    "Frequency DFG":         "//",
    "Genetic Miner":         "\\\\",
    "Inductive Miner":       "xx",
    "Inductive Miner (IMd)": "..",
    "ILP Miner":             "--",
    "Heuristics Miner":      "++",
    "Alpha Miner":           "||",
}

# Order: [Sepsis, Domestic, BPI 2012, Road Traffic, BPI 2013, BPI 2019]
TABLE2_FITNESS = {
    "DeepVAG (Ours)":        [0.9020, 0.9994, 0.8963, 0.9958, 0.9822, 0.9275],
    "Split Miner":           [0.7391, 0.9964, 0.8551, 0.9896, np.nan, np.nan],
    "IMopt":                 [0.9086, 0.9369, 0.9326, 0.8301, 0.8215, np.nan],
    "Frequency DFG":         [1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000],
    "Genetic Miner":         [1.0000, 1.0000, 1.0000, 1.0000, 1.0000, np.nan],
    "Inductive Miner":       [0.9632, 0.9369, 0.9440, 0.9065, 0.8215, np.nan],
    "Inductive Miner (IMd)": [1.0000, 0.8452, 1.0000, 1.0000, 0.9063, 1.0000],
    "ILP Miner":             [1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000],
    "Heuristics Miner":      [0.7783, 0.8904, 0.7922, 0.8478, np.nan, np.nan],
    "Alpha Miner":           [0.1363, np.nan, np.nan, np.nan, 0.2714, np.nan],
}

TABLE2_PRECISION = {
    "DeepVAG (Ours)":        [0.9192, 0.9542, 0.9416, 0.9971, 0.9509, 0.9783],
    "Split Miner":           [0.8554, 0.8868, 0.7472, 1.0000, np.nan, np.nan],
    "IMopt":                 [0.8121, 0.8766, 0.4311, 0.8151, 0.7525, np.nan],
    "Frequency DFG":         [0.7199, 0.8443, 0.7256, 0.9562, 0.8792, 0.7065],
    "Genetic Miner":         [0.7199, 0.8443, 0.7256, 0.9562, 0.8792, np.nan],
    "Inductive Miner":       [0.7455, 0.8766, 0.4109, 0.6676, 0.7525, np.nan],
    "Inductive Miner (IMd)": [0.5362, 0.2225, 0.2670, 0.5303, 0.6336, 0.3493],
    "ILP Miner":             [0.5772, 0.2031, 0.3339, 0.6145, 0.6253, 0.4782],
    "Heuristics Miner":      [0.9026, 0.9209, 0.7137, 0.9347, np.nan, np.nan],
    "Alpha Miner":           [0.2456, np.nan, np.nan, np.nan, 0.8258, np.nan],
}

TABLE2_GEI = {
    "DeepVAG (Ours)":        [0.9105, 0.9763, 0.9184, 0.9964, 0.9663, 0.9522],
    "Split Miner":           [0.7939, 0.9386, 0.7982, 0.9948, np.nan, np.nan],
    "IMopt":                 [0.8580, 0.9058, 0.6189, 0.8226, 0.7858, np.nan],
    "Frequency DFG":         [0.8404, 0.9161, 0.8440, 0.9776, 0.9360, 0.8317],
    "Genetic Miner":         [0.8404, 0.9161, 0.8440, 0.9776, 0.9360, np.nan],
    "Inductive Miner":       [0.8425, 0.9058, 0.6064, 0.7728, 0.7858, np.nan],
    "Inductive Miner (IMd)": [0.7143, 0.4369, 0.4992, 0.7100, 0.7514, 0.5688],
    "ILP Miner":             [0.7439, 0.4428, 0.5560, 0.7701, 0.7775, 0.6711],
    "Heuristics Miner":      [0.8366, 0.9054, 0.7514, 0.8893, np.nan, np.nan],
    "Alpha Miner":           [0.1880, np.nan, np.nan, np.nan, 0.4718, np.nan],
}

TABLE2_F1 = {
    "DeepVAG (Ours)":        [0.9105, 0.9763, 0.9184, 0.9964, 0.9663, 0.9522],
    "Split Miner":           [0.7930, 0.9384, 0.7975, 0.9948, np.nan, np.nan],
    "IMopt":                 [0.8577, 0.9057, 0.5896, 0.8225, 0.7855, np.nan],
    "Frequency DFG":         [0.8372, 0.9156, 0.8410, 0.9776, 0.9357, 0.8280],
    "Genetic Miner":         [0.8372, 0.9156, 0.8410, 0.9776, 0.9357, np.nan],
    "Inductive Miner":       [0.8405, 0.9057, 0.5726, 0.7689, 0.7855, np.nan],
    "Inductive Miner (IMd)": [0.6981, 0.3522, 0.4215, 0.6931, 0.7458, 0.5178],
    "ILP Miner":             [0.7319, 0.3376, 0.5006, 0.7612, 0.7694, 0.6470],
    "Heuristics Miner":      [0.8359, 0.9054, 0.7509, 0.8891, np.nan, np.nan],
    "Alpha Miner":           [0.1753, np.nan, np.nan, np.nan, 0.4086, np.nan],
}

TABLE2_SOUND = {
    "DeepVAG (Ours)":        [True, True, True, True, True, True],
    "Split Miner":           [True, True, True, True, None, None],
    "IMopt":                 [True, True, True, True, True, None],
    "Frequency DFG":         [True, True, True, True, True, True],
    "Genetic Miner":         [True, True, True, True, True, None],
    "Inductive Miner":       [True, True, True, True, True, None],
    "Inductive Miner (IMd)": [True, True, True, True, True, True],
    "ILP Miner":             [True, False, False, True, True, False],
    "Heuristics Miner":      [False, False, False, False, False, False],
    "Alpha Miner":           [False, False, False, False, False, False],
}


# =============================================================================
# FIGURE 1 (Paper Fig. 3): Multi-Baseline Grouped Bar Chart
# =============================================================================
def plot_fig1_main_grouped_bars() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 6.8), sharex=True)
    axes = axes.flatten()

    metrics_info = [
        ("(a) Fitness $F(M|L)$", TABLE2_FITNESS, (0.0, 1.15)),
        ("(b) Precision $P(M|L)$", TABLE2_PRECISION, (0.0, 1.15)),
        ("(c) GEI", TABLE2_GEI, (0.0, 1.15)),
        ("(d) $F_1$-Score", TABLE2_F1, (0.0, 1.15)),
    ]

    x = np.arange(len(DATASETS))
    n_methods = len(METHODS)
    total_width = 0.74
    bar_width = total_width / n_methods

    for ax_idx, (title, metric_dict, ylim) in enumerate(metrics_info):
        ax = axes[ax_idx]
        ax.grid(axis="y", linestyle="--", color="#CCCCCC", linewidth=0.55, zorder=0)
        for sep in np.arange(0.5, len(DATASETS) - 0.5, 1.0):
            ax.axvline(sep, color="#B8B8B8", linestyle="--", linewidth=0.75, zorder=1)

        for m_idx, method in enumerate(METHODS):
            offset = (m_idx - (n_methods - 1) / 2.0) * bar_width
            vals = metric_dict[method]
            plot_vals = [v if np.isfinite(v) else 0.0 for v in vals]

            is_ours = method == "DeepVAG (Ours)"
            ax.bar(
                x + offset,
                plot_vals,
                width=bar_width * 0.92,
                color=METHOD_COLORS[method],
                edgecolor="#111111" if is_ours else "#333333",
                linewidth=0.9 if is_ours else 0.45,
                hatch=METHOD_HATCHES[method],
                label=method if ax_idx == 0 else None,
                zorder=4 if is_ours else 3,
            )

            for d_idx, v in enumerate(vals):
                bx = x[d_idx] + offset
                if np.isfinite(v):
                    if is_ours:
                        ax.text(
                            bx,
                            v + 0.02,
                            f"{v:.2f}",
                            ha="center",
                            va="bottom",
                            fontsize=7.2,
                            fontweight="bold",
                            color="#A81818",
                            rotation=90,
                            zorder=6,
                        )
                    elif TABLE2_SOUND[method][d_idx] is False and ax_idx in (2, 3):
                        ax.text(
                            bx,
                            v + 0.015,
                            r"$\times$",
                            ha="center",
                            va="bottom",
                            fontsize=8.2,
                            fontweight="bold",
                            color="#333333",
                            zorder=5,
                        )
                else:
                    ax.plot(
                        [bx - bar_width * 0.32, bx + bar_width * 0.32],
                        [0.012, 0.012],
                        color=METHOD_COLORS[method],
                        linewidth=1.6,
                        solid_capstyle="butt",
                        zorder=4,
                    )

        ax.set_title(title, pad=8, fontsize=11.8)
        ax.set_xlim(-0.5, len(DATASETS) - 0.5)
        ax.set_ylim(*ylim)
        ax.set_yticks(np.linspace(0.0, 1.0, 6))
        ax.axhline(1.0, color="#888888", linestyle=":", linewidth=0.7, zorder=1)
        if ax_idx in (0, 2):
            ax.set_ylabel("Score", fontsize=11.0)
        if ax_idx in (2, 3):
            ax.set_xticks(x)
            ax.set_xticklabels(DATASETS, fontsize=10.0, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.055),
        ncol=10,
        fontsize=7.8,
        columnspacing=0.85,
        handletextpad=0.35,
        handlelength=1.35,
        frameon=True,
        facecolor="#FAFAFA",
        edgecolor="#CCCCCC",
    )

    fig.text(
        0.5,
        0.036,
        r"Note: Missing bars indicate unavailable quality metrics; '$\times$' denotes Sound=False. "
        r"See the main results table for evaluation status.",
        ha="center",
        va="top",
        fontsize=8.5,
        style="italic",
        color="#333333",
    )

    fig.subplots_adjust(left=0.075, right=0.99, top=0.95, bottom=0.17, wspace=0.10, hspace=0.18)
    fig.savefig(
        OUTPUT_DIR / "fig1_main_grouped_bars.eps",
        format="eps",
        bbox_inches="tight",
        pad_inches=0.12,
    )
    plt.close(fig)


# =============================================================================
# FIGURE 2 (Paper Fig. 5): Runtime Scalability & BPI 2019 Trade-off
# =============================================================================
def _fmt_time(val: float, is_bound: bool = False) -> str:
    prefix = ">" if is_bound else ""
    if val >= 10000:
        return f"{prefix}{val / 1000.0:.1f}k"
    if val >= 1000:
        return f"{prefix}{val / 1000.0:.2f}k"
    if val >= 100:
        return f"{prefix}{val:.1f}"
    if val >= 10:
        return f"{prefix}{val:.1f}"
    if val >= 1:
        return f"{prefix}{val:.2f}"
    return f"{prefix}{val:.2f}"


def plot_fig2_runtime_scalability() -> None:
    ordered_names = [
        "Sepsis\n(15.2K)",
        "Dom. Decl.\n(56.4K)",
        "BPI 2013\n(65.5K)",
        "BPI 2012\n(164.5K)",
        "Road Traffic\n(561.5K)",
        "BPI 2019\n(1.60M)",
    ]
    order_idx = [0, 1, 4, 2, 3, 5]

    runtime_raw = {
        "DeepVAG (Ours)":        [36.9287, 1.1628, 55.0490, 9.0671, 26.0527, 97.0738],
        "Frequency DFG":         [0.2112, 0.1006, 0.5322, 0.0559, 0.4088, 8.2974],
        "Inductive Miner (IMd)": [0.2952, 0.1143, 3.8541, 0.3829, 1.8590, 25.6849],
        "ILP Miner":             [11.5004, 0.6775, 47.9096, 3.9910, 15.4994, 600.6710],
        "Inductive Miner":       [132.6531, 0.1448, 34.3944, 34.1474, 5.2104, 23334.0],
        "Split Miner":           [7.4019, 0.4902, 1833.2138, 6.3364, 22587.0, 22647.0],
        "IMopt":                 [524.2095, 0.5782, 1499.1094, 518.1228, 139.7014, 41758.0],
        "Alpha Miner":           [2.5735, 0.0370, 0.1244, 0.4770, 3.4513, 30362.0],
        "Heuristics Miner":      [578.2835, 0.1850, 30250.7425, 28.1785, 13032.8151, 16692.5346],
        "Genetic Miner":         [3158.2237, 93.7392, 13385.8811, 1009.1017, 5054.5451, 34548.0],
    }

    hm_methods = [
        "DeepVAG (Ours)",
        "Frequency DFG",
        "Inductive Miner (IMd)",
        "ILP Miner",
        "Inductive Miner",
        "Split Miner",
        "IMopt",
        "Alpha Miner",
        "Heuristics Miner",
        "Genetic Miner",
    ]
    hm_labels = [
        "DeepVAG (Ours)",
        "Frequency DFG",
        "IMd",
        "ILP Miner",
        "Inductive Miner",
        "Split Miner",
        "IMopt",
        "Alpha Miner",
        "Heuristics Miner",
        "Genetic Miner",
    ]

    lower_bounds = {
        ("IMopt", 5),
        ("Genetic Miner", 5),
        ("Alpha Miner", 5),
        ("Inductive Miner", 5),
        ("Split Miner", 4),
        ("Split Miner", 5),
    }

    fig = plt.figure(figsize=(14.2, 5.4))
    gs_outer = gridspec.GridSpec(
        1, 2, width_ratios=[1.38, 1.18],
        left=0.10, right=0.98, bottom=0.15, top=0.89, wspace=0.28,
    )
    ax_hm = fig.add_subplot(gs_outer[0])
    gs_right = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_outer[1], width_ratios=[1.0, 0.46], wspace=0.05
    )
    ax_sc = fig.add_subplot(gs_right[0])
    ax_to = fig.add_subplot(gs_right[1], sharey=ax_sc)

    # Panel (a): Log-Runtime Heatmap
    mat = np.zeros((len(hm_methods), len(order_idx)), dtype=float)
    mask_to = np.zeros_like(mat, dtype=bool)
    for r, m in enumerate(hm_methods):
        for c, orig_idx in enumerate(order_idx):
            mat[r, c] = runtime_raw[m][orig_idx]
            if (m, orig_idx) in lower_bounds:
                mask_to[r, c] = True

    mat_display = np.ma.array(mat, mask=mask_to)
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad(color="#E8ECEF")

    x_edges = np.arange(-0.5, len(order_idx) + 0.5, 1.0)
    y_edges = np.arange(-0.5, len(hm_methods) + 0.5, 1.0)
    im = ax_hm.pcolormesh(
        x_edges,
        y_edges,
        mat_display,
        cmap=cmap,
        norm=LogNorm(vmin=0.03, vmax=35000),
        edgecolors="#FFFFFF",
        linewidth=1.5,
        shading="flat",
        zorder=2,
    )
    ax_hm.set_xlim(-0.5, len(order_idx) - 0.5)
    ax_hm.set_ylim(len(hm_methods) - 0.5, -0.5)

    for r in range(len(hm_methods)):
        for c in range(len(order_idx)):
            val = mat[r, c]
            is_to = mask_to[r, c]
            if is_to:
                rect = Rectangle(
                    (c - 0.5, r - 0.5), 1.0, 1.0,
                    facecolor="#E8ECEF", edgecolor="#FFFFFF",
                    hatch="///", linewidth=1.4, zorder=3,
                )
                ax_hm.add_patch(rect)
                ax_hm.text(
                    c, r, _fmt_time(val, True),
                    ha="center", va="center",
                    fontsize=8.3, fontweight="bold", color="#333333",
                    bbox=dict(boxstyle="round,pad=0.10", fc="#E8ECEF", ec="none"),
                    zorder=5,
                )
            else:
                text_color = "#FFFFFF" if val >= 300.0 else "#1A1A1A"
                ax_hm.text(
                    c, r, _fmt_time(val, False),
                    ha="center", va="center",
                    fontsize=8.4,
                    fontweight="bold" if r == 0 else "normal",
                    color=text_color,
                    zorder=5,
                )

    ax_hm.set_xticks(np.arange(-0.5, len(order_idx), 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, len(hm_methods), 1), minor=True)
    ax_hm.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.5, zorder=4)
    ax_hm.tick_params(which="minor", bottom=False, left=False)

    hero_rect = Rectangle(
        (-0.5, -0.5), len(order_idx), 1.0,
        facecolor="none", edgecolor="#C82423", linewidth=2.0, zorder=6,
    )
    ax_hm.add_patch(hero_rect)

    ax_hm.set_xticks(np.arange(len(order_idx)))
    ax_hm.set_xticklabels(ordered_names, fontsize=9.0, fontweight="bold")
    ax_hm.set_yticks(np.arange(len(hm_methods)))
    ax_hm.set_yticklabels(hm_labels, fontsize=9.4)
    ax_hm.get_yticklabels()[0].set_fontweight("bold")
    ax_hm.get_yticklabels()[0].set_color("#A81818")
    ax_hm.set_xlabel("Event Logs (Ordered by Event Count)", labelpad=6)
    ax_hm.set_title("(a) Runtime Across Six Event Logs", pad=10)
    for sp in ("top", "right", "bottom", "left"):
        ax_hm.spines[sp].set_visible(False)

    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.042, pad=0.025)
    cbar.set_label("Runtime (s, Log Scale)", fontsize=9.8, fontweight="bold")
    cbar.ax.tick_params(labelsize=8.8)

    # Panel (b) Left: BPI 2019 Quality vs. Runtime
    ax_sc.grid(True, linestyle="-", color="#E2E6EB", zorder=0)

    bpic19_valid = [
        ("DeepVAG (Ours)",        97.0738,  0.9522, True,  (6, -24),   "center"),
        ("Frequency DFG",         8.2974,   0.8317, True,  (10, 6),    "left"),
        ("Inductive Miner (IMd)", 25.6849,  0.5688, True,  (10, 4),    "left"),
        ("ILP Miner",             600.6710, 0.6711, False, (-10, 12),  "right"),
    ]
    for method, rt, gei, sound, (dx, dy), ha in bpic19_valid:
        ours = method == "DeepVAG (Ours)"
        ax_sc.scatter(
            rt, gei,
            marker="*" if ours else "o",
            s=240 if ours else 95,
            facecolors=METHOD_COLORS[method] if sound else "#FFFFFF",
            edgecolors="#111111" if sound else METHOD_COLORS[method],
            linewidths=1.0 if sound else 2.0,
            zorder=5,
        )
        short_lbl = "DeepVAG" if ours else method.replace("Inductive Miner (IMd)", "IMd")
        ax_sc.annotate(
            f"{short_lbl}\n{rt:.2f} s; GEI={gei:.4f}",
            xy=(rt, gei),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.8,
            color="#A81818" if ours else "#1A1A1A",
            fontweight="bold" if ours else "normal",
        )

    ax_sc.set_xscale("log")
    ax_sc.set_xlim(4.5, 1100)
    ax_sc.set_ylim(0.50, 1.03)
    ax_sc.set_xlabel("Runtime on BPI 2019 (s, Log Scale)")
    ax_sc.set_ylabel("Game Equilibrium Index (GEI)")
    ax_sc.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="none", markersize=7.5,
                   markerfacecolor="#333333", markeredgecolor="#111111", label="Sound = True"),
            Line2D([], [], marker="o", linestyle="none", markersize=7.5,
                   markerfacecolor="#FFFFFF", markeredgecolor="#333333", markeredgewidth=1.8,
                   label="Sound = False"),
        ],
        loc="lower left",
        fontsize=8.6,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#D0D5DD",
    )

    # Panel (b) Right Strip: Timeout / No Valid Model Band on BPI 2019
    ax_to.set_facecolor("#F2F4F7")
    ax_to.set_xlim(0, 1)
    ax_to.set_xticks([])
    ax_to.tick_params(axis="y", left=False, labelleft=False)
    ax_to.spines["left"].set_visible(True)
    ax_to.spines["left"].set_linestyle("--")
    ax_to.spines["left"].set_color("#888888")
    ax_to.spines["left"].set_linewidth(1.1)
    ax_to.spines["right"].set_visible(False)
    ax_to.spines["top"].set_visible(False)

    ax_to.text(
        0.5, 0.985,
        "Timeout /\nNo Valid Model",
        ha="center", va="top",
        fontsize=8.6, fontweight="bold", color="#333333",
    )

    unfinished_bpi19 = [
        ("IMopt",            ">41.8k s", "d"),
        ("Genetic Miner",    ">34.5k s", "v"),
        ("Alpha Miner",      ">30.4k s", "X"),
        ("Inductive Miner",  ">23.3k s", "s"),
        ("Split Miner",      ">22.6k s", "h"),
        ("Heuristics Miner", "16.7k s*", "o"),
    ]
    ys_strip = np.linspace(0.86, 0.56, len(unfinished_bpi19))
    for y_pos, (m_name, t_str, mk) in zip(ys_strip, unfinished_bpi19):
        ax_to.scatter(
            0.14, y_pos,
            marker=mk, s=62,
            facecolors="#FFFFFF",
            edgecolors=METHOD_COLORS[m_name],
            linewidths=1.5,
            zorder=5,
        )
        short_m = (
            m_name.replace("Heuristics Miner", "HM")
            .replace("Inductive Miner", "IM")
            .replace("Genetic Miner", "Genetic")
            .replace("Alpha Miner", "Alpha")
        )
        ax_to.text(
            0.26, y_pos,
            f"{short_m}\n({t_str})",
            ha="left", va="center",
            fontsize=8.0, color="#222222",
        )
    ax_to.set_xlabel("*Unsound", fontsize=8.0, fontweight="normal", color="#555555", labelpad=8)

    pos_sc = ax_sc.get_position()
    pos_to = ax_to.get_position()
    mid_b = 0.5 * (pos_sc.x0 + pos_to.x1)
    fig.text(
        mid_b, 0.915,
        "(b) GEI vs. Runtime on BPI 2019",
        ha="center", va="bottom",
        fontsize=12.0, fontweight="bold", color="#1A1A1A",
    )

    fig.savefig(
        OUTPUT_DIR / "fig2_runtime_scalability.eps",
        format="eps",
        bbox_inches="tight",
        pad_inches=0.12,
    )
    plt.close(fig)


# =============================================================================
# FIGURE 3 (Paper Fig. 4): Fitness-Precision Trade-off Across ALL 6 Event Logs
#   - 2x3 subplot layout following Table 1 / Table 2 order
#   - Subtle GEI iso-contours (beta = 0.5) + F = P diagonal
#   - Coincident baseline pairs cleanly merged (FreqDFG / Genetic, IM / IMopt)
#   - Centered subplot titles + single-row bottom legend
# =============================================================================
def plot_fig3_final_quality_comparison() -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14.8, 8.6))
    axes_flat = axes.flatten()

    markers = {
        "DeepVAG (Ours)":        "*",
        "Split Miner":           "h",
        "IMopt":                 "d",
        "Frequency DFG":         "^",
        "Genetic Miner":         "v",
        "Inductive Miner":       "s",
        "Inductive Miner (IMd)": "P",
        "ILP Miner":             "D",
        "Heuristics Miner":      "o",
        "Alpha Miner":           "X",
    }
    short = {
        "DeepVAG (Ours)":        "DeepVAG",
        "Split Miner":           "Split Miner",
        "IMopt":                 "IMopt",
        "Frequency DFG":         "FreqDFG",
        "Genetic Miner":         "Genetic",
        "Inductive Miner":       "IM",
        "Inductive Miner (IMd)": "IMd",
        "ILP Miner":             "ILP",
        "Heuristics Miner":      "HM",
        "Alpha Miner":           "Alpha",
    }
    legend_names = {
        "DeepVAG (Ours)":        "DeepVAG (Ours)",
        "Split Miner":           "Split Miner",
        "IMopt":                 "IMopt",
        "Frequency DFG":         "Frequency DFG",
        "Genetic Miner":         "Genetic Miner",
        "Inductive Miner":       "Inductive Miner",
        "Inductive Miner (IMd)": "Inductive Miner (IMd)",
        "ILP Miner":             "ILP Miner",
        "Heuristics Miner":      "Heuristics Miner",
        "Alpha Miner":           "Alpha",
    }

    settings = [
        # Row 1: Sepsis Cases, Domestic Declarations, BPI 2012
        (0, "(a) Sepsis Cases", (0.0, 1.06), {
            "DeepVAG (Ours)":        (0.76, 1.01, "right"),
            "Heuristics Miner":      (0.58, 0.93, "right"),
            "Split Miner":           (0.54, 0.82, "right"),
            "IMopt":                 (0.69, 0.74, "right"),
            "Inductive Miner":       (0.75, 0.66, "right"),
            "Frequency DFG":         (0.79, 0.58, "right"),
            "ILP Miner":             (0.79, 0.49, "right"),
            "Inductive Miner (IMd)": (0.79, 0.40, "right"),
            "Alpha Miner":           (0.24, 0.28, "left"),
        }),
        (1, "(b) Domestic Declarations", (0.52, 1.06), {
            "DeepVAG (Ours)":        (0.84, 1.01, "right"),
            "Heuristics Miner":      (0.74, 0.92, "right"),
            "IMopt":                 (0.79, 0.83, "right"),
            "Split Miner":           (0.84, 0.74, "right"),
            "Frequency DFG":         (0.86, 0.65, "right"),
            "Inductive Miner (IMd)": (0.75, 0.28, "right"),
            "ILP Miner":             (0.94, 0.34, "right"),
        }),
        (2, "(c) BPI 2012", (0.45, 1.06), {
            "DeepVAG (Ours)":        (0.76, 0.99, "right"),
            "Split Miner":           (0.73, 0.83, "right"),
            "Heuristics Miner":      (0.67, 0.71, "right"),
            "Frequency DFG":         (0.84, 0.61, "right"),
            "IMopt":                 (0.79, 0.49, "right"),
            "Inductive Miner":       (0.84, 0.33, "right"),
            "ILP Miner":             (0.86, 0.26, "right"),
            "Inductive Miner (IMd)": (0.86, 0.18, "right"),
        }),
        # Row 2: Road Traffic, BPI 2013, BPI 2019
        (3, "(d) Road Traffic", (0.52, 1.06), {
            "Split Miner":           (0.82, 1.02, "right"),
            "DeepVAG (Ours)":        (0.94, 0.88, "right"),
            "Heuristics Miner":      (0.72, 0.94, "right"),
            "Frequency DFG":         (0.96, 0.76, "right"),
            "IMopt":                 (0.72, 0.82, "right"),
            "Inductive Miner":       (0.77, 0.65, "right"),
            "ILP Miner":             (0.86, 0.56, "right"),
            "Inductive Miner (IMd)": (0.86, 0.46, "right"),
        }),
        (4, "(e) BPI 2013", (0.0, 1.06), {
            "DeepVAG (Ours)":        (0.74, 0.99, "right"),
            "Frequency DFG":         (0.78, 0.89, "right"),
            "Alpha Miner":           (0.38, 0.83, "left"),
            "IMopt":                 (0.64, 0.73, "right"),
            "Inductive Miner (IMd)": (0.72, 0.62, "right"),
            "ILP Miner":             (0.80, 0.53, "right"),
        }),
        (5, "(f) BPI 2019", (0.45, 1.06), {
            "DeepVAG (Ours)":        (0.78, 0.99, "right"),
            "Frequency DFG":         (0.86, 0.73, "right"),
            "ILP Miner":             (0.86, 0.49, "right"),
            "Inductive Miner (IMd)": (0.86, 0.34, "right"),
        }),
    ]

    # Precompute GEI iso-contour grid (beta = 0.5)
    fg, pg = np.meshgrid(np.linspace(0.0, 1.06, 220), np.linspace(0.10, 1.06, 220))
    gei_grid = 0.5 * (fg + pg) - 0.25 * (fg - pg) ** 2

    for idx, (ax, (dataset_idx, title, xlim, label_pos)) in enumerate(zip(axes_flat, settings)):
        ax.grid(True, linestyle="-", color="#EDF0F3", linewidth=0.55, zorder=0)

        cs = ax.contour(
            fg, pg, gei_grid,
            levels=[0.6, 0.7, 0.8, 0.9],
            colors="#C5CCD3",
            linewidths=0.75,
            linestyles="-",
            zorder=1,
        )
        ax.clabel(cs, fmt="GEI=%.1f", inline=True, fontsize=7.2, colors="#8A949E")

        # Subtle F = P equilibrium reference line
        ax.plot([0.0, 1.05], [0.0, 1.05], color="#D6DCE2", linestyle=":", linewidth=0.9, zorder=1)

        # Check coincident baseline pairs for this dataset
        gf = TABLE2_FITNESS["Genetic Miner"][dataset_idx]
        gp = TABLE2_PRECISION["Genetic Miner"][dataset_idx]
        coincident_dfg_gen = (
            np.isfinite(gf) and np.isfinite(gp)
            and gf == TABLE2_FITNESS["Frequency DFG"][dataset_idx]
            and gp == TABLE2_PRECISION["Frequency DFG"][dataset_idx]
        )

        imf = TABLE2_FITNESS["Inductive Miner"][dataset_idx]
        imp = TABLE2_PRECISION["Inductive Miner"][dataset_idx]
        coincident_im_imopt = (
            np.isfinite(imf) and np.isfinite(imp)
            and imf == TABLE2_FITNESS["IMopt"][dataset_idx]
            and imp == TABLE2_PRECISION["IMopt"][dataset_idx]
        )

        for method in METHODS:
            f = TABLE2_FITNESS[method][dataset_idx]
            p = TABLE2_PRECISION[method][dataset_idx]
            if not (np.isfinite(f) and np.isfinite(p)):
                continue

            ours = method == "DeepVAG (Ours)"
            # Keep IMopt diamond slightly larger when coincident with IM square so both markers remain visible
            msize = 220 if ours else (105 if (method == "IMopt" and coincident_im_imopt) else 86)
            ax.scatter(
                f, p,
                marker=markers[method],
                s=msize,
                color=METHOD_COLORS[method],
                edgecolors="#111111",
                linewidths=0.8,
                zorder=6 if ours else (4.2 if (method == "Inductive Miner" and coincident_im_imopt) else 4),
            )
            if TABLE2_SOUND[method][dataset_idx] is False:
                ax.scatter(f, p, marker="x", color="#000000", s=110, linewidths=1.3, zorder=7)

            if method == "Genetic Miner" and coincident_dfg_gen:
                continue
            if method == "Inductive Miner" and coincident_im_imopt:
                continue

            if method == "Frequency DFG" and coincident_dfg_gen:
                label = "FreqDFG / Genetic"
            elif method == "IMopt" and coincident_im_imopt:
                label = "IM / IMopt"
            else:
                label = short[method]

            tx, ty, ha = label_pos[method]
            ax.annotate(
                label,
                xy=(f, p),
                xytext=(tx, ty),
                ha=ha,
                va="center",
                fontsize=8.6,
                color="#A81818" if ours else "#1A1A1A",
                fontweight="bold" if ours else "normal",
                arrowprops=dict(arrowstyle="-", color="#777777", lw=0.75),
                zorder=8,
            )

        ax.set_xlim(*xlim)
        ax.set_ylim(0.14, 1.06)
        if idx >= 3:
            ax.set_xlabel("Fitness $F(M|L)$")
        if idx in (0, 3):
            ax.set_ylabel("Precision $P(M|L)$")
        ax.set_title(title, pad=9)

    handles = [
        Line2D([], [], marker=markers[m], color=METHOD_COLORS[m],
               markeredgecolor="#111111", linestyle="none",
               markersize=9.5 if m == "DeepVAG (Ours)" else 7.5,
               label=legend_names[m])
        for m in METHODS
    ]
    handles.append(
        Line2D([], [], marker="x", color="#000000", linestyle="none",
               markersize=7.5, markeredgewidth=1.4, label="Sound=False")
    )

    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=11,
        fontsize=8.2,
        columnspacing=0.78,
        handletextpad=0.25,
        frameon=True,
        facecolor="#FAFAFA",
        edgecolor="#CCCCCC",
    )

    fig.subplots_adjust(left=0.055, right=0.99, top=0.94, bottom=0.12, wspace=0.17, hspace=0.24)
    fig.savefig(
        OUTPUT_DIR / "fig3_final_quality_comparison.eps",
        format="eps",
        bbox_inches="tight",
        pad_inches=0.12,
    )
    plt.close(fig)


# =============================================================================
# FIGURE 4 (Paper Fig. 6): Ablation Study (Synchronized with Table 3)
# =============================================================================
def plot_fig4_ablation_study() -> None:
    variants = ["Full (DeepVAG)", "NoGAT", "FirstPrice", "EdgeParam", "NoGame", "NoPrior"]
    short_legend = ["Full", "NoGAT", "FirstPrice", "EdgeParam", "NoGame", "NoPrior"]
    short_vars = ["Full\n(Ours)", "NoGAT", "First\nPrice", "Edge\nParam", "NoGame", "NoPrior"]

    var_colors = {
        "Full (DeepVAG)": "#C82423",
        "NoGAT":          "#224B8F",
        "FirstPrice":     "#E07A22",
        "EdgeParam":      "#1B8A6B",
        "NoGame":         "#7B52AB",
        "NoPrior":        "#B8336A",
    }
    var_styles = ["-o", "--s", "-.^", ":D", "--P", "-v"]

    time_logs = ["Sepsis\nCases", "Dom.\nDecl.", "BPI\n2013", "BPI\n2012", "Road\nTraffic", "BPI\n2019"]
    ablation_train_time = {
        "Full (DeepVAG)": [26.5203, 0.9943, 6.6746, 22.4462, 7.5796, 43.6404],
        "NoGAT":          [1.4209, 0.5077, 0.5419, 1.4342, 0.6118, 4.4649],
        "FirstPrice":     [2.0500, 0.6860, 0.8664, 1.9814, 0.8957, 5.7870],
        "EdgeParam":      [1.0117, 0.1156, 0.2375, 0.9541, 0.3273, 2.3586],
        "NoGame":         [37.0735, 1.1353, 18.1239, 51.0414, 6.1238, 37.3189],
        "NoPrior":        [73.7187, 14.8295, 56.1887, 93.6604, 57.3120, 130.3479],
    }

    bpic12_edges = [65.8, 92.0, 96.4, 102.0, 34.2, 60.4]
    bpic12_fitness = [0.8851, 0.9639, 0.9657, 0.9667, 0.6412, 0.7804]
    bpic12_precision = [0.9435, 0.8561, 0.8082, 0.7666, 0.9760, 0.9314]
    bpic12_gei = [0.9125, 0.9071, 0.8804, 0.8566, 0.7798, 0.8387]

    ablation_datasets = [
        "Sepsis Cases",
        "BPI 2012",
        "BPI 2013",
        "BPI 2019",
        "Domestic Decl.",
        "Road Traffic",
    ]
    gei_matrix = np.array([
        [0.9093, 0.9058, 0.9030, 0.8694, 0.8726, 0.9132],
        [0.9125, 0.9071, 0.8804, 0.8566, 0.7798, 0.8387],
        [0.9665, 0.9679, 0.9605, 0.9587, 0.9121, 0.9565],
        [0.9450, 0.9420, 0.9331, 0.9239, 0.9204, 0.8014],
        [0.9802, 0.9763, 0.9763, 0.9763, 0.8235, 0.9622],
        [0.9966, 0.9959, 0.9951, 0.9469, 0.9957, 0.9920],
    ])

    fig = plt.figure(figsize=(16.6, 5.2))
    gs = gridspec.GridSpec(
        1, 3, width_ratios=[1.16, 1.18, 1.24],
        left=0.045, right=0.96, bottom=0.22, top=0.90, wspace=0.38,
    )

    ax_time = fig.add_subplot(gs[0])
    ax_time.grid(True, which="major", linestyle="-", color="#E2E6EB", zorder=0)
    x_logs = np.arange(len(time_logs))
    for v_name, s_lbl, style in zip(variants, short_legend, var_styles):
        is_full = v_name == "Full (DeepVAG)"
        ax_time.plot(
            x_logs,
            ablation_train_time[v_name],
            style,
            color=var_colors[v_name],
            linewidth=2.4 if is_full else 1.5,
            markersize=6.6 if is_full else 5.5,
            label=s_lbl,
            zorder=5 if is_full else 3,
        )
    ax_time.set_yscale("log")
    ax_time.set_ylim(0.08, 300)
    ax_time.set_xticks(x_logs)
    ax_time.set_xticklabels(time_logs, fontsize=9.0, fontweight="bold")
    ax_time.set_ylabel("Training Time (s, Log Scale)")
    ax_time.set_title("(a) Training Time Across Event Logs", pad=10)
    ax_time.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=6,
        fontsize=7.6,
        columnspacing=0.65,
        handletextpad=0.25,
        handlelength=1.45,
        frameon=True,
        facecolor="#FAFAFA",
        edgecolor="#CCCCCC",
    )

    ax_bar = fig.add_subplot(gs[1])
    ax_line = ax_bar.twinx()
    ax_line.spines["top"].set_visible(False)
    ax_line.spines["right"].set_visible(True)
    ax_bar.grid(axis="y", linestyle="-", color="#E2E6EB", zorder=0)

    x_pos = np.arange(len(variants))
    bars = ax_bar.bar(
        x_pos,
        bpic12_edges,
        width=0.50,
        color="#DCE8F5",
        edgecolor="#224B8F",
        linewidth=1.1,
        label="Retained Edges $|E|$",
        zorder=2,
    )
    for bx, edg in zip(bars, bpic12_edges):
        ax_bar.text(
            bx.get_x() + bx.get_width() / 2.0,
            8.5,
            f"{edg:.1f}",
            ha="center",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="#1A1A1A",
            bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="none"),
            zorder=4,
        )

    l1 = ax_line.plot(x_pos, bpic12_fitness, "-s", color="#224B8F", linewidth=1.8, markersize=6.2, label="Fitness $F$", zorder=5)
    l2 = ax_line.plot(x_pos, bpic12_precision, "-^", color="#1B8A6B", linewidth=1.8, markersize=6.5, label="Precision $P$", zorder=5)
    l3 = ax_line.plot(x_pos, bpic12_gei, "-*", color="#C82423", linewidth=2.3, markersize=9.5, label="GEI", zorder=6)

    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(short_vars, fontsize=8.8, fontweight="bold")
    ax_bar.set_ylim(0, 128)
    ax_bar.set_ylabel("Retained Edges $|E|$")
    ax_line.set_ylim(0.55, 1.05)
    ax_line.set_ylabel("Quality Score", labelpad=6)
    ax_bar.set_title("(b) Retained Edges vs. Quality Metrics (BPI 2012)", pad=10)

    lines_all = [bars[0]] + l1 + l2 + l3
    labels_all = ["Edges $|E|$", "Fitness $F$", "Precision $P$", "GEI"]
    ax_line.legend(
        lines_all,
        labels_all,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=4,
        fontsize=8.2,
        columnspacing=0.9,
        handletextpad=0.35,
        frameon=True,
        facecolor="#FAFAFA",
        edgecolor="#CCCCCC",
    )

    ax_hm = fig.add_subplot(gs[2])
    im = ax_hm.imshow(gei_matrix, cmap="YlOrRd", aspect="auto", vmin=0.76, vmax=1.00)

    ax_hm.set_xticks(np.arange(-0.5, len(short_vars), 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, len(ablation_datasets), 1), minor=True)
    ax_hm.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.6, zorder=4)
    ax_hm.tick_params(which="minor", bottom=False, left=False)
    for sp in ("top", "right", "bottom", "left"):
        ax_hm.spines[sp].set_visible(False)

    ax_hm.set_xticks(np.arange(len(short_vars)))
    ax_hm.set_xticklabels(short_vars, fontsize=8.8, fontweight="bold")
    ax_hm.set_yticks(np.arange(len(ablation_datasets)))
    ax_hm.set_yticklabels(ablation_datasets, fontsize=9.3, fontweight="bold")
    ax_hm.set_title("(c) GEI Ablation Results Across All Datasets", pad=10)

    for i in range(gei_matrix.shape[0]):
        row_max = np.max(gei_matrix[i])
        for j in range(gei_matrix.shape[1]):
            val = gei_matrix[i, j]
            is_best = np.isclose(val, row_max)
            text_color = "#FFFFFF" if val >= 0.90 else "#1A1A1A"
            ax_hm.text(
                j,
                i,
                f"{val:.4f}" + ("*" if is_best else ""),
                ha="center",
                va="center",
                fontsize=8.2,
                fontweight="bold" if is_best else "normal",
                color=text_color,
                zorder=5,
            )

    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.048, pad=0.04)
    cbar.set_label("GEI Score", fontsize=10.2, fontweight="bold")
    cbar.ax.tick_params(labelsize=9.2)

    fig.savefig(
        OUTPUT_DIR / "fig4_ablation_study.eps",
        format="eps",
        bbox_inches="tight",
        pad_inches=0.12,
    )
    plt.close(fig)


# =============================================================================
