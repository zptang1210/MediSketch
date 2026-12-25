import argparse
import ast
import math
import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

# ── args ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("base_dir", nargs="?",
                    default="self_reflection/results",
                    help="Base folder containing the budget analysis CSVs")
parser.add_argument("--hybrid-csv", default=None,
                    help="Path to hybrid reflection CSV (overrides base_dir)")
parser.add_argument("--sr-csv", default=None,
                    help="Path to self reflection CSV (overrides base_dir)")
parser.add_argument("--output", default=None,
                    help="Output directory for plots (default: <base_dir>/plots_budget_vs_score)")
parser.add_argument("--no-truncate", action="store_true",
                    help="Draw lines through num_cases=0 points (no truncation at budget=12)")
parser.add_argument("--dots-only", action="store_true",
                    help="Plot hybrid reflection as dots only (no connecting lines)")
parser.add_argument("--annotate", action="store_true",
                    help="Annotate each data point with its score value")
parser.add_argument("--combine", nargs="+", default=None, metavar="KEYWORD",
                    help="Keywords to select backends; matching backends are combined into one figure")
parser.add_argument("--layout", default=None, metavar="NxM",
                    help="Grid layout for combined figure, e.g. 2x3 (rows x cols)")
parser.add_argument("--share-axes", action="store_true",
                    help="Share x and y axes across all subplots in combined figure")
parser.add_argument("--no-grid", action="store_true",
                    help="Remove background grid from all plots")
args = parser.parse_args()

# ── paths ──────────────────────────────────────────────────────────────────────
DEFAULT_HYBRID = "budget_analysis_hybridReflection_carryPassed.csv"
DEFAULT_SR     = "budget_analysis_selfReflection_carryPassed.csv"

HYBRID_CSV = args.hybrid_csv if args.hybrid_csv else os.path.join(args.base_dir, DEFAULT_HYBRID)
SR_CSV     = args.sr_csv     if args.sr_csv     else os.path.join(args.base_dir, DEFAULT_SR)
OUT_DIR    = args.output     if args.output     else os.path.join(args.base_dir, "plots_budget_vs_score")

for p in (HYBRID_CSV, SR_CSV):
    if not os.path.exists(p):
        parser.error(f"File not found: {p}")

os.makedirs(OUT_DIR, exist_ok=True)

# ── styling ────────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid")
MARKERS = ["o", "X", "s", "P", "D", "^", "v", "<", ">"]
MARKERSIZE = 5
LEGEND_FONTSIZE = 8

# ── load data ──────────────────────────────────────────────────────────────────
sr_df_full = pd.read_csv(SR_CSV)
sr_df = sr_df_full if args.no_truncate else sr_df_full[sr_df_full["num_cases"] > 0]

hyb_df_full = pd.read_csv(HYBRID_CSV)
key_col = hyb_df_full.columns[0]
hyb_df_full[["backend", "num_candidates", "max_attempts"]] = hyb_df_full[key_col].apply(
    lambda s: pd.Series(ast.literal_eval(s))
)
hyb_df = hyb_df_full if args.no_truncate else hyb_df_full[hyb_df_full["num_cases"] > 0]

# ── collect all backends ───────────────────────────────────────────────────────
backends = sorted(set(sr_df["backend"].unique()) | set(hyb_df["backend"].unique()))


def _sort_key(spec):
    m = re.search(r"C(\d+)", spec[0])
    return (int(m.group(1)) if m else float("inf"), spec[0])


def build_line_specs(backend):
    """Return sorted list of (label, df_rows, is_hybrid) for one backend."""
    specs = []
    sr_b = sr_df[sr_df["backend"] == backend].sort_values("budget")
    if not sr_b.empty:
        specs.append(("Self Reflection (C1, A12)", sr_b, False))
    hyb_b = hyb_df[hyb_df["backend"] == backend]
    for (a, b), grp in hyb_b.groupby(["num_candidates", "max_attempts"]):
        specs.append((f"Hybrid Reflection (C{a}, A{b})", grp.sort_values("budget"), True))
    specs.sort(key=_sort_key)
    return specs


def plot_one(ax, backend, colors):
    """Draw all lines for `backend` onto `ax` using the provided color list."""
    line_specs = build_line_specs(backend)
    for idx, (label, grp, is_hybrid) in enumerate(line_specs):
        linestyle = "none" if (is_hybrid and args.dots_only) else ("--" if is_hybrid else "-")
        alpha     = 0.35 if is_hybrid else 1.0
        linewidth = 0.5  if is_hybrid else 1.5
        ax.plot(
            grp["budget"], grp["avg_judge_score"],
            marker=MARKERS[idx % len(MARKERS)],
            markersize=MARKERSIZE,
            linestyle=linestyle,
            linewidth=linewidth,
            label=label,
            color=colors[idx],
            alpha=alpha,
        )
        if args.annotate:
            max_budget = grp["budget"].max()
            for _, row in grp.iterrows():
                if is_hybrid and row["budget"] != max_budget:
                    continue
                ax.annotate(
                    f"{row['avg_judge_score']:.1f}",
                    xy=(row["budget"], row["avg_judge_score"]),
                    xytext=(4, -6), textcoords="offset points",
                    fontsize=6 if is_hybrid else 8, color=colors[idx],
                    va="top", ha="left",
                )
    ax.set_title(backend, fontweight="bold")
    ax.set_xlabel("Budget (Avg Num Edited Images)")
    ax.set_ylabel("Avg Judge Score")
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    xmin, xmax = ax.get_xlim()
    ax.set_xlim(xmin, xmax + (xmax - xmin) * 0.01)
    if args.no_grid:
        ax.grid(False)
    return line_specs


def make_legend(fig, ax, line_specs):
    """Add a legend with larger font for self reflection entries."""
    handles, labels = ax.get_legend_handles_labels()
    label_to_handle = dict(zip(labels, handles))
    legend_handles, legend_labels = [], []
    for label, _, is_hybrid in line_specs:
        if label in label_to_handle:
            legend_handles.append(label_to_handle[label])
            legend_labels.append(label)
    # build a legend with per-entry font sizes via workaround: draw it normally
    # then override text sizes
    leg = ax.legend(legend_handles, legend_labels, fontsize=LEGEND_FONTSIZE)
    return leg


# ── individual figures (always generated) ─────────────────────────────────────
for backend in backends:
    fig, ax = plt.subplots(figsize=(8, 5))
    line_specs = plot_one(ax, backend, sns.color_palette("tab10", n_colors=20))
    ax.get_legend().remove() if ax.get_legend() else None
    make_legend(fig, ax, line_specs)

    fig.tight_layout()
    safe_name = backend.replace("/", "_").replace(" ", "_")
    grid_suffix = "_noGrid" if args.no_grid else ""
    stem = os.path.join(OUT_DIR, f"{safe_name}{grid_suffix}")
    for ext, kw in [(".png", {"dpi": 150}), (".pdf", {})]:
        fig.savefig(stem + ext, bbox_inches="tight", **kw)
        print(f"saved: {stem + ext}")
    plt.close(fig)

# ── combined figure mode (only when --combine is specified) ───────────────────
if args.combine:
    selected = [b for b in backends if any(kw in b for kw in args.combine)]
    if not selected:
        parser.error(f"No backends matched keywords: {args.combine}")

    n_plots = len(selected)
    if args.layout:
        nrows, ncols = map(int, args.layout.lower().split("x"))
    else:
        ncols = math.ceil(math.sqrt(n_plots))
        nrows = math.ceil(n_plots / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows),
                             squeeze=False,
                             sharex=True if args.share_axes else "col",
                             sharey=True if args.share_axes else "row")
    axes_flat = [axes[r][c] for r in range(nrows) for c in range(ncols)]

    # determine global color palette from the backend with the most lines
    max_lines = max(len(build_line_specs(b)) for b in selected)
    colors = sns.color_palette("tab10", n_colors=max_lines)

    last_line_specs = None
    for ax, backend in zip(axes_flat, selected):
        last_line_specs = plot_one(ax, backend, colors)
        ax.get_legend().remove() if ax.get_legend() else None

    # hide unused axes
    for ax in axes_flat[len(selected):]:
        ax.set_visible(False)

    # place shared legend in the subplot with the most empty vertical space
    def _empty_score(ax):
        """Heuristic: how much relative vertical space is unused by data."""
        ylim = ax.get_ylim()
        ax_yrange = ylim[1] - ylim[0]
        if ax_yrange == 0:
            return 0
        yvals = [y for line in ax.get_lines() for y in line.get_ydata()]
        if not yvals:
            return 1
        data_yrange = max(yvals) - min(yvals)
        return 1 - data_yrange / ax_yrange

    best_ax = max(axes_flat[:len(selected)], key=_empty_score)
    handles, labels = axes_flat[0].get_legend_handles_labels()
    leg = best_ax.legend(handles, labels, loc="best", fontsize=LEGEND_FONTSIZE)
    leg.get_frame().set_alpha(1.0)
    leg.get_frame().set_facecolor("white")

    fig.tight_layout()
    kw_str = "_".join(args.combine)
    share_suffix = "_sharedAxes" if args.share_axes else ""
    grid_suffix = "_noGrid" if args.no_grid else ""
    stem = os.path.join(OUT_DIR, f"combined_{kw_str}_{nrows}x{ncols}{share_suffix}{grid_suffix}")
    for ext, kw in [(".png", {"dpi": 150}), (".pdf", {})]:
        fig.savefig(stem + ext, bbox_inches="tight", **kw)
        print(f"saved: {stem + ext}")
    plt.close(fig)

print(f"\nAll plots saved to: {OUT_DIR}")
