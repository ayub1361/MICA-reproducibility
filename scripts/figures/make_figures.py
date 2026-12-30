"""Figures 1-5 and S1 of the paper, drawn with one typographic system.
Figs. 3 and 4 use the user-disjoint Google Local groups; Figs. 1 and 5 the Yelp Philadelphia evaluation half.
Every figure is drawn at its printed size: one-panel figures 4.6 in wide, two-panel figures 6.2 in wide,
so the text inside all figures prints at the same size (8 pt labels, 7.5 pt ticks and legends)."""
import os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import PercentFormatter

NAVY = "#1b3a5c"; ORANGE = "#c0562a"; RED = "#b03a2e"; GREY = "#6b6b6b"; LGREY = "#d2d2d2"; INK = "#262626"; PALE = "#f4f6f8"
ONE, TWO = 4.6, 6.2
FS, FT = 8.0, 7.5

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial"],
    "mathtext.fontset": "custom", "mathtext.it": "Liberation Sans:italic", "mathtext.rm": "Liberation Sans",
    "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS + 0.5, "xtick.labelsize": FT, "ytick.labelsize": FT,
    "legend.fontsize": FT, "legend.frameon": False, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": "#444444", "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "lines.linewidth": 1.3, "lines.markersize": 4.5,
    "pdf.fonttype": 42, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})


DATA = Path(__file__).resolve().parents[2] / "results" / "figure_data"
OUT = Path(__file__).resolve().parent


def ygrid(ax):
    ax.yaxis.grid(False); ax.set_axisbelow(True)


def save(fig, name):
    for e in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{e}")
    plt.close(fig)


def fig1():
    df = pd.read_csv(DATA / "fig1_trajectory.csv"); alpha = float(df.alpha.iloc[0])
    fig, ax = plt.subplots(figsize=(ONE, 2.3)); 
    ax.plot(df.day, df.A_sigma, color=NAVY, marker="o", markerfacecolor="white", markeredgewidth=1.3, zorder=4,
            label=r"Robust attainability ceiling $A_\sigma(X_t)$")
    ax.plot(df.day, df.worst_member_coverage, color=GREY, linestyle="--", marker="s", markerfacecolor="white",
            markeredgewidth=1.1, zorder=3, label=r"Realized worst-member coverage $\mathrm{min}_{i}\, c_i(t)$")
    ax.axhline(alpha, color=RED, linestyle="--", linewidth=1.3, zorder=2)
    ax.text(df.day.min(), alpha - 0.035, r"contract level $\alpha$", color=RED, fontsize=FT, va="top", ha="left")
    day0 = int(df.loc[df.A_sigma < alpha - 1e-9, "day"].iloc[0]); y0 = float(df.loc[df.day == day0, "A_sigma"].iloc[0])
    ax.plot([day0], [y0], marker="X", markersize=8, color=RED, markeredgecolor="white", markeredgewidth=0.8, zorder=6)
    ax.annotate("irrecoverable\nfrom day 3", xy=(day0, y0), xytext=(day0 + 0.25, y0 - 0.22), fontsize=FT, color=RED,
                ha="left", va="top", arrowprops=dict(arrowstyle="-", color=RED, linewidth=0.8))
    ax.set_xlabel(r"Day of the horizon, $t$"); ax.set_ylabel("Coverage (share of own reference)")
    ax.set_xticks(df.day); ax.set_xlim(df.day.min() - 0.15, df.day.max() + 0.15); ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ygrid(ax)
    ax.legend(loc="lower right", borderaxespad=0.2)
    save(fig, "fig1")


def fig2():
    W, H = ONE, 2.55
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    K = "black"

    def box(x, y, w, h, txt):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc="white", ec=K, lw=0.8, zorder=2))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=FS, color=K, linespacing=1.2, zorder=3)

    def line(*pts):
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=K, lw=0.8, zorder=1, solid_joinstyle="miter")

    def arr(p, q):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=K, lw=0.8, shrinkA=0, shrinkB=0, zorder=1))

    def lab(x, y, t):
        ax.text(x, y, t, ha="center", va="bottom", fontsize=FT, color=K, linespacing=1.1)
    y1, h1, y2, h2, w2, ym = 1.80, 0.62, 0.05, 0.62, 1.40, 1.45
    box(0.05, y1, 1.15, h1, "Base ranking\n$r(q)$")
    box(1.55, y1, 1.50, h1, "Program (P):\nattainability test\nover remaining days")
    box(3.40, y1, 1.15, h1, "Abstain or\nOperationally-\nInfeasible")
    ym1 = y1 + h1 / 2
    arr((1.20, ym1), (1.55, ym1)); arr((3.05, ym1), (3.40, ym1))
    xs = [0.05, 1.60, 3.15]; cx = [x + w2 / 2 for x in xs]
    line((cx[1], y1), (cx[1], ym)); line((cx[0], ym), (cx[2], ym))
    for x in cx:
        line((x, ym), (x, 1.24)); arr((x, 0.92), (x, y2 + h2))
    lab(cx[0], 0.95, "top candidate\nkeeps contract"); lab(cx[1], 0.95, "another candidate\nkeeps contract"); lab(cx[2], 0.95, "no candidate\nkeeps contract")
    box(xs[0], y2, w2, h2, "Accept:\ncommit the\ntop candidate")
    box(xs[1], y2, w2, h2, "Override:\ncommit best-ranked\nfeasible alternative")
    box(xs[2], y2, w2, h2, "Fallback or\nInitially-Infeasible:\nannounce the state")
    fig.savefig(OUT / "fig2.png", bbox_inches=None); fig.savefig(OUT / "fig2.pdf", bbox_inches=None); plt.close(fig)


def fig3():
    raw = pd.read_csv(DATA / "fig3_day_of_loss.csv"); DAYS = [2, 3, 4]
    fig, ax = plt.subplots(figsize=(ONE, 2.3)); w = 0.36; x = np.arange(len(DAYS))
    for i, (city, color) in enumerate([("Philadelphia", NAVY), ("Tampa", ORANGE)]):
        sub = raw[raw.city == city]; counts = [int((sub.irrecoverable_day == d).sum()) for d in DAYS]; off = (i - 0.5) * w
        ax.bar(x + off, counts, width=w, color=color, label=f"{city} ({len(sub)} of 480)", zorder=3)
        for xi, c in zip(x + off, counts):
            ax.text(xi, c + 0.8, str(c), ha="center", va="bottom", fontsize=FT, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([f"Day {d}\n(after day-{d - 1} anchor)" for d in DAYS])
    ax.set_xlabel("First day that begins in an irrecoverable state")
    ax.set_ylabel("Irrecoverable trips"); ygrid(ax); ax.set_ylim(0, 66); ax.legend(loc="upper left")
    save(fig, "fig3")


def fig4():
    df = pd.read_csv(DATA / "fig4_policy_field.csv")
    FAM = {"control": ("s", ORANGE), "classical": ("D", GREY), "DRO": ("^", "#c99a2e"), "OSF": ("o", "#2f8f7a"), "reconstructed": ("v", "#8a5aab")}
    fig, axes = plt.subplots(1, 2, figsize=(TWO, 2.6), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, city in zip(axes, ["Philadelphia", "Tampa"]):
        sub = df[df.city == city]
        for fam, (mk, col) in FAM.items():
            f = sub[sub.family == fam]
            ax.scatter(f.intervention_rate, f.irrecoverability, marker=mk, s=20, facecolor="white", edgecolor=col, linewidth=1.0, label=fam if fam in ("DRO", "OSF") else fam.capitalize(), zorder=3)
        m = sub[sub.policy == "vista"].iloc[0]
        ax.scatter([m.intervention_rate], [m.irrecoverability], marker="*", s=110, color=NAVY, edgecolor="white", linewidth=0.5, zorder=5)
        ax.annotate("MICA", xy=(m.intervention_rate, 0), xytext=(m.intervention_rate, 0.045), fontsize=FT, color=NAVY, ha="center")
        c = sub[sub.policy == "horizon_maxmin"].iloc[0]
        ax.annotate("horizon control", xy=(c.intervention_rate, 0), xytext=(c.intervention_rate + 0.045, -0.018), fontsize=FT, color=ORANGE)
        b = sub[sub.policy == "utilitarian"].iloc[0]
        ax.axhline(b.irrecoverability, color=GREY, linewidth=0.6, linestyle=":", zorder=1)
        ax.text(0.99, b.irrecoverability + 0.012, "unfiltered base", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=FT - 0.5, color=GREY)
        ax.set_xlim(-0.02, 0.95); ax.set_ylim(-0.04, 0.95)
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
        ax.set_xlabel("Intervention rate"); ygrid(ax)
        ax.set_title("(a) Philadelphia" if city == "Philadelphia" else "(b) Tampa", loc="left", fontsize=FS, pad=4)
    axes[0].set_ylabel("Irrecoverability")
    h, l = axes[0].get_legend_handles_labels(); seen = dict(zip(l, h))
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.98), columnspacing=1.6, handletextpad=0.4)
    save(fig, "fig4")


def fig5():
    full = pd.read_csv(DATA / "fig5_cost_and_scope.csv"); df = full[full.k <= 20]; e = full[full.k > 20]
    v = df[df.policy == "MICA"].sort_values("k"); c = df[df.policy == "horizon control"].sort_values("k")
    ve = pd.concat([v, e[e.policy == "MICA"]]).sort_values("k"); ce = pd.concat([c, e[e.policy == "horizon control"]]).sort_values("k")
    be = full[full.policy == "unfiltered base"].sort_values("k")
    fig, (a, bx) = plt.subplots(1, 2, figsize=(TWO, 2.4), gridspec_kw=dict(wspace=0.32))
    a.plot(v.k, v.median_decision_ms, color=NAVY, marker="o", label="MICA")
    a.plot(c.k, c.median_decision_ms, color=RED, marker="s", label="Horizon control")
    a.set_yscale("log")
    for k, x, y in zip(v.k, v.median_decision_ms, c.median_decision_ms):
        a.annotate(f"{x / y:.2f}×", xy=(k, y), xytext=(5, -3), textcoords="offset points", fontsize=FT - 0.5, color="#4b5563", ha="left", va="top")
    a.set_xlabel("Graph degree $k$"); a.set_ylabel("Median decision time (ms)")
    a.set_xticks(sorted(df.k.unique())); a.set_ylim(a.get_ylim()[0] * 0.55, a.get_ylim()[1] * 1.6); a.set_xlim(3.5, 24.5)
    ygrid(a); a.set_title("(a)", loc="left", fontsize=FS, pad=4); a.legend(loc="upper left")
    bx.plot(be.k, be.irrecoverability, color="#8a94a0", marker="^", label="Unfiltered base")
    bx.plot(ce.k, ce.irrecoverability, color=RED, marker="s", label="Horizon control")
    bx.plot(ve.k, ve.irrecoverability, color=NAVY, marker="o", label="MICA")
    bx.set_xlabel("Graph degree $k$"); bx.set_ylabel("Irrecoverability")
    bx.set_xticks(sorted(ve.k.unique())); bx.set_ylim(-0.03, 0.30)
    ygrid(bx); bx.set_title("(b)", loc="left", fontsize=FS, pad=4); bx.legend(loc="upper right")
    save(fig, "fig5")


def figS1():
    df = pd.read_csv(DATA / "figS1_contract_level.csv")
    m = df[df.policy == "MICA"].sort_values("rho"); c = df[df.policy == "horizon max-min control"].sort_values("rho")
    fig, ax = plt.subplots(figsize=(ONE, 2.3))
    ax.plot(c.rho, c.intervention_rate, color=RED, marker="s", label="Horizon control")
    ax.plot(m.rho, m.intervention_rate, color=NAVY, marker="o", label="MICA")
    for r, a, b in zip(m.rho, m.intervention_rate, c.intervention_rate):
        ax.annotate(f"{b / a:.1f}×", xy=(r, a), xytext=(0, 6), textcoords="offset points", ha="center", va="bottom", fontsize=FT, color=INK)
    ax.set_xlabel(r"Contract level $\rho$"); ax.set_ylabel("Intervention rate")
    ax.set_xticks([0.7, 0.8, 0.9, 0.95]); ax.set_xticklabels(["0.70", "0.80", "0.90", "0.95"])
    ax.set_ylim(-0.01, 0.36); ax.set_xlim(0.68, 0.97); ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.62))
    save(fig, "figS1")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, figS1):
        f()
