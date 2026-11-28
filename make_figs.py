"""Redraw Fig. 2 and Fig. 3 of the manuscript from the saved result tables (no recomputation)."""
import sys
from fractions import Fraction
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1]
ideal = pd.read_csv(f"{src}/final_table_ideal.csv")
noisy = pd.read_csv(f"{src}/final_table_noisy.csv")
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.linewidth": 0.6, "mathtext.fontset": "dejavuserif"})
frac = lambda t: (lambda f: (r"\pi" if f.numerator == 1 else rf"{f.numerator}\pi") + (f"/{f.denominator}" if f.denominator != 1 else ""))(Fraction(t).limit_denominator(64))

# ---- consistency checks against the numbers quoted in the manuscript ------------------------------------------
w = ideal[(ideal.model == "werner") & (ideal.F > 0.5) & (ideal.F < 1)]
gain = 1 - w.gamma_achievable / np.minimum(w.gamma_cut, w.gamma_purify_teleport)
print(f"Sec. VII: median {100*gain.median():.1f}%  max {100*gain.max():.1f}%")
for lev in ["ideal", "ibm_like", "noisy_x2"]:
    s = noisy[(noisy.level == lev) & (noisy.model == "werner")]
    g = 100 * (1 - s.gamma_proposed / np.minimum(s.gamma_cut, s.gamma_purify))
    print(f"Sec. VIII {lev}: n={len(s)} median {g.median():.1f}%  max {g.max():.1f}%")

# ---- Fig. 2 ------------------------------------------------------------------------------------------------------
C = {"ppt": "#0072B2", "prop": "#009E73", "pt": "#D55E00", "cut": "0.35", "cf": "black"}
fig, axs = plt.subplots(1, 4, figsize=(7.16, 2.15), sharex=True)
for ax, th in zip(axs, [1/32, 1/16, 1/8, 1/4]):
    s = ideal[(ideal.model == "werner") & np.isclose(ideal.theta_over_pi, th)].sort_values("F")
    ax.axhline(s.gamma_cut.iloc[0], color=C["cut"], ls=":", lw=1, label=r"cut $1+2|\sin2\theta|$")
    pt = s[s.F > 0.5]
    ax.plot(pt.F, pt.gamma_purify_teleport, color=C["pt"], ls="--", lw=1.1, label=r"purify-then-teleport $2/F-1$")
    ax.plot(s.F, s.gamma_achievable, color=C["prop"], lw=1.4, marker="o", ms=2.2, label="proposed (achievable)")
    ax.plot(s.F, s.gamma_ppt, color=C["ppt"], lw=1.0, label="PPT lower bound")
    cf = s[s.closed_valid == True]
    if len(cf):
        ax.plot(cf.F, cf.gamma_closed, ls="none", marker="x", ms=4, color=C["cf"], label="closed form (Prop. 1)")
    top = min(s.gamma_cut.iloc[0] * 1.08, 3.1) if th < 0.25 else 3.1
    ax.set_ylim(0.95, max(top, 1.5)); ax.set_xlim(0.48, 1.02)
    ax.set_title(rf"$\theta={frac(th)}$", fontsize=9); ax.set_xlabel(r"pair fidelity $F$")
    ax.grid(alpha=0.25, lw=0.4)
axs[0].set_ylabel(r"sampling overhead $\gamma$")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.07))
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig("fig2_gamma_vs_F.pdf", bbox_inches="tight"); fig.savefig("fig2_gamma_vs_F.png", dpi=250, bbox_inches="tight")

# ---- Fig. 3 ------------------------------------------------------------------------------------------------------
levels = [("ideal", "ideal local operations\n" + r"($p_2=0$, $p_m=0$)"), ("ibm_like", "IBM-like\n" + r"($p_2=0.003$, $p_m=0.015$)"), ("noisy_x2", "twice IBM-like\n" + r"($p_2=0.006$, $p_m=0.03$)")]
ths = sorted(noisy.theta_over_pi.unique()); Fs = sorted(noisy.F.unique())
grids = []
for lev, _ in levels:
    s = noisy[(noisy.level == lev) & (noisy.model == "werner")]
    G = np.zeros((len(ths), len(Fs)))
    for _, r in s.iterrows():
        G[ths.index(r.theta_over_pi), Fs.index(r.F)] = 100 * (1 - r.gamma_proposed / min(r.gamma_cut, r.gamma_purify))
    grids.append(np.clip(G, 0, None))
vmax = max(g.max() for g in grids)
fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.9), sharey=True)
for ax, G, (lev, title) in zip(axs, grids, levels):
    im = ax.imshow(G, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=vmax)
    for i in range(len(ths)):
        for j in range(len(Fs)):
            v = G[i, j]
            ax.text(j, i, f"{v:.1f}" if v >= 0.05 else "0", ha="center", va="center", fontsize=4.6,
                    color="white" if v < 0.55 * vmax else "black")
    ax.set_xticks(range(len(Fs))); ax.set_xticklabels([f"{f:g}" for f in Fs], fontsize=6, rotation=90)
    ax.set_title(title, fontsize=8); ax.set_xlabel(r"pair fidelity $F$ (Werner)")
axs[0].set_yticks(range(len(ths))); axs[0].set_yticklabels([rf"${frac(t)}$" for t in ths], fontsize=6.5)
axs[0].set_ylabel(r"rotation angle $\theta$")
cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.015); cb.set_label("reduction of $\\gamma$ [%]", fontsize=8); cb.ax.tick_params(labelsize=7)
fig.savefig("fig3_gain_heatmaps.pdf", bbox_inches="tight"); fig.savefig("fig3_gain_heatmaps.png", dpi=250, bbox_inches="tight")
print("written")
