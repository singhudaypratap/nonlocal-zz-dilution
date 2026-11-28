"""
Final analysis for Paper 1 (replaces the diamond-telegate comparisons of analyze_exp2.py, which used a
non-local, non-achievable mitigation as reference).

Inputs : exp2 PPT jsonl (lower bound), exp4 reduced json (achievable optimum, ideal local ops),
         exp5 noisy jsonl (achievable protocols with noisy local hardware; optional).
Outputs: final_report.txt, final_table_ideal.csv, final_table_noisy.csv,
         figA_gamma_vs_F.(png|pdf), figB_gain_heatmaps.(png|pdf)
Usage  : python analyze_final.py results/exp2_scs_clean.jsonl results/exp4_reduced.json [results/exp5_noisy.jsonl]
"""
import sys, json, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def closed_form(th, F):
    """Werner small-angle closed form gamma* = cos2θ + κ(F) sin2θ, valid iff tanθ <= (λ0/a0) tanφ*."""
    a0, a1, lam = (2*F+1)/3, 2*(1-F)/3, (4*F-1)/3
    phi = 0.5*np.arccos(a0/(1+a1))
    g = np.cos(2*th) + np.sin(2*th)*2*np.sqrt(6*(1-F))/(4*F-1)
    valid = np.tan(th) <= (lam/a0)*np.tan(phi) + 1e-12
    return g, phi, valid


def main():
    ppt_f, red_f = sys.argv[1], sys.argv[2]
    noisy_f = sys.argv[3] if len(sys.argv) > 3 else None
    rep = []
    ppt = {}
    for l in open(ppt_f):
        r = json.loads(l); ppt[(round(r["theta_over_pi"], 6), round(r["F"], 2), r["model"])] = r["gamma_ppt"]
    red = [r for f in red_f.split(",") for r in json.load(open(f))["rows"]]   # comma-separated list allowed
    # ---- ideal local hardware -------------------------------------------------------------
    rows = []
    for r in red:
        th = r["theta_over_pi"]*np.pi; F = r["F"]
        rr = dict(model=r["model"], theta_over_pi=r["theta_over_pi"], F=F, gamma_ppt=r["gamma_ppt"],
                  gamma_achievable=r["gamma_achievable"], gamma_cut=r["gamma_cut"],
                  gamma_purify_teleport=(2/F-1) if (r["model"] == "werner" and F > 0.5) else np.nan)
        if r["model"] == "werner" and 0.5 < F < 1:
            g, phi, ok = closed_form(th, F)
            rr.update(gamma_closed=g if ok else np.nan, phi_star_over_pi=phi/np.pi, closed_valid=bool(ok))
        rows.append(rr)
    # gates
    assert all(x["gamma_achievable"] >= x["gamma_ppt"] - 2e-5 for x in rows)
    assert all(x["gamma_achievable"] <= x["gamma_cut"] + 1e-9 for x in rows)
    cf = [x for x in rows if x.get("closed_valid")]
    dev = max(abs(x["gamma_closed"] - x["gamma_achievable"]) for x in cf) if cf else float("nan")
    rep.append(f"[ideal] rows={len(rows)}; gates PASS (PPT <= achievable <= cut)")
    useful = [x for x in cf if x["gamma_closed"] < x["gamma_cut"]]
    rel = [x["gamma_closed"]/x["gamma_achievable"]-1 for x in useful]
    rep.append(f"[ideal] closed form (single dilution telegate + Pauli corrections) valid at {len(cf)} Werner grid points; "
               f"beats plain cut at {len(useful)} of them")
    if rel:
        rep.append(f"[ideal]   where it beats the cut, closed form exceeds the full-family LP optimum by median "
                   f"{100*np.median(rel):.1f}%, max {100*max(rel):.1f}% (LP also mixes cut terms and separable-state telegates)")
    for m in sorted(set(x["model"] for x in rows)):
        sel = [x for x in rows if x["model"] == m and 0.5 < x["F"] < 1]
        gap = [x["gamma_achievable"]/x["gamma_ppt"]-1 for x in sel]
        rep.append(f"[ideal] {m:14s} gap achievable vs PPT: median {100*np.median(gap):.1f}%  max {100*max(gap):.1f}%")
    w = [x for x in rows if x["model"] == "werner" and 0.5 < x["F"] < 1]
    gain = [1 - x["gamma_achievable"]/min(x["gamma_cut"], x["gamma_purify_teleport"]) for x in w]
    best = max(w, key=lambda x: 1 - x["gamma_achievable"]/min(x["gamma_cut"], x["gamma_purify_teleport"]))
    rep.append(f"[ideal] werner gain vs best simple baseline (cut, purify-then-teleport 2/F-1): median {100*np.median(gain):.1f}% "
               f"max {100*max(gain):.1f}% at θ={best['theta_over_pi']:.4f}π F={best['F']:.2f}")
    with open("final_table_ideal.csv", "w", newline="") as f:
        keys = ["model", "theta_over_pi", "F", "gamma_ppt", "gamma_achievable", "gamma_cut", "gamma_purify_teleport",
                "gamma_closed", "phi_star_over_pi", "closed_valid"]
        wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader()
        for x in rows: wr.writerow({k: x.get(k, "") for k in keys})
    # ---- figure A: gamma vs F at four angles (Werner) ------------------------------------
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))
    for k, th_pi in enumerate([1/32, 1/16, 1/8, 1/4]):
        sel = sorted([x for x in rows if x["model"] == "werner" and abs(x["theta_over_pi"]-th_pi) < 1e-9], key=lambda x: x["F"])
        Fs = [x["F"] for x in sel]
        ax[k].axhline(sel[0]["gamma_cut"], ls=":", c="gray", label=r"plain cut $1+2|\sin 2\theta|$")
        ax[k].plot(Fs[1:], [x["gamma_purify_teleport"] for x in sel[1:]], "s--", c="tab:orange", ms=3, label="purify-then-teleport $2/F-1$")
        ax[k].plot(Fs, [x["gamma_achievable"] for x in sel], "o-", c="tab:green", ms=3, label="proposed (achievable)")
        ax[k].plot(Fs, [x["gamma_ppt"] for x in sel], "-", c="tab:blue", lw=1, label="PPT lower bound")
        cfx = [(x["F"], x["gamma_closed"]) for x in sel if x.get("closed_valid") and x["gamma_closed"] < x["gamma_cut"]]
        if cfx:
            ax[k].plot(*zip(*cfx), "x", c="k", ms=6, label="closed form")
        ax[k].set_ylim(0.95, min(3.2, max(sel[0]["gamma_cut"], 2.4) + 0.1))
        ax[k].set_title(rf"$\theta = {th_pi:.4g}\pi$"); ax[k].set_xlabel("Bell-pair fidelity $F$ (Werner)")
        ax[k].grid(alpha=.3)
    ax[0].set_ylabel(r"sampling overhead $\gamma$"); ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig("figA_gamma_vs_F.png", dpi=200); fig.savefig("figA_gamma_vs_F.pdf")
    # ---- noisy hardware -------------------------------------------------------------------
    if noisy_f:
        nz = [json.loads(l) for l in open(noisy_f)]
        assert all(r["gamma_proposed"] <= min(r["gamma_cut"], r["gamma_purify"]) + 1e-7 for r in nz)
        rep.append(f"[noisy] rows={len(nz)}; gate PASS (proposed <= both baselines)")
        levels = sorted(set(r["level"] for r in nz))
        with open("final_table_noisy.csv", "w", newline="") as f:
            keys = ["level", "p2", "pm", "model", "theta_over_pi", "F", "gamma_cut", "gamma_purify", "gamma_proposed"]
            wr = csv.DictWriter(f, fieldnames=keys); wr.writeheader()
            for r in nz: wr.writerow({k: r[k] for k in keys})
        fig, ax = plt.subplots(1, len(levels), figsize=(5.2*len(levels), 4.2), squeeze=False)
        for k, lev in enumerate(levels):
            sel = [r for r in nz if r["level"] == lev and r["model"] == "werner"]
            th = sorted(set(r["theta_over_pi"] for r in sel)); Fs = sorted(set(r["F"] for r in sel))
            G = {(r["theta_over_pi"], r["F"]): r for r in sel}
            M = np.full((len(th), len(Fs)), np.nan)
            for i, t in enumerate(th):
                for j, F in enumerate(Fs):
                    r = G.get((t, F))
                    if r: M[i, j] = 100*(1 - r["gamma_proposed"]/min(r["gamma_cut"], r["gamma_purify"]))
            im = ax[0, k].imshow(M, origin="lower", aspect="auto", cmap="viridis", vmin=0)
            for i in range(len(th)):
                for j in range(len(Fs)):
                    if not np.isnan(M[i, j]): ax[0, k].text(j, i, f"{M[i,j]:.1f}", ha="center", va="center", fontsize=6, color="w")
            ax[0, k].set_xticks(range(len(Fs))); ax[0, k].set_xticklabels([f"{F:g}" for F in Fs], fontsize=7)
            ax[0, k].set_yticks(range(len(th))); ax[0, k].set_yticklabels([f"{t:.4g}" for t in th], fontsize=7)
            p2, pm = sel[0]["p2"], sel[0]["pm"]
            ax[0, k].set_title(f"{lev}: p2={p2}, readout={pm}\nreduction vs best baseline [%]", fontsize=9)
            ax[0, k].set_xlabel("F (Werner)"); ax[0, k].set_ylabel(r"$\theta/\pi$")
            fig.colorbar(im, ax=ax[0, k])
            g = M[~np.isnan(M)]
            rep.append(f"[noisy] {lev:9s} werner reduction vs best baseline: median {np.median(g):.1f}%  max {g.max():.1f}%")
        fig.tight_layout(); fig.savefig("figB_gain_heatmaps.png", dpi=200); fig.savefig("figB_gain_heatmaps.pdf")
    open("final_report.txt", "w").write("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
