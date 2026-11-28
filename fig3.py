import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = json.load(open("results/exp3_locc.json"))["rows"]
w = [r for r in d if r["model"]=="werner"]
th = sorted(set(r["theta_over_pi"] for r in w)); Fs = sorted(set(r["F"] for r in w))
G = {(r["theta_over_pi"], r["F"]): r for r in w}
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for k, (key, title) in enumerate([("gain", "Reduction vs best achievable baseline [%]\n(min of plain cut, purify-then-teleport)"),
                                   ("gap", r"Remaining gap to PPT bound $\gamma_{\rm LOCC}/\gamma_{\rm PPT}-1$ [%]")]):
    M = np.zeros((len(th), len(Fs)))
    for i, t in enumerate(th):
        for j, F in enumerate(Fs):
            r = G[(t, F)]
            M[i, j] = 100*(1 - r["gamma_locc"]/min(r["gamma_cut"], r["gamma_purify_teleport"])) if key=="gain" else 100*(r["gamma_locc"]/r["gamma_ppt"]-1)
    im = ax[k].imshow(M, origin="lower", aspect="auto", cmap="viridis")
    for i in range(len(th)):
        for j in range(len(Fs)):
            ax[k].text(j, i, f"{M[i,j]:.1f}", ha="center", va="center", fontsize=6, color="w")
    ax[k].set_xticks(range(len(Fs))); ax[k].set_xticklabels([f"{F:g}" for F in Fs], fontsize=7)
    ax[k].set_yticks(range(len(th))); ax[k].set_yticklabels([f"{t:.4g}" for t in th], fontsize=7)
    ax[k].set_xlabel("Bell-pair fidelity F (Werner)"); ax[k].set_ylabel(r"$\theta/\pi$"); ax[k].set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax[k])
fig.tight_layout(); fig.savefig("results/fig3_locc_protocol.png", dpi=200); fig.savefig("results/fig3_locc_protocol.pdf")
