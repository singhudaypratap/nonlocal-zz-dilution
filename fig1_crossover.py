import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from core import telegate_gamma_optimal, cut_gamma_rzz
P2, PM = 0.005, 0.01
thetas = np.linspace(np.pi/128, np.pi/4, 40)
Fs = np.linspace(0.50, 0.99, 40)
R = np.array([[np.log10(telegate_gamma_optimal(t, F, P2, PM)**2 / cut_gamma_rzz(t)**2) for t in thetas] for F in Fs])
np.savez("results/fig1_grid.npz", thetas=thetas, Fs=Fs, log10_var_ratio=R, p2=P2, pm=PM)
fig, ax = plt.subplots(figsize=(6.2, 4.4))
lim = np.abs(R).max()
im = ax.pcolormesh(thetas/np.pi, Fs, R, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto")
cs = ax.contour(thetas/np.pi, Fs, R, levels=[0], colors="k", linewidths=1.5)
ax.clabel(cs, fmt={0: "break-even"}, fontsize=8)
ax.set_xlabel(r"RZZ angle $\theta/\pi$  (gate $e^{-i\theta Z\otimes Z}$)")
ax.set_ylabel(r"Bell-pair fidelity $F_{\rm EPR}$")
cb = fig.colorbar(im); cb.set_label(r"$\log_{10}(\gamma_{\rm tele}^2/\gamma_{\rm cut}^2)$  (blue: telegate cheaper)")
ax.set_title(f"Per-gate sampling cost, exact telegate channel\n(local 2q error {P2}, readout flip {PM})", fontsize=10)
fig.tight_layout(); fig.savefig("results/fig1_crossover.png", dpi=200)
