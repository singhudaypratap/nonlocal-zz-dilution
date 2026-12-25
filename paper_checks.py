"""Check the theorems and print every statistic quoted in the paper; redraw Figs. 2-4 as plain matplotlib.
Usage: python paper_checks.py results        (about two minutes on one core)"""
import json, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import reduced_lp as R

src = sys.argv[1]
G = np.linspace(-np.pi / 2, np.pi / 2, 1441)
kappa = lambda q, lam: 2 * np.sqrt(q) / lam
werner = lambda F: kappa(2 * (1 - F) / 3, (4 * F - 1) / 3)
bitflip = lambda th, F: np.sqrt(np.cos(2 * th) ** 2 + np.sin(2 * th) ** 2 / (2 * F - 1) ** 2)
mix = lambda th, w: R.gamma_reduced(th, w, [th])[0]
load = lambda f: pd.DataFrame(json.loads(l) for l in open(f"{src}/{f}"))

# --- Proposition 2, Theorems 3 and 4 on random Bell-diagonal pairs ---------------------------------------------
rng = np.random.default_rng(7)
for _ in range(300):
    e = rng.dirichlet([1, 1, 1]) * rng.uniform(.01, .45); w10, q = e[0], e[1] + e[2]; F = 1 - q - w10; lam = F - w10
    w = (F, q / 2, w10, q / 2); ps = np.arctan(np.sqrt(q)); th = rng.uniform(.02, 1) * np.arctan(lam * np.sqrt(q) / (1 - q))
    cost = lambda p: (lambda x: abs(x) + np.abs((R.U_vec(th) - x * R.T_vec(p, w))[:4]).sum())(np.sin(2 * th) / (lam * np.sin(2 * p)))
    g = np.cos(2 * th) + kappa(q, lam) * np.sin(2 * th)
    assert abs(cost(ps) - g) < 1e-12 and all(cost(p) >= g - 1e-10 for p in rng.uniform(-np.pi / 2, np.pi / 2, 50))
    if q / lam < .9:
        tc = .5 * np.arcsin(q / lam)
        assert abs(mix(.97 * tc, w) - 1 - 2 * np.sin(1.94 * tc)) < 1e-9 and mix(1.03 * tc, w) < 1 + 2 * np.sin(2.06 * tc) - 1e-6
    F = rng.uniform(.52, .999); th = rng.uniform(0, np.pi / 4); g = bitflip(th, F)
    T = R.T_vec(.5 * np.arctan2(np.sin(2 * th) / (2 * F - 1), np.cos(2 * th)), (F, 0, 1 - F, 0))
    assert np.abs((1 + g) / 2 * T - (g - 1) / 2 * R.act_P(T) - R.U_vec(th)).max() < 1e-10
    # Proposition 5: angles above the range of Theorem 3
    e = rng.dirichlet([1, 1, 1]) * rng.uniform(.005, .45); w10, q = e[0], e[1] + e[2]; F = 1 - q - w10; lam = F - w10; w = (F, q / 2, w10, q / 2)
    th = rng.uniform(np.arctan(lam * np.sqrt(q) / (1 - q)), min(np.arctan(lam / (1 - q)), np.pi / 4))
    g = 2 * np.cos(th) ** 2 / (1 - q) + 2 * (1 - q) * np.sin(th) ** 2 / lam ** 2 - 1
    assert abs(cost(np.arctan((1 - q) * np.tan(th) / lam)) - g) < 1e-10 and all(cost(p) >= g - 1e-10 for p in rng.uniform(-np.pi / 2, np.pi / 2, 50))
print("Proposition 2, Theorem 3, Theorem 4, Proposition 5: OK")
joint = lambda n, T: (2 * (1 + np.sin(2 * T / n)) ** n - 1) ** 2      # optimal joint cut, Schmitt et al., Quantum 9, 1634 (2025)
print("joint cut, total angle 1:", [round(joint(n, 1)) for n in (10, 50)], "limit", round((2 * np.exp(2) - 1) ** 2))
C = load("ppt_certificates.jsonl")
print(f"PPT certificates, {len(C)} points: largest primal-dual difference {(C.primal - C.dual).abs().max():.1e}")
V = pd.read_csv(f"{src}/grid_convergence.csv"); print(f"angle grid: 1441 versus 5761 angles differ by at most {(V.n1441 - V.n5761).max():.1e}")

# --- ideal operations and PPT bound ----------------------------------------------------------------------------
I = pd.read_csv(f"{src}/final_table_ideal.csv").drop(columns="gamma_ppt")
S = load("ppt_signed_440.jsonl")
for d in (I, S): d["t"] = d.theta_over_pi.round(6); d["F"] = d.F.round(2)
Q = I.merge(S[["model", "t", "F", "gamma_ppt"]], on=["model", "t", "F"])
W = Q[(Q.model == "werner") & (Q.F > .5) & (Q.F < 1)].copy()
W["mix"] = [mix(t * np.pi, R.werner_w(F)) for t, F in zip(W.t, W.F)]
red = 100 * (1 - W.gamma_achievable / W.mix); gap = 100 * (W.gamma_achievable / W.gamma_ppt - 1)
print(f"Werner, {len(W)} points: reduction median {red.median():.1f} % max {red.max():.1f} %; gap to PPT median {gap.median():.1f} % max {gap.max():.1f} %")
A = pd.read_csv(f"{src}/single_error_family.csv"); g = 100 * (A.fam_relabel / A.gamma_ppt - 1)
hit = (np.abs(bitflip(A.t * np.pi, A.F) - A.gamma_ppt) < 5e-6).sum()
print(f"single-error pairs: gap median {g.median():.1f} % max {g.max():.1f} %; bit-flip formula equals the PPT bound at {hit} of {len(A)} points")

# --- local noise -----------------------------------------------------------------------------------------------
key = ["level", "model", "theta_over_pi", "F"]
N = pd.read_csv(f"{src}/final_table_noisy.csv").drop(columns="gamma_proposed").merge(load("exp5_grid1441.jsonl")[key + ["gamma_proposed"]], on=key)
N = N[(N.model == "werner") & (N.F < .96)].copy()
N["red"] = 100 * (1 - N.gamma_proposed / np.minimum(N.gamma_cut, N.gamma_purify))
for l, s in N.groupby("level"):
    print(f"{l}: median {s.red.median():.1f}, small angles {s[s.theta_over_pi < .1].red.median():.1f}, large {s[s.theta_over_pi > .1].red.median():.1f}, max {s.red.max():.1f} %")

# --- figures --------------------------------------------------------------------------------------------------
n = np.unique(np.round(np.geomspace(5, 1000, 40)).astype(int)); th = 1 / n; F = .9
sl, bi = pd.read_csv(f"{src}/small_angle_exponents.csv"), pd.read_csv(f"{src}/bias_exponents_F0.90.csv")
fig, (a, b, c) = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained")
a.loglog(n, (1 + 2 * np.sin(2 * th)) ** (2 * n), ":", label="cutting")
a.loglog(n, np.array([mix(x, R.werner_w(F)) for x in th]) ** (2 * n), "--", label="mixture at target angle")
a.loglog(n[n < 60], (2 / F - 1) ** (2. * n[n < 60]), "-.", label="repair, teleport")
a.loglog(n, (np.cos(2 * th) + werner(F) * np.sin(2 * th)) ** (2 * n), label="dilution, Werner")
a.loglog(n, bitflip(th, F) ** (2 * n), label="dilution, bit flips"); a.set(ylim=(.7, 3e4), xlabel="n", ylabel="shot overhead"); a.legend(fontsize=7)
for x, d, k in ((b, sl, "F"), (c, bi, "eta")):
    for col in ("kappa", "fam", "ppt"): x.plot(d[k], d[col], label=col)
    x.set(xlabel=k, ylabel="exponent"); x.legend()
fig.savefig("fig2_check.pdf")
fig, ax = plt.subplots(1, 4, figsize=(10, 3), layout="constrained")
for x, t in zip(ax, (1 / 32, 1 / 16, 1 / 8, 1 / 4)):
    s = Q[(Q.model == "werner") & np.isclose(Q.t, t)].sort_values("F")
    for col in ("gamma_cut", "gamma_achievable", "gamma_ppt"): x.plot(s.F, s[col], label=col)
    v = W[np.isclose(W.t, t)]; x.plot(v.F, v.mix, "--", label="mixture"); x.set(xlabel="F", title=f"theta/pi={t:.4f}")
ax[0].legend(fontsize=6); fig.savefig("fig3_check.pdf")
fig, ax = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained")
for x, l in zip(ax, ("ideal", "ibm_like", "noisy_x2")):
    p = N[N.level == l].pivot(index="theta_over_pi", columns="F", values="red"); im = x.imshow(p.values, origin="lower", aspect="auto", vmin=0, vmax=17); x.set_title(l)
    x.set_xticks(range(p.shape[1]), p.columns, rotation=90); x.set_yticks(range(p.shape[0]), [f"{v:.4f}" for v in p.index])
fig.colorbar(im, ax=ax); fig.savefig("fig4_check.pdf")
