"""5-state ODE model plus numerical answer key (plots).

State y = [c1, c2, n, a, b]  (sensitive, resistant, nutrient, antibiotic, byproduct)

Run:  python new_method.py            (all sections)
      python new_method.py dynamics bifurcation   (selected sections)
Sections: dynamics, phase, regimes, equilibria, bifurcation, sensitivity,
          identifiability, practical
Figures are written to ./figures_key/.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares


def rhs(t: float, y: np.ndarray, params: dict) -> np.ndarray:
    """Compute dy/dt for state y = [c1, c2, n, a, b]."""
    c1, c2, n, a, b = y

    c1_s = max(c1, 0.0)
    c2_s = max(c2, 0.0)
    n_s = max(n, 0.0)
    a_s = max(a, 0.0)
    b_s = max(b, 0.0)

    g = (n_s / (1.0 + n_s)) * (1.0 - (c1_s + c2_s) / params["c_max"])

    l1 = params["gamma"] * g if a_s >= params["A_th1"] else 0.0
    l2 = params["gamma"] * g if a_s >= params["A_th2"] else 0.0

    dc1_dt = (g - l1) * c1_s - params["rho"] * c1_s * c2_s
    dc2_dt = params["rho"] * c1_s * c2_s + (g - l2) * c2_s
    dn_dt = (params["xi"] * l1 - g) * c1_s + (params["xi2"] * l2 - g) * c2_s
    da_dt = -params["kappa_B"] * b_s * a_s
    db_dt = l1 * c1_s + l2 * c2_s - params["d_b"] * b_s

    return np.array([dc1_dt, dc2_dt, dn_dt, da_dt, db_dt], dtype=float)


OUT = Path(__file__).resolve().parent / "figures_key"
OUT.mkdir(exist_ok=True)

BASE = {"c_max": 1.0, "rho": 0.1, "gamma": 0.5, "A_th1": 0.2, "A_th2": 0.5,
        "xi": 1.0, "xi2": 1.0, "kappa_B": 0.2, "d_b": 0.05}
Y0 = np.array([0.1, 0.05, 0.8, 0.6, 0.0])
NAMES = ["c1 (sensitive)", "c2 (resistant)", "n (nutrient)", "a (antibiotic)", "b (byproduct)"]
T_END = 200.0


def simulate(p=BASE, y0=Y0, t_end=T_END, n_pts=2001, t_eval=None):
    if t_eval is None:
        t_eval = np.linspace(0, t_end, n_pts)
    return solve_ivp(rhs, (t_eval[0], t_eval[-1]), y0, t_eval=t_eval, args=(p,),
                     method="LSODA", rtol=1e-9, atol=1e-12, max_step=0.25)


def growth(y, p):
    c1, c2, n = max(y[0], 0), max(y[1], 0), max(y[2], 0)
    return n / (1 + n) * (1 - (c1 + c2) / p["c_max"])


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    print("saved", OUT / name)


def final_state(p, y0=Y0, t_end=T_END):
    return simulate(p, y0, t_end, n_pts=2).y[:, -1]


# ---------------------------------------------------------------- dynamics
def plot_dynamics():
    s = simulate()
    t, Y = s.t, s.y
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for i, a_ in enumerate(ax.flat[:5]):
        a_.plot(t, Y[i], lw=2)
        a_.set_title(NAMES[i]); a_.set_xlabel("t"); a_.grid(alpha=.3)
        if i == 3:
            a_.axhline(BASE["A_th1"], color="r", ls="--", label="A_th1")
            a_.axhline(BASE["A_th2"], color="m", ls="--", label="A_th2")
            a_.legend()
    ax[1, 2].plot(t, Y[0] + Y[1], label="c1+c2 (total)")
    ax[1, 2].plot(t, Y[1] / np.maximum(Y[0] + Y[1], 1e-12), label="resistant fraction")
    ax[1, 2].plot(t, Y[0] + Y[1] + Y[2], "k--", label="c1+c2+n (conserved if xi=xi2=1)")
    ax[1, 2].legend(); ax[1, 2].grid(alpha=.3); ax[1, 2].set_xlabel("t")
    save(fig, "01_time_series.png")

    # Multiple initial antibiotic doses and resistant seeds
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for a0 in [0.0, 0.1, 0.3, 0.6, 1.0, 2.0]:
        s = simulate(y0=np.array([0.1, 0.05, 0.8, a0, 0]))
        ax[0].plot(s.t, s.y[0], label=f"A0={a0}")
        ax[1].plot(s.t, s.y[1])
        ax[2].plot(s.t, s.y[3])
    for a_, ttl in zip(ax, ["c1 vs initial dose", "c2 vs initial dose", "a vs initial dose"]):
        a_.set_title(ttl); a_.set_xlabel("t"); a_.grid(alpha=.3)
    ax[0].legend()
    save(fig, "02_dose_response_time_series.png")


# ------------------------------------------------------------------- phase
def plot_phase():
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    rng = np.random.default_rng(0)
    for _ in range(25):
        c1 = rng.uniform(0.01, 0.5); c2 = rng.uniform(0.005, 0.5 - c1 + 0.01)
        y0 = np.array([c1, max(c2, 0.005), rng.uniform(.2, 2), rng.uniform(0, 1.2), 0])
        s = simulate(y0=y0, t_end=150, n_pts=800)
        ax[0].plot(s.y[0], s.y[1], lw=1); ax[0].plot(*s.y[:2, 0], "k.", ms=4)
        ax[1].plot(s.y[3], s.y[4], lw=1)
        ax[2].plot(s.y[2], s.y[0] + s.y[1], lw=1)
    ax[0].plot([0, 1], [1, 0], "k--", label="c1+c2=c_max"); ax[0].legend()
    ax[0].set(xlabel="c1", ylabel="c2", title="Sensitive vs resistant")
    ax[1].axvline(BASE["A_th1"], color="r", ls="--"); ax[1].axvline(BASE["A_th2"], color="m", ls="--")
    ax[1].set(xlabel="a", ylabel="b", title="Antibiotic vs byproduct (thresholds dashed)")
    ax[2].set(xlabel="n", ylabel="c1+c2", title="Nutrient vs total biomass")
    for a_ in ax:
        a_.grid(alpha=.3)
    save(fig, "03_phase_portraits.png")


# ----------------------------------------------------------------- regimes
def plot_regimes():
    """Per-capita growth of each strain as a function of (n, a) at c=0 and the
    switching structure (a vs A_th1, A_th2)."""
    n = np.linspace(0, 5, 300); a = np.linspace(0, 1, 300)
    N, A = np.meshgrid(n, a)
    g0 = N / (1 + N)
    r1 = g0 * (1 - BASE["gamma"] * (A >= BASE["A_th1"]))
    r2 = g0 * (1 - BASE["gamma"] * (A >= BASE["A_th2"]))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    for a_, z, ttl in zip(ax[:2], [r1, r2], ["Sensitive net growth (c->0)", "Resistant net growth (c->0)"]):
        im = a_.pcolormesh(N, A, z, shading="auto"); fig.colorbar(im, ax=a_)
        a_.set(xlabel="n", ylabel="a", title=ttl)
    ax[2].pcolormesh(N, A, (r2 - r1), shading="auto")
    ax[2].set(xlabel="n", ylabel="a", title="Resistant advantage r2 - r1 (pre-rho)")
    save(fig, "04_growth_regimes.png")

    s = simulate()
    fig, ax = plt.subplots(figsize=(9, 4))
    reg = (s.y[3] >= BASE["A_th1"]).astype(int) + (s.y[3] >= BASE["A_th2"]).astype(int)
    ax.step(s.t, reg, where="post"); ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["a<A1: no lysis", "A1<=a<A2: c1 lyses", "a>=A2: both lyse"])
    ax.set_xlabel("t"); ax.set_title("Active switching regime along baseline trajectory"); ax.grid(alpha=.3)
    save(fig, "05_regime_timeline.png")


# -------------------------------------------------------------- equilibria
def plot_equilibria():
    """Equilibria require c1*c2*rho=0 and g*c=0 -> (i) extinction line (0,0,n*,a*,0),
    (ii) full-capacity states with n=anything (c1+c2=c_max), where c1->0 if rho>0 and c2>0.
    Eigenvalues of the numeric Jacobian (smooth within each regime) are shown."""
    def jac(y, p, eps=1e-7):
        J = np.zeros((5, 5)); f0 = rhs(0, y, p)
        for j in range(5):
            yy = y.copy(); yy[j] += eps
            J[:, j] = (rhs(0, yy, p) - f0) / eps
        return J

    rows = []
    for a_star in np.linspace(0, 1, 11):
        for n_star in [0.5, 2.0]:
            y = np.array([0, 0, n_star, a_star, 0.0])
            rows.append(("extinction", a_star, n_star, np.linalg.eigvals(jac(y, BASE))))
    for n_star in [0.5, 2.0]:
        for a_star in [0.0, 0.3, 0.8]:
            rows.append(("resistant-fixed", a_star, n_star,
                         np.linalg.eigvals(jac(np.array([1e-9, BASE["c_max"] - 1e-9, n_star, a_star, 0]), BASE))))
            rows.append(("sensitive-fixed", a_star, n_star,
                         np.linalg.eigvals(jac(np.array([BASE["c_max"] - 1e-9, 1e-9, n_star, a_star, 0]), BASE))))
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = {"extinction": "tab:red", "resistant-fixed": "tab:green", "sensitive-fixed": "tab:blue"}
    for kind, a_s, n_s, ev in rows:
        ax.scatter(ev.real, ev.imag, c=colors[kind], s=25, alpha=.7,
                   label=kind if kind not in ax.get_legend_handles_labels()[1] else None)
    ax.axvline(0, color="k"); ax.set(xlabel="Re(lambda)", ylabel="Im(lambda)",
                                     title="Jacobian spectra at equilibria\n(zero eigenvalues => continuum of equilibria)")
    ax.legend(); ax.grid(alpha=.3)
    save(fig, "06_equilibria_eigenvalues.png")

    # Outcome map: which strain wins vs (c1(0), c2(0))
    grid = np.linspace(0.005, 0.5, 20)
    M = np.zeros((20, 20))
    for i, c2 in enumerate(grid):
        for j, c1 in enumerate(grid):
            f = final_state(BASE, np.array([c1, c2, 0.8, 0.6, 0]))
            M[i, j] = f[1] / max(f[0] + f[1], 1e-12)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    im = ax.pcolormesh(grid, grid, M, shading="auto", vmin=0, vmax=1); fig.colorbar(im, label="final resistant fraction")
    ax.set(xlabel="c1(0)", ylabel="c2(0)", title="Basin map: final resistant fraction")
    save(fig, "07_basin_map.png")


# -------------------------------------------------------------- bifurcation
def sweep(param, values, outputs=("c1", "c2", "total")):
    res = []
    for v in values:
        p = dict(BASE); p[param] = v
        f = final_state(p)
        res.append([f[0], f[1], f[0] + f[1], f[2], f[3], f[4]])
    return np.array(res)


def plot_bifurcation():
    specs = [("gamma", np.linspace(0, 1.0, 61)), ("rho", np.linspace(0, 1.0, 61)),
             ("kappa_B", np.linspace(0, 2.0, 61)), ("d_b", np.linspace(0.0, 1.0, 61)),
             ("A_th1", np.linspace(0, 1.0, 61)), ("A_th2", np.linspace(0, 1.5, 61)),
             ("xi", np.linspace(0, 2.0, 61)), ("c_max", np.linspace(0.2, 3.0, 61))]
    fig, axes = plt.subplots(2, 4, figsize=(20, 8))
    for ax, (p, v) in zip(axes.flat, specs):
        r = sweep(p, v)
        ax.plot(v, r[:, 0], label="c1*"); ax.plot(v, r[:, 1], label="c2*")
        ax.plot(v, r[:, 4], "--", label="a*"); ax.plot(v, r[:, 3], ":", label="n*")
        ax.axvline(BASE[p], color="gray", lw=.8)
        ax.set(xlabel=p, title=f"Terminal state (t={T_END:g}) vs {p}"); ax.grid(alpha=.3)
    axes[0, 0].legend()
    save(fig, "08_bifurcation_1d.png")

    # Initial-dose bifurcation (state parameter)
    a0s = np.linspace(0, 2.0, 81)
    r = np.array([final_state(BASE, np.array([0.1, 0.05, 0.8, a, 0])) for a in a0s])
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, nm in [(0, "c1*"), (1, "c2*"), (2, "n*"), (3, "a*"), (4, "b*")]:
        ax.plot(a0s, r[:, i], label=nm)
    ax.axvline(BASE["A_th1"], color="r", ls="--"); ax.axvline(BASE["A_th2"], color="m", ls="--")
    ax.set(xlabel="initial dose a(0)", title="Dose bifurcation (threshold-induced switching)"); ax.legend(); ax.grid(alpha=.3)
    save(fig, "09_bifurcation_dose.png")

    # 2-D maps
    def heat(px, vx, py, vy, name, fn, title):
        Z = np.zeros((len(vy), len(vx)))
        for i, y in enumerate(vy):
            for j, x in enumerate(vx):
                p = dict(BASE); p[px] = x; p[py] = y
                Z[i, j] = fn(final_state(p))
        fig, ax = plt.subplots(figsize=(7, 5.5))
        im = ax.pcolormesh(vx, vy, Z, shading="auto"); fig.colorbar(im)
        ax.set(xlabel=px, ylabel=py, title=title)
        save(fig, name)
    vx = np.linspace(0, 1, 25)
    heat("rho", vx, "gamma", vx, "10_map_rho_gamma_total.png", lambda f: f[0] + f[1], "Final total biomass")
    heat("rho", vx, "gamma", vx, "11_map_rho_gamma_resfrac.png",
         lambda f: f[1] / max(f[0] + f[1], 1e-12), "Final resistant fraction")
    heat("kappa_B", np.linspace(0, 2, 25), "d_b", np.linspace(0, 1, 25), "12_map_kappaB_db_a.png",
         lambda f: f[3], "Final antibiotic a*")


# -------------------------------------------------------------- sensitivity
PN = list(BASE)


def plot_sensitivity():
    t = np.linspace(0, 100, 401)
    S = np.zeros((len(PN), 5, len(t)))
    base = simulate(t_eval=t).y
    for k, nm in enumerate(PN):
        p = dict(BASE); h = 1e-4 * max(abs(BASE[nm]), 1e-2); p[nm] += h
        S[k] = (simulate(p, t_eval=t).y - base) / h * BASE[nm]  # scaled (elasticity-like)
    fig, ax = plt.subplots(1, 5, figsize=(22, 4.5))
    for i in range(5):
        for k, nm in enumerate(PN):
            ax[i].plot(t, S[k, i], label=nm)
        ax[i].set_title(f"dS: {NAMES[i]}"); ax[i].grid(alpha=.3)
    ax[0].legend(fontsize=7)
    save(fig, "13_local_sensitivities.png")
    return S


# ----------------------------------------------------- structural identif.
def _mul(p, q, K):
    return np.convolve(p, q)[:K + 1]


def _inv(p, K):
    q = np.zeros(K + 1, dtype=complex); q[0] = 1 / p[0]
    for k in range(1, K + 1):
        q[k] = -sum(p[j] * q[k - j] for j in range(1, k + 1)) / p[0]
    return q


def _taylor_outputs(z, s1, s2, K):
    """Taylor coefficients (orders 0..K) of all 5 states at t=0 for state/param vector z
    (smooth regime flags s1, s2); computed by Picard iteration on truncated power series."""
    x0, (cm, rho, gam, xi, xi2, kB, db) = z[:5], z[5:]
    X = [np.zeros(K + 1, dtype=complex) for _ in range(5)]
    for i in range(5):
        X[i][0] = x0[i]
    one = np.zeros(K + 1, dtype=complex); one[0] = 1
    for _ in range(K + 1):
        c1, c2, n, a, b = X
        g = _mul(_mul(n, _inv(one + n, K), K), one - (c1 + c2) / cm, K)
        l1, l2 = s1 * gam * g, s2 * gam * g
        f = [_mul(g - l1, c1, K) - rho * _mul(c1, c2, K),
             rho * _mul(c1, c2, K) + _mul(g - l2, c2, K),
             _mul(xi * l1 - g, c1, K) + _mul(xi2 * l2 - g, c2, K),
             -kB * _mul(b, a, K),
             _mul(l1, c1, K) + _mul(l2, c2, K) - db * b]
        for i in range(5):
            integ = np.zeros(K + 1, dtype=complex)
            integ[1:] = f[i][:K] / np.arange(1, K + 1)
            integ[0] = x0[i]
            X[i] = integ
    return np.array(X)  # (5, K+1); Taylor coefficients encode all Lie derivatives


def structural_identifiability(K=9, seed=0):
    """Generating-series rank test per smooth regime. Parameters are appended as constant
    states; the Jacobian of the output Taylor coefficients w.r.t. (x0, p) is obtained by
    complex-step differentiation. Param p_i is locally structurally identifiable iff the
    i-th param row of the null space of that Jacobian vanishes."""
    pn = ["c_max", "rho", "gamma", "xi", "xi2", "kappa_B", "d_b"]
    regimes = {"R0: a<A1 (no lysis)": (0, 0), "R1: A1<=a<A2 (c1 lyses)": (1, 0),
               "R2: a>=A2 (both lyse)": (1, 1)}
    out_sets = {
        "y=(c1,c2,a)": lambda X: np.array([X[0], X[1], X[3]]),
        "y=(c1+c2,a)": lambda X: np.array([X[0] + X[1], X[3]]),
        "y=(c1+c2,b)": lambda X: np.array([X[0] + X[1], X[4]]),
        "y=(c1,c2,n,a,b) full": lambda X: X,
    }
    rng = np.random.default_rng(seed)
    results = {}
    for rname, (s1, s2) in regimes.items():
        for oname, h in out_sets.items():
            pts, ranks, nulls = [], [], []
            for _ in range(3):
                z0 = np.concatenate([rng.uniform(.05, .4, 2), rng.uniform(.3, 2, 1), rng.uniform(.3, 1, 2),
                                     [rng.uniform(.8, 1.6), rng.uniform(.05, .3), rng.uniform(.2, .9),
                                      rng.uniform(.5, 1.5), rng.uniform(.5, 1.5), rng.uniform(.1, .5),
                                      rng.uniform(.03, .2)]])
                cols = []
                for j in range(len(z0)):
                    z = z0.astype(complex); z[j] += 1e-30j
                    cols.append((h(_taylor_outputs(z, s1, s2, K)).imag / 1e-30).ravel())
                M = np.array(cols).T
                M = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-300)
                _, sv, vt = np.linalg.svd(M)
                r = int((sv > 1e-9 * sv[0]).sum())
                ranks.append(r); nulls.append(vt[r:].T)
            r = min(ranks); Nsp = nulls[int(np.argmin(ranks))]
            ident = {pn[i]: bool(Nsp.size == 0 or np.linalg.norm(Nsp[5 + i]) < 1e-6) for i in range(7)}
            results[(rname, oname)] = (r, ident)
            print(f"[{rname} | {oname}] rank={r}/12 identifiable:", ident)
    return results


def plot_identifiability():
    res = structural_identifiability()
    pnames = ["c_max", "rho", "gamma", "xi", "xi2", "kappa_B", "d_b"]
    keys = list(res)
    M = np.array([[1.0 if res[k][1][p] else 0.0 for p in pnames] for k in keys])
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(keys) + 2))
    ax.imshow(M, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(pnames))); ax.set_xticklabels(pnames, rotation=45)
    ax.set_yticks(range(len(keys))); ax.set_yticklabels([f"{r.split(':')[0]} | {o}" for r, o in keys], fontsize=8)
    ax.set_title("Structural local identifiability (green = identifiable)\n"
                 "thresholds A_th1/A_th2 are switching points (identified from switch times, not rank test)")
    save(fig, "14_structural_identifiability.png")


# ------------------------------------------------- practical identifiability
def practical_identifiability(noise=0.02, seed=1):
    """Synthetic noisy data of (c1, c2, a, b); FIM eigen-spectrum and profile likelihood."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 60, 61)
    free = ["rho", "gamma", "xi", "kappa_B", "d_b"]
    obs_idx = [0, 1, 3, 4]
    truth = simulate(t_eval=t).y[obs_idx]
    data = truth + rng.normal(0, noise, truth.shape)

    def model(theta):
        p = dict(BASE); p.update(dict(zip(free, theta)))
        return simulate(p, t_eval=t).y[obs_idx]

    def resid(theta):
        return ((model(theta) - data) / noise).ravel()

    th0 = np.array([BASE[k] for k in free])
    # FIM
    J = np.zeros((truth.size, len(free)))
    for k in range(len(free)):
        h = 1e-4 * max(th0[k], 1e-2); th = th0.copy(); th[k] += h
        J[:, k] = ((model(th) - model(th0)) / h).ravel() / noise
    J *= th0  # log-parameter scaling
    ev = np.linalg.eigvalsh(J.T @ J)[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    ax[0].semilogy(range(1, len(ev) + 1), np.maximum(ev, 1e-16), "o-")
    ax[0].set(xlabel="eigenvalue index", ylabel="FIM eigenvalue (log-param)", title="FIM spectrum (small => sloppy/non-identifiable)")
    ax[0].grid(alpha=.3)

    fit = least_squares(resid, th0 * 1.2, bounds=(1e-6, 5))
    cost0 = 2 * fit.cost
    for k, nm in enumerate(free):
        grid = fit.x[k] * np.linspace(.4, 1.8, 15); prof = []
        for v in grid:
            idx = [i for i in range(len(free)) if i != k]
            def r2(q, v=v, idx=idx):
                th = fit.x.copy(); th[idx] = q; th[k] = v
                return resid(th)
            sol = least_squares(r2, fit.x[idx], bounds=(1e-6, 5))
            prof.append(2 * sol.cost - cost0)
        ax[1].plot(grid / th0[k], prof, label=nm)
    ax[1].axhline(3.84, color="k", ls="--", label="95% (chi2, 1 dof)")
    ax[1].set(xlabel="parameter / true value", ylabel="Δχ² (profile likelihood)", ylim=(0, 30),
              title="Profile likelihoods (flat = practically non-identifiable)")
    ax[1].legend(); ax[1].grid(alpha=.3)
    save(fig, "15_practical_identifiability.png")


SECTIONS = {"dynamics": plot_dynamics, "phase": plot_phase, "regimes": plot_regimes,
            "equilibria": plot_equilibria, "bifurcation": plot_bifurcation,
            "sensitivity": plot_sensitivity, "identifiability": plot_identifiability,
            "practical": practical_identifiability}

def run_demo():
    sol = simulate(t_end=50.0, n_pts=1001)
    print(f"Final state [c1, c2, n, a, b] at t=50: {sol.y[:, -1]}")


SECTIONS["demo"] = run_demo

if __name__ == "__main__":
    for name in (sys.argv[1:] or [s for s in SECTIONS if s != "demo"]):
        print("==", name)
        SECTIONS[name]()
