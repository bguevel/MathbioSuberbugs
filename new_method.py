import numpy as np
from scipy.integrate import solve_ivp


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


if __name__ == "__main__":
    params = {
        "c_max": 1.0,
        "rho": 0.1,
        "gamma": 0.5,
        "A_th1": 0.2,
        "A_th2": 0.5,
        "xi": 1.0,
        "xi2": 1.0,
        "kappa_B": 0.2,
        "d_b": 0.05,
    }

    y0 = np.array([0.1, 0.05, 0.8, 0.6, 0.0], dtype=float)
    t_span = (0.0, 50.0)
    t_eval = np.linspace(t_span[0], t_span[1], 1001)

    sol = solve_ivp(
        fun=rhs,
        t_span=t_span,
        y0=y0,
        method="RK45",
        t_eval=t_eval,
        args=(params,),
        rtol=1e-6,
        atol=1e-9,
    )

    if not sol.success:
        raise RuntimeError(f"Integration failed: {sol.message}")

    # sol.y has shape (5, len(t_eval)); transpose to (N, 5) to match row-per-time-step layout
    y_vals = sol.y.T
    print(f"Final state [c1, c2, n, a, b]: {y_vals[-1]}")