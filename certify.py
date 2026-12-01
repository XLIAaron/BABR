#!/usr/bin/env python
"""Certification of a frozen policy on D_cert.

Three certificate modes are computed from the same outcome counts and reported side by side: a
multinomial KL region and two Clopper-Pearson variants.
"""
import numpy as np
from scipy.stats import beta
from scipy.optimize import minimize

EPS = 1e-12


# --------------------------------------------------------------------------- #
# outcome counts
# --------------------------------------------------------------------------- #
def counts(sim):
    """Outcome counts of one simulation, the only summary any certificate mode reads:
      N0 = #defer, N1 = #commit_correct, N2 = #commit_wrong, n = N0+N1+N2, M = N1+N2, K = N2.
    A is the commit indicator and W the wrong-commit indicator, so risk is K/M and coverage M/n."""
    A = sim["A"].astype(bool); W = sim["W"].astype(bool)
    n = len(A); M = int(A.sum()); K = int(W.sum())
    N1 = int((A & ~W).sum()); N2 = K; N0 = n - M
    return dict(N0=N0, N1=N1, N2=N2, n=n, M=M, K=K)


# --------------------------------------------------------------------------- #
# Clopper-Pearson one-sided bounds
# --------------------------------------------------------------------------- #
def cp_upper(x, m, d):
    if m == 0:
        return 1.0
    return 1.0 if x == m else float(beta.ppf(1 - d, x + 1, m - x))


def cp_lower(x, m, d):
    if m == 0:
        return 0.0
    return 0.0 if x == 0 else float(beta.ppf(d, x, m - x + 1))


def cp_certificate(cnt, alpha, kappa, delta_r, delta_c):
    """CP risk-upper <= alpha AND coverage-lower >= kappa. M==0 -> fail."""
    M, K, n = cnt["M"], cnt["K"], cnt["n"]
    if M == 0:
        return dict(cert_pass=False, risk_upper=1.0, coverage_lower=0.0,
                    delta_r=delta_r, delta_c=delta_c)
    U = cp_upper(K, M, delta_r)         # risk: wrong commits K out of M
    L = cp_lower(M, n, delta_c)         # coverage: commits M out of n
    return dict(cert_pass=bool(U <= alpha and L >= kappa),
                risk_upper=U, coverage_lower=L, delta_r=delta_r, delta_c=delta_c)


def tune_delta_split(cnt_opt, alpha, kappa, delta):
    """Pick (delta_r, delta_c) on D_opt maximizing the bottleneck margin, i.e. the smaller of the
    risk slack alpha - U and the coverage slack L - kappa."""
    best, best_score = None, -np.inf
    for frac in np.arange(0.1, 0.95, 0.1):
        dr = round(frac * delta, 6); dc = round(delta - dr, 6)
        M, K, n = cnt_opt["M"], cnt_opt["K"], cnt_opt["n"]
        if M == 0:
            score = -np.inf
        else:
            score = min(alpha - cp_upper(K, M, dr), cp_lower(M, n, dc) - kappa)
        if score > best_score:
            best_score, best = score, (dr, dc)
    return best  # (delta_r, delta_c)


# --------------------------------------------------------------------------- #
# joint-KL multinomial certificate
# --------------------------------------------------------------------------- #
def _kl(that, th):
    s = 0.0
    for a, b in zip(that, th):
        if a > 0:
            s += a * np.log(a / max(b, EPS))
    return s


def kl_radius(n, delta):
    return (3 * np.log(n + 1) + np.log(1 / delta)) / n


def _worst_case_kl(that, r, alpha, kappa):
    """
    Over the KL ball {theta: D_KL(that||theta) <= r} return
      cov_worst  = min (theta1+theta2)
      risk_worst = max ((1-alpha)theta2 - alpha theta1)
    theta parameterized by x=(theta0,theta1); theta2=1-theta0-theta1.
    SLSQP multi-start with a dense-grid fallback; returns (cov_worst, risk_worst, ok).
    """
    def kl_con(x):
        th = [x[0], x[1], 1 - x[0] - x[1]]
        return r - _kl(that, th)

    def simplex_con(x):        # theta2 >= EPS
        return 1 - x[0] - x[1] - EPS

    cons = [{"type": "ineq", "fun": kl_con}, {"type": "ineq", "fun": simplex_con}]
    bnds = [(EPS, 1 - EPS), (EPS, 1 - EPS)]
    starts = [
        np.clip([that[0], that[1]], EPS, 1 - 2 * EPS),
        [1 / 3, 1 / 3],
        [max(EPS, 1 - kappa - 0.05), kappa / 2],   # near coverage boundary
        [that[0], max(EPS, that[1] - 0.1)],        # push mass toward theta2 (risk)
    ]

    def run(obj_sign_for_cov):
        # cov objective: minimize theta1+theta2 = 1-theta0  -> minimize (1-x0)
        # risk objective: maximize (1-a)th2 - a th1 -> minimize negative
        best = None
        for s0 in starts:
            if obj_sign_for_cov:
                f = lambda x: 1 - x[0]
            else:
                f = lambda x: -((1 - alpha) * (1 - x[0] - x[1]) - alpha * x[1])
            try:
                res = minimize(f, s0, method="SLSQP", bounds=bnds,
                               constraints=cons, options={"maxiter": 200, "ftol": 1e-9})
                if res.success:
                    val = f(res.x)
                    if best is None or val < best[0]:
                        best = (val, res.x)
            except Exception:
                pass
        return best

    cov_res = run(True)
    risk_res = run(False)
    ok = cov_res is not None and risk_res is not None
    if ok:
        cov_worst = 1 - cov_res[1][0]                                  # theta1+theta2 min
        rr = risk_res[1]
        risk_worst = (1 - alpha) * (1 - rr[0] - rr[1]) - alpha * rr[1]  # max linear risk viol
        return cov_worst, risk_worst, True

    # ---- dense-grid fallback ----
    g = np.linspace(EPS, 1 - EPS, 240)
    cov_min, risk_max = np.inf, -np.inf
    for t0 in g:
        t1 = g[g <= 1 - t0 - EPS]
        for a1 in t1:
            t2 = 1 - t0 - a1
            if t2 < EPS:
                continue
            if _kl(that, [t0, a1, t2]) <= r:
                cov_min = min(cov_min, a1 + t2)
                risk_max = max(risk_max, (1 - alpha) * t2 - alpha * a1)
    return cov_min, risk_max, False


def joint_kl_certificate(cnt, alpha, kappa, delta):
    n = cnt["n"]
    if n == 0:
        return dict(cert_pass=False, coverage_worst=0.0, risk_worst=1.0, optimizer_success=False)
    that = [cnt["N0"] / n, cnt["N1"] / n, cnt["N2"] / n]
    r = kl_radius(n, delta)
    cov_worst, risk_worst, ok = _worst_case_kl(that, r, alpha, kappa)
    return dict(cert_pass=bool(cov_worst >= kappa and risk_worst <= 0.0),
                coverage_worst=float(cov_worst), risk_worst=float(risk_worst),
                kl_radius=float(r), optimizer_success=bool(ok))


# --------------------------------------------------------------------------- #
# unified entry: run all three modes on a frozen policy
# --------------------------------------------------------------------------- #
def certify_all(sim_cert, sim_opt, alpha, kappa, h, delta, seed):
    """Run all three certificate modes on one frozen policy and return one row per mode:
      joint_kl        : method-of-types multinomial KL region over (defer, correct, wrong)
      cp_dopt_tuned   : Clopper-Pearson with (delta_r, delta_c) tuned on D_opt
      cp_equal_split  : Clopper-Pearson with delta_r = delta_c = delta/2
    Every mode spends the same total budget delta, so the three are directly comparable."""
    cnt = counts(sim_cert)
    cnt_opt = counts(sim_opt)
    base = dict(seed=seed, alpha=alpha, kappa=kappa, h=h,
                N0=cnt["N0"], N1=cnt["N1"], N2=cnt["N2"],
                n=cnt["n"], M=cnt["M"], K=cnt["K"])
    rows = []

    jk = joint_kl_certificate(cnt, alpha, kappa, delta)
    rows.append({**base, "cert_mode": "joint_kl", "cert_pass": jk["cert_pass"],
                 "risk_upper_or_joint_worst": round(jk["risk_worst"], 5),
                 "coverage_lower_or_joint_worst": round(jk["coverage_worst"], 5),
                 "delta_r": "", "delta_c": "",
                 "optimizer_success": jk["optimizer_success"],
                 "notes": f"kl_radius={jk['kl_radius']:.4f}"})

    dr, dc = tune_delta_split(cnt_opt, alpha, kappa, delta)
    cp = cp_certificate(cnt, alpha, kappa, dr, dc)
    rows.append({**base, "cert_mode": "cp_dopt_tuned", "cert_pass": cp["cert_pass"],
                 "risk_upper_or_joint_worst": round(cp["risk_upper"], 5),
                 "coverage_lower_or_joint_worst": round(cp["coverage_lower"], 5),
                 "delta_r": dr, "delta_c": dc, "optimizer_success": "",
                 "notes": "tuned_on_Dopt"})

    cpe = cp_certificate(cnt, alpha, kappa, delta / 2, delta / 2)
    rows.append({**base, "cert_mode": "cp_equal_split", "cert_pass": cpe["cert_pass"],
                 "risk_upper_or_joint_worst": round(cpe["risk_upper"], 5),
                 "coverage_lower_or_joint_worst": round(cpe["coverage_lower"], 5),
                 "delta_r": delta / 2, "delta_c": delta / 2, "optimizer_success": "",
                 "notes": "equal_split"})
    return rows
