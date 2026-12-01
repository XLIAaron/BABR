#!/usr/bin/env python
"""The rule engine: pure functions over cached candidate statistics that decide which candidates a
selection rule admits and which admitted candidate is chosen. No simulation, no DP, no D_cert.
"""
import sys
import numpy as np
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("BABR_ROOT", os.path.dirname(HERE))
DATA = os.environ.get("BABR_DATA", os.path.join(ROOT, "data"))

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from certify import cp_upper, cp_lower, tune_delta_split      # noqa: E402

DELTA = 0.10

TOL = 1e-9

# Every selection rule reads the SAME candidate set. A candidate's D_opt statistics (M, K, n, cost)
# are properties of the POLICY, not of the rule looking at them, so each candidate is trained and
# simulated once, (M, K, n, cost) is cached, and every rule is pure arithmetic on that cache.
#
# (delta_r, delta_c) depend on kappa but are a pure function of the D_opt counts, so they are
# recomputed per (kappa, candidate) from the cache. The cache itself is kappa-free and rule-free.
#
# DEFINITIONS (all on D_opt):
#     r_hat = K/M          (empirical selective risk)   q_hat = M/n     (empirical coverage)
#     U_opt = cp_upper(K, M; delta_r)                   L_opt = cp_lower(M, n; delta_c)
#     w_r   = U_opt - r_hat  >= 0  (risk CP width)      w_c   = q_hat - L_opt >= 0 (coverage width)

# ----------------------------------------------------------------------------- candidate statistics
def opt_stats(M, K, n, alpha, kappa, delta=DELTA):
    """All D_opt quantities a rule can see. M == 0 means the policy commits nowhere, the selective
    risk K/M is undefined and the candidate is inadmissible, so None is returned."""
    if M <= 0:
        return None
    dr, dc = tune_delta_split({"M": int(M), "K": int(K), "n": int(n)}, alpha, kappa, delta)
    r_hat = K / M
    q_hat = M / n
    U = cp_upper(int(K), int(M), dr)
    L = cp_lower(int(M), int(n), dc)
    w_r = U - r_hat
    w_c = q_hat - L
    # invariants: the point estimates are probabilities and the CP bounds bracket them on the correct
    # side, so both widths are non-negative.
    assert 0.0 - TOL <= r_hat <= 1.0 + TOL, f"r_hat={r_hat} out of [0,1]  (M={M} K={K})"
    assert 0.0 - TOL <= q_hat <= 1.0 + TOL, f"q_hat={q_hat} out of [0,1]  (M={M} n={n})"
    assert U >= r_hat - TOL, f"CP UPPER below the point estimate: U={U} < r_hat={r_hat}"
    assert L <= q_hat + TOL, f"CP LOWER above the point estimate: L={L} > q_hat={q_hat}"
    assert w_r >= -TOL, f"w_r={w_r} < 0"
    assert w_c >= -TOL, f"w_c={w_c} < 0"
    return dict(delta_r=dr, delta_c=dc, r_hat=r_hat, q_hat=q_hat,
                U=U, L=L, w_r=max(w_r, 0.0), w_c=max(w_c, 0.0))

# ----------------------------------------------------------------------------- the rules
def parse(rule):
    """rule string -> (family, params).  Fails loudly on anything unknown."""
    p = rule.split(":")
    f = p[0]
    if f == "empirical":
        return ("empirical", ())
    if f == "eps":
        return ("eps", (float(p[1]),))
    if f == "epsrel":
        return ("epsrel", (float(p[1]),))
    if f == "widthrisk":
        return ("widthrisk", (float(p[1]),))
    if f == "widthboth":
        return ("widthboth", (float(p[1]), float(p[2])))
    if f == "widthcap":
        return ("widthcap", (float(p[1]), float(p[2])))
    if f == "tau":
        return ("tau", (float(p[1]),))
    if f == "epstau":                       # "epstau:0.02:0.10" = eps:0.02 admission, tau:0.10 choice
        return ("epstau", (float(p[1]), float(p[2])))
    raise ValueError(f"unknown rule: {rule!r}")

# fixed empirical margins used by the `empirical` reference rule, which buffers the point estimates
# instead of the confidence bounds
GAMMA_R, GAMMA_C = 0.02, 0.03

# THE FOUR FAMILIES. Each is a different answer to the question of what the admission buffer should
# scale with:
#
#   eps:X            U_opt <= alpha - X                buffer is an absolute constant, so it scales
#                                                      with neither the target nor the uncertainty
#   epsrel:rho       U_opt <= alpha*(1 - rho)          buffer = rho*alpha, scales with the TARGET
#   widthrisk:lam    U_opt + lam*w_r <= alpha          buffer = lam*w_r, scales with the UNCERTAINTY
#   widthboth:lr:lc  widthrisk plus a coverage buffer, L_opt - lc*w_c >= kappa
#   widthcap:lam:rho U_opt + min(lam*w_r, rho*alpha) <= alpha, the width buffer under a cap that is
#                    relative to alpha
#
# ALGEBRA. U_opt = r_hat + w_r, so
#     widthrisk:lam  <=>  r_hat + (1+lam)*w_r <= alpha  <=>  (alpha - r_hat)/w_r >= 1 + lam
# widthrisk is therefore a STUDENTIZED MARGIN: the D_opt risk must sit at least (1+lam) of its own
# confidence widths below alpha. The winner's curse from selecting the minimum-cost candidate over N
# candidates has magnitude O(w_r * sqrt(2 log N)), i.e. it scales with the CP width and not with
# alpha.

def admits(rule, st, alpha, kappa):
    """Does this rule ADMIT this candidate? `st` is opt_stats(...). Never sees D_cert."""
    fam, prm = parse(rule)
    if fam == "empirical":                                   # fixed-margin reference rule
        return st["r_hat"] <= alpha - GAMMA_R and st["q_hat"] >= kappa + GAMMA_C
    if fam in ("eps", "tau", "epstau"):
        e = prm[0] if fam == "eps" else (prm[0] if fam == "epstau" else 0.0)
        return st["U"] <= alpha - e and st["L"] >= kappa
    if fam == "epsrel":                                      # buffer = rho * alpha
        return st["U"] <= alpha * (1.0 - prm[0]) and st["L"] >= kappa
    if fam == "widthrisk":                                   # buffer = lam * w_r   (studentized)
        return st["U"] + prm[0] * st["w_r"] <= alpha and st["L"] >= kappa
    if fam == "widthboth":                                   # + a symmetric coverage buffer
        lr, lc = prm
        return (st["U"] + lr * st["w_r"] <= alpha) and (st["L"] - lc * st["w_c"] >= kappa)
    if fam == "widthcap":                                    # min(width buffer, alpha-relative cap)
        lam, rho = prm
        return st["U"] + min(lam * st["w_r"], rho * alpha) <= alpha and st["L"] >= kappa
    raise ValueError(rule)

def stats_for_all(cands, alpha, kappa):
    """
    opt_stats depends ONLY on (candidate, alpha, kappa) and not on the rule, so it is computed once
    per (candidate, kappa) and every rule reads the same values.
    Returns {i: st} for candidates with M > 0; candidates with M == 0 are simply absent.
    """
    return {i: st for i, c in enumerate(cands)
            if (st := opt_stats(c["opt_M"], c["opt_K"], c["opt_n"], alpha, kappa)) is not None}

def select(rule, cands, alpha, kappa, sts=None):
    """
    cands: list of dicts with keys  mu, nu, opt_M, opt_K, opt_n, opt_cost.
    sts:   the PRE-COMPUTED {i: opt_stats} for this (alpha, kappa) -- see stats_for_all().
           (Passing it in is a pure speed optimization; results are bit-identical either way.)
    Returns (index or None, fail_reason, the chosen candidate's stats).

    SELECTION IS ALWAYS: minimum D_opt empirical cost among the admitted
    (except `tau`/`epstau`, which spend <=X extra cost to take the largest D_opt CP slack).
    D_CERT IS NEVER READ HERE. Selection sees D_opt statistics only.
    """
    if sts is None:
        sts = stats_for_all(cands, alpha, kappa)
    fam, prm = parse(rule)
    ok = [i for i, st in sts.items() if admits(rule, st, alpha, kappa)]
    if not ok:
        return None, "no_candidate", None
    if fam in ("tau", "epstau"):
        t = prm[0] if fam == "tau" else prm[1]
        cmin = min(cands[i]["opt_cost"] for i in ok)
        near = [i for i in ok if cands[i]["opt_cost"] <= cmin * (1.0 + t)]
        best = max(near, key=lambda i: (alpha - sts[i]["U"], -cands[i]["opt_cost"]))
    else:
        best = min(ok, key=lambda i: cands[i]["opt_cost"])
    return best, "", sts[best]

# ----------------------------------------------------------------------------- the rule list
REFERENCE = ["empirical", "eps:0.0", "eps:0.01", "eps:0.02", "tau:0.20", "epstau:0.02:0.10"]
FAM_A = [f"epsrel:{r}" for r in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)]

# THE lambda RANGE. The winner's curse from selecting the minimum over N candidates has magnitude
#    ~ w_r * sqrt(2 ln N). With N = 135 candidates, sqrt(2 * ln 135) = sqrt(2 * 4.905) = 3.13, so the
#    motivated lambda is around 2 to 3.
#    The alpha-relative family lands in the same place from the other direction: epsrel:0.2 has
#    buffer 0.2*alpha, which at alpha = 0.10 is 0.020 against a measured w_r of 0.0086, i.e. it is
#    implicitly widthrisk with lambda about 2.3.
FAM_B = [f"widthrisk:{l}" for l in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.13, 4.0)]

FAM_C = ([f"widthboth:{l}:{l}" for l in (0.25, 0.5, 0.75, 1.0, 2.0, 3.0)] +
         [f"widthboth:{lr}:{lc}" for lr in (1.0, 2.0, 3.0) for lc in (0.0, 0.5, 1.0)])
# widthcap = the fusion: min(lambda*w_r, rho*alpha).
FAM_D = [f"widthcap:{l}:{r}" for l in (1.0, 2.0, 3.0) for r in (0.1, 0.15, 0.2, 0.3)]
ALL_RULES = REFERENCE + FAM_A + sorted(set(FAM_B)) + sorted(set(FAM_C)) + FAM_D

if __name__ == "__main__":
    print(f"{len(ALL_RULES)} rules:")
    for r in ALL_RULES:
        parse(r)
        print(f"   {r}")
    # at a zero buffer every family must reduce to eps:0.0, which is the plain CP admission rule
    st = opt_stats(M=1000, K=30, n=3000, alpha=0.10, kappa=0.5)
    for a in (0.05, 0.10, 0.20):
        for k in (0.3, 0.5, 0.7):
            s = opt_stats(1000, 30, 3000, a, k)
            base = admits("eps:0.0", s, a, k)
            assert admits("epsrel:0.0", s, a, k) == base, "epsrel:0.0 != eps:0.0"
            assert admits("widthrisk:0.0", s, a, k) == base, "widthrisk:0.0 != eps:0.0"
            assert admits("widthboth:0.0:0.0", s, a, k) == base, "widthboth:0.0:0.0 != eps:0.0"
    print("\nALGEBRAIC EQUIVALENCE: PASS  (epsrel:0.0 == widthrisk:0.0 == widthboth:0.0:0.0 == eps:0.0)")
    print(f"\nsample stats (M=1000 K=30 n=3000 a=.10 k=.5): "
          f"r_hat={st['r_hat']:.4f} U={st['U']:.4f} w_r={st['w_r']:.4f} | "
          f"q_hat={st['q_hat']:.4f} L={st['L']:.4f} w_c={st['w_c']:.4f}")
    print(f"  studentized margin (alpha - r_hat)/w_r = {(0.10 - st['r_hat'])/st['w_r']:.2f}")
