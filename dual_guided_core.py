"""Dual-guided search core: the boundary scan over the dual variables and the BABR two-phase
procedure, as pure algorithms. All dataset and topology specifics are injected through a backend
namespace, so the same code runs on either dataset and on the fixed chain or the skip-connected DAG.
"""
import math
import numpy as np


# ------------------------------------------------------------------ the boundary scan
def mu_on_boundary(ev, nb, al, mb_hint, EXPAND, BISECT):
    """Smallest mu_bar whose risk_side <= alpha, by bisection on the UP-SET {mu: risk_side<=a}.
    mb_hint only seeds the bracket; expansion is two-sided.  Returns (result_dict_or_None, flag in
    {ok, floor, never, none})."""
    r = ev(mb_hint, nb)
    if r is None:
        return None, "none"
    if r["risk"] <= al:                                   # safe at the hint -> walk DOWN to the boundary
        hi = mb_hint; lo = mb_hint; found = False
        for _ in range(EXPAND):
            lo /= 2.0
            rr = ev(lo, nb)
            if rr is None:
                break
            if rr["risk"] > al:
                found = True; break
            hi = lo
        if not found:
            return ev(hi, nb), "floor"                    # safe even at the floor: mu ladder BINDS
    else:                                                 # unsafe -> walk UP until safe
        lo = mb_hint; hi = None
        for _ in range(EXPAND):
            cand = lo * 2.0
            rr = ev(cand, nb)
            if rr is None:
                break
            if rr["risk"] <= al:
                hi = cand; break
            lo = cand
        if hi is None:
            return None, "never"                          # never safe at this nu
    for _ in range(BISECT):
        mid = math.sqrt(lo * hi)
        rr = ev(mid, nb)
        if rr is None:
            break
        if rr["risk"] <= al:
            hi = mid
        else:
            lo = mid
    return ev(hi, nb), "ok"


# ------------------------------------------------------------------ shared ev/finish builders
# TIE-BREAK IN THE BACKEND. `simulate` uses a plain argmin over the action columns, ordered
# commit > cheap escalation > pricey escalation > defer, first wins.
# ==================================================================================================
# BABR -- Boundary-Adaptive Bellman Routing.  The two-phase procedure.
# ==================================================================================================
#   PHASE 1 (generate).  The boundary search runs on a HELD-OUT PART OF D_fit, out of fold, so the
#          risk predictor is never scored on its own training rows.  The visited dual set Lambda_BA
#          is FROZEN here, before D_opt is read at all.
#   PHASE 2 (select).   Only then is the frozen class evaluated on D_opt, for the exact min-cost
#          admissible selection.
#
# Conditional on D_fit, Pi_BA is a fixed finite class of size N = |dedup(Lambda_BA)|.
#
# Downstream: widthcap admission on D_opt, one-shot Clopper-Pearson on D_cert, and D_test held for
# reporting only.
def babr_generate(backend, d_gen_tr, d_gen_va, TOPO, al, H, KA, S, LAM, RHO, RULE, cfg):
    """PHASE 1 -- boundary-adaptive generation on D_fit, OUT-OF-FOLD.
    d_gen_tr: rows used to TRAIN p/g and the generation policies.
    d_gen_va: rows HELD OUT from that training, on which the boundary is evaluated (so the risk
              predictor is scored out-of-sample).
    Returns (lambda_ba: sorted list of (mb, nb) dual points visited, n_gen_trains)."""
    risk = backend.fit_risk_predictors(d_gen_tr, TOPO)
    P_tr = backend.precompute_p(risk, d_gen_tr)
    P_va = backend.precompute_p(risk, d_gen_va)
    memo = {}; n = [0]

    def ev(mb, nb):
        k = (round(mb, 6), round(nb, 6))
        if k in memo:
            return memo[k]
        n[0] += 1
        pol = backend.train_dp(d_gen_tr, TOPO, P_tr, round(S * mb / al, 6), round(S * nb, 6), al, H)
        s = backend.simulate(d_gen_va, pol, P_va)            # OUT-OF-SAMPLE evaluation
        c = backend.counts(s)
        st = backend.opt_stats(c["M"], c["K"], c["n"], al, KA)
        r = None if st is None else dict(
            mb=mb, nb=nb, risk=st["U"] + min(LAM * st["w_r"], RHO * al), cov=st["L"],
            cost=float(s["total_cost"].mean()), admit=bool(backend.admits(RULE, st, al, KA)))
        memo[k] = r
        return r

    hint = cfg["MU_START"]
    # The nu ladder comes from the runner as cfg["NUS"] and its endpoints are absolute values of
    # nu_bar. nu_bar is scale-free, so one ladder transports across cost ledgers.
    for nb in cfg["NUS"]:
        r, _ = mu_on_boundary(ev, nb, al, hint, cfg["EXPAND"], cfg["BISECT"])
        if r is not None:
            hint = r["mb"]
    # Downward enrichment near the cheapest admitting visited point, evaluated on d_gen_va.
    adm = [r for r in memo.values() if r is not None and r["admit"]]
    if adm:
        best = min(adm, key=lambda r: r["cost"])
        for m in cfg["GUARD_MULTS"]:
            ev(best["mb"] * m, best["nb"])
    lambda_ba = sorted(memo.keys())                          # ALL probed (mb,nb) -- the frozen class
    return lambda_ba, n[0]


def babr_select(backend, lambda_ba, d, P, TOPO, al, H, KA, S, RULE, DELTA):
    """PHASE 2 -- the FROZEN class is evaluated on D_opt with FULL-D_fit policies; exact widthcap
    min-cost selection; one-shot CP on D_cert; D_test report.  P = precompute_p on FULL d['fit'].
    Policies are deduped by the hash of their D_opt action vector, so two dual points that induce the
    same policy count once."""
    import hashlib
    cands = {}
    for (mb, nb) in lambda_ba:
        pol = backend.train_dp(d["fit"], TOPO, P["fit"], round(S * mb / al, 6), round(S * nb, 6), al, H)
        s = backend.simulate(d["opt"], pol, P["opt"])
        ph = hashlib.md5("|".join(s["path"]).encode()).hexdigest()[:16]      # dedup key
        if ph in cands:
            continue
        c = backend.counts(s)
        st = backend.opt_stats(c["M"], c["K"], c["n"], al, KA)
        cands[ph] = dict(mb=mb, nb=nb, pol=pol, c=c, cost=float(s["total_cost"].mean()),
                         admit=(st is not None and bool(backend.admits(RULE, st, al, KA))), st=st)
    n_distinct = len(cands)
    adm = [c for c in cands.values() if c["admit"]]
    base = dict(n_frozen=len(lambda_ba), n_distinct=n_distinct, n_admitted=len(adm))
    if not adm:
        return dict(base, selected=0, no_candidate=1, cert_pass=False)
    best = min(adm, key=lambda c: c["cost"])
    cc = backend.counts(backend.simulate(d["cert"], best["pol"], P["cert"]))
    dr, dc = backend.tune_delta_split(best["c"], al, KA, DELTA)
    cp = backend.cp_certificate(cc, al, KA, dr, dc)
    stt = backend.simulate(d["test"], best["pol"], P["test"])
    st = best["st"]
    return dict(base, selected=1, no_candidate=0,
                opt_cost=best["cost"], mb_sel=round(best["mb"], 4), nb_sel=round(best["nb"], 5),
                opt_M=best["c"]["M"], opt_K=best["c"]["K"], opt_n=best["c"]["n"],
                opt_U=st["U"], opt_L=st["L"], delta_r=dr, delta_c=dc,
                cert_M=cc["M"], cert_K=cc["K"], cert_n=cc["n"],
                cert_U=round(cp["risk_upper"], 5), cert_L=round(cp["coverage_lower"], 5),
                cert_pass=bool(cp["cert_pass"]),
                test_cost=float(stt["total_cost"].mean()),
                test_cov=float(stt["A"].mean()),
                test_risk=float(stt["W"].sum() / max(stt["A"].sum(), 1)))


def make_ev_finish(backend, d, P, TOPO, al, H, KA, S, LAM, RHO, RULE, DELTA):
    """Build the two closures the core needs, from an injected `backend` namespace providing
    train_dp, simulate, counts, opt_stats, admits, cp_certificate, tune_delta_split.

    ev(mb, nb)   -> None when opt_stats returns None, i.e. the policy commits nowhere, OR a dict with
                    keys mb, nb, risk (= U + min(LAM*w_r, RHO*alpha)), cov (= L), cost (D_opt mean
                    cost), admit (bool), c (counts dict), pol (the trained policy).
    finish(best) -> (cert_pass: bool, test_cost: float), one-shot CP on D_cert plus the D_test cost.
    """
    memo = {}; ntrain = [0]

    def ev(mb, nb):
        k = (round(mb, 6), round(nb, 6))
        if k in memo:
            return memo[k]
        ntrain[0] += 1
        pol = backend.train_dp(d["fit"], TOPO, P["fit"], round(S * mb / al, 6), round(S * nb, 6), al, H)
        s = backend.simulate(d["opt"], pol, P["opt"]); c = backend.counts(s)
        st = backend.opt_stats(c["M"], c["K"], c["n"], al, KA)
        r = None if st is None else dict(
            mb=mb, nb=nb, risk=st["U"] + min(LAM * st["w_r"], RHO * al), cov=st["L"],
            cost=float(s["total_cost"].mean()), admit=bool(backend.admits(RULE, st, al, KA)),
            c=c, pol=pol)
        memo[k] = r
        return r

    def finish(best):
        cc = backend.counts(backend.simulate(d["cert"], best["pol"], P["cert"]))
        dr, dc = backend.tune_delta_split(best["c"], al, KA, DELTA)
        cp = backend.cp_certificate(cc, al, KA, dr, dc)
        tc = float(backend.simulate(d["test"], best["pol"], P["test"])["total_cost"].mean())
        return bool(cp["cert_pass"]), tc

    return ev, finish, memo, ntrain
