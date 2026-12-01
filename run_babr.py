#!/usr/bin/env python
"""Runner for a BABR (Boundary-Adaptive Bellman Routing) sweep: two-phase certified cost-sensitive
cascade routing over a grid of alpha, kappa, budget h and split seeds. Generic over dataset
(mmlu / hpqa) and topology (fixed chain or skip-connected DAG); writes one CSV row per grid cell.
"""
import os, sys, time, argparse, traceback
from types import SimpleNamespace
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("BABR_ROOT", os.path.dirname(HERE))
DATA = os.environ.get("BABR_DATA", os.path.join(ROOT, "data"))

sys.path.insert(0, HERE)                             # certify, rules, topo_split, dual_guided_core
sys.path.insert(0, os.path.join(ROOT, "backends"))   # the per-dataset backends

from certify import counts, cp_certificate, tune_delta_split       # dataset-independent
from rules import opt_stats, admits                                # dataset-independent
from topo_split import make_split                                  # dataset-independent
import dual_guided_core as core

RULE = "widthcap:2.0:0.2"; DELTA = 0.10; LAM, RHO = 2.0, 0.2

# ------------------------------------------------------------------ THE GRID
# 8 alpha x 3 kappa x 8 h rungs x seeds. All three axes are swept.
ALPHAS = [0.02, 0.03, 0.04, 0.05, 0.075, 0.10, 0.15, 0.20]
KAPPAS = [0.30, 0.50, 0.70]

# h IS A RATIO ON THE GPT AXIS and the ABSOLUTE value is DERIVED per dataset:
# c_GPT is 36.0 on MMLU and 78.7364 on HotpotQA.
H_RATIOS = [("0.1xGPT", 0.1), ("0.25xGPT", 0.25), ("0.5xGPT", 0.5), ("0.75xGPT", 0.75),
            ("1xGPT", 1.0), ("1.5xGPT", 1.5), ("2xGPT", 2.0), ("10xGPT", 10.0)]

def h_ladder(gpt_cost, ratios=None):
    """[(label, h)] for one dataset. h = round(ratio * c_GPT, 4); the rounding to 4 decimals is part
    of the convention, so that the same rung label always maps to the same h and cells from separate
    runs join on it exactly."""
    return [(lab, round(r * float(gpt_cost), 4)) for lab, r in (ratios or H_RATIOS)]
SEEDS = list(range(10))
CFG = dict(NRUNG=25, MU_START=1.0, EXPAND=8, BISECT=6, GUARD_MULTS=[0.9, 0.8, 0.7, 0.6, 0.5], SUB=3)
CFG["NUS"] = [0.0] + list(np.geomspace(0.002, 4.0, CFG["NRUNG"] - 1))
CFG["SUB_IDX"] = list(range(0, CFG["NRUNG"], CFG["SUB"]))

def get_backend(dataset):
    """Return (backend namespace, add_meta, canonical_path, c_GPT, S_fn).

    c_GPT is the terminal-model cost, from which every h rung is derived.
    """
    if dataset == "mmlu":
        from topo_registry import escalation_costs, COST
        from topo_features import add_meta
        from topo_risk import fit_risk_predictors, precompute_p
        from topo_dp import train_dp, simulate
        c_gpt = COST["GPT"]          # 36.0 on MMLU
        canon = os.path.join(DATA, "canonical_mmlu.parquet")
        S_fn = lambda topo, h: max(escalation_costs(topo) + [h])
    else:
        from hotpot_registry import escalation_costs, COST, scale_S
        from hotpot_features import add_meta
        from hotpot_risk import fit_risk_predictors, precompute_p
        from hotpot_dp import train_dp, simulate
        c_gpt = COST["GPT"]
        canon = os.path.join(DATA, "canonical_hotpotqa.parquet")
        S_fn = lambda topo, h: scale_S(topo, h)
    be = SimpleNamespace(train_dp=train_dp, simulate=simulate, counts=counts, opt_stats=opt_stats,
                         admits=admits, cp_certificate=cp_certificate, tune_delta_split=tune_delta_split,
                         fit_risk_predictors=fit_risk_predictors, precompute_p=precompute_p)
    return be, add_meta, canon, c_gpt, S_fn

def subsplit_fit(d_fit, seed, frac=0.5):
    """Deterministically split D_fit rows into (gen_tr, gen_va). The generator is trained on gen_tr
    and its boundary evaluated on gen_va, so the risk predictor is never scored on its own training
    rows. Seeded distinctly from make_split so the two partitions do not line up."""
    rng = np.random.default_rng(seed * 1000 + 7)
    idx = np.arange(len(d_fit)); rng.shuffle(idx)
    cut = int(frac * len(d_fit))
    tr = d_fit.iloc[sorted(idx[:cut])].reset_index(drop=True)
    va = d_fit.iloc[sorted(idx[cut:])].reset_index(drop=True)
    return tr, va

# THE TWO PHASES, one cell at a time:
#   PHASE 1 (generate, on a held-out part of D_fit, out of fold): the boundary-adaptive search visits
#     a set of dual points, giving a class Lambda_BA that is FROZEN before D_opt is read at all.
#   PHASE 2 (select, on D_opt): the full-D_fit policies at those frozen points are evaluated, deduped
#     by action vector, admitted under the width-capped rule, and the cheapest admissible one is
#     selected. Clopper-Pearson is then applied once on D_cert; D_test is held for reporting only.
# Conditional on D_fit, Pi_BA is a fixed finite class.
#
# Usage:
#   python run_babr.py --dataset mmlu --topo T5_full_skip_DAG
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["mmlu", "hpqa"])
    # Both backends define all three topologies. T3 (fixed chain) and T5 (skip DAG) are the reported
    # settings and differ in exactly one thing, the skip edges, which is what makes their comparison
    # single-variable; T1 is available but is not a reported setting.
    ap.add_argument("--topo", required=True,
                    choices=["T3_3B_14B_70B_GPT", "T5_full_skip_DAG", "T1_3B_14B_GPT"])
    ap.add_argument("--alphas", type=float, nargs="+", default=ALPHAS)
    ap.add_argument("--kappas", type=float, nargs="+", default=KAPPAS)
    ap.add_argument("--h-ratios", dest="h_ratios", type=float, nargs="+", default=None,
                    help="h/c_GPT multipliers; default 0.1 0.25 0.5 0.75 1 1.5 2 10")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--genfrac", type=float, default=0.5, help="fraction of D_fit used to TRAIN the generator (rest is held-out eval)")
    ap.add_argument("--tag", default="")
    x = ap.parse_args()
    topo = x.topo
    be, add_meta, canon, c_gpt, S_fn = get_backend(x.dataset)
    ratios = [(f"{r:g}xGPT", r) for r in x.h_ratios] if x.h_ratios else None
    HS = h_ladder(c_gpt, ratios)
    arm = ""
    if x.dataset == "hpqa":
        from hotpot_features import USE_LEVEL
        arm = f"_lvl{'1' if USE_LEVEL else '0'}"
    df = add_meta(pd.read_parquet(canon))
    qkeys = df["qkey"].tolist()
    ncell = len(x.alphas) * len(x.kappas) * len(HS) * len(x.seeds)
    print(f"=== BABR {x.dataset} {topo}{arm} | c_GPT={c_gpt:.4g} | "
          f"{len(x.alphas)} alpha x {len(x.kappas)} kappa x {len(HS)} h x {len(x.seeds)} seeds "
          f"= {ncell} cells | genfrac={x.genfrac} ===", flush=True)
    print("    h ladder: " + ", ".join(f"{lab}={h:g}" for lab, h in HS), flush=True)

    rows = []; t0 = time.time(); done = 0
    # SEED IS THE OUTER LOOP.  make_split depends on the seed alone and fit_risk_predictors on
    # (D_fit, topo) alone, so a seed's split, risk predictors and precomputed p are shared by every
    # (alpha, kappa, h) cell of that seed.
    for seed in x.seeds:
        sp = make_split(qkeys, seed)
        d = {r: df[df["qkey"].isin(sp[r])].reset_index(drop=True) for r in sp}
        gen_tr, gen_va = subsplit_fit(d["fit"], seed, x.genfrac)
        risk = be.fit_risk_predictors(d["fit"], topo)
        P = {r: be.precompute_p(risk, d[r]) for r in sp}
        for al in x.alphas:
            for ka in x.kappas:
                for hlab, H in HS:
                    # S and the frozen class both depend on (alpha, kappa, h).
                    S = S_fn(topo, H)
                    try:
                        # PHASE 1: freeze Lambda_BA on held-out D_fit
                        lambda_ba, n_gen = core.babr_generate(be, gen_tr, gen_va, topo, al, H, ka, S,
                                                              LAM, RHO, RULE, CFG)
                        # PHASE 2: full-D_fit policies, select on D_opt, certify on D_cert
                        res = core.babr_select(be, lambda_ba, d, P, topo, al, H, ka, S, RULE, DELTA)
                    except Exception:
                        traceback.print_exc(); continue
                    res.update(dataset=x.dataset, topology=topo, arm=arm.lstrip("_"), seed=seed,
                               alpha=al, kappa=ka, h=H, h_label=hlab, S=S, n_gen_trains=n_gen,
                               genfrac=x.genfrac)
                    rows.append(res); done += 1
                    tag = f"  s={seed} a={al} k={ka} h={hlab}"
                    if res.get("selected"):
                        print(f"{tag} | test_cost={res['test_cost']:6.2f} "
                              f"cert={str(res['cert_pass'])[0]} | frozen={res['n_frozen']} "
                              f"distinct={res['n_distinct']} adm={res['n_admitted']} | "
                              f"genTr={n_gen} | {done}/{ncell} {time.time()-t0:.0f}s", flush=True)
                    else:
                        print(f"{tag} | NO CANDIDATE | frozen={res['n_frozen']} "
                              f"distinct={res['n_distinct']} | {done}/{ncell} "
                              f"{time.time()-t0:.0f}s", flush=True)

    R = pd.DataFrame(rows)
    out = os.path.join(HERE, f"babr_{x.dataset}_{topo}{arm}{x.tag}.csv")
    R.to_csv(out, index=False)
    if len(R):
        cp = R.get("cert_pass", pd.Series([False]*len(R))).fillna(False).astype(bool)
        print(f"\n[BABR {x.dataset} {topo}] {cp.sum()}/{len(R)} certify | "
              f"mean distinct class N={R.n_distinct.mean():.0f} (log N honest) | "
              f"gen {R.n_gen_trains.mean():.0f} + select {R.n_distinct.mean():.0f} trains/cell | {time.time()-t0:.0f}s")
        for a in x.alphas:
            g = R[R.alpha == a]; gp = g.get("cert_pass", pd.Series([False]*len(g))).fillna(False).astype(bool)
            print(f"   a={a}: {gp.sum()}/{len(g)}")
        # the grid is a cube, so report the kappa and h faces as well as the alpha one
        for col in ("kappa", "h_label"):
            for v in R[col].unique():
                g = R[R[col] == v]
                gp = g.get("cert_pass", pd.Series([False]*len(g))).fillna(False).astype(bool)
                print(f"   {col}={v}: {gp.sum()}/{len(g)}")
        print(f"wrote {out}")

if __name__ == "__main__":
    main()
