#!/usr/bin/env python
"""Single-sided evaluation of a BABR sweep: whether the certificate holds, how often it issues, and
what a certified policy costs. Reads the per-cell CSV written by run_babr.py and needs nothing else.
"""
import argparse
import os

import numpy as np
import pandas as pd

# WHAT IS REPORTED.
#
#   1. VALIDITY. Among the cells where a certificate was issued, how often the realized D_test
#      risk exceeds the target alpha and the realized coverage falls below kappa. These are
#      one-sided checks against the cell's own alpha and kappa.
#
#   2. CERTIFICATION RATE. The fraction of cells in which a certificate is issued at all, over every
#      cell present in the file.
#
#   3. CERTIFIED COST. Reported two ways: seed-balanced (mean within a seed, then across the seeds
#      that certify anything), which treats the split seed as the unit of inference, and pooled
#      (mean over all certified cells at once), which weights a seed by how many cells it certifies.


def summarise(d, label=""):
    """One block of numbers for a set of cells. `d` must carry one row per cell."""
    n = len(d)
    if not n:
        return None
    cert = d.cert_pass.astype(bool)
    c = d[cert]
    out = dict(label=label, n_cells=n, n_cert=int(cert.sum()), cert_rate=100.0 * cert.mean())

    # --- validity, on the certified cells only: the certificate is a claim about those ---
    if len(c):
        risk_bad = (c.test_risk > c.alpha).sum()
        cov_bad = (c.test_cov < c.kappa).sum()
        out.update(risk_viol=100.0 * risk_bad / len(c), cov_viol=100.0 * cov_bad / len(c),
                   risk_margin=float((c.alpha - c.test_risk).mean()),
                   cov_margin=float((c.test_cov - c.kappa).mean()))
        # make_split depends on the seed alone, so all cells of one seed share a single partition.
        # Violation rates and spreads are taken per seed and then across seeds.
        per = c.groupby("seed").apply(
            lambda x: 100.0 * (x.test_risk > x.alpha).mean(), include_groups=False)
        out.update(risk_viol_seed_max=float(per.max()), n_seeds_cert=int(per.size))
        # --- cost, two weightings ---
        sb = c.groupby("seed").test_cost.mean()
        out.update(cost_seed_balanced=float(sb.mean()), cost_pooled=float(c.test_cost.mean()),
                   cost_seed_sd=float(sb.std(ddof=1)) if sb.size > 1 else float("nan"))
    else:
        for k in ("risk_viol", "cov_viol", "risk_margin", "cov_margin", "risk_viol_seed_max",
                  "cost_seed_balanced", "cost_pooled", "cost_seed_sd"):
            out[k] = float("nan")
        out["n_seeds_cert"] = 0
    return out


def show(rows, title):
    print(f"\n{title}")
    print(f"  {'slice':<18} {'cells':>6} {'cert%':>7} {'risk viol%':>11} {'cov viol%':>10} "
          f"{'cost (seed-bal)':>16} {'cost (pooled)':>14}")
    for r in rows:
        if r is None:
            continue
        f = lambda v, w, p=2: (" " * (w - 2) + "--") if v != v else f"{v:>{w}.{p}f}"
        print(f"  {r['label']:<18} {r['n_cells']:>6} {r['cert_rate']:>7.2f} "
              f"{f(r['risk_viol'], 11)} {f(r['cov_viol'], 10)} "
              f"{f(r['cost_seed_balanced'], 16)} {f(r['cost_pooled'], 14)}")


# Usage:
#   python evaluate.py --csv babr_mmlu_T5_full_skip_DAG.csv
#   python evaluate.py --csv babr_mmlu_T5_full_skip_DAG.csv --by alpha kappa h_label
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="per-cell output of run_babr.py")
    ap.add_argument("--by", nargs="*", default=["alpha", "kappa", "h_label"],
                    help="axes to slice on; pass nothing for the overall block only")
    x = ap.parse_args()

    d = pd.read_csv(x.csv)
    need = {"cert_pass", "test_cost", "test_risk", "test_cov", "alpha", "kappa", "seed"}
    miss = need - set(d.columns)
    assert not miss, f"{x.csv} is missing {sorted(miss)}; is it a run_babr.py output?"
    # a cell that produced no candidate has no test row: it counts as not certified, and its cost is
    # undefined rather than zero.
    d["cert_pass"] = d.cert_pass.fillna(False).astype(bool)

    ds = d.dataset.iloc[0] if "dataset" in d else "?"
    tp = d.topology.iloc[0] if "topology" in d else "?"
    print(f"{os.path.basename(x.csv)}   dataset={ds}  topology={tp}  "
          f"cells={len(d)}  seeds={d.seed.nunique()}")

    show([summarise(d, "ALL")], "Overall")
    for ax in x.by:
        if ax not in d.columns:
            print(f"\n  (no column {ax!r}; skipped)")
            continue
        rows = [summarise(g, f"{ax}={v}") for v, g in d.groupby(ax)]
        show(rows, f"By {ax}")

    o = summarise(d, "ALL")
    if o and o["n_cert"]:
        print(f"\nValidity readout: of the {o['n_cert']} certified cells, "
              f"{o['risk_viol']:.2f}% realize a D_test risk above their own alpha and "
              f"{o['cov_viol']:.2f}% fall below their own kappa.")
        print(f"  worst single seed's risk-violation rate: {o['risk_viol_seed_max']:.2f}% "
              f"over {o['n_seeds_cert']} seeds that certify at least one cell")
        print(f"  mean slack: risk is {o['risk_margin']:.4f} below alpha, "
              f"coverage {o['cov_margin']:.4f} above kappa")
    print("\nNo paired cost estimator is reported: Delta C is defined on cells that BABR and a "
          "comparator both certify,\nand this file contains one method's rows only.")


if __name__ == "__main__":
    main()
