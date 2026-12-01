#!/usr/bin/env python
"""The four-way partition of the question pool into D_fit, D_opt, D_cert and D_test. One seed defines
one partition, and every cell of the grid run at that seed reuses it.
"""
import numpy as np

# THE ROLES ARE FIXED SIZES, NOT PROPORTIONS. fit, opt and cert take exactly the counts below and
# D_test is whatever remains of the pool, so a larger pool grows D_test alone.
#
#   fit  3000   the risk and continuation models are estimated here
#   opt  3000   selection happens here, and the winner's curse from selecting the cheapest admissible
#               candidate is a finite-sample effect that falls like 1/sqrt(|D_opt|)
#   cert 6000   the certificate is computed here; the Clopper-Pearson penalty on the risk bound
#               scales like 1/sqrt(M)
#   test        the remainder, used for reporting only. Its size sets the variance of the per-seed
#               cost estimate.
SIZES = {"fit": 3000, "opt": 3000, "cert": 6000}     # test = the remaining qkeys


def make_split(qkeys, seed):
    """Partition qkeys into the four roles. This function depends on `seed` alone, so every cell
    within a seed shares one partition."""
    rng = np.random.default_rng(seed)
    perm = list(qkeys)
    rng.shuffle(perm)
    out, i = {}, 0
    for role, n in SIZES.items():
        out[role] = set(perm[i:i + n]); i += n
    out["test"] = set(perm[i:])
    assert sum(len(v) for v in out.values()) == len(qkeys)
    assert set.intersection(*[set(v) for v in out.values()]) == set()   # disjoint
    return out


def split_frame(qkeys, seed):
    import pandas as pd
    parts = make_split(qkeys, seed)
    return pd.DataFrame([(k, r) for r, ks in parts.items() for k in ks], columns=["qkey", "split"])
