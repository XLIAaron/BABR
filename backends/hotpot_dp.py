#!/usr/bin/env python
"""
DAG Bellman dynamic program and the matching simulator, for HotpotQA.

Fitting the policy on D_fit and replaying it on a split are both defined here, so one code path
determines the policy's behaviour.
"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from hotpot_registry import COST, reachable_states, state_successors, TOPOLOGIES
from hotpot_features import legal_feats

RIDGE_ALPHA = 1.0
MODELS = ("3B", "14B", "70B", "GPT")


def _ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))


class TopoPolicy:
    __slots__ = ("topo", "mu", "nu", "alpha", "h", "risk", "cont")

    def __init__(self, topo, mu, nu, alpha, h, risk, cont):
        self.topo, self.mu, self.nu, self.alpha, self.h = topo, mu, nu, alpha, h
        self.risk, self.cont = risk, cont


def _succ_by_cost(topo, s):
    """Child states ordered by successor-model cost ascending (the tie-break order)."""
    return sorted(state_successors(topo, s), key=lambda cs: COST[cs[-1]])


assert [COST[m] for m in MODELS] == sorted(COST[m] for m in MODELS), \
    f"the HotpotQA ledger is not monotone in tier size: {COST} -- the tie-break order assumption in " \
    f"_succ_by_cost and every 'cheap-to-expensive' reading of the results would need revisiting"


def train_dp(df_fit, topo, Pfit, mu, nu, alpha, h):
    """Backward DP on D_fit. Pfit = {state: p_s array over df_fit}. Returns TopoPolicy.

    States are solved in reverse-topological order, longest state first:

        V_s = min( Q_commit, Q_defer, min_j [ c_j + g_{s->j}(F_s) ] )
        Q_commit = mu*(p_s - alpha) - nu ,  Q_defer = h ,

    where g_{s->j} is a ridge trained on D_fit to predict the child value V_{s+j} from CURRENT-path
    features F_s only.  A continuation model never reads a downstream feature, so a state's value is
    a function of information that has already been paid for at that state.
    """
    V, cont = {}, {}
    n = len(df_fit)
    Xcache = {}
    for s in reachable_states(topo):               # longest-first == reverse topo
        p = Pfit[s]
        q_commit = mu * (p - alpha) - nu
        succ = _succ_by_cost(topo, s)
        if not succ:
            V[s] = np.minimum(q_commit, h)
            continue
        if s not in Xcache:
            Xcache[s] = df_fit[legal_feats(s)].to_numpy(float)
        Xs = Xcache[s]
        cols = [q_commit]
        for cs in succ:
            j = cs[-1]
            g = _ridge().fit(Xs, V[cs])
            cont[(s, j)] = g
            cols.append(COST[j] + g.predict(Xs))
        cols.append(np.full(n, h))
        V[s] = np.minimum.reduce(cols)
    return TopoPolicy(topo, mu, nu, alpha, h, None, cont)


def simulate(df, policy, Psplit, risk=None):
    """Vectorized DAG simulation. Psplit = {state: p_s array over df rows}.

    Cost is post-call: the start model is paid on entry, each escalation pays c_j, deferring pays h,
    and committing pays nothing extra.
    The tie-break order is commit, then cheaper-model escalation, then pricier-model escalation, then
    defer.  It is realized by the column order built below plus argmin returning the first minimum.
    """
    topo = policy.topo
    mu, nu, alpha, h = policy.mu, policy.nu, policy.alpha, policy.h
    start = TOPOLOGIES[topo]["start"]
    n = len(df)

    A = np.zeros(n, bool); W = np.zeros(n, bool); done = np.zeros(n, bool)
    cost = np.full(n, COST[start], float)          # pay the start model on entry
    commit_node = np.full(n, None, object)
    final_action = np.full(n, None, object)
    path_sig = np.full(n, None, object)
    call = {m: np.zeros(n, bool) for m in MODELS}
    call[start][:] = True
    defer_human = np.zeros(n, bool)

    wrong = {m: df[f"wrong_{m}"].to_numpy(bool) for m in MODELS if f"wrong_{m}" in df.columns}
    Xcache = {}

    states_forward = sorted(reachable_states(topo), key=lambda s: (len(s), s))  # shortest first
    at = {s: np.zeros(n, bool) for s in states_forward}
    at[(start,)][:] = True

    for s in states_forward:
        rows = at[s] & ~done
        if not rows.any():
            continue
        m = s[-1]; p = Psplit[s]
        succ = _succ_by_cost(topo, s)
        cols = [mu * (p - alpha) - nu]             # 0 = commit
        labels = [("commit", m)]
        if succ:
            if s not in Xcache:
                Xcache[s] = df[legal_feats(s)].to_numpy(float)
            Xs = Xcache[s]
            for cs in succ:
                j = cs[-1]
                cols.append(COST[j] + policy.cont[(s, j)].predict(Xs))
                labels.append(("esc", j, cs))
        cols.append(np.full(n, h))                 # last = defer
        labels.append(("defer", m))
        Q = np.column_stack(cols)
        act = Q.argmin(1)                          # first-wins => tie-break order

        for i, lab in enumerate(labels):
            sel = rows & (act == i)
            if not sel.any():
                continue
            if lab[0] == "commit":
                A[sel] = True
                W[sel] = wrong[m][sel]
                commit_node[sel] = m
                final_action[sel] = f"commit_{m}"
                path_sig[sel] = "->".join(s) + "->commit"
                done[sel] = True
            elif lab[0] == "defer":
                cost[sel] += h
                defer_human[sel] = True
                final_action[sel] = f"defer_{m}"
                path_sig[sel] = "->".join(s) + "->defer"
                done[sel] = True
            else:
                _, j, cs = lab
                cost[sel] += COST[j]
                call[j][sel] = True
                at[cs][sel] = True

    assert done.all(), f"{(~done).sum()} rows never terminated in {topo}"
    return {"qkey": df["qkey"].to_numpy(), "A": A, "W": W, "total_cost": cost,
            "commit_node": commit_node, "final_action": final_action, "path": path_sig,
            "call_3B": call["3B"], "call_14B": call["14B"], "call_70B": call["70B"],
            "call_GPT": call["GPT"], "defer_human": defer_human}


def outcome_metrics(sim):
    A, W = sim["A"], sim["W"]
    n = len(A); M = int(A.sum()); K = int(W.sum())
    return {"n": n, "M": M, "K": K,
            "selective_risk": (K / M) if M > 0 else float("nan"),
            "coverage": M / n, "cost_mean": float(sim["total_cost"].mean())}
