#!/usr/bin/env python
"""
Bellman DP over path-states on an arbitrary acyclic routing topology, plus the simulator
that every experiment uses to replay a fitted policy.
"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from topo_registry import COST, reachable_states, state_successors, TOPOLOGIES
from topo_features import legal_feats

RIDGE_ALPHA = 1.0


def _ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))


class TopoPolicy:
    __slots__ = ("topo", "mu", "nu", "alpha", "h", "risk", "cont")

    def __init__(self, topo, mu, nu, alpha, h, risk, cont):
        self.topo, self.mu, self.nu, self.alpha, self.h = topo, mu, nu, alpha, h
        self.risk, self.cont = risk, cont          # risk: {state:CalLogit}; cont: {(state,j):ridge}


def _succ_by_cost(topo, s):
    """Child states ordered by successor-model cost ascending (tie-break order)."""
    return sorted(state_successors(topo, s), key=lambda cs: COST[cs[-1]])


def train_dp(df_fit, topo, Pfit, mu, nu, alpha, h):
    """
    Backward DP on D_fit. Pfit = {state: p_s array over df_fit}. Returns TopoPolicy.

    A state is a path, and escalation only ever appends a model, so visiting states in
    order of decreasing path length is a valid reverse-topological order. For fixed
    (topology, alpha, mu, nu, h) and pre-fit risk predictors:

      V_s = min( Q_commit, Q_defer, min_j [ c_j + g_{s->j}(F_s) ] )
      with Q_commit = mu*(p_s - alpha) - nu ,  Q_defer = h ,

    where g_{s->j} is a ridge regressor trained on D_fit to predict the child value
    V_{s+j} from CURRENT-path features F_s only. Restricting the regressor to F_s is what
    keeps the continuation value free of downstream signal. Terminal states have no
    successor and reduce to V_s = min(Q_commit, Q_defer).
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
            g = _ridge().fit(Xs, V[cs])            # V[cs] already computed (cs longer than s)
            cont[(s, j)] = g
            cols.append(COST[j] + g.predict(Xs))
        cols.append(np.full(n, h))
        V[s] = np.minimum.reduce(cols)
    return TopoPolicy(topo, mu, nu, alpha, h, None, cont)


def simulate(df, policy, Psplit, risk=None):
    """
    Vectorized DAG simulation. Psplit = {state: p_s array over df rows}.
    Returns a dict of per-row numpy arrays.

    The graph is walked forward, shortest state first, with boolean row masks. Cost is
    post-call: the start model is paid on entry, each escalation pays c_j, defer pays h,
    and commit pays nothing extra.

    Tie-break order is commit > cheaper-model escalation > pricier-model escalation >
    defer, realized by the column order plus argmin first-wins.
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
    call = {m: np.zeros(n, bool) for m in ("3B", "14B", "70B", "GPT")}
    call[start][:] = True
    defer_human = np.zeros(n, bool)

    wrong = {m: df[f"wrong_{m}"].to_numpy(bool) for m in ("3B", "14B", "70B", "GPT")
             if f"wrong_{m}" in df.columns}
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
            else:                                   # escalate
                _, j, cs = lab
                cost[sel] += COST[j]
                call[j][sel] = True
                at[cs][sel] = True                 # move to child state (visited later)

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


def simulate_instrumented(df, policy, Psplit):
    """
    IDENTICAL decisions to simulate(), but also records, for every row that actually ARRIVES at a
    node, the decision-time quantities needed for action-region / structure diagnostics:

      p = calibrated risk of the CURRENT model at this state
      B = continuation benefit = min(Q_commit, Q_defer) - min_j Q_esc->j
          (>0 => escalation is the cheaper continuation; the DAG generalization of B_t)
      action in {commit, defer, esc_<model>}

    Also records per-node DEFER (defer_node), which simulate() does not expose.
    Returns (sim, node_records).
    """
    topo = policy.topo
    mu, nu, alpha, h = policy.mu, policy.nu, policy.alpha, policy.h
    start = TOPOLOGIES[topo]["start"]; n = len(df)

    A = np.zeros(n, bool); W = np.zeros(n, bool); done = np.zeros(n, bool)
    cost = np.full(n, COST[start], float)
    commit_node = np.full(n, None, object); defer_node = np.full(n, None, object)
    final_action = np.full(n, None, object); path_sig = np.full(n, None, object)
    call = {m: np.zeros(n, bool) for m in ("3B", "14B", "70B", "GPT")}; call[start][:] = True
    defer_human = np.zeros(n, bool)
    wrong = {m: df[f"wrong_{m}"].to_numpy(bool) for m in ("3B", "14B", "70B", "GPT")}

    recs = []
    states_forward = sorted(reachable_states(topo), key=lambda s: (len(s), s))
    at = {s: np.zeros(n, bool) for s in states_forward}
    at[(start,)][:] = True

    for s in states_forward:
        rows = at[s] & ~done
        if not rows.any():
            continue
        m = s[-1]; p = Psplit[s]
        succ = _succ_by_cost(topo, s)
        q_commit = mu * (p - alpha) - nu
        q_defer = np.full(n, float(h))
        cols = [q_commit]; labels = [("commit", m)]
        esc_cols = []
        if succ:
            Xs = df[legal_feats(s)].to_numpy(float)
            for cs in succ:
                j = cs[-1]
                qe = COST[j] + policy.cont[(s, j)].predict(Xs)
                esc_cols.append(qe); cols.append(qe); labels.append(("esc", j, cs))
        cols.append(q_defer); labels.append(("defer", m))
        Q = np.column_stack(cols)
        act = Q.argmin(1)                                   # same tie-break as simulate()
        q_esc_best = np.minimum.reduce(esc_cols) if esc_cols else np.full(n, np.inf)
        B = np.minimum(q_commit, q_defer) - q_esc_best      # >0 => escalate preferred
        # TERMINAL node: no successor => q_esc_best=+inf => B=-inf. B is undefined there and is
        # stored as NaN.
        B = np.where(np.isfinite(B), B, np.nan)

        # vectorized node record
        lab_str = np.array(["commit" if L[0] == "commit" else
                            ("defer" if L[0] == "defer" else f"esc_{L[1]}") for L in labels])
        idx = np.where(rows)[0]
        recs.append({"path_signature": "->".join(s), "node": m, "rows": idx,
                     "p": p[idx], "B": B[idx], "action": lab_str[act[idx]]})

        for i_lab, lab in enumerate(labels):
            sel = rows & (act == i_lab)
            if not sel.any():
                continue
            if lab[0] == "commit":
                A[sel] = True; W[sel] = wrong[m][sel]; commit_node[sel] = m
                final_action[sel] = f"commit_{m}"; path_sig[sel] = "->".join(s) + "->commit"; done[sel] = True
            elif lab[0] == "defer":
                cost[sel] += h; defer_human[sel] = True; defer_node[sel] = m
                final_action[sel] = f"defer_{m}"; path_sig[sel] = "->".join(s) + "->defer"; done[sel] = True
            else:
                _, j, cs = lab
                cost[sel] += COST[j]; call[j][sel] = True; at[cs][sel] = True

    assert done.all()
    sim = {"qkey": df["qkey"].to_numpy(), "A": A, "W": W, "total_cost": cost,
           "commit_node": commit_node, "defer_node": defer_node, "final_action": final_action,
           "path": path_sig, "defer_human": defer_human,
           **{f"call_{m}": call[m] for m in ("3B", "14B", "70B", "GPT")}}
    return sim, recs
