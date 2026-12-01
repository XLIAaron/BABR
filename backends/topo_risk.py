#!/usr/bin/env python
"""
Path-specific calibrated commit-risk predictors p_s, one per reachable state, together
with their per-split calibration diagnostics.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss

from topo_registry import reachable_states
from topo_features import legal_feats

C_GRID = [0.01, 0.1, 1.0, 10.0]


def _pick_C(X, y):
    if y.sum() < 5 or (1 - y).sum() < 5:
        return 1.0
    kf = KFold(5, shuffle=True, random_state=0)
    best, bc = np.inf, 1.0
    for C in C_GRID:
        ll = []
        for tr, te in kf.split(X):
            if 0 < y[tr].sum() < len(tr):
                m = LogisticRegression(C=C, max_iter=2000).fit(X[tr], y[tr])
                ll.append(log_loss(y[te], m.predict_proba(X[te])[:, 1], labels=[0, 1]))
        if ll and np.mean(ll) < best:
            best, bc = np.mean(ll), C
    return bc


class CalLogit:
    """
    L2-logistic on the legal features followed by isotonic calibration, with both stages
    fit on D_fit only. Single-class-safe: a degenerate label column falls back to a
    constant predictor.
    """
    def __init__(self, feats):
        self.feats = feats

    def fit(self, df, target):
        X = df[self.feats].to_numpy(float); y = df[target].to_numpy(float)
        if y.min() == y.max():                       # degenerate label on this split
            self.const_ = float(np.clip(y.mean(), 1e-6, 1 - 1e-6)); return self
        self.const_ = None
        self.lr_ = LogisticRegression(C=_pick_C(X, y), max_iter=2000).fit(X, y)
        raw = self.lr_.predict_proba(X)[:, 1]
        self.iso_ = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw, y)
        return self

    def predict(self, df):
        if self.const_ is not None:
            return np.full(len(df), self.const_)
        raw = self.lr_.predict_proba(df[self.feats].to_numpy(float))[:, 1]
        return np.clip(self.iso_.predict(raw), 1e-6, 1 - 1e-6)


def fit_risk_predictors(df_fit, topo):
    """
    {state -> CalLogit} predicting wrongness of the state's last model. For a state s
    ending at model m, the predictor estimates P(model m wrong | legal path features F_s).

    These predictors do not depend on (mu, nu, alpha, h), so they are fit once per
    (topology, seed) and reused across the whole grid.
    """
    out = {}
    for s in reachable_states(topo):
        target = f"wrong_{s[-1]}"
        out[s] = CalLogit(legal_feats(s)).fit(df_fit, target)
    return out


def precompute_p(risk, df):
    """{state -> np.array of p_s over df rows} (predict once; reused by DP + simulate)."""
    return {s: mdl.predict(df) for s, mdl in risk.items()}


def risk_metrics(risk, df, split_name, topo, seed):
    """AUROC / Brier / ECE per state on a split. ECE uses 10 equal-width probability bins."""
    rows = []
    for s, mdl in risk.items():
        m = s[-1]; y = df[f"wrong_{m}"].to_numpy(float); p = mdl.predict(df)
        auc = roc_auc_score(y, p) if 0 < y.mean() < 1 else float("nan")
        edges = np.linspace(0, 1, 11); idx = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
        ece = sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean())
                  for b in range(10) if (idx == b).any())
        rows.append(dict(topology_id=topo, seed=seed, split=split_name,
                         path_signature="->".join(s), node=m, n=len(df),
                         wrong_rate=round(float(y.mean()), 4),
                         auroc=round(float(auc), 4),
                         brier=round(float(brier_score_loss(y, p)), 4),
                         ece=round(float(ece), 4)))
    return rows
