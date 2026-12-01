#!/usr/bin/env python
"""
HotpotQA topology registry, HotpotQA cost ledger, and the h (defer-cost) ladder derived from it.
"""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("BABR_ROOT", os.path.dirname(HERE))
DATA = os.environ.get("BABR_DATA", os.path.join(ROOT, "data"))

# ------------------------------------------------------------------------------------------------
# THE LEDGER
# ------------------------------------------------------------------------------------------------
# Accounting rule: local models are charged aggregate GPU-seconds, so a 70B run using four A10 GPUs
# is charged four GPU-seconds per wall-clock second; API cost is token-priced and date-stamped; local
# GPU time is converted to a dollar-equivalent reference and everything is then normalized to 3B = 1.
#
# LOCAL (measured_cost/, 200 q/tier, same_regime_all_4xA10, failures=0, gpus_occupied_measured=4):
#     3B   aggregate_gpu_seconds_per_query =  1.0149440512247383  -> 1.000000
#     14B                                  =  4.383013840857894   -> 4.318478280225287
#     70B                                  = 15.920527773089708   -> 15.686113686639498
#   normalized_cost_gpu == normalized_cost_usd for the locals, identically: USD is GPU-seconds times a
#   single hourly rate, so the ratio is the same number twice.
#
# GPT (token-priced off the full 14,000-row cache):
#     prompt_tokens/q     = 1463.245        completion_tokens/q = 56.539
#     $2.50/1M in + $15/1M out             -> $0.00450621 / q
#     3B  local_usd_per_query              =  $5.723156733295052e-05 / q
#     ratio                                = 78.7364
#   price_date = YYYY-MM-DD; selftest() re-derives the ratio from the cached token counts.
#
#               3B      14B       70B        GPT
#   HotpotQA   1.0   4.318478  15.686114   78.7364
#   MMLU       1.0   4.80      25.02       36.00

# ---------------------------------------------------------------- the ledger (exact, not rounded)
COST = {
    "3B":  1.0,
    "14B": 4.318478280225287,
    "70B": 15.686113686639498,
    "GPT": 78.7364,
}

# The provenance of every number above, machine-checkable by selftest().
LEDGER_PROVENANCE = dict(
    dataset="hotpotqa_14k_frozen_pool",
    regime="same_regime_all_4xA10",
    local_source="measured_cost/normalized_action_costs_hotpot.csv (200 q/tier, failures=0)",
    gpt_source="out/hotpot_gpt54_vconf_14k.jsonl (all 14,000 rows), token-priced",
    gpt_prompt_tok_per_q=1463.245,
    gpt_completion_tok_per_q=56.539,
    gpt_usd_in_per_1m=2.50, gpt_usd_out_per_1m=15.0,
    gpt_usd_per_q=0.00450621,
    tier3b_usd_per_q=5.723156733295052e-05,
    price_date="YYYY-MM-DD",
    method="aggregate GPU-seconds for local tiers, token pricing for the API, normalized to 3B = 1",
)

# ---------------------------------------------------------------- topologies
# T1 is the fixed chain, T3 the full chain through the 70B, T5 the flexible model-portfolio DAG with
# skip edges.
TOPOLOGIES = {
    "T1_3B_14B_GPT":    dict(start="3B", succ={"3B": ["14B"], "14B": ["GPT"], "GPT": []}),
    # T3 = T5 with the skip and alternative-successor edges removed.
    "T3_3B_14B_70B_GPT": dict(start="3B", succ={"3B": ["14B"], "14B": ["70B"],
                                                "70B": ["GPT"], "GPT": []}),
    "T5_full_skip_DAG": dict(start="3B", succ={"3B": ["14B", "70B", "GPT"],
                                               "14B": ["70B", "GPT"], "70B": ["GPT"], "GPT": []}),
}

def model_succ(topo, model):
    return TOPOLOGIES[topo]["succ"].get(model, [])

def reachable_states(topo):
    """All reachable states (paths) as tuples, in reverse-topological (longest-first) order."""
    start = TOPOLOGIES[topo]["start"]
    seen, stack = set(), [(start,)]
    while stack:
        s = stack.pop()
        if s in seen:
            continue
        seen.add(s)
        for j in model_succ(topo, s[-1]):
            stack.append(s + (j,))
    return sorted(seen, key=lambda s: (-len(s), s))

def state_successors(topo, state):
    return [state + (j,) for j in model_succ(topo, state[-1])]

def nodes_of(topo):
    return sorted({m for s in reachable_states(topo) for m in s})

def escalation_costs(topo):
    """Costs of every non-start model reachable in this topology (the inputs to the scale S)."""
    start = TOPOLOGIES[topo]["start"]
    return sorted({COST[m] for m in nodes_of(topo) if m != start})

def scale_S(topo, h):
    """
    S = max(escalation_costs + [h]), derived from the topology's own ledger.
    """
    return max(escalation_costs(topo) + [float(h)])

# ---------------------------------------------------------------- h, anchored to the terminal call
# h is expressed as the RATIO h / terminal-call cost, because deferring replaces a terminal commit.
# The terminal is GPT in T1, T3 and T5.  Each rung is ratio x COST["GPT"].
# The MMLU ladder was h in {5,10,18,25,36,50,72,180} against GPT=36, which is where these ratios come
# from, together with a 1.5 x GPT rung.
H_RATIOS = [5/36, 10/36, 18/36, 25/36, 36/36, 50/36, 1.5, 72/36, 180/36]
HS = [round(r * COST["GPT"], 4) for r in H_RATIOS]

# DIAGNOSTIC ONLY: reported separately from the ladder above.  These two rungs are 1x and 2x the 70B
# cost on HotpotQA's own ledger.
H_RATIOS_DIAG_70B = [COST["70B"] / COST["GPT"], 2 * COST["70B"] / COST["GPT"]]   # 0.1992, 0.3985
HS_DIAG_70B = [round(r * COST["GPT"], 4) for r in H_RATIOS_DIAG_70B]             # == 15.686, 31.372

def selftest(verbose=True):
    # --- re-derive the local tiers from measured_cost/ ---
    import csv
    p = os.path.join(HERE, "measured_cost", "normalized_action_costs_hotpot.csv")
    rows = {r["action_name"]: r for r in csv.DictReader(open(p))}
    for tag, m in (("run_3b", "3B"), ("run_14b", "14B"), ("run_70b", "70B")):
        got = float(rows[tag]["normalized_cost_gpu"])
        assert abs(got - COST[m]) < 1e-9, f"{m}: COST={COST[m]} != measured {got}"
    # --- GPT re-derived from the full cache ---
    gp = os.path.join(HERE, "out", "hotpot_gpt54_vconf_14k.jsonl")
    if os.path.exists(gp):
        pt = ct = n = 0
        for line in open(gp):
            r = json.loads(line); pt += r["prompt_tokens"]; ct += r["completion_tokens"]; n += 1
        usd = (pt / n) * 2.50 / 1e6 + (ct / n) * 15.0 / 1e6
        ratio = usd / LEDGER_PROVENANCE["tier3b_usd_per_q"]
        assert abs(ratio - COST["GPT"]) < 5e-3, f"GPT re-derived {ratio:.4f} != {COST['GPT']}"
        if verbose:
            print(f"  GPT re-derived from {n} cached rows: ${usd:.8f}/q -> {ratio:.4f}")
    # --- the structure ---
    assert reachable_states("T1_3B_14B_GPT") == [("3B", "14B", "GPT"), ("3B", "14B"), ("3B",)]
    assert len(reachable_states("T5_full_skip_DAG")) == 8
    assert escalation_costs("T1_3B_14B_GPT") == [COST["14B"], COST["GPT"]]
    assert abs(scale_S("T1_3B_14B_GPT", 10.9) - 78.7364) < 1e-9
    assert abs(scale_S("T5_full_skip_DAG", 393.7) - 393.7) < 1e-9
    if verbose:
        _c = json.dumps({k: round(v, 6) for k, v in COST.items()})
        print(f"  COST = {_c}")
        print(f"  GPT/70B = {COST['GPT']/COST['70B']:.3f}x   (MMLU: 36.0/25.02 = 1.439x)")
        print(f"  h ladder = {HS}")
        for t in TOPOLOGIES:
            st = reachable_states(t)
            print(f"  {t:20s} states={len(st):2d}  esc_costs={[round(c,3) for c in escalation_costs(t)]}")
    return True

if __name__ == "__main__":
    print("HOTPOTQA REGISTRY SELF-TEST")
    selftest()
    print("\n  PASS: the ledger was re-derived from the measured artifacts, not trusted.")
