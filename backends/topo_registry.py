#!/usr/bin/env python
"""
Registry of the seven cascade topologies, the model cost ledger, and enumeration of the
reachable path states of each topology.
"""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("BABR_ROOT", os.path.dirname(HERE))
DATA = os.environ.get("BABR_DATA", os.path.join(ROOT, "data"))

# Measured cost ledger, normalized so that one 3B call costs 1.0. All four entries were
# measured in the same serving regime; the deferral price h is expressed on this same scale.
COST = {"3B": 1.0, "14B": 4.8, "70B": 25.0, "GPT": 36.0}

# successors are per-MODEL adjacency; start is the entry model
TOPOLOGIES = {
    "T1_3B_14B_GPT":            dict(start="3B",  succ={"3B": ["14B"], "14B": ["GPT"], "GPT": []}),
    "T2_3B_70B_GPT":            dict(start="3B",  succ={"3B": ["70B"], "70B": ["GPT"], "GPT": []}),
    "T3_3B_14B_70B_GPT":        dict(start="3B",  succ={"3B": ["14B"], "14B": ["70B"], "70B": ["GPT"], "GPT": []}),
    "T4_3B_choose_14B_or_70B_GPT": dict(start="3B", succ={"3B": ["14B", "70B"], "14B": ["GPT"], "70B": ["GPT"], "GPT": []}),
    "T5_full_skip_DAG":         dict(start="3B",  succ={"3B": ["14B", "70B", "GPT"], "14B": ["70B", "GPT"], "70B": ["GPT"], "GPT": []}),
    "T6_original_local_3B_14B_70B": dict(start="3B", succ={"3B": ["14B"], "14B": ["70B"], "70B": []}),
    "T7_14B_70B_GPT":           dict(start="14B", succ={"14B": ["70B"], "70B": ["GPT"], "GPT": []}),
}

def model_succ(topo, model):
    return TOPOLOGIES[topo]["succ"].get(model, [])

def reachable_states(topo):
    """
    All reachable states (paths) as tuples, in reverse-topological (longest-first) order.

    A state is the ordered tuple of models visited so far, for example ("3B","14B").
    Escalation always appends exactly one model and every graph here is acyclic and never
    revisits a model, so a child state is strictly longer than its parent. Decreasing
    len(state) is therefore a valid reverse-topological order for the backward DP.
    """
    start = TOPOLOGIES[topo]["start"]
    seen, stack = set(), [(start,)]
    while stack:
        s = stack.pop()
        if s in seen:
            continue
        seen.add(s)
        for j in model_succ(topo, s[-1]):
            stack.append(s + (j,))
    return sorted(seen, key=lambda s: (-len(s), s))   # longest first == reverse topo

def state_successors(topo, state):
    """Child states reachable by one escalation from `state`."""
    return [state + (j,) for j in model_succ(topo, state[-1])]

def nodes_of(topo):
    """Models that can actually appear on some path (== keys with in/out edges from start)."""
    return sorted({m for s in reachable_states(topo) for m in s})

def escalation_costs(topo):
    """Costs of every non-start model reachable in this topology (used to set the scale S)."""
    start = TOPOLOGIES[topo]["start"]
    return sorted({COST[m] for m in nodes_of(topo) if m != start})

def dump_registry():
    reg = {}
    for t in TOPOLOGIES:
        states = reachable_states(t)
        reg[t] = {
            "topology_id": t,
            "start": TOPOLOGIES[t]["start"],
            "model_successors": TOPOLOGIES[t]["succ"],
            "nodes": nodes_of(t),
            "model_costs": {m: COST[m] for m in nodes_of(t)},
            "reachable_states": ["->".join(s) for s in states],
            "n_states": len(states),
            "terminal_states": ["->".join(s) for s in states if not state_successors(t, s)],
            "escalation_costs_for_S": escalation_costs(t),
        }
    json.dump({"cost_vector": COST, "topologies": reg},
              open(os.path.join(HERE, "topology_registry.json"), "w"), indent=2)
    return reg

if __name__ == "__main__":
    reg = dump_registry()
    for t, r in reg.items():
        print(f"{t:32s} start={r['start']:3s} states={r['n_states']:2d}  "
              f"{ '  '.join(r['reachable_states']) }")
    print("\n[topo_registry] wrote topology_registry.json")
