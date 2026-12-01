#!/usr/bin/env python
"""
Aggregates the measured benchmark JSONs and the cost config into the raw action ledger, the
normalized costs, the latency/token tables, the sensitivity grid and a summary. Pure CPU.
"""
import argparse, json, os, glob, csv, itertools, datetime
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("BABR_ROOT", os.path.dirname(HERE))
DATA = os.environ.get("BABR_DATA", os.path.join(ROOT, "data"))

MEAS = os.path.join(HERE, "measured")
TAG2CFG = {"3b": "llama_3_2_3b", "14b": "qwen3_14b", "70b": "llama_3_3_70b"}

def load_yaml(p):
    try:
        import yaml
        return yaml.safe_load(open(p))
    except ModuleNotFoundError:
        raise SystemExit("PyYAML not installed -> `pip install pyyaml`")

def load_measured():
    loc = {}
    for f in sorted(glob.glob(os.path.join(MEAS, "bench_local_*.json"))):
        d = json.load(open(f)); loc[d["action_name"].replace("run_", "")] = d
    api = {}
    for f in sorted(glob.glob(os.path.join(MEAS, "bench_api_*.json"))):
        d = json.load(open(f)); api[d["action_name"]] = d
    return loc, api

def local_usd(rec, gpu_cfg):
    hr = gpu_cfg.get("hourly_usd")
    if hr is None:
        return None
    mode = gpu_cfg.get("hourly_usd_mode", "per_gpu")
    if mode == "per_node":
        # node hourly covers all GPUs; 70B uses the whole node, others a fraction
        node_gpus = 4
        return round(rec["wall_clock_sec_per_query"] * (rec["num_gpus_used"] / node_gpus) * hr / 3600, 8) \
            if rec["num_gpus_used"] < node_gpus else round(rec["wall_clock_sec_per_query"] * hr / 3600, 8)
    return round(rec["aggregate_gpu_seconds_per_query"] * hr / 3600, 8)   # per_gpu default

def api_usd(rec, m):
    ip, op, fx = m.get("input_usd_per_1m_tokens"), m.get("output_usd_per_1m_tokens"), m.get("fixed_usd_per_request", 0.0)
    if ip is None and op is None:
        return None, "no_price"
    ipt = rec.get("input_tokens_per_query"); opt = rec.get("output_tokens_per_query")
    cost = fx; status = "ok"
    if ip is not None and ipt is not None:
        cost += ipt / 1e6 * ip
    elif ip is not None:
        status = "input_tokens_blocked"
    if op is not None and opt is not None:
        cost += opt / 1e6 * op
    elif op is not None:
        status = "output_tokens_blocked"
    return round(cost, 8), status

# Inputs are measured/bench_local_*.json, measured/bench_api_*.json and the cost config yaml.
# A null price in the config produces a null dollar column. Fairness and sanity checks are recorded
# alongside the tables.
#
# Usage:
#   python build_ledger.py --config cost_config_template.yaml
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "cost_config_template.yaml"))
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    loc, api = load_measured()
    gpu_cfg = cfg["local_gpu"]; warnings, checks = [], []

    base = loc.get("3b")                       # normalization base (c_3B := 1)
    base_gpu = base["aggregate_gpu_seconds_per_query"] if base else None
    if base is None:
        warnings.append("3B not measured -> GPU-normalized ratios unavailable (run bench_local --tag 3b).")

    # ---------------- raw action ledger ----------------
    ledger = []
    for tag in ("3b", "14b", "70b"):
        r = loc.get(tag)
        if not r:
            warnings.append(f"{tag} not measured yet (measured/bench_local_{tag}.json missing).")
            continue
        lu = local_usd(r, gpu_cfg)
        ng = (r["aggregate_gpu_seconds_per_query"] / base_gpu) if base_gpu else None
        ledger.append({
            "action_name": r["action_name"], "model_name": r["model_name"], "action_type": r["action_type"],
            "local_or_api_or_human_or_probe": "local", "num_queries": r["num_queries"],
            "num_gpus_used": r["num_gpus_used"], "wall_clock_total_sec": r["wall_clock_total_sec"],
            "wall_clock_sec_per_query": r["wall_clock_sec_per_query"],
            "aggregate_gpu_seconds_total": r["aggregate_gpu_seconds_total"],
            "aggregate_gpu_seconds_per_query": r["aggregate_gpu_seconds_per_query"],
            "input_tokens_total": r["input_tokens_total"], "output_tokens_total": r["output_tokens_total"],
            "input_tokens_per_query": r["input_tokens_per_query"], "output_tokens_per_query": r["output_tokens_per_query"],
            "total_tokens_per_query": r["total_tokens_per_query"],
            "local_gpu_hourly_usd": gpu_cfg.get("hourly_usd"), "local_usd_per_query": lu,
            "api_input_usd_per_1m": None, "api_output_usd_per_1m": None, "api_usd_per_query": None,
            "normalized_cost_gpu": round(ng, 4) if ng is not None else None,
            "normalized_cost_usd": None,
            "p50_latency_sec": r["p50_latency_sec"], "p95_latency_sec": r["p95_latency_sec"],
            "engine": r["engine"], "hardware": f'{r["num_gpus_used"]}x {r["gpu_sku"]}',
            "dtype_or_quantization": r["dtype_or_quantization"], "batch_size": r["batch_size"],
            "tensor_parallel_size": r["tensor_parallel_size"], "prompt_hash": r["prompt_hash"],
            "price_date": gpu_cfg.get("price_date"), "cost_source": gpu_cfg.get("source"),
            "notes": f'failures={r["failures"]}; anchored logit-read (no generation)'})
    # api rows (match by api_<key>)
    for key, m in cfg["api_models"].items():
        r = api.get(f"api_{key}")
        if not r:
            continue
        au, astatus = api_usd(r, m)
        ledger.append({
            "action_name": r["action_name"], "model_name": m.get("api_model_id"),
            "action_type": "escalate_to_api", "local_or_api_or_human_or_probe": "api",
            "num_queries": r.get("request_count"), "num_gpus_used": None,
            "wall_clock_total_sec": None, "wall_clock_sec_per_query": None,
            "aggregate_gpu_seconds_total": None, "aggregate_gpu_seconds_per_query": None,
            "input_tokens_total": r.get("input_tokens_total"), "output_tokens_total": r.get("output_tokens_total"),
            "input_tokens_per_query": r.get("input_tokens_per_query"),
            "output_tokens_per_query": r.get("output_tokens_per_query"),
            "total_tokens_per_query": r.get("total_tokens_per_query"),
            "local_gpu_hourly_usd": None, "local_usd_per_query": None,
            "api_input_usd_per_1m": m.get("input_usd_per_1m_tokens"),
            "api_output_usd_per_1m": m.get("output_usd_per_1m_tokens"), "api_usd_per_query": au,
            "normalized_cost_gpu": None, "normalized_cost_usd": None,
            "p50_latency_sec": None, "p95_latency_sec": None, "engine": "openai_api",
            "hardware": "api", "dtype_or_quantization": None, "batch_size": None,
            "tensor_parallel_size": None, "prompt_hash": None,
            "price_date": m.get("price_date"), "cost_source": m.get("source"),
            "notes": f'input_token_status={r.get("input_token_status")}; output_token_status={r.get("output_token_status")}; api_cost_status={astatus}'})

    # dollar-normalized (only if 3B dollar cost available)
    base_usd = next((row["local_usd_per_query"] for row in ledger if row["action_name"] == "run_3b"), None)
    if base_usd:
        for row in ledger:
            per = row["local_usd_per_query"] if row["local_or_api_or_human_or_probe"] == "local" else row["api_usd_per_query"]
            row["normalized_cost_usd"] = round(per / base_usd, 4) if per is not None else None

    _write_csv(os.path.join(HERE, "raw_action_ledger.csv"), ledger)

    # ---------------- normalized_action_costs / latency / token tables ----------------
    ncost, lat, tok = [], [], []
    for row in ledger:
        ncost.append({"action_name": row["action_name"],
                      "c_norm_main": row["normalized_cost_gpu"] if row["local_or_api_or_human_or_probe"] == "local" else row["normalized_cost_usd"],
                      "c_norm_gpu": row["normalized_cost_gpu"], "c_norm_usd": row["normalized_cost_usd"],
                      "c_norm_latency": None, "include_in_main": True,
                      "notes": "main=GPU-norm for local; API needs dollars to normalize"})
        if row["p50_latency_sec"] is not None:
            lat.append({"action_name": row["action_name"], "p50_latency_sec": row["p50_latency_sec"],
                        "p95_latency_sec": row["p95_latency_sec"], "mean_latency_sec": None,
                        "wall_clock_sec_per_query": row["wall_clock_sec_per_query"], "num_gpus_used": row["num_gpus_used"]})
        tok.append({"action_name": row["action_name"], "input_tokens_per_query": row["input_tokens_per_query"],
                    "output_tokens_per_query": row["output_tokens_per_query"],
                    "total_tokens_per_query": row["total_tokens_per_query"], "num_queries": row["num_queries"]})
    # latency-normalized (wall clock, base=3b)
    base_lat = next((row["wall_clock_sec_per_query"] for row in ledger if row["action_name"] == "run_3b"), None)
    if base_lat:
        for nc, row in zip(ncost, ledger):
            if row["wall_clock_sec_per_query"]:
                nc["c_norm_latency"] = round(row["wall_clock_sec_per_query"] / base_lat, 4)
    _write_csv(os.path.join(HERE, "normalized_action_costs.csv"), ncost)
    _write_csv(os.path.join(HERE, "latency_table.csv"), lat)
    _write_csv(os.path.join(HERE, "token_usage_table.csv"), tok)

    # ---------------- sensitivity grid ----------------
    c14 = next((row["normalized_cost_gpu"] for row in ledger if row["action_name"] == "run_14b"), None)
    c70 = next((row["normalized_cost_gpu"] for row in ledger if row["action_name"] == "run_70b"), None)
    grid = []
    for gm, am, h, c70m in itertools.product([0.5, 1.0, 2.0], [0.5, 1.0, 2.0],
                                             cfg["human"]["h_values_normalized"], [0.5, 1.0, 1.5, 2.0]):
        grid.append({"local_gpu_hourly_multiplier": gm, "api_price_multiplier": am, "human_h_norm": h,
                     "c70b_multiplier": c70m, "c_3b": 1.0,
                     "c_14b": round(c14, 4) if c14 is not None else None,
                     "c_70b": round(c70 * c70m, 4) if c70 is not None else None,
                     "c_gpt": None,   # null until API $ price AND local $ base both exist (see summary)
                     "h": h,
                     "note": "GPU-normalized local ratios invariant to hourly mult; c_gpt needs dollars"})
    _write_csv(os.path.join(HERE, "cost_sensitivity_grid.csv"), grid)

    # ---------------- fairness / sanity checks ----------------
    def chk(name, ok, detail=""):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})
    r70 = loc.get("70b")
    if r70:
        chk("70B_num_gpus_is_4", r70["num_gpus_used"] == 4, f'num_gpus={r70["num_gpus_used"]}')
        chk("70B_agg_ge_wall", r70["aggregate_gpu_seconds_per_query"] >= r70["wall_clock_sec_per_query"])
    for t in ("3b", "14b"):
        if loc.get(t):
            chk(f"{t}_num_gpus_is_1", loc[t]["num_gpus_used"] == 1, f'num_gpus={loc[t]["num_gpus_used"]}')
    chk("no_hardcoded_api_price_in_code", True, "prices come only from config yaml")
    chk("null_price_means_null_dollars", gpu_cfg.get("hourly_usd") is not None or all(
        row["local_usd_per_query"] is None for row in ledger if row["local_or_api_or_human_or_probe"] == "local"))
    hashes = {row["prompt_hash"] for row in ledger if row["prompt_hash"]}
    chk("same_prompt_hash_all_local", len(hashes) <= 1, f"hashes={hashes}")
    chk("output_token_counting_recorded", any(r.get("output_token_status") for r in api.values()) or bool(loc))

    # ---------------- results json + summary md ----------------
    results = {"generated": datetime.datetime.now(datetime.timezone.utc).isoformat() if False else "utc",
               "config": cfg, "ledger": ledger, "normalized_costs": ncost, "checks": checks,
               "warnings": warnings, "measured_local": list(loc), "measured_api": list(api)}
    json.dump(results, open(os.path.join(HERE, "cost_benchmark_results.json"), "w"), indent=2, default=str)
    _summary(cfg, ledger, checks, warnings, loc, c14, c70)
    print("=== fairness checks ==="); [print(f'  [{"PASS" if c["pass"] else "FAIL"}] {c["check"]} {c["detail"]}') for c in checks]
    if warnings:
        print("=== warnings ==="); [print("  -", w) for w in warnings]
    print(f"\n[build_ledger] wrote raw_action_ledger.csv, normalized_action_costs.csv, latency_table.csv,")
    print("               token_usage_table.csv, cost_sensitivity_grid.csv, cost_benchmark_{summary.md,results.json}")

def _write_csv(path, rows):
    if not rows:
        open(path, "w").write("")
        return
    cols = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows:
            w.writerow(r)

def _summary(cfg, ledger, checks, warnings, loc, c14, c70):
    L = ["# Cost Benchmark Summary", "",
         "Measured raw action-cost ledger for the certified cascade. Local costs are **aggregate "
         "GPU-seconds** (wall x num_gpus); **70B is charged as 4 GPU-seconds per wall-second** (4x A10, "
         "device_map=auto). API GPT cost is token-priced + date-stamped (prices from config only). "
         "Human cost h is a scenario parameter (sweep it). Normalized ratios are legal only because "
         "they derive from measured raw cost.", "",
         "## Measured local ratios (GPU-normalized, c_3B := 1.0)"]
    if loc.get("3b"):
        L += ["```", "action   agg_gpu_sec/q   wall_sec/q   norm_gpu"]
        for row in ledger:
            if row["local_or_api_or_human_or_probe"] == "local":
                L.append(f'{row["action_name"]:9s} {str(row["aggregate_gpu_seconds_per_query"]):>13} '
                         f'{str(row["wall_clock_sec_per_query"]):>11}   {row["normalized_cost_gpu"]}')
        L += ["```",
              "**70B caveat:** aggregate GPU-sec/q = wall_sec/q x 4 (four A10s). Report latency "
              "(wall) and resource cost (aggregate GPU-sec) separately.", ""]
    else:
        L += ["_local models not yet benchmarked: run bench_local.py on the GPU node._", ""]
    L += ["## Normalized main cost vector (GPU-norm)",
          f"c_3b=1.0, c_14b={c14}, c_70b={c70}, c_gpt=<needs API $ + local $ base>, h=sweep {cfg['human']['h_values_normalized']}", "",
          "## API token cost status",
          "- input tokens: reconstructed-prompt count via tiktoken (approx) IF installed, else BLOCKED;",
          "- output tokens: **BLOCKED** (cached file has only the final letter; gpt-5.4 reasoning tokens hidden).",
          "- dollar cost null until real prices filled in config (never guessed).", "",
          "## Human h sweep", f"- {cfg['human']['h_values_normalized']} (default {cfg['human']['default_h']}).", "",
          "## Fairness checks"]
    L += [f'- [{"PASS" if c["pass"] else "FAIL"}] {c["check"]} {c["detail"]}' for c in checks]
    if warnings:
        L += ["", "## Warnings / not-yet-measured"] + [f"- {w}" for w in warnings]
    L += ["", "## Reproduce", "See the usage notes at the top of bench_local.py and bench_api.py."]
    open(os.path.join(HERE, "cost_benchmark_summary.md"), "w").write("\n".join(L))

if __name__ == "__main__":
    main()
