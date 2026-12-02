"""
B09 analysis (pre-registered rule in outputs/benchmarks/B09_frame0/protocol.json "decision_rule_preregistered").
CPU only, reads metrics.json + attn_mass.json, writes <bench>/b09_summary.json and b09_mass_by_layer.csv.
  python research/frame0_analyze.py ../outputs/benchmarks/B09_frame0 [--b04 ../outputs/benchmarks]
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

VARS = ("f0_official", "f0_full", "f0_full_bias", "f0_full_prevbias")
GROUPS = ("f0", "cur", "spec", "other")


def per_seq(bench, variant, key="acc", seed="seed0"):
    out = {}
    for f in glob.glob(os.path.join(bench, "runs", variant, "*", seed, "metrics.json")):
        out[os.path.basename(os.path.dirname(os.path.dirname(f)))] = json.load(open(f))[key]
    return out


def ratio(A, B, n_boot=5000):
    s = sorted(set(A) & set(B))
    lr = np.log(np.array([A[k] / B[k] for k in s]))
    rng = np.random.default_rng(0)
    bs = [np.median(rng.choice(lr, len(lr))) for _ in range(n_boot)]
    return {"n": len(s), "ratio": round(float(np.exp(np.median(lr))), 4),
            "lo": round(float(np.exp(np.percentile(bs, 2.5))), 4), "hi": round(float(np.exp(np.percentile(bs, 97.5))), 4),
            "n_lower": int((lr < 0).sum())}


def masses(bench, variant, t_min=99):
    """{seq: {group: median over (layer, t >= t_min) records}} and per-layer curves {layer: {t: [f0 over seqs]}}."""
    per, curves = {}, {}
    for f in glob.glob(os.path.join(bench, "runs", variant, "*", "seed0", "attn_mass.json")):
        seq = os.path.basename(os.path.dirname(os.path.dirname(f)))
        rec = json.load(open(f))["records"]
        late = [r for r in rec if r["t"] >= t_min]
        if not late or max(r["t"] for r in rec) < 189:
            continue                                   # incomplete (OOM-era) file
        per[seq] = {g: float(np.median([r[g] for r in late])) for g in GROUPS}
        per[seq]["bias"] = float(np.median([r["bias"] for r in late]))
        for r in rec:
            curves.setdefault(r["layer"], {}).setdefault(r["t"], []).append(r["f0"])
    return per, curves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("--b04", default=None, help="benchmarks dir for sanity / secondary comparisons")
    a = ap.parse_args()
    B = a.bench
    S = {}
    acc = {v: per_seq(B, v) for v in VARS}
    S["n_runs"] = {v: len(acc[v]) for v in VARS}
    S["acc_mean"] = {v: round(float(np.mean(list(acc[v].values()))), 5) for v in VARS}
    S["primary_bias_over_full"] = ratio(acc["f0_full_bias"], acc["f0_full"])
    S["control_prevbias_over_full"] = ratio(acc["f0_full_prevbias"], acc["f0_full"])
    S["context_full_over_official"] = ratio(acc["f0_full"], acc["f0_official"])
    S["secondary_bias_over_official"] = ratio(acc["f0_full_bias"], acc["f0_official"])
    for k in ("comp", "nc"):
        o = {v: per_seq(B, v, k) for v in VARS}
        S[f"{k}_bias_over_full"] = ratio(o["f0_full_bias"], o["f0_full"])
        S[f"{k}_prevbias_over_full"] = ratio(o["f0_full_prevbias"], o["f0_full"])

    M, C = {}, {}
    for v in VARS:
        M[v], C[v] = masses(B, v)
    S["mass_t99_median_over_seqs"] = {v: {g: round(float(np.median([M[v][s][g] for s in M[v]])), 4)
                                          for g in GROUPS + ("bias",)} | {"n": len(M[v])} for v in VARS}
    common = sorted(set(M["f0_official"]) & set(M["f0_full"]))
    r = [M["f0_official"][s]["f0"] / M["f0_full"][s]["f0"] for s in common]
    S["mass_f0_official_over_full"] = {"n": len(common), "median": round(float(np.median(r)), 3),
                                       "min": round(float(np.min(r)), 3), "max": round(float(np.max(r)), 3)}

    p, c, m = S["primary_bias_over_full"], S["control_prevbias_over_full"], S["mass_f0_official_over_full"]
    support = p["ratio"] <= 0.85 and p["hi"] < 1 and c["lo"] >= 0.95 and m["median"] >= 2
    reject = p["lo"] >= 0.95
    S["verdict"] = "SUPPORT" if support else ("REJECT" if reject else "INCONCLUSIVE")
    S["verdict_parts"] = {"bias<=0.85_and_hi<1": p["ratio"] <= 0.85 and p["hi"] < 1, "prevbias_lo>=0.95": c["lo"] >= 0.95,
                          "mass_ratio>=2": m["median"] >= 2, "reject_lo>=0.95": reject}

    if a.b04:
        b4f = {}
        for f in glob.glob(os.path.join(a.b04, "B04_all7_full_cache", "runs", "full_cache", "*", "seed*", "metrics.json")):
            b4f.setdefault(os.path.basename(os.path.dirname(os.path.dirname(f))), []).append(json.load(open(f))["acc"])
        b4o = per_seq(os.path.join(a.b04, "B04_all7_official_200k"), "official")
        d_full = [abs(acc["f0_full"][s] - np.mean(b4f[s])) / np.mean(b4f[s]) for s in acc["f0_full"] if s in b4f]
        d_off = [abs(acc["f0_official"][s] - b4o[s]) / b4o[s] for s in acc["f0_official"] if s in b4o]
        S["sanity"] = {"f0_full_vs_B04_full_max_rel_diff": round(float(max(d_full)), 5) if d_full else None,
                       "n_full": len(d_full),
                       "f0_official_vs_B04_seed0_max_rel_diff": round(float(max(d_off)), 5) if d_off else None,
                       "n_off": len(d_off)}
        b4o_mean = {}
        for f in glob.glob(os.path.join(a.b04, "B04_all7_official_200k", "runs", "official", "*", "seed*", "metrics.json")):
            b4o_mean.setdefault(os.path.basename(os.path.dirname(os.path.dirname(f))), []).append(json.load(open(f))["acc"])
        S["secondary_bias_over_B04_official_seedmean"] = ratio(acc["f0_full_bias"], {k: float(np.mean(v)) for k, v in b4o_mean.items()})

    with open(os.path.join(B, "b09_summary.json"), "w") as fh:
        json.dump(S, fh, indent=1)
    with open(os.path.join(B, "b09_mass_by_layer.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "layer", "t", "f0_median_over_seqs", "n"])
        for v in VARS:
            for l in sorted(C[v]):
                for t in sorted(C[v][l]):
                    w.writerow([v, l, t, round(float(np.median(C[v][l][t])), 5), len(C[v][l][t])])
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
