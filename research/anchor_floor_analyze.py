"""
B12 / B12b analysis (pre-registered rules in <bench>/protocol.json "decision_rule_preregistered"). CPU only.
Reads metrics.json (official Acc/Comp/NC), run_summary.json (peak memory), attn_mass.json and bias_log.json.
Reference arms come from earlier benches in the same environment (same run_ablation code hashes):
  B12_anchor_floor       official_200k = B07_gate_context official (3 seeds)
  B12b_anchor_floor500   official_200k = B08_horizon500 official, cap_plain = B08_horizon500_1250k official (3 seeds)
Writes <bench>/b12_summary.json.
  python research/anchor_floor_analyze.py ../outputs/benchmarks/B12_anchor_floor
"""
import argparse
import glob
import json
import os

import numpy as np

from frame0_analyze import ratio

REFS = {"B12_anchor_floor": {"official_200k": ("B07_gate_context", "official")},
        "B12b_anchor_floor500": {"official_200k": ("B08_horizon500", "official"),
                                 "cap_plain": ("B08_horizon500_1250k", "official")}}
KEYS = ("acc", "comp", "nc")


def load_arm(bench, variant):
    """{seq: {key: [per seed]}} and peak memory list from finished runs."""
    out, peak = {}, []
    for f in glob.glob(os.path.join(bench, "runs", variant, "*", "seed*", "metrics.json")):
        seq = os.path.basename(os.path.dirname(os.path.dirname(f)))
        m = json.load(open(f))
        for k in KEYS:
            out.setdefault(seq, {}).setdefault(k, []).append(m[k])
        rs = os.path.join(os.path.dirname(f), "run_summary.json")
        if os.path.exists(rs):
            peak.append(json.load(open(rs)).get("peak_alloc_GB"))
    return out, [p for p in peak if p is not None]


def seed_mean(arm, key, seeds_min=1):
    return {s: float(np.mean(d[key])) for s, d in arm.items() if len(d[key]) >= seeds_min}


def mass_stats(bench, variant, t_min=99):
    f0, oth, n = [], [], 0
    for f in glob.glob(os.path.join(bench, "runs", variant, "*", "seed0", "attn_mass.json")):
        rec = [r for r in json.load(open(f))["records"] if r["t"] >= t_min]
        if rec:
            f0.append(np.median([r["f0"] for r in rec]))
            oth.append(np.median([r["other"] for r in rec]))
            n += 1
    if not n:
        return None
    return {"n": n, "f0_t99_median": round(float(np.median(f0)), 4), "other_t99_median": round(float(np.median(oth)), 4)}


def bias_stats(bench, variant):
    fr, bm, dl, n = [], [], [], 0
    for f in glob.glob(os.path.join(bench, "runs", variant, "*", "seed0", "bias_log.json")):
        rows = np.array(json.load(open(f))["rows"], dtype=float)
        if not len(rows):
            continue
        fr.append(float((rows[:, 2] > 0).mean()))
        bm.append(float(np.median(rows[rows[:, 2] > 0, 2])) if (rows[:, 2] > 0).any() else 0.0)
        dl.append(float(np.nanmean(rows[:, 5])))
        n += 1
    if not n:
        return None
    return {"n": n, "frac_calls_biased": round(float(np.median(fr)), 3), "median_b_when_biased": round(float(np.median(bm)), 3),
            "mean_f0_floor_delta": round(float(np.median(dl)), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    a = ap.parse_args()
    B = os.path.normpath(a.bench)
    root = os.path.dirname(B)
    proto = json.load(open(os.path.join(B, "protocol.json")))
    arms, peaks = {}, {}
    for v in proto["variants"]:
        arms[v], peaks[v] = load_arm(B, v)
    for name, (bench, var) in REFS[proto["id"]].items():
        arms[name], peaks[name] = load_arm(os.path.join(root, bench), var)
    S = {"id": proto["id"], "n_seqs": {v: len(d) for v, d in arms.items()},
         "n_runs": {v: int(sum(len(x["acc"]) for x in d.values())) for v, d in arms.items()},
         "peak_alloc_GB_median": {v: round(float(np.median(p)), 2) for v, p in peaks.items() if p},
         "acc_mean": {v: round(float(np.mean(list(seed_mean(d, "acc").values()))), 5) for v, d in arms.items() if d}}
    S["seed_cv_acc_median"] = {v: round(float(np.median([np.std(x["acc"]) / np.mean(x["acc"]) for x in d.values()
                                                         if len(x["acc"]) > 1])), 4)
                               for v, d in arms.items() if any(len(x["acc"]) > 1 for x in d.values())}
    pairs = [("cap_plain", "official_200k"), ("cap_f0floor", "cap_plain"), ("cap_sink", "cap_plain"),
             ("cap_f1floor", "cap_plain"), ("cap_f0floor", "cap_sink"), ("cap_f0floor", "cap_f1floor"),
             ("off_f0floor", "official_200k"), ("cap_f0floor", "official_200k"),
             ("cap_f0floor_x05", "cap_plain"), ("cap_f0floor_x2", "cap_plain")]
    R = {}
    for k in KEYS:
        for x, y in pairs:
            if x in arms and y in arms and arms[x] and arms[y]:
                if x.endswith(("_x05", "_x2")):          # dose arms: seed 0 vs seed 0
                    A = {s: d[k][0] for s, d in arms[x].items()}
                    Bm = {s: float(np.mean(d[k])) for s, d in arms[y].items()}
                else:
                    A, Bm = seed_mean(arms[x], k), seed_mean(arms[y], k)
                if len(set(A) & set(Bm)) >= 3:
                    r = ratio(A, Bm)
                    if k == "nc":                        # higher is better: report so that < 1 = better, like acc/comp
                        r = ratio(Bm, A)
                    R[f"{k}: {x}/{y}"] = r
    S["ratios"] = R
    S["note"] = "all ratios oriented so < 1 = variant better (nc inverted); CI = 95% bootstrap over seqs"

    def g(x, y):
        return R.get(f"acc: {x}/{y}")
    V = {}
    if proto["id"] == "B12_anchor_floor":
        r = g("cap_plain", "official_200k")
        if r:
            V["Q0"] = "EARLY_COST" if r["lo"] > 1 else ("NO_COST" if r["lo"] <= 1 <= r["hi"] and r["ratio"] <= 1.03 else "INCONCLUSIVE")
        r = g("cap_f0floor", "cap_plain")
        if r:
            V["Q1_floor"] = "FLOOR_HELPS" if r["hi"] < 0.97 else ("FLOOR_NO" if r["lo"] >= 0.97 else "INCONCLUSIVE")
            rs, rf = g("cap_f0floor", "cap_sink"), g("cap_f0floor", "cap_f1floor")
            if rs and rf:
                V["Q1_specific"] = bool(V["Q1_floor"] == "FLOOR_HELPS" and rs["hi"] < 1 and rf["hi"] < 1)
            r2 = g("cap_sink", "cap_plain")
            if r2:
                V["sink_alone_helps"] = bool(r2["hi"] < 0.97)
        r = g("off_f0floor", "official_200k")
        if r:
            V["Q3"] = ("BEATS_OVGGT_EQUAL_MEMORY" if r["hi"] < 1 and r["ratio"] <= 0.97
                       else ("NO_GAIN_AT_200K" if r["lo"] >= 0.97 else "INCONCLUSIVE"))
        r = g("cap_f0floor", "official_200k")
        if r:
            V["Q4"] = "BEATS_OVGGT" if r["hi"] < 1 and r["ratio"] <= 0.97 else "NO_CLAIM"
        V["stage_B_gate"] = V.get("Q1_floor") == "FLOOR_HELPS" or V.get("Q4") == "BEATS_OVGGT"
    else:
        r = g("cap_f0floor", "official_200k")
        if r:
            V["primary"] = "BEATS_OVGGT_500" if r["hi"] < 1 and r["ratio"] <= 0.97 else "NO_CLAIM"
        r = g("cap_f0floor", "cap_plain")
        if r:
            V["floor_500"] = "FLOOR_HELPS_500" if r["hi"] < 0.97 else "NO_CLAIM"
    S["verdict"] = V
    S["attention_mass_seed0"] = {v: mass_stats(B, v) for v in proto["variants"]}
    S["bias_seed0"] = {v: bias_stats(B, v) for v in proto["variants"]}
    with open(os.path.join(B, "b12_summary.json"), "w") as fh:
        json.dump(S, fh, indent=1)
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
