"""
B14 summary: qlora (B14 bench) vs official (reference bench, e.g. B08_horizon500), per sequence seed means, ratio,
median over sequences, bootstrap 95% CI (5000, seed 0), n_better; official seed spread; pre-registered verdict.
Light CPU (reads metrics.json / horizon_metrics.json / run_summary.json only).
  python research/qlora_summary.py ../outputs/benchmarks/B14_qlora_7s500 ../outputs/benchmarks/B08_horizon500
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

METRICS = [("acc", "metrics", False), ("comp", "metrics", False), ("nc", "metrics", True),
           ("head_res_all_0_200", "horizon", False), ("head_res_all_350_500", "horizon", False),
           ("head_off_350_500", "horizon", False), ("proj_res_all_350_500", "horizon", False),
           ("peak_alloc_GB", "summary", False)]
FILES = {"metrics": "metrics.json", "horizon": "horizon_metrics.json", "summary": "run_summary.json"}


def load(bench, variant):
    out = {}
    for d in sorted((Path(bench) / "runs" / variant).glob("*/seed*")):
        rec = {}
        for kind, fn in FILES.items():
            f = d / fn
            if f.exists():
                rec.update({f"{kind}:{k}": v for k, v in json.loads(f.read_text()).items() if isinstance(v, (int, float))})
        out.setdefault(d.parent.name, []).append(rec)
    return out


def boot(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    m = np.median(x[rng.integers(0, len(x), (n, len(x)))], axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("ref")
    ap.add_argument("--var", default="qlora")
    ap.add_argument("--ref_var", default="official")
    ap.add_argument("--tag", default="", help="suffix for summary/verdict files (e.g. vs_B14c)")
    a = ap.parse_args()
    bench, ref, sfx = a.bench, a.ref, f"_{a.tag}" if a.tag else ""
    Q, O = load(bench, a.var), load(ref, a.ref_var)
    print(f"{a.var} ({bench}) / {a.ref_var} ({ref})")
    seqs = sorted(set(Q) & set(O))
    print(f"{len(seqs)} sequences in both (qlora seeds {[len(Q[s]) for s in seqs]})")
    rows, res = [], {}
    for name, kind, higher in METRICS:
        key = f"{kind}:{name}"
        r, cv = [], []
        for s in seqs:
            q = [x[key] for x in Q[s] if key in x]
            o = [x[key] for x in O[s] if key in x]
            if q and o:
                r.append(np.mean(q) / np.mean(o))
                if len(o) > 1:
                    cv.append(np.std(o) / np.mean(o))
        if not r:
            continue
        r = np.array(r)
        lo, hi = boot(r)
        better = int(np.sum(r > 1)) if higher else int(np.sum(r < 1))
        res[name] = {"n": len(r), "median": float(np.median(r)), "ci_lo": lo, "ci_hi": hi, "n_better": better,
                     "official_seed_cv": float(np.median(cv)) if cv else None}
        rows.append({"metric": name, **res[name]})
        print(f"{name:24s} ratio median {np.median(r):.3f} [{lo:.3f}, {hi:.3f}]  better {better}/{len(r)}  "
              f"official seed CV {res[name]['official_seed_cv']}")
    acc, late = res.get("acc"), res.get("head_res_all_350_500")
    verdict = "INCOMPLETE"
    if acc and late:
        spread_ok = acc["official_seed_cv"] is not None and (1 - acc["median"]) > acc["official_seed_cv"]
        go = all(x["median"] <= 0.90 and x["ci_hi"] < 1 for x in (acc, late)) and spread_ok
        verdict = "GO" if go else "KILL"
        if go and res.get("comp", {}).get("median", 9) <= 1.0 and res.get("nc", {}).get("median", 0) >= 1.0 \
                and res.get("head_res_all_0_200", {}).get("median", 9) <= 1.0 \
                and res.get("peak_alloc_GB", {}).get("median", 9) <= 1.05:
            verdict = "GO + ALL_ASPECTS"
    if a.tag:
        verdict += " (B14 GO/KILL thresholds; for a non-official reference apply that protocol's own rule)"
    print("verdict (pre-registered):", verdict)
    with open(Path(bench) / f"summary{sfx}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["metric", "n", "median", "ci_lo", "ci_hi", "n_better", "official_seed_cv"])
        w.writeheader()
        w.writerows(rows)
    (Path(bench) / f"verdict{sfx}.json").write_text(json.dumps({"verdict": verdict, "var": a.var, "ref": ref,
                                                               "ref_var": a.ref_var, "results": res}, indent=1))


if __name__ == "__main__":
    main()
