"""Aggregate benchmark runs into mean / std / n per (method, sequence).

Layout: outputs/benchmarks/<bench_id>/runs/<method>/<scene>_<seq>/seed<k>/metrics.json
metrics.json: flat {metric_name: float}. A run without metrics.json is reported as missing.
Also accepts eval logs: --from_log <logs_all.txt> --method M --seed k converts mv_recon log lines to metrics.json.

Usage:
  python research/aggregate_runs.py ../outputs/benchmarks/<bench_id>
  python research/aggregate_runs.py --from_log <logs_all.txt> --out_dir <runs/<method>> --seed 0
"""
import argparse, csv, json, math, re, sys
from pathlib import Path

LOG_RE = re.compile(r"Idx: (?P<idx>[^,]+), (?P<rest>.*)")
KV_RE = re.compile(r"(\w+): ([-+0-9.eE]+)")


def from_log(log, out_dir, seed):
    n = 0
    for line in Path(log).read_text().splitlines():
        m = LOG_RE.match(line.strip())
        if not m:
            continue
        idx = m["idx"].replace("/", "_")
        metrics = {k: float(v) for k, v in KV_RE.findall(m["rest"])}
        d = Path(out_dir) / idx / f"seed{seed}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "metrics.json").write_text(json.dumps(metrics, indent=1))
        n += 1
    print(f"wrote {n} metrics.json under {out_dir}")


def stats(xs):
    n = len(xs)
    mu = sum(xs) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1)) if n > 1 else float("nan")
    return mu, sd, n


def aggregate(bench):
    runs = Path(bench) / "runs"
    groups, missing = {}, []
    for seed_dir in sorted(runs.glob("*/*/seed*")):
        method, seq = seed_dir.parent.parent.name, seed_dir.parent.name
        f = seed_dir / "metrics.json"
        if not f.exists():
            missing.append(str(seed_dir))
            continue
        for k, v in json.loads(f.read_text()).items():
            groups.setdefault((method, seq, k), []).append(float(v))
    if not groups:
        sys.exit(f"no metrics.json under {runs}")
    rows = []
    for (method, seq, k), xs in sorted(groups.items()):
        mu, sd, n = stats(xs)
        rows.append({"method": method, "seq": seq, "metric": k, "mean": mu, "std": sd, "n": n})
    # per-method mean over sequences (seed-mean first, then across sequences)
    per_method = {}
    for r in rows:
        per_method.setdefault((r["method"], r["metric"]), []).append(r["mean"])
    for (method, k), xs in sorted(per_method.items()):
        mu, sd, n = stats(xs)
        rows.append({"method": method, "seq": "ALL", "metric": k, "mean": mu, "std": sd, "n": n})
    out = Path(bench) / "summary.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["seq"] == "ALL":
            print(f"{r['method']:<24} {r['metric']:<10} {r['mean']:.4f} +/- {r['std']:.4f} (n={r['n']} seqs)")
    small = sorted({(r["method"], r["seq"]) for r in rows if r["seq"] != "ALL" and r["n"] < 3})
    if small:
        print(f"WARNING: {len(small)} (method, seq) groups have < 3 seeds")
    if missing:
        print(f"WARNING: {len(missing)} runs missing metrics.json, e.g. {missing[0]}")
    print(f"-> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bench", nargs="?")
    ap.add_argument("--from_log")
    ap.add_argument("--out_dir")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.from_log:
        from_log(a.from_log, a.out_dir, a.seed)
    else:
        aggregate(a.bench)
