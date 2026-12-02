"""
Compare two run_trace.py runs frame by frame (preds_summary.jsonl): camera pose and depth/point checksums.
Used to confirm the tracer changes nothing: a traced run and a same-seed --no_tracer run must match.

  python research/compare_runs.py <run_dir_a> <run_dir_b>
Exit code 0 = bit-identical, 1 = differences (printed, with the first differing frame).
"""
import json
import os
import sys


def load(d):
    with open(os.path.join(d, "preds_summary.jsonl")) as f:
        return [json.loads(line) for line in f if line.strip()]


def main(a, b):
    A, B = load(a), load(b)
    if len(A) != len(B):
        print(f"DIFFERENT frame counts: {len(A)} vs {len(B)}")
        return 1
    keys = ["depth_sum", "pts_sum", "pts_abs_sum", "conf_mean"]
    first, worst = None, {k: 0.0 for k in keys + ["camera_pose"]}
    for ra, rb in zip(A, B):
        d = {k: abs(ra[k] - rb[k]) for k in keys}
        d["camera_pose"] = max(abs(x - y) for x, y in zip(ra["camera_pose"], rb["camera_pose"]))
        for k, v in d.items():
            worst[k] = max(worst[k], v)
        if first is None and any(v > 0 for v in d.values()):
            first = ra["frame"]
    if first is None:
        print(f"IDENTICAL: {len(A)} frames, pose and depth/point checksums match exactly")
        return 0
    print(f"DIFFERENT from frame {first}; max abs differences: {worst}")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
