"""
Figures + text summary from a cache trace (research/run_trace.py output).

  python research/analyze_trace.py ../outputs/experiments/<run_id> [--lifetime_frames 50 120] [--layers 0 6 12 18 23]

Writes <run_dir>/plots/*.png and <run_dir>/summary.md:
  fig1_budget.png         B_l per layer over frames; fallback-path cells marked
  fig2_cur_survival.png   share of the current frame's T tokens that survive eviction, per layer and frame
  fig3_retention.png      at the last frame: tokens held per (layer, source frame)
  fig4_lifetime_f<f>.png  patch grid of frame f: frames each patch stays in the cache, per layer
  fig5_anchor_promotion.png  per anchor event and layer: how many of the intended tokens were really protected
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Sequential blue ramp, steps 100..700 (dataviz reference palette); muted ink for axes and reference lines.
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
BAR = "#2a78d6"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": "#c3c2b7",
                     "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "font.size": 9, "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False})


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def heat(ax, M, title, cbar_label, frames, anchors, vmin=None, vmax=None):
    im = ax.imshow(M, aspect="auto", origin="lower", cmap=SEQ, vmin=vmin, vmax=vmax, interpolation="nearest",
                   extent=[frames[0] - 0.5, frames[-1] + 0.5, -0.5, M.shape[0] - 0.5])
    for a in anchors:
        ax.axvline(a, color=INK2, lw=0.8, ls="--")
    ax.set_xlabel("frame")
    ax.set_ylabel("global layer")
    ax.set_title(title, loc="left")
    cb = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label(cbar_label, color=INK2)
    cb.outline.set_visible(False)
    return im


def exact_metric(rd, events):
    """Adds e["exact"] = intended tokens found in the new anchor's protected slots (min over heads).
    New traces log it as promoted_exact; older traces get it from the post-sync snapshot ids/frame_<t>.npz,
    where sync_anchor_change puts the promoted tokens at slots [anchor_count - chunk, anchor_count)."""
    by_frame = {}
    for e in events:
        by_frame.setdefault(e["frame"], []).append(e)
    for f, rows in by_frame.items():
        sel = np.array(next(e["selected_tok"] for e in rows if "selected_tok" in e))
        snap = os.path.join(rd, "ids", f"frame_{f:06d}.npz")
        z = np.load(snap) if os.path.exists(snap) else None
        for e in rows:
            if "promoted_exact" in e:
                e["exact"] = None if e["skipped"] else e["promoted_exact"][0]
            elif z is not None and not e["skipped"]:
                T = int(z["T"])
                a = z[f"L{e['layer']:02d}"]
                zone = a[:, e["anchor_token_count"] - e["chunk"]: e["anchor_token_count"]]
                e["exact"] = int(min(np.isin(zone[h], f * T + sel).sum() for h in range(a.shape[0])))
            else:
                e["exact"] = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--lifetime_frames", type=int, nargs="*", default=None)
    ap.add_argument("--layers", type=int, nargs="*", default=[0, 6, 12, 18, 23])
    ap.add_argument("--out_dir", default=None, help="default: <run_dir>/plots (summary.md goes next to it)")
    args = ap.parse_args()
    rd = args.run_dir
    out = args.out_dir or os.path.join(rd, "plots")
    os.makedirs(out, exist_ok=True)

    recs = load_jsonl(os.path.join(rd, "trace_frames.jsonl"))
    events = load_jsonl(os.path.join(rd, "anchor_events.jsonl")) if os.path.exists(os.path.join(rd, "anchor_events.jsonl")) else []
    T = recs[0]["T"]
    L = len(recs[0]["n_after"])
    frames = np.array([r["frame"] for r in recs])
    anchors = sorted({e["frame"] for e in events})

    budget = np.array([r["budget"] for r in recs], dtype=float).T                      # [L, F]
    n_after = np.array([r["n_after"] for r in recs], dtype=float).T
    fallback = np.array([[p == "fallback" for p in r["path"]] for r in recs]).T
    hybrid = np.array([[p == "hybrid" for p in r["path"]] for r in recs]).T
    cur_mean = np.array([[c[1] for c in r["cur_kept"]] for r in recs], dtype=float).T / T
    cur_min = np.array([[c[0] for c in r["cur_kept"]] for r in recs], dtype=float).T / T
    zone_bad = np.array([[z[2] for z in r["zone_bad"]] for r in recs]).T
    spec_na = np.array([[s[1] for s in r["special_alive_nonanchor"]] for r in recs], dtype=float).T

    # fig 1: budgets
    fig, ax = plt.subplots(figsize=(10, 3.6))
    heat(ax, budget, f"Per-layer budget B_l (tokens); dots = fallback path ran (per-head diversity)", "tokens",
         frames, anchors)
    yy, xx = np.nonzero(fallback)
    ax.scatter(frames[xx], yy, s=2, c=INK, marker=".", linewidths=0)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_budget.png"), dpi=150)
    plt.close(fig)

    # fig 2: current-frame survival
    fig, ax = plt.subplots(figsize=(10, 3.6))
    heat(ax, cur_mean, f"Share of the current frame's {T} tokens that survive eviction (mean over heads); dashed = anchor frames",
         "share kept", frames, anchors, vmin=0, vmax=1)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_cur_survival.png"), dpi=150)
    plt.close(fig)

    # fig 3 + 4 need id snapshots
    snaps = sorted(glob.glob(os.path.join(rd, "ids", "frame_*.npz")))
    snap_frames = [int(os.path.basename(p)[6:12]) for p in snaps]
    life_frames = []
    if snaps:
        last = np.load(snaps[-1])
        t_last = snap_frames[-1]
        R = np.zeros((L, t_last + 1))
        for l in range(L):
            a = last[f"L{l:02d}"]
            R[l] = np.bincount((a // T).ravel(), minlength=t_last + 1)[: t_last + 1] / a.shape[0]
        fig, ax = plt.subplots(figsize=(10, 3.6))
        Rm = np.where(R > 0, R, np.nan)
        im = ax.imshow(np.log10(Rm), aspect="auto", origin="lower", cmap=SEQ, interpolation="nearest",
                       extent=[-0.5, t_last + 0.5, -0.5, L - 0.5])
        for a_ in anchors:
            ax.axvline(a_, color=INK2, lw=0.8, ls="--")
        ax.set_xlabel("source frame")
        ax.set_ylabel("global layer")
        ax.set_title(f"Tokens held at frame {t_last}, by source frame (log10 count; blank = none left)", loc="left")
        cb = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
        cb.set_label("log10 tokens", color=INK2)
        cb.outline.set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig3_retention.png"), dpi=150)
        plt.close(fig)

        # fig 4: patch lifetime maps. Evicted tokens never come back, so lifetime = snapshots present x stride.
        grid = tuple(int(x) for x in last["grid"])
        life_frames = args.lifetime_frames
        if life_frames is None:
            life_frames = sorted({min(10, t_last), *(a for a in anchors[:1])})
        stride = snap_frames[1] - snap_frames[0] if len(snap_frames) > 1 else 1
        for f in life_frames:
            gids = f * T + 5 + np.arange(grid[0] * grid[1])
            life = {l: np.zeros(gids.size) for l in args.layers}
            for p, t in zip(snaps, snap_frames):
                if t < f:
                    continue
                z = np.load(p)
                for l in args.layers:
                    a = z[f"L{l:02d}"]
                    life[l] += np.mean([np.isin(gids, a[h]) for h in range(a.shape[0])], axis=0) * stride
            horizon = t_last - f + 1
            fig, axes = plt.subplots(1, len(args.layers), figsize=(2.6 * len(args.layers), 2.4))
            axes = np.atleast_1d(axes)
            for ax, l in zip(axes, args.layers):
                im = ax.imshow(life[l].reshape(grid), cmap=SEQ, vmin=0, vmax=horizon, interpolation="nearest")
                ax.set_title(f"layer {l}", loc="left")
                ax.set_xticks([])
                ax.set_yticks([])
            cb = fig.colorbar(im, ax=axes.tolist(), fraction=0.02, pad=0.01)
            cb.set_label(f"frames kept (max {horizon})", color=INK2)
            cb.outline.set_visible(False)
            fig.suptitle(f"Frame {f}: how many frames each of its {grid[0]}x{grid[1]} patches stays in the cache",
                         x=0.01, ha="left", fontsize=10)
            fig.savefig(os.path.join(out, f"fig4_lifetime_f{f:04d}.png"), dpi=150, bbox_inches="tight")
            plt.close(fig)

    # exact metric: of the intended tokens (frame t, selected_tok), how many sit in the new anchor's protected slots
    exact_metric(rd, events)

    # fig 5: anchor promotion
    ev_frames = sorted({e["frame"] for e in events})
    if ev_frames:
        fig, axes = plt.subplots(len(ev_frames), 1, figsize=(8, 1.9 * len(ev_frames)), squeeze=False)
        for ax, f in zip(axes[:, 0], ev_frames):
            rows = sorted((e for e in events if e["frame"] == f), key=lambda e: e["layer"])
            chunk = rows[0]["chunk"]
            ls = [e["layer"] for e in rows]
            got = [np.nan if e["skipped"] or e.get("exact") is None else e["exact"] for e in rows]
            ax.bar(ls, got, color=BAR, width=0.7)
            if np.all(np.isnan(got)):
                ax.text((L - 1) / 2, chunk / 2, "all layers skipped by sync_anchor_change (nothing promoted)",
                        ha="center", va="center", color=INK2)
            ax.axhline(chunk, color=INK2, lw=0.8, ls="--")
            ax.text(L - 0.5, chunk, f" {chunk} = intended", va="center", ha="left", color=INK2, fontsize=8)
            ax.set_ylim(0, chunk * 1.15)
            ax.set_xlim(-0.6, L - 0.4)
            ax.set_ylabel("correct tokens")
            ax.set_title(f"Anchor at frame {f}{' (FIFO)' if rows[0]['is_fifo'] else ''}: intended tokens actually protected, "
                         f"per layer (min over heads; gap = layer skipped)", loc="left")
        axes[-1, 0].set_xlabel("global layer")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig5_anchor_promotion.png"), dpi=150)
        plt.close(fig)

    # text summary
    lines = [f"# Trace summary: {os.path.basename(os.path.normpath(rd))}", "",
             f"Frames {frames[0]}-{frames[-1]} ({len(frames)}), T = {T} tokens/frame, {L} global layers. "
             f"Anchor events: {anchors or 'none'}.", "",
             "| layer | fallback frames | hybrid frames | mean B_l | mean N after | mean cur kept (share) | min cur kept (share) | max zone_bad | mean non-anchor special tokens |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for l in range(L):
        lines.append(f"| {l} | {int(fallback[l].sum())} | {int(hybrid[l].sum())} | {budget[l].mean():.0f} | {n_after[l].mean():.0f} | "
                     f"{cur_mean[l].mean():.3f} | {cur_min[l].min():.3f} | {int(zone_bad[l].max())} | {spec_na[l].mean():.1f} |")
    if events:
        lines += ["", "## Anchor promotion (sync_anchor_change)", "",
                  "| frame | FIFO | layers synced / skipped | exact intended tokens protected: min / median (of chunk) | layers with 0 correct | any token from frame t: median | intended tokens still in cache: min | max zone_bad after |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for f in ev_frames:
            rows = [e for e in events if e["frame"] == f]
            syn = [e for e in rows if not e["skipped"] and "promoted_from_current" in e]
            ex = [e["exact"] for e in syn if e.get("exact") is not None]
            pf = [e["promoted_from_current"][0] for e in syn]
            lines.append(f"| {f} | {rows[0]['is_fifo']} | {len(syn)} / {len(rows) - len(syn)} | "
                         f"{min(ex) if ex else '-'} / {int(np.median(ex)) if ex else '-'} (of {rows[0]['chunk']}) | "
                         f"{sum(1 for x in ex if x == 0)} | {int(np.median(pf)) if pf else '-'} | "
                         f"{min(e['intended_in_cache'][0] for e in rows)} | {max(e['zone_bad_after'][2] for e in rows)} |")
        lines += ["", "Per layer (exact correct of chunk): " + "; ".join(
            f"frame {f}: " + " ".join(f"L{e['layer']}={'-' if e.get('exact') is None else e['exact']}"
                                     for e in sorted((e for e in events if e['frame'] == f), key=lambda e: e['layer']))
            for f in ev_frames)]
    with open(os.path.join(os.path.dirname(os.path.normpath(out)) if args.out_dir else rd, "summary.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nplots -> {out}")


if __name__ == "__main__":
    main()
