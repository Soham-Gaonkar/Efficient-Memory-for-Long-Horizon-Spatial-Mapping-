"""
Explain one anchor event token by token: what sync_anchor_change wanted to protect vs what it protected.

  python research/explain_anchor.py ../outputs/experiments/<run_id> [--frame 167] [--layers 1 7 4] [--picks 15]

Prints, per layer, the "last 1041 slots" that sync_anchor_change treats as the anchor frame, and the first
--picks of its 52 picks (wanted token -> slot -> token actually there). Draws <out_dir>/anchor_explain_f<t>.png:
  left : the 1041 slots, coloured by source frame (anchor frame vs older), with the 52 picked positions
  right: the anchor frame's 28x37 patch grid: intended patches that were protected / intended but missed

Cache ids before sync come from ids/anchor_pre_frame_<t>.npz (new traces) or are rebuilt exactly from the
post-sync snapshot ids/frame_<t>.npz by undoing sync's reordering (non-FIFO events), and are checked against
the source frames the tracer logged at sync time.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

INK, INK2, MUTED, SURFACE = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"
C_CUR, C_OLD, C_HIT, C_MISS, C_NONE = "#2a78d6", "#cde2fb", "#2a78d6", "#eb6834", "#e1e0d9"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "text.color": INK, "font.size": 9,
                     "axes.titlesize": 9, "xtick.color": MUTED, "ytick.color": MUTED})


def tok_name(tok, T, gw):
    if tok == 0:
        return "camera"
    if tok < 5:
        return f"register{tok}"
    r, c = divmod(tok - 5, gw)
    return f"patch({r},{c})"


def gid_name(g, T, gw):
    return f"frame {g // T} {tok_name(g % T, T, gw)}"


def pre_window(post, e, sel, T):
    """Undo sync_anchor_change (non-FIFO) for one head: return the T ids it read as 'the new frame', in order."""
    N = post.shape[0]
    nfs = N - T
    if e["skipped"]:
        return post[nfs:]
    if e["is_fifo"]:
        raise NotImplementedError("rebuild for FIFO events not implemented; new traces save anchor_pre_frame_*.npz")
    c, ac = e["chunk"], e["anchor_token_count"]
    oae = max(ac - c, T)
    win = np.empty(T, dtype=post.dtype)
    rem = np.setdiff1d(np.arange(T), sel)  # sync keeps the rest in ascending order
    win[sel] = post[oae:oae + c]
    win[rem] = post[nfs + c:nfs + T]
    return win


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--frame", type=int, default=None, help="anchor frame (default: first)")
    ap.add_argument("--layers", type=int, nargs="*", default=None, help="default: best, middle, worst layer")
    ap.add_argument("--picks", type=int, default=15, help="picks to print per layer")
    ap.add_argument("--head", type=int, default=0)
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()
    rd = args.run_dir
    events = [json.loads(l) for l in open(os.path.join(rd, "anchor_events.jsonl")) if l.strip()]
    t = args.frame if args.frame is not None else min(e["frame"] for e in events)
    rows = {e["layer"]: e for e in events if e["frame"] == t}
    sel = np.array(rows[0]["selected_tok"])

    pre_path = os.path.join(rd, "ids", f"anchor_pre_frame_{t:06d}.npz")
    rebuilt = not os.path.exists(pre_path)
    z = np.load(os.path.join(rd, "ids", f"frame_{t:06d}.npz") if rebuilt else pre_path)
    T = int(z["T"])
    gh, gw = (int(x) for x in z["grid"])
    intended = t * T + sel

    wins, exact = {}, {}
    for l, e in rows.items():
        a = z[f"L{l:02d}"]
        h = min(args.head, a.shape[0] - 1)
        w = pre_window(a[h], e, sel, T) if rebuilt else a[h][a.shape[1] - T:]
        wins[l] = w
        exact[l] = int(np.isin(w[sel], intended).sum()) if not e["skipped"] else None  # intended tokens protected
        if rebuilt and a.shape[0] == 1:  # cross-check against what the tracer logged at sync time
            fr, cnt = np.unique(w[sel] // T, return_counts=True)
            logged = {int(k): v for k, v in e["promoted_frames"].items()}
            if {int(a_): float(b) for a_, b in zip(fr, cnt)} != {k: float(v) for k, v in logged.items()}:
                raise SystemExit(f"layer {l}: rebuilt window does not match the logged source frames")

    layers = args.layers
    if not layers:
        order = sorted((l for l in exact if exact[l] is not None), key=lambda l: (exact[l], l))
        layers = [order[-1], order[len(order) // 2], order[0]]

    print(f"Anchor at frame {t}. Intended: the 52 tokens below (5 special + 47 patches with highest point confidence).")
    print(f"sync_anchor_change reads the LAST {T} cache slots as 'frame {t} tokens 0..{T - 1}' and takes positions = token index.")
    print(f"(cache ids before sync: {'rebuilt from post-sync snapshot, checked against the trace log' if rebuilt else 'saved by tracer'})\n")
    for l in layers:
        e, w = rows[l], wins[l]
        n_cur = int((w // T == t).sum())
        old = w[w // T != t]
        print(f"=== layer {l}: cache N = {e['N']}; last {T} slots = {e['N'] - T}..{e['N'] - 1}")
        print(f"    these slots hold {n_cur} tokens of frame {t} and {T - n_cur} older tokens"
              + (f" (frames {old.min() // T}-{old.max() // T})" if old.size else ""))
        h = min(args.head, z[f"L{l:02d}"].shape[0] - 1)
        alive = int((z[f"L{l:02d}"][h] // T == t).sum())
        head_txt = f" (head {h}; heads differ in this layer)" if z[f"L{l:02d}"].shape[0] > 1 else ""
        print(f"    frame {t} still has {alive} of its {T} tokens in this layer{head_txt} -> eviction removed {T - alive} before sync")
        print(f"    {'pick':>4}  {'wanted':<26} {'slot':>6}  got")
        for i, tok in enumerate(sel[: args.picks]):
            g = int(w[tok])
            ok = "OK" if g == t * T + tok else ("other intended token" if g in intended else "WRONG")
            print(f"    {i + 1:>4}  {tok_name(int(tok), T, gw):<26} {e['N'] - T + int(tok):>6}  {gid_name(g, T, gw):<28} {ok}")
        print(f"    -> {exact[l]} of {len(sel)} intended tokens protected\n")
    print("exact correct per layer:", " ".join(f"L{l}={exact[l]}" for l in sorted(exact)))

    # figure
    out = args.out_dir or os.path.join(rd, "plots")
    os.makedirs(out, exist_ok=True)
    fig, axes = plt.subplots(len(layers), 2, figsize=(11, 2.3 * len(layers)), gridspec_kw={"width_ratios": [2.4, 1]},
                             squeeze=False)
    for (ax_s, ax_g), l in zip(axes, layers):
        w = wins[l]
        strip = (w // T == t).astype(int)[None, :]
        ax_s.imshow(strip, aspect="auto", cmap=ListedColormap([C_OLD, C_CUR]), vmin=0, vmax=1, interpolation="nearest",
                    extent=[-0.5, T - 0.5, 0, 1])
        ax_s.vlines(sel, 1.0, 1.35, color=INK, lw=0.6)
        ax_s.set_ylim(0, 1.4)
        ax_s.set_yticks([])
        ax_s.set_xlabel(f"position in the last {T} cache slots (= token index sync assumes)")
        ax_s.set_title(f"Layer {l}: last {T} slots before sync; ticks = the 52 positions sync takes", loc="left")
        g = np.zeros(gh * gw, dtype=int)                 # 0 = not intended
        p_int = sel[sel >= 5] - 5
        hit = np.isin(t * T + sel[sel >= 5], w[sel])  # intended patch ended up in the protected zone
        g[p_int[hit]] = 2
        g[p_int[~hit]] = 1
        ax_g.imshow(g.reshape(gh, gw), cmap=ListedColormap([C_NONE, C_MISS, C_HIT]), vmin=0, vmax=2, interpolation="nearest")
        ax_g.set_xticks([])
        ax_g.set_yticks([])
        ax_g.set_title(f"{int(hit.sum())}/{len(p_int)} intended patches protected", loc="left")
    axes[0, 0].legend(handles=[Patch(color=C_CUR, label=f"token of frame {t}"), Patch(color=C_OLD, label="token of an older frame")],
                      loc="upper right", fontsize=8, frameon=False, ncol=2, bbox_to_anchor=(1, 1.45))
    axes[0, 1].legend(handles=[Patch(color=C_HIT, label="intended, protected"), Patch(color=C_MISS, label="intended, missed")],
                      loc="upper right", fontsize=8, frameon=False, ncol=1, bbox_to_anchor=(1, 1.5))
    fig.tight_layout()
    path = os.path.join(out, f"anchor_explain_f{t:04d}.png")
    fig.savefig(path, dpi=150)
    print(f"\nfigure -> {path}")


if __name__ == "__main__":
    main()
