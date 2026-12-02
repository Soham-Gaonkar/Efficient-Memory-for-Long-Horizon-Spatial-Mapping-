"""
Benchmark runner for variant "qlora_clip" (B14c control, adapter from research/train_qlora_clip.py). Same as
research/run_qlora.py but loads research/weights/qlora_B14c.pt. 7-Scenes protocol only. Used by slurm/pack_array.sh
via RUNNER=research/run_qlora_clip.py.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_ablation as ra  # noqa: E402
import anchor_variants as av  # noqa: E402
import qlora as ql  # noqa: E402
import train_qlora_clip as tc  # noqa: E402


def register():
    if getattr(av, "_qlora_clip_registered", False):
        return
    av.VARIANTS = tuple(av.VARIANTS) + ("qlora_clip",)
    orig_install = av.install

    def _install(model, variant, seed=0, check=False):
        if variant == "qlora_clip":
            return ql.install(model, variant, seed=seed, check=check, path=tc.ADAPTER_CLIP)
        return orig_install(model, variant, seed=seed, check=check)
    av.install = _install
    av._qlora_clip_registered = True


def main():
    register()
    for f in tc.EXTRA_CODE_CLIP:
        if f not in ra.CODE_FILES:
            ra.CODE_FILES.append(f)
    ra.main()


if __name__ == "__main__":
    main()
