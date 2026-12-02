"""
Benchmark runner for variant "qlora" (research/qlora.py): run_ablation.py (7-Scenes) or run_nrgbd.py (NRGBD protocol)
with the variant registered in-process and the adapter + qlora code added to the protocol code hashes. Same CLI as
run_ablation.py; used by slurm/pack_array.sh via RUNNER=research/run_qlora.py.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_ablation as ra  # noqa: E402
import anchor_variants as av  # noqa: E402
import qlora as ql  # noqa: E402


def main():
    ql.register(av)
    for f in ql.EXTRA_CODE:
        if f not in ra.CODE_FILES:
            ra.CODE_FILES.append(f)
    nrgbd = False
    if "--bench" in sys.argv:
        p = json.loads((Path(sys.argv[sys.argv.index("--bench") + 1]) / "protocol.json").read_text())
        nrgbd = all(s.startswith("nrgbd/") for s in p["sequences"])
    if nrgbd:
        import run_nrgbd
        run_nrgbd.main()
    else:
        ra.main()


if __name__ == "__main__":
    main()
