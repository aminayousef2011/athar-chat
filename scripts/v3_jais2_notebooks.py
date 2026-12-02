"""Post hoc (RQ3 on a second set of new writers): the two Kaggle notebooks that score S4 Jais 2 8B
(6-shot) and the frozen S7 Jais 2 + QLoRA adapters on the v3 set.

    uv run python scripts/v3_jais2_notebooks.py

Same settings as the natural-set runs 3 and 5 (scripts/natural_run_notebooks.py: same notebook, same
GATE_TAU, same frozen S7 adapters checked by SHA-256); only the evaluation manifest changes, to
data/v3/manifest.json. The kit must then contain the v3 texts (scripts/build_kaggle_kit.py adds
them; run it with --v3 so it refuses to build without them), so upload it as a **private** Kaggle dataset.

v3 was labelled and locked on 2026-11-06 and these systems were frozen in October, so nothing is
tuned on v3; the analysis is still post hoc (decided after the v3 results were known) and is
reported as exploratory. Output: dist/v3_runs/run3_s4_jais2_v3.ipynb and run5_s7_v3.ipynb.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import natural_run_notebooks as nat  # noqa: E402

OUT = nat.ROOT / "dist" / "v3_runs"
V3 = {**nat.COMMON,
      "EVAL_MANIFEST = MANIFEST": 'EVAL_MANIFEST = f"{KIT}/data/v3/manifest.json"   # v3 set (post hoc RQ3)',
      # several attached datasets (an older kit, the S7 adapters) can hold a wheel; the last path in
      # sort order may be a kit without the v3 texts, so take only a kit that holds them
      "WHEEL = _wheels[-1]": (
          '_v3 = [w for w in _wheels if os.path.isfile(os.path.join(os.path.dirname(w), '
          '"data", "raw", "private", "v3", "v3.jsonl"))]\n'
          'print("kits found:", [os.path.dirname(w) for w in _wheels])\n'
          'if not _v3:\n'
          '    raise FileNotFoundError("no attached kit holds data/raw/private/v3/v3.jsonl: attach the kit built "\n'
          '                            "with `build_kaggle_kit.py --v3` (latest version). Kits seen: "\n'
          '                            + ", ".join(os.path.dirname(w) for w in _wheels))\n'
          'WHEEL = _v3[-1]')}
RUNS = {"run3_s4_jais2_v3": nat.RUNS["run3_s4_jais2"], "run5_s7_v3": nat.RUNS["run5_s7"]}


def main() -> int:
    sys.path.insert(0, str(nat.ROOT / "src"))
    from athar.data.split import load_split

    try:   # the notebooks are useless without the v3 texts: check them (and their hash) here first
        n = len(load_split(nat.ROOT / "data/v3/manifest.json", "test", unlock_test=True))
    except Exception as e:  # noqa: BLE001  (missing file or hash mismatch: say which, write nothing)
        sys.exit(f"v3 texts not usable on this computer ({type(e).__name__}: {e}); nothing written. "
                 "Run this where data/raw/private/v3/v3.jsonl is, then "
                 "`uv run python scripts/build_kaggle_kit.py --v3`.")
    print(f"v3 texts found and verified against data/v3/manifest.json: {n} items")
    nb = json.loads(nat.SRC.read_text(encoding="utf-8"))
    built = {name: nat.configure(nb, {**V3, **extra}, name) for name, extra in RUNS.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, out in built.items():
        path = OUT / f"{name}.ipynb"
        path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        print("wrote", path.relative_to(nat.ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
