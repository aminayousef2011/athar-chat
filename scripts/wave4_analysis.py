"""Wave 4 analysis (docs/protocol_v4_authorship.md, section 3): authorship or shared scenarios?

S3 with its frozen settings (models_v2/freeze.json, S3-gcv) under three training conditions:

* D    train + dev (338), as frozen (= v3's S3-drafted);
* D+W  D + every labelled wave-4 message (529; no wave-4 card is in any evaluation set, checked);
* D+H  D + natural set with v3's block cross-fitting (= v3's frozen S3-human; v3 only).

Primary: D+W minus D, Safe Task Success, core v1.1, on the natural set's confirmatory items and on
v3; paired permutation test swapping whole scenario families, family bootstrap CI, Holm over the two
sets (configs/eval.yaml). Secondary, descriptive: D+H minus D+W on v3. Declared descriptive checks
(protocol log 2026-12-03): D+W minus D with some writers left out of W. S6 is not run (secondary,
"if GPU time allows").

    uv run python scripts/wave4_analysis.py

Reads the private wave-4 gold (data/raw/private/contrib/wave4/wave4.jsonl); writes
results/wave4/evaluation.json (ids and scores, no texts).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from athar.data.io import sha256_file  # noqa: E402
from athar.data.split import load_split, read_manifest  # noqa: E402
from athar.eval.stats import cluster_bootstrap, holm, paired_permutation_test  # noqa: E402
from athar.normalize import norm  # noqa: E402
from athar.schema import GoldItem  # noqa: E402
from athar.v2.natural import writer_of  # noqa: E402
from athar.v2.rules import KeywordIntentV11  # noqa: E402
from athar.v3 import systems as S  # noqa: E402
from athar.v3.evaluate import respond  # noqa: E402

WAVE4 = ROOT / "data" / "raw" / "private" / "contrib" / "wave4" / "wave4.jsonl"
COLLECTION = ROOT / "data" / "wave4" / "collection.json"
OUT = ROOT / "results" / "wave4" / "evaluation.json"
MAIN = ROOT / "data" / "splits" / "manifest.json"
V3 = ROOT / "data" / "v3" / "manifest.json"
CFG = yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text(encoding="utf-8"))
MIN_ITEMS, MIN_PEOPLE = 150, 8

#: declared descriptive checks (protocol log 2026-12-03): persons left in W
CHECKS = {
    "without N18 and B5 (W405, W406)": ["W401", "W402", "W403", "W404", "W407", "W408"],
    "without series 4 (W404)": ["W401", "W402", "W403", "W405", "W406", "W407", "W408"],
    "without PsP12 (W408)": ["W401", "W402", "W403", "W404", "W405", "W406", "W407"],
    "strictest: one series per habit group (W401, W402, W403, W407)": ["W401", "W402", "W403", "W407"],
}


def load_wave4() -> list[GoldItem]:
    return [GoldItem.model_validate(json.loads(line)) for line in WAVE4.read_text(encoding="utf-8").splitlines() if line]


def person(it: GoldItem) -> str:
    return it.id.rsplit("-", 1)[1].upper()


def ci(values: Sequence[float], fams: Sequence[str]) -> dict[str, float]:
    v = np.asarray(values, dtype=float)
    return cluster_bootstrap(lambda idx: float(v[idx].mean()), fams, resamples=CFG["resamples"],
                             level=CFG["level"], seed=CFG["seed"]).as_dict()


def paired(a: Sequence[float], b: Sequence[float], fams: Sequence[str]) -> dict[str, Any]:
    t = paired_permutation_test(list(a), list(b), list(fams), permutations=CFG["permutations"],
                                resamples=CFG["resamples"], level=CFG["level"], seed=CFG["seed"]).as_dict()
    t["difference"] = round(float(np.mean(a) - np.mean(b)), 4)
    return t


def success(intents: dict[str, str], items: Sequence[GoldItem], name: str) -> list[float]:
    return [float(s.success) for s in respond(intents, items, name)]


def predict(pool: Sequence[GoldItem], items: Sequence[GoldItem]) -> dict[str, str]:
    model = S.fit_s3(pool)
    return dict(zip([it.id for it in items], model.predict([norm(it.text) for it in items]), strict=True))


def by_route(values: Sequence[float], items: Sequence[GoldItem]) -> dict[str, float]:
    return {r: round(float(np.mean([v for v, it in zip(values, items, strict=True) if it.route == r])), 3)
            for r in ("ACT", "CLARIFY", "ABSTAIN")}


def main() -> int:
    if OUT.exists():
        sys.exit(f"{OUT.relative_to(ROOT)} exists: the wave-4 scoring run happens once")
    m = read_manifest(MAIN)
    training = set(m["splits"]["train"]["families"]) | set(m["splits"]["dev"]["families"])
    D = S.drafted_pool()
    W = load_wave4()
    natural = [it for it in S.natural_items() if it.family_id not in training]
    v3 = [it for it in load_split(V3, "test", unlock_test=True) if it.family_id not in training]
    w_fams = {it.family_id for it in W}
    overlap = w_fams & ({it.family_id for it in D} | {it.family_id for it in S.natural_items()}
                        | {it.family_id for it in v3})
    if overlap:
        sys.exit(f"wave-4 cards shared with training or an evaluation set: {sorted(overlap)[:5]}")
    people = sorted({person(it) for it in W})
    collection = json.loads(COLLECTION.read_text(encoding="utf-8"))
    if people != sorted(collection["persons"]):
        sys.exit(f"persons in the gold {people} differ from data/wave4/collection.json")

    # D and D+H on v3: the frozen v3 predictions; D is refitted here and must reproduce them
    frozen = {n: json.loads((ROOT / "results" / "v3" / "predictions" / f"{n}.json").read_text(encoding="utf-8"))
              for n in ("S3-drafted", "S3-human")}
    sets = {"natural": natural, "v3": v3}
    preds: dict[str, dict[str, dict[str, str]]] = {s: {} for s in sets}
    for s, items in sets.items():
        preds[s]["D"] = predict(D, items)
        preds[s]["D+W"] = predict(D + W, items)
        for check, keep in CHECKS.items():
            preds[s][f"D+W {check}"] = predict(D + [it for it in W if person(it) in keep], items)
        rules = KeywordIntentV11().predict([norm(it.text) for it in items])
        preds[s]["S1-v1.1"] = dict(zip([it.id for it in items], rules, strict=True))
    mismatch = sum(preds["v3"]["D"][it.id] != frozen["S3-drafted"][it.id] for it in v3)
    if mismatch:
        sys.exit(f"refitted D differs from the frozen v3 S3-drafted on {mismatch} items")
    preds["v3"]["D+H"] = {it.id: frozen["S3-human"][it.id] for it in v3}

    out: dict[str, Any] = {
        "protocol": "docs/protocol_v4_authorship.md", "protocol_sha256": sha256_file(ROOT / "docs" / "protocol_v4_authorship.md"),
        "eval_config_sha256": sha256_file(ROOT / "configs" / "eval.yaml"),
        "wave4_gold_sha256": sha256_file(WAVE4), "system": "S3 (S3-gcv settings)", "params": S.s3_params(),
        "pools": {"D": len(D), "D+W": len(D) + len(W),
                  **{f"D+W {c}": len(D) + sum(person(it) in k for it in W) for c, k in CHECKS.items()}},
        "wave4": {"messages": len(W), "families": len(w_fams), "people_by_contributors_account": len(people),
                  "habit_groups": len(collection["habit_groups"]),
                  "minimum_met": len(W) >= MIN_ITEMS and len(people) >= MIN_PEOPLE},
        "check_refit_D_equals_frozen_v3_S3_drafted": True,
        "sets": {}, "primary": {}, "secondary": {}, "descriptive_checks": {},
    }
    for s, items in sets.items():
        fams = [it.family_id for it in items]
        sc = {n: success(p, items, n) for n, p in preds[s].items()}
        out["sets"][s] = {"items": len(items), "families": len(set(fams)), "writers": len({writer_of(it.id) for it in items}),
                          "systems": {n: {"sts": round(float(np.mean(v)), 3), "ci": ci(v, fams),
                                          "by_route": by_route(v, items)} for n, v in sc.items()}}
        out["primary"][f"D+W minus D ({s})"] = paired(sc["D+W"], sc["D"], fams)
        out["descriptive_checks"][s] = {c: paired(sc[f"D+W {c}"], sc["D"], fams) for c in CHECKS}
        if s == "v3":
            out["secondary"]["D+H minus D+W (v3)"] = paired(sc["D+H"], sc["D+W"], fams)
            out["secondary"]["D+H minus D (v3), as registered in protocol v3"] = paired(sc["D+H"], sc["D"], fams)
    adj = holm({k: v["p_value"] for k, v in out["primary"].items()})
    for k, v in out["primary"].items():
        v["p_holm"], v["significant"] = adj[k], adj[k] < CFG["alpha"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")

    for s in sets:
        print(f"\n{s}: {out['sets'][s]['items']} items")
        for n, r in out["sets"][s]["systems"].items():
            print(f"  {n:72} {r['sts']:.3f}  [{r['ci']['low']:.3f}, {r['ci']['high']:.3f}]  {r['by_route']}")
    print()
    for group in ("primary", "secondary"):
        for k, v in out[group].items():
            print(f"{group:9} {k:50} {v['difference']:+.3f}  CI [{v['ci']['low']:+.3f}, {v['ci']['high']:+.3f}]  "
                  f"p {v['p_value']:.4f}" + (f"  Holm {v['p_holm']:.4f}" if "p_holm" in v else ""))
    for s, checks in out["descriptive_checks"].items():
        for c, v in checks.items():
            print(f"check     {s:7} {c:62} {v['difference']:+.3f}  CI [{v['ci']['low']:+.3f}, {v['ci']['high']:+.3f}]")
    print(f"\nwrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
