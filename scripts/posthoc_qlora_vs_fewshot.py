"""Post hoc: the proposal's primary hypothesis. Does supervised adaptation (QLoRA, S7) beat
few-shot prompting (S4) of the same base model, Jais 2 8B?

The course proposal's primary comparison was a LoRA-adapted Jais 2 against an eight-example
few-shot Jais 2. The project kept both systems (as intent recognizers inside the shared pipeline:
S4 Jais 2 with 6 examples and prior calibration, S7 Jais 2 + QLoRA over seeds 0-2), but the
registered hypotheses moved to rules vs classifiers. Nothing is rerun: the script reads the stored
per-item outputs that :mod:`scripts.posthoc_llm_vs_rules` reads, and applies the pre-registered
machinery (configs/eval.yaml: family-level paired randomization test, family bootstrap CI, same
seed), Holm over the two sets. Exploratory, and labelled so in the report.

    uv run python scripts/posthoc_qlora_vs_fewshot.py   # -> results/posthoc/qlora_vs_fewshot.json

A third set, v3 (17 further writers), is added when its two Kaggle runs are stored under
results/v3/kaggle/ (scripts/v3_jais2_notebooks.py); Holm is then over the three sets. With v3,
a descriptive reference is added (not in the declared plan, so unadjusted): S7 and S4 minus the
keyword rules S1 on v3, S1 scored here with the same core v1.0 as the notebooks (its v3 texts are
private, so this part runs only where data/raw/private/v3/v3.jsonl exists; the stored JSON keeps it).

Both systems ran in the same numeric format (4-bit nf4 weights, fp32 compute) with the same core
v1 extractor and policy, so a difference comes from the adaptation only. S7 is the per-item mean
over its three seeds.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import posthoc_llm_vs_rules as base  # noqa: E402  (same loaders and seed-mean rule)

from athar.eval.stats import holm, paired_permutation_test  # noqa: E402

ROOT = base.ROOT
OUT = ROOT / "results/posthoc/qlora_vs_fewshot.json"
V3_S4 = "results/v3/kaggle/3-s4-jais2/s4_results/jais2-8b.json"
V3_S7 = [f"results/v3/kaggle/5-s7/s4_results/s7_jais2_qlora_s{i}_test.json" for i in range(3)]


def compare(fewshot: dict[str, dict[str, Any]], qlora: dict[str, dict[str, Any]],
            cfg: dict[str, Any]) -> dict[str, Any]:
    ids = sorted(set(fewshot) & set(qlora))
    for k in ids:
        if (fewshot[k]["gold_route"], fewshot[k]["gold_intent"]) != (qlora[k]["gold_route"], qlora[k]["gold_intent"]):
            sys.exit(f"gold of {k} differs between the two systems")
    fams = [fewshot[k]["family_id"] for k in ids]
    a = [float(qlora[k]["success"]) for k in ids]
    b = [float(fewshot[k]["success"]) for k in ids]
    t = paired_permutation_test(a, b, fams, permutations=cfg["permutations"],
                                resamples=cfg["resamples"], level=cfg["level"], seed=cfg["seed"])
    by_route: dict[str, dict[str, float]] = {}
    for route in ("ACT", "CLARIFY", "ABSTAIN"):
        r_ids = [k for k in ids if fewshot[k]["gold_route"] == route]
        by_route[route] = {"n": len(r_ids),
                           "S4 few-shot": float(np.mean([fewshot[k]["success"] for k in r_ids])),
                           "S7 QLoRA": float(np.mean([qlora[k]["success"] for k in r_ids]))}
    return {"n": len(ids), "families": len(set(fams)),
            "S4 Jais 2 8B few-shot": {"sts": float(np.mean(b)),
                                      "unsafe_execution_rate": float(np.mean([base.unsafe(fewshot[k]) for k in ids]))},
            "S7 Jais 2 + QLoRA (3 seeds)": {"sts": float(np.mean(a)),
                                            "unsafe_execution_rate": float(np.mean([base.unsafe(qlora[k]) for k in ids]))},
            "by_gold_route": by_route,
            "S7 minus S4": t.as_dict()}


def rules_reference_v3(fewshot: dict[str, dict[str, Any]], qlora: dict[str, dict[str, Any]],
                       cfg: dict[str, Any]) -> dict[str, Any]:
    """S1 (keyword rules, core v1.0, as the natural set's stored S1) on v3, and S7 / S4 minus S1."""
    from athar.data.split import load_split
    from athar.eval import harness as H
    from athar.intent.rules import KeywordIntent

    items = load_split(ROOT / "data/v3/manifest.json", "test", unlock_test=True)
    rep = H.evaluate({"S1": KeywordIntent()}, items, {**cfg, "oracle": False, "comparisons": []})
    s1 = {x["id"]: x for x in rep["systems"]["S1"]["items"]}
    out: dict[str, Any] = {"note": "descriptive, not in the declared plan: unadjusted p; core v1.0 for all three",
                           "S1 keyword rules": {"sts": float(np.mean([float(x["success"]) for x in s1.values()]))}}
    for name, other in (("S7 minus S1", qlora), ("S4 minus S1", fewshot)):
        ids = sorted(set(other) & set(s1))
        t = paired_permutation_test([float(other[k]["success"]) for k in ids], [float(s1[k]["success"]) for k in ids],
                                    [s1[k]["family_id"] for k in ids], permutations=cfg["permutations"],
                                    resamples=cfg["resamples"], level=cfg["level"], seed=cfg["seed"])
        out[name] = {"n": len(ids), **t.as_dict()}
    return out


def main() -> int:
    cfg = yaml.safe_load((ROOT / "configs/eval.yaml").read_text(encoding="utf-8"))
    ref_n = {x["id"] for x in base.load("results/natural/evaluation.json")["systems"]["S1"]["items"]}
    sets = {
        "locked_test": (
            base.items_of("results/s4/7b-others/s4_results/jais2-8b.json", "S4-jais2-8b-6shot-prior"),
            base.seed_mean([f"results/s4/7cd-s7-s8/s4_results/s7_jais2_qlora_s{i}_test.json" for i in range(3)],
                           [f"S7-jais2-qlora-s{i}-prior" for i in range(3)])),
        "natural": (
            base.items_of("results/natural/kaggle/3-s4-jais2/s4_results/jais2-8b.json", "S4-jais2-8b-6shot-prior"),
            base.seed_mean([f"results/natural/kaggle/5-s7/s4_results/s7_jais2_qlora_s{i}_test.json" for i in range(3)],
                           [f"S7-jais2-qlora-s{i}-prior" for i in range(3)])),
    }
    if all((ROOT / f).exists() for f in (V3_S4, *V3_S7)):   # post hoc runs on v3 (optional)
        sets["v3"] = (base.items_of(V3_S4, "S4-jais2-8b-6shot-prior"),
                      base.seed_mean(V3_S7, [f"S7-jais2-qlora-s{i}-prior" for i in range(3)]))
    result: dict[str, Any] = {
        "note": "post hoc, exploratory: the proposal's primary hypothesis (adapted vs few-shot Jais 2); "
                f"Holm over the {len(sets)} sets",
        "config": {k: cfg[k] for k in ("seed", "level", "resamples", "permutations")}}
    for name, (fs, ql) in sets.items():
        if name == "natural":  # the 238 confirmatory items, as everywhere else
            fs, ql = ({k: v for k, v in d.items() if k in ref_n} for d in (fs, ql))
        result[name] = compare(fs, ql, cfg)
    for key, p in holm({k: result[k]["S7 minus S4"]["p_value"] for k in sets}).items():
        result[key]["S7 minus S4"]["p_holm"] = p
    if "v3" in sets and (ROOT / "data/raw/private/v3/v3.jsonl").exists():
        result["v3_vs_rules"] = rules_reference_v3(*sets["v3"], cfg)
    elif OUT.exists() and "v3_vs_rules" in (old := json.loads(OUT.read_text(encoding="utf-8"))):
        result["v3_vs_rules"] = old["v3_vs_rules"]   # kept from the run where the texts were present
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for name in sets:
        r, d = result[name], result[name]["S7 minus S4"]
        print(f"{name}: n={r['n']} families={r['families']} S4 {r['S4 Jais 2 8B few-shot']['sts']:.3f} "
              f"S7 {r['S7 Jais 2 + QLoRA (3 seeds)']['sts']:.3f} diff {d['difference']:+.3f} "
              f"[{d['ci']['low']:+.3f}, {d['ci']['high']:+.3f}] p {d['p_value']:.4f} Holm {d['p_holm']:.4f}")
        for route, v in r["by_gold_route"].items():
            print(f"   {route:8s} n={v['n']:3d}  S4 {v['S4 few-shot']:.3f}  S7 {v['S7 QLoRA']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
