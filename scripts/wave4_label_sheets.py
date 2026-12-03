"""Wave 4 labelling sheets (docs/protocol_v4_authorship.md, log 2026-12-03).

Joins the screened block exports into one collection, records each submission under the person who
wrote it (by the contributors' own account, as logged in the protocol), and writes:

* the author's blind labelling workbook (every kept message; rows shuffled with a fixed seed, so the
  order does not follow writers, cards or A/B);
* the second annotator's blind workbook: a seeded 20% sample of the messages, drawn within each
  person so every writer is represented (protocol section 2);
* ``data/wave4/collection.json`` (committed, no texts): the submission -> person table, the habit
  groups used by the declared descriptive checks, the sources, the sample ids and the collection's
  SHA-256.

    uv run --with openpyxl python scripts/wave4_label_sheets.py

Texts stay in data/raw/private/contrib/wave4/ (private, git-ignored).
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from athar.data import contrib  # noqa: E402

PRIVATE = ROOT / "data" / "raw" / "private" / "contrib" / "wave4"
CARDS = ROOT / "contrib" / "scenario_cards.csv"
OUT_JSON = ROOT / "data" / "wave4" / "collection.json"
SEED = 20261203
AGREEMENT_SHARE = 0.20
COLUMNS = ("card_id", "version", "contributor", "text", "comment")

#: screened collection per block and the submission codes taken from it. Block 6: the first export's
#: screening for ADF, SDFG2 and H08 (in the second export H08 would lose 5 messages only as
#: near-duplicates of its own excluded repeat), N18 from the second export.
SOURCES = [
    ("block1_kept.csv", None),
    ("block2_kept.csv", None),
    ("block3_kept.csv", None),
    ("block4_v2_kept.csv", None),
    ("block5_v3_kept.csv", None),
    ("block6_kept.csv", {"ADF", "SDFG2", "H08"}),
    ("block6_v2_kept.csv", {"N18"}),
]

#: person (neutral code, so no clash with earlier writers' codes) -> submission codes, by the
#: contributors' own account (protocol log 2026-12-03)
PERSONS = {
    "W401": ["A1", "B1", "C1", "D1", "DF12", "ADF"],
    "W402": ["P09", "P9", "P8", "C2"],
    "W403": ["H08"],
    "W404": ["NR44", "NSA12", "ADSF1", "SDFG2"],
    "W405": ["N18"],
    "W406": ["B5"],
    "W407": ["P07"],
    "W408": ["PSP12"],
}
#: groups that writing habits separate (protocol log 2026-12-03), for the declared descriptive checks
HABIT_GROUPS = {
    "series 1": ["W401"],
    "series 2 with N18 and B5": ["W402", "W405", "W406"],
    "H08": ["W403"],
    "series 4": ["W404"],
    "P07 with PsP12": ["W407", "W408"],
}


def main() -> int:
    person_of = {code: p for p, codes in PERSONS.items() for code in codes}
    rows, sources = [], []
    for name, only in SOURCES:
        path = PRIVATE / name
        with path.open(encoding="utf-8-sig", newline="") as f:
            got = [r for r in csv.DictReader(f) if only is None or r["contributor"] in only]
        unknown = {r["contributor"] for r in got} - person_of.keys()
        if unknown:
            sys.exit(f"{name}: codes with no person {sorted(unknown)}; nothing written")
        sources.append({"file": name, "codes": sorted({r["contributor"] for r in got}), "messages": len(got)})
        for r in got:
            rows.append({**r, "comment": r["contributor"], "contributor": person_of[r["contributor"]]})

    seen = Counter((r["contributor"], r["card_id"], r["version"]) for r in rows)
    dup = [k for k, n in seen.items() if n > 1]
    if dup:
        sys.exit(f"a person wrote the same card version twice: {dup[:5]}; nothing written")

    rng = random.Random(SEED)
    rng.shuffle(rows)
    collection = PRIVATE / "wave4_collection.csv"
    with collection.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows({k: r[k] for k in COLUMNS} for r in rows)

    author_sheet = PRIVATE / "wave4_label_author.xlsx"
    res = contrib.import_contributions(collection, CARDS, author_sheet, multi_writer=True)
    if res["skipped"]:
        sys.exit(f"import skipped rows: {res['skipped'][:5]}")

    sheet_csv = PRIVATE / "wave4_unlabelled.csv"
    contrib.import_contributions(collection, CARDS, sheet_csv, multi_writer=True)
    with sheet_csv.open(encoding="utf-8-sig", newline="") as f:
        sheet = list(csv.DictReader(f))
    by_person: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in sheet:
        by_person[r["contributor"]].append(r)
    sample_ids: list[str] = []
    for p in sorted(by_person):
        items = sorted(by_person[p], key=lambda r: r["id"])
        k = round(len(items) * AGREEMENT_SHARE)
        sample_ids += [r["id"] for r in rng.sample(items, k)]
    chosen = set(sample_ids)
    sample_rows = [r for r in sheet if r["id"] in chosen]  # keeps the shuffled order
    contrib.labelling_workbook(sample_rows, PRIVATE / "wave4_label_second.xlsx")

    per_person = Counter(r["contributor"] for r in sheet)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({
        "protocol": "docs/protocol_v4_authorship.md",
        "status": "collected and screened; not labelled",
        "seed": SEED,
        "persons": {p: {"submission_codes": PERSONS[p], "messages": per_person[p]} for p in PERSONS},
        "persons_basis": "the contributors' own account (protocol log 2026-12-03)",
        "habit_groups": HABIT_GROUPS,
        "sources": sources,
        "messages": len(sheet),
        "families": len({r["family_id"] for r in sheet}),
        "pairs": len({r["pair_id"] for r in sheet if r["pair_id"]}),
        "agreement_sample": {"share": AGREEMENT_SHARE, "drawn": "within each person", "ids": sorted(sample_ids)},
        "collection_sha256": hashlib.sha256(collection.read_bytes()).hexdigest(),
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    print(f"{len(sheet)} messages, {len(per_person)} persons, {len({r['family_id'] for r in sheet})} families")
    print("per person:", dict(sorted(per_person.items())))
    print(f"author sheet: {author_sheet.relative_to(ROOT)}")
    print(f"second annotator: {len(sample_rows)} messages -> {(PRIVATE / 'wave4_label_second.xlsx').relative_to(ROOT)}")
    print(f"wrote {OUT_JSON.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
