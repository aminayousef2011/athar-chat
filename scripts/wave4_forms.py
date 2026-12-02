"""Wave 4 (docs/protocol_v4_authorship.md): Google Forms for the 77 scenario cards that no split,
the natural set or v3 uses, so human-written training data can be tested without sharing a
scenario with any evaluation set.

    uv run python scripts/wave4_forms.py          # -> contrib/make_forms_wave4.gs

Six blocks (each about 24 messages, 10-15 minutes); every block goes to two new writers. The cards
are checked here, so the script refuses if any of them is in a split, the natural set or v3.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from athar.data import contrib  # noqa: E402

CARDS = ROOT / "contrib" / "scenario_cards.csv"
OUT = ROOT / "contrib" / "make_forms_wave4.gs"
PEOPLE = 6   # blocks; two writers per block


def unused_cards() -> set[str]:
    """Card ids whose family is in no split of the main manifest, the natural set or v3."""
    m = json.loads((ROOT / "data/splits/manifest.json").read_text(encoding="utf-8"))
    used = {f for v in m["splits"].values() for f in v["families"]}
    used |= {json.loads(line)["family_id"]
             for line in (ROOT / "data/natural/natural.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}
    used |= set(json.loads((ROOT / "data/v3/manifest.json").read_text(encoding="utf-8"))["splits"]["test"]["families"])
    with CARDS.open(encoding="utf-8-sig", newline="") as f:
        cards = list(csv.DictReader(f))
    return {c["card_id"] for c in cards if f"fam-{c['card_id']}" not in used}


def main() -> int:
    ids = unused_cards()
    if len(ids) != 77:
        sys.exit(f"expected the 77 unused cards, found {len(ids)}: the splits changed; nothing written")
    n = contrib.form_script(CARDS, OUT, wave="4", people=PEOPLE, card_ids=ids,
                            intro=contrib.FORM_INTRO_NATURAL, relative=True, consent=contrib.CONSENT_PUBLIC)
    print(f"wrote {OUT.relative_to(ROOT)}: {n['forms']} forms, {n['requests']} requests per full pass "
          f"({len(ids)} cards); give each form to two new writers")
    return 0


if __name__ == "__main__":
    sys.exit(main())
