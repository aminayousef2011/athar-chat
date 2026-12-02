# Protocol v4: is it human authorship, or shared scenarios? (declared 2026-12-02, before collection)

**Status:** declared before any wave-4 message exists. Exploratory follow-up to Finding 2; it changes
no registered result.

## 1. Question

Finding 2: adding human-written messages to training raised S3 and S6 on v3 by about 0.09 STS. But
every human training message was written for one of the 71 test scenarios, the same pool as v3 (by
block cross-fitting, never a v3 message's own card; protocol v3, section 4.1), while the drafted
data come from the training scenarios. Authorship and scenario source therefore change together.

**Q.** Do human-written messages help when they share **no** scenario with the evaluation sets?

## 2. Data: wave 4

- **Cards.** The 77 cards of `contrib/scenario_cards.csv` whose family is in no split, the natural set
  or v3 (65 ACT+CLARIFY pairs, 12 ABSTAIN; 53 project management, 24 general). The generator
  (`scripts/wave4_forms.py`) checks this and refuses otherwise.
- **Forms.** Six blocks (about 24 messages, 10-15 minutes), same intro and typing-moment display as
  wave 2b; consent includes publication under CC BY 4.0 (`contrib.CONSENT_PUBLIC`).
- **Writers.** New native Egyptian Arabic speakers: not the author, not any of the 34 earlier
  writers. Codes `N01`-`N12`; each block goes to two writers (target 12 writers, about 284 messages).
- **Screening.** The wave-2 rules (`athar-data check-contrib`, with the existing training, natural and
  v3 texts as references for near-duplicates), fixed now and applied before labelling.
- **Labels.** The author labels every kept message under the frozen contract and annotation guide;
  a second native speaker labels a seeded 20% sample blind, and intent and route kappa are reported.
- **Minimum size.** At least 150 kept messages from at least 8 writers; otherwise the result is
  reported as underpowered and not interpreted.

## 3. Systems and comparison

S3 (word + character TF-IDF, logistic regression) with its frozen settings (`models_v2/freeze.json`);
S6 MARBERTv2 with its registered recipe if GPU time allows (secondary).

| Condition | Training data |
|---|---|
| D | train + dev as frozen (338: drafted and author) |
| D+W | D + wave 4 (human, no shared scenario) |
| D+H | D + natural set (human, test-scenario pool), as registered for v3 |

**Primary comparison: D+W minus D**, Safe Task Success, core v1.1, on the natural set (238) and on v3
(236, if its texts are available), with no cross-fitting needed for D+W because wave 4 shares no card
with either set. Family-level paired permutation test and bootstrap CI (configs/eval.yaml), Holm over
the two sets. Secondary, descriptive: D+H minus D+W (scenario overlap given human authorship), on v3.

**Reading.** D+W clearly above D: human writing helps without shared scenarios, supporting
authorship. D+W near D while D+H is above: the earlier gain came from scenario overlap. Both
outcomes are reported, whatever they are.

## 4. Fixed now

Cards, forms, screening rules, labelling procedure, systems, comparisons, test and minimum size are
fixed by this document and the commit that adds it. Any change is logged below with a date and reason.

## Log

- 2026-12-02: declared; forms generated (`contrib/make_forms_wave4.gs`).
