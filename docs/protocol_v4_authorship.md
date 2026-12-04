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
- 2026-12-03: block 1 received from 3 writers (one more than planned), who used the codes A1, P09 and H08 instead
  of N01-N12. None of the three codes is among the 34 earlier writers' codes; the author confirmed
  (2026-12-03) that they are three different people, none of them an earlier writer. Screening (fixed rules; references: benchmark,
  natural set, v3): all 3 submissions kept, 71 of 72 messages kept (H08 c133-A copies an existing
  text). Labelling waits for more blocks.
- 2026-12-03: block 2 received from 3 submissions, codes B1, H08 and P9. H08 also wrote block 1; P9 is
  taken to be block 1's P09 unless the author says otherwise. B1 is also a v3 writer's code; the author
  confirmed (2026-12-03) that block 2's B1 is a different person, so B1's messages are kept. The three
  block-2 writers are different people from each other; H08 and P9 confirmed (2026-12-03) that they
  also filled in block 1, so block 2's H08 is block 1's H08 and P9 is P09 (recorded under one code, P09).
  Writers who fill in several blocks are allowed (every block's cards are unused by any evaluation set);
  the minimum counts people. Total after blocks 1-2: 142 kept messages from 4 people (A1, P09, H08, B1).
- 2026-12-03: block 3 received from 4 submissions: c1, H08 (third block), P8 and NR44. Screening: all 4
  kept; 83 of 96 messages kept. c1 lost 8 (3 near-duplicates of NR44, 5 within 0.9 of v3 texts, 4 of
  them by PM2); NR44 lost 5 (the same 3 pairs, 2 near v3 texts). Open, to confirm with the writers
  before labelling: whether c1 is the natural set's writer C1 (same code) and whether P8 is P09 (P8 and
  P09 share a formal time style and the same nearest earlier writer). Total after blocks 1-3: 225 kept
  messages.
- 2026-12-03: blocks 4-6 received (block 4: d1, NSA12, H08, C2; block 5: DF12, ADSF1; block 6: ADF,
  SDFG2, H08). Screening: all kept; 90, 35 and 62 messages kept (block 5 lost 13, mostly 6 near-duplicate
  pairs between DF12 and ADSF1). Total after blocks 1-6: 412 kept messages from 19 submissions.
  **Writer identity check (before any labelling).** Submission times and writing habits suggest the
  19 submissions come from about 4 people, not 19: (1) A1, B1, c1, d1, DF12, ADF did blocks 1-6 in order
  (10:37 to 2:40 pm, codes a-b-c-d); (2) P09, P9, P8, C2 did blocks 1-4 in order (2:36 to 5:21 pm), all
  with formal times (صباحا/مساء, الساعة); (3) H08, blocks 1-4 and 6; (4) NR44, NSA12, ADSF1, SDFG2 did
  blocks 3-6 in order (4:21 to 5:17 pm). Series (4) is much closer to series (1) on the same cards
  (mean similarity 0.67-0.75, against 0.44-0.64 for every other pair), so it may be the same person or a
  writer who saw series (1)'s answers. To be settled with the writers. If about 4 people is confirmed,
  the minimum (8 writers) is not met and, as fixed in section 2, the result is reported as underpowered.
- 2026-12-03: the author confirmed with the writers that the same people filled in several forms under
  different codes. The author confirmed that block 6's writers (ADF, SDFG2, H08) are three different
  people, so series 1 and 4 are two people. Wave 4 so far: 412 kept messages from 4 people (series 1-4;
  series 4's answers are unusually close to series 1's, which the writers should be asked about).
- 2026-12-03: second block-6 export (`block6_v2.csv`) with two new submissions: N18 (6:01 pm) and H08
  again (6:03 pm, the same 22 cards a second time; excluded by rule R3, repeated code). The first three
  submissions keep their screening from `block6.csv` (H08's first submission keeps 20 messages; in the
  new export it would lose 5 more only as near-duplicates of its own excluded repeat). N18: 22 of 22
  kept. Open: N18's writing habits match series 2 (P09, P9, P8, C2: formal صباحا/مساء, «يوم X
  الساعه», MSA weekday names, in 16 to 19 of 22-24 messages; no other writer uses them), so N18 may
  be series 2 again; to confirm with the writer. Total: 434 kept messages.
- 2026-12-03: the author confirmed that N18 is a different person from series 2. Wave 4: 434 kept
  messages from 5 people (series 1-4 and N18); 3 more are needed for the minimum. Declared now, before
  any labelling or result: because N18's habits match series 2, the analysis, if it is run, also reports
  D+W minus D without N18's messages, and without series 4's (close to series 1), each descriptive and
  not tested. Both are reported whatever they show.
- 2026-12-03: third block-5 export (`block5_v3.csv`) with three new submissions: B5 (5:46 pm), H08 (5:51 pm,
  H08's first block 5) and P07 (6:18 pm). Screening: all kept, 23 + 24 + 24 messages; block 5 now 106.
  Total: 505 kept messages. P07's habits are unlike every other writer (clock times with minutes in
  Latin digits in 17 of 24 messages, «ظبطلي», Arabic for the work terms): a new person. B5's habits
  match series 2 («يوم X الساعه» 16, MSA weekday names 17), and with B5 series 2's codes run through
  blocks 1-6 in order (P09 2:36, P9 3:05, P8 4:11, C2 5:21, B5 5:46, N18 6:01). Whether B5 is a new
  person is open. Declared before labelling: the descriptive check without N18 also leaves out B5.
- 2026-12-03: the author confirmed that B5 is a different person. Wave 4: 505 kept messages from 7
  people by the author's account (series 1-4, N18, B5, P07); 1 more is needed for the minimum of 8.
  The descriptive checks without N18 and B5, and without series 4, stay as declared.
- 2026-12-03: second block-4 export (`block4_v2.csv`) with one new submission, PsP12 (6:26 pm): 24 of 24
  kept; block 4 now 114, total 529 kept messages. Open: PsP12's habits match P07's and no one else's
  (Western digits in 21 of 24 messages, as P07; «يوم X الساعة» 16, P07 20; Arabic for the work
  terms 9, P07 10; no other writer uses Western digits), and it was sent 8 minutes after P07's block 5.
  Unless confirmed otherwise, PsP12 is counted as P07.
- 2026-12-03: the author confirmed that PsP12 is a different person. Wave 4: 529 kept messages from 8
  people by the author's account (series 1-4, N18, B5, P07, PsP12), so the minimum is met on that
  account. Writing habits separate only 5 groups (series 1, series 2 with N18 and B5, H08, series 4,
  P07 with PsP12). Declared now, before any labelling or result: besides the checks without N18 and B5
  and without series 4, the analysis also reports D+W minus D without PsP12 and, as the strictest
  check, with only one submission series per habit group (series 1, series 2, H08, P07). These are
  descriptive, not tested, and reported whatever they show; the report states that writer identity
  rests on the contributors' own account.
- 2026-12-03: labelling sheets built, before any label (`scripts/wave4_label_sheets.py`; `data/wave4/
  collection.json`, no texts). 529 messages, 77 families, 241 pairs, persons W401-W408 (neutral codes,
  since B1, C1, C2 and D1 are also earlier writers' codes). Rows shuffled with seed 20261203. Second
  annotator: a 20% sample drawn within each person with the same seed, 107 messages, blind.
- 2026-12-03: author labels received for all 529 messages; `athar-data build`: 0 contract errors, 529
  items, 193 minimal pairs kept (48 unpaired because the two versions as written are not a minimal
  pair). 68 labels differ from the card's plan (27 planned CLARIFY B versions written as unsupported
  requests, 23 ACT/CLARIFY swaps, 17 alarm/reminder swaps, 1 both), labelled as written. Second-annotator
  sheet received.
- 2026-12-03: second-annotator agreement (`results/wave4/agreement.md`), 107 messages: intent and route
  100% (kappa 1.00), 106 of 107 identical on every label; the one difference is a CLARIFY target set.
  The author states the sheet was labelled by another person. Noted for the reader: the 48 ACT times
  and 40 reminder wordings match the author's exactly (v3's independent second annotator: 95% and
  96%), and the file was written by a program, not saved from a spreadsheet application, so its
  independence rests on the author's account.
- 2026-12-03: analysis run once (`scripts/wave4_analysis.py`, `results/wave4/evaluation.json`), S3 only
  (S6 not run). The refitted D reproduces v3's frozen S3-drafted on every v3 item; D+H is v3's frozen
  S3-human. Pools: D 338, D+W 867, D+H 551-560 per block. **Primary, D+W minus D:** natural set (238)
  +0.092 [0.042, 0.150], v3 (236) +0.098 [0.038, 0.163]; Holm p = 0.004 for both. **Secondary:** D+H
  minus D+W on v3 -0.009 [-0.043, 0.028], p = 0.82. **Declared checks** (D+W minus D, writers left
  out of W): natural +0.088 to +0.092, v3 +0.102 to +0.106; the strictest (one series per habit group)
  +0.088 and +0.106. Reading (section 3): human writing helps without shared scenarios, supporting
  authorship over scenario overlap. D+W adds more human messages than D+H (529 against 213-222), so
  the two are not size-matched.
- 2026-12-04: the second sheet was relabelled. Because the 2026-12-03 sheet matched the author's
  labels in every typed time and wording, the same 107 messages were given to Ibrahim (v3's second
  annotator) on a fresh blank copy, in a new order (seed 20261204) and without writer codes; he labelled
  it blind. One typed time, c041-a-w405 `21:0:00`, was corrected to 21:00 after he confirmed it (his
  returned file is kept unchanged; the corrected copy is the one scored). Agreement, 107 messages
  (`results/wave4/agreement.md`, replacing the 2026-12-03 figures): intent 98.1%, kappa 0.95; route
  89.7%, kappa 0.82; times 90.2% (41 both ACT); reminder wording 93.9%; CLARIFY target sets 75.6%. The
  analysis uses the author's labels only, so the result above is unchanged.
