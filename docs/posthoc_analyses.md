# Post hoc analyses (after the locked test run)

The pre-registered protocol ([evaluation_protocol.md](evaluation_protocol.md)) and its deviations
log are part of the freeze: `models/freeze.json` hashes them, and `athar-train verify` fails if they
change. Analyses made **after** the locked test run are therefore recorded here, not in the protocol.

Rules for everything below:
- no frozen system, model, threshold, gold label or locked output is changed;
- nothing here replaces a pre-registered result; the report labels each item *post hoc*;
- every number is produced by a committed script from committed inputs.

## 2026-10-20: review-driven analyses

**Trigger.** An internal review of the results report raised five questions: the test texts look
templated; the family-level statistics may overstate independence; S2/S3 may be over-regularized;
the error analysis' account of the 13 text failures; and how close S1's lexicon is to the test.

**Timing.** All locked runs finished by 2026-10-18 (core) and the 7a/7b/7cd GPU commits. These
analyses read only their stored outputs, the frozen models and the data.

**Script.** `scripts/posthoc_analysis.py` → `results/posthoc/`. Figures: `scripts/make_figures.py`
→ `docs/figures/`.

| Analysis | Output | Finding (details in the report) |
|---|---|---|
| H1-H3 with test items that share a sentence frame treated as dependent (two frame definitions, and frames joined with families) | `template_sensitivity.csv` | Same differences; Holm p rises from 0.002 / 0.005 (families) to 0.05-0.11 (frames) and 0.53 (families + frames joined, 19 clusters) |
| Frame overlap between test and train | `frame_overlap.csv`, `frame_overlap_summary.json` | 59/120 test items reuse a train frame (51 via the author's 37 train items). The oracle shows the same seen/unseen gap as the trained systems, so the gap is the shared extractor, not training exposure |
| S2/S3 regularization (C) sweep; family-grouped 5-fold CV on train+dev as a test-blind selection rule | `regularization_sweep.csv` | Dev selected the most regularized model. Grouped CV would choose S2 C=1 (test STS 0.650) and S3 C=0.3 (0.675): better than frozen, still below S1 (0.767) |
| Shared-core framing fix («عايز / محتاج + تذكير», the «اعمللي» spelling), applied in memory | `extractor_fix.csv`, `extractor_fix_items.csv` | Oracle 0.808 → 0.925; S1 0.767 → 0.883; no item gets worse on train, dev or test |
| Share of in-scope requests containing S1's gold-intent cue | `lexicon_coverage.csv` | train 0.992, dev 0.939, test 1.000 |

**Housekeeping in the same change.** The second annotator's first-pass sheet (the κ source) is
restored to `data/agreement/` byte-identical from commit `5fba0c9`; later revisions and the
discarded first author attempt are moved out of the repository root with READMEs; stale statements
in `data/draft/README.md` and `docs/data_card.md` are corrected.

## 2026-11-05: review-driven analyses, after the natural-phrasing evaluation

**Trigger.** A review of the report asked whether the classifier arm was a fair test of supervised
learning (the S5/S6 encoders were implemented but never reported), why the classifiers were trained
on AI-drafted data when human-written data existed, and which properties of Egyptian Arabic make
the task hard.

**Timing.** After the locked test (2026-10-18) and the locked natural evaluation (2026-11-02). These
analyses read the frozen models and data, fit new models only in memory, and change no frozen
system, split, label or locked output. Report section 9.

| Analysis | Script → output | Finding |
|---|---|---|
| S5 (e5-small + LR) and S6 (MARBERTv2, 5 seeds), fit exactly as `configs/train.yaml` specified on the frozen train split; scored on the locked test and the 238 confirmatory natural items | `scripts/posthoc_encoders_human.py encoders` → `encoders.json`, kept as `encoders_run1.json` (the run the report cites) and `encoders_run2.json` (a full rerun: S5 and S6 seeds 1-4 identical, seed 0 one item different) | S6 ties S1 on the locked test (0.775 ± 0.019 vs 0.767, p = 0.79) but is below it on new writers (0.614 vs 0.718, p = 0.0009), mostly on out-of-scope requests; S5 0.683 / 0.483 |
| Leave-one-writer-out over the 17 contributors: train+dev vs train+dev + other writers' messages vs other writers only, with the held-out writer's scenario families removed from training; hyper-parameters fixed (S2-gcv, S3-gcv, S5 C = 1) | `scripts/posthoc_encoders_human.py human` → `human_training.json` | Human messages add +0.12 to +0.14 STS (Holm p ≤ 0.002); S3 + contributors 0.697 vs S1 v1.1 0.723 (p = 0.49) |
| STS by surface phenomenon (regex tags; the two day-part tags match the normalized text against the extractor's own `lexicon.PERIODS`) from the stored natural outputs | `scripts/posthoc_phenomena.py` → `phenomena.{md,json}` | Verb triggers (oracle 0.684) far below tool nouns (0.915); day-scale expressions hardest (0.45-0.58). The day parts the proposal motivated the project with are pervasive but not the bottleneck: 157 of 238 messages carry one (oracle 0.758, S1 0.675) and 86 a prayer-named one (0.791 / 0.698), both within about 0.04 of the overall 0.786 / 0.718 |

**Consequence for the data.** Section 9.2 trains on folds of the natural set, so the natural set is
no longer untouched evidence for any system built after 2026-11-05.

## 2026-11-06: label tokenization check (plan step 1.4)

**Question.** S4 (`athar.intent.llm.LLMIntent.token_logprobs`) tokenizes the prompt and each label
verbalizer separately and concatenates the ids. Does a tokenizer split the joined text differently
at the boundary, so that the scored ids are not the ones the model would see?

**Method.** `scripts/check_label_tokenization.py` (tokenizers only, pinned revisions). It uses the
prompts S4 used: normalized text, the notebook's train exemplars, and 0-shot, 6-shot turns and
6-shot inline. For 40 requests × 3 labels per setting, it compares `tok(prompt) + tok(label)` with
`tok(prompt + label)` → `results/posthoc/label_tokenization.json`.

**Result.** No difference for any of the five S4 models (Jais-3-7B, Jais-3-3.7B, Jais 2 8B,
Nile-Chat 4B, Qwen3 8B): 0 of 120 pairs in every setting, and `answer_consistent` holds for all five.
The S4 and S7 results of report sections 6.3, 6.4 and 8.4 need no correction. Jais 2, which is gated,
was checked on 2026-11-06 with the author's token.

## 2026-11-18: LLM intent recognizers vs the rules (final-report review)

**Question.** The final report compared the LLM recognizers (S4, S7) with the rules only
descriptively (report Table 4). Does any of them differ from S1 under the pre-registered test?

**Method.** `scripts/posthoc_llm_vs_rules.py` → `results/posthoc/llm_vs_rules.json`. Nothing is
rerun: it reads the stored per-item outputs of the GPU runs (S4 6-shot with prior calibration, the
primary setting; S7 as the per-item mean over three seeds) and S1's stored outputs, checks that the
gold labels agree item by item, and applies the family-level paired randomization test and family
bootstrap of `configs/eval.yaml` (same seed), Holm over the six comparisons within each set. All
systems use core v1, so differences come from intent recognition only.

**Result.** Natural set (238): only Jais 2 8B differs from S1 (−0.101 [−0.170, −0.032], Holm p
0.040, worse). Jais-3-3.7B (+0.025 [−0.016, 0.070]) and S7 (+0.011 [−0.032, 0.057]) are level with
the rules; Jais-3-3.7B's unsafe execution rate is lower (0.134 vs 0.151, not tested). Locked test
(120): only Jais-3-7B differs (−0.217, Holm p 0.001, worse). No LLM recognizer beats the rules
significantly on either set.

**Consequence for the report.** The conclusion no longer calls the rules the *safer* choice; it
calls them the practical one at low compute (level with the best LLMs, no GPU, no training data).
This analysis is post hoc and was chosen after the results were known; the report labels it so.

## 2026-11-28: a learned reminder-text extractor (final-report review)

**Question.** Finding 3 (now Finding 4) shows that the hand-written extractor limits every system, but no learned
alternative was tried. Can a reminder-text extractor learned from labelled messages replace the
hand-written framing and filler lists?

**Method.** `scripts/posthoc_learned_text.py` → `results/posthoc/learned_text.json` (tests:
`tests/test_learned_text.py`). Each word of the normalized message is labelled *content* when it
belongs to the gold reminder text; a per-word logistic regression (C = 1, threshold 0.5, fixed in
advance, not tuned) over the word, its neighbours, affixes, position and core v1.1's time spans
predicts the label. Times are still resolved by core v1.1, and the policy and scoring are unchanged
(gold and predicted texts are both canonicalized, as for every system). Trained on the reminder
messages of train + dev (215, mostly AI-drafted) or of the natural set (61 human messages);
evaluated with gold intents against oracle v1.1, family-level paired test (unadjusted p).

**Result.** Drafted + author → natural: text right on 32 vs 25 of 49 complete reminders, oracle
0.790 → 0.824 (+0.034 [0.012, 0.061], p 0.015). Drafted + author → v3: 32 vs 29 of 52, +0.004
(n.s.). Natural (human) → v3: 40 vs 29 of 52, oracle 0.669 → 0.708 (+0.038 [0.013, 0.067], p 0.023).
Adding core v1.1's word lists as a feature and output filter changed no score. All v3 scenario cards
also occur in the natural set, so the human-trained gain is in-distribution, as in Finding 2.

**Consequence for the report.** Finding 3 (now Finding 4), the abstract and the conclusion report the result as
exploratory (Table 13); §3.3 states why time resolution stays rule-based. Only aggregates of v3
were read.

## 2026-12-02: the proposal's primary hypothesis, QLoRA vs few-shot Jais 2 (final-report review)

**Question.** The course proposal's primary comparison was a LoRA-adapted Jais 2 against a
few-shot Jais 2. Both systems were run (S7: Jais 2 8B + QLoRA, seeds 0-2; S4: Jais 2 8B, 6-shot
with prior calibration), but only compared with the rules (above). Does adaptation beat prompting
of the same model?

**Method.** `scripts/posthoc_qlora_vs_fewshot.py` → `results/posthoc/qlora_vs_fewshot.json`.
Nothing is rerun: same stored per-item outputs and loaders as `posthoc_llm_vs_rules.py`, the
family-level paired randomization test and bootstrap of `configs/eval.yaml` (same seed), Holm over
the two sets. Both systems ran in the same numeric format (`nf4-fp32`), with the same training
split (S7's fine-tuning data, S4's exemplars) and the core v1 extractor and policy.

**Result.** Natural set (238): S7 0.730 vs S4 0.618, +0.112 [0.058, 0.172], Holm p 0.0004. Almost
all of the gain is on out-of-scope requests (declined 0.870 vs 0.475, n = 59); ACT and CLARIFY
differ by less than 0.03. Locked test (120): +0.028 [−0.008, 0.070], Holm p 0.22. Neither system
beats the rules significantly (previous section).

**Consequence for the report.** Added as RQ3 (exploratory, the proposal's question) and Finding 3 (the extractor finding became Finding 4);
report section 3.4 now lists every change from the proposal (scope, data source, research
question, dropped analyses). Post hoc and chosen after the results were known; labelled so.

## 2026-12-02 (declared before the run): RQ3 on v3

Declared before any Jais 2 system has scored v3. Question: does the QLoRA gain over few-shot Jais 2
seen on the natural set hold on v3's 17 further writers? Systems unchanged: S4 Jais 2 8B 6-shot prior
(natural-set run 3 settings, same GATE_TAU) and the frozen S7 adapters (SHA-256 checked, run 5
settings); only the evaluation manifest changes (`scripts/v3_jais2_notebooks.py`). Analysis: the
existing `scripts/posthoc_qlora_vs_fewshot.py`, S7 (mean of three seeds) minus S4, family-level
paired permutation test and bootstrap CI with configs/eval.yaml's seed, Holm over the three sets.
Both systems use core v1.0 on all three sets (as in the notebook), so v3 absolute scores differ
from Table 3's core v1.1 numbers; the paired difference is the quantity of interest. The result is
reported whatever its direction, labelled exploratory.

### 2026-12-03: result (RQ3 on v3, as declared above)

Runs: `results/v3/kaggle/3-s4-jais2/` (S4 Jais 2, nf4-fp32, 335 min) and `results/v3/kaggle/5-s7/`
(frozen S7 adapters, SHA-256 checked). Checks before analysis: both runs record the v3 evaluation
manifest; ids equal v3's 236; no output file contains a v3 message; the S7 run re-scored the dev
split with the frozen weights and matched the October run on every item (9 systems x 40 items);
environment differs only in the CUDA build (cu130 vs cu128) and peft (0.21.2 vs 0.20.0).

**Result.** v3 (236, 67 families): S7 0.624 vs S4 0.487, +0.137 [0.072, 0.212], Holm p 0.0003 (Holm
over the three sets; natural stays 0.0004, test 0.22). Out-of-scope requests declined: 0.853 vs 0.300
(n = 50); ACT 0.621 vs 0.591, CLARIFY 0.510 vs 0.490. The natural-set finding replicates.

**Added after seeing the result (descriptive, unadjusted).** To check "not the rules" on v3, S1 was
scored on v3 with the same core v1.0 (the method reproduces the stored natural-set S1 on all 238
items): S1 0.585; S7 − S1 +0.040 [−0.012, 0.095], p 0.16; S4 − S1 −0.097 [−0.187, −0.012], p 0.052.

**Consequence for the report.** Finding 3, the abstract, the conclusion and Table 4 (v3 cells marked
core v1.0) report both sets.

## 2026-12-02 to 12-03: authorship or shared scenarios? (protocol v4)

Declared before collection in `docs/protocol_v4_authorship.md`, which logs every step (forms, screening,
writer identity, the checks declared before labelling). S3 trained on D (338), D+W (D + 529 wave-4
messages on 77 cards no evaluation set uses) and D+H (v3's frozen S3-human). Result
(`scripts/wave4_analysis.py`, `results/wave4/evaluation.json`): D+W minus D +0.092 [0.042, 0.150]
on the natural set and +0.098 [0.038, 0.163] on v3, Holm p = 0.004 each; D+H minus D+W on v3 -0.009,
p = 0.82; every declared check leaving doubtful writers out +0.088 to +0.106. Writer identity (8
people) rests on the contributors' own account; writing habits separate 5 groups. Second-annotator
agreement on the seeded 20% sample (107 messages, Ibrahim, labelled blind on a fresh copy): intent
kappa 0.95, route kappa 0.82 (`results/wave4/agreement.md`; an earlier second sheet that matched the
author's in every typed value was replaced, see the protocol log). S6 not run. Report: Finding 2, abstract,
conclusion and Table 14.
