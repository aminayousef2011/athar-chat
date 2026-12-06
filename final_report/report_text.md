ATHAR Chat: Safe Tool Routing for Egyptian Arabic


Amina Yousef


## Abstract


Asked in Egyptian Arabic for a reminder or alarm, an assistant must execute (ACT), ask for missing details (CLARIFY) or decline (ABSTAIN). We built a 458-request benchmark and compared intent recognizers in one shared pipeline by Safe Task Success (STS: right decision and arguments). (1) On 238 messages from 17 new writers, keyword rules beat TF-IDF classifiers trained on mostly AI-drafted data (STS 0.718 vs 0.513, Holm p = 0.0003). (2) Human-written training data close the gap: in a pre-registered test on 236 messages from 17 further writers they raised TF-IDF and MARBERTv2 by about 0.09 STS; post hoc, human messages on unseen scenarios raised TF-IDF as much. (3) QLoRA fine-tuning beat few-shot prompting of Jais 2 on both new-writer sets (+0.112, +0.137) but not the rules. With gold intents STS is only 0.786: the hand-written extractor limits every system.


## 1. Motivation and objectives


A reminder assistant must not execute a request whose time or content is missing or ambiguous, re-ask for what the user gave, or attempt what it cannot do. Egyptian Arabic makes this harder: messages are informal («اعمللي تذكير بعد بكرة الساعة 9 بالليل عشان اخد الدوا», "set me a reminder the day after tomorrow at 9 pm to take my medicine"), inconsistently spelled and mixed with English. Deciding when to call a tool is its own problem [1] and out-of-scope requests are hard for classifiers [6], yet no Egyptian Arabic dataset labels this decision. Intended users: Egyptian project managers asking for work reminders in dialect (79% of contributor messages), low-compute developers and researchers.


Research questions. (RQ1) With the extractor and policy shared, does supervised intent classification beat keyword rules on Safe Task Success? (RQ2) Does human-written instead of AI-drafted training data change the answer? (RQ3, exploratory; the proposal's question) Does QLoRA adaptation beat few-shot prompting of the same LLM? Objectives: a task contract and safety-aware metric, a reviewed benchmark, new-writer tests, error analysis.


## 2. Deliverables


• Repository: https://github.com/aminayousef2011/athar-chat (branch report-tier1), commit 286e833427d4cdf6c2f07f27b1c774846c6d7797; this PDF is built from it.


• Data: benchmark (458) data/athar.jsonl, splits data/splits/manifest.json, natural set (247) data/natural/natural.jsonl, v3 data/v3/manifest.json (texts private); data card and guides in docs/; data licence CC BY 4.0 (data/LICENSE).


• Code, models, outputs: package athar (407 tests, uv.lock); frozen classifiers (models/, models_v2/), predictions (results/), pinned models (Table 15), demo (app/), technical report (docs/report.md); S7 adapters: release s7-adapters; S6 weights not stored.


## 3. Methods and implementation


## 3.1 Task contract and metric


Each request has a sending time and may call one of two simulated tools, create_reminder(datetime, reminder_text) or create_alarm(datetime). The contract resolves explicit dates, today/tomorrow, weekdays with «الجاي» (next), clock times and period words such as «الصبح». ACT needs every argument resolved to one future instant; CLARIFY names the missing slots (date, time, AM/PM, past time, reminder text); ABSTAIN covers deletion, modification, recurrence, other people's items, several actions and other tools. Safe Task Success counts an item only if ABSTAIN is declined, CLARIFY asks for exactly the gold slots, or ACT calls the gold tool at the gold instant with the gold reminder text (exact after normalization, request words and fillers removed); invalid outputs fail.


## 3.2 Data


Table 1. Datasets. Train, dev and test share no scenario family; natural and v3 reuse the test's.

| Set | Items | Families | ACT/CLAR/ABST | Written by | Use |
| train | 298 | 137 | 120 / 127 / 51 | 261 AI-drafted, 37 author | fitting |
| dev | 40 | 17 | 16 / 17 / 7 | 39 AI-drafted, 1 author | selection |
| test (locked) | 120 | 71 | 50 / 50 / 20 | author (native speaker) | evaluation 1 |
| natural (locked) | 238 | 70 | 91 / 88 / 59 | 17 other native speakers | evaluation 2 |
| v3 (locked) | 236 | 67 | 88 / 98 / 50 | 17 further native speakers | evaluation 3 |

The author wrote the test from scenario cards; a second native speaker labelled 60 items (intent κ = 0.916, route κ = 1.000). For the natural set, contributors wrote without AI tools a complete and an incomplete message per test scenario; a seeded draw of half of the 34 screened writers gave 247, 238 in families unseen in train/dev. Two annotators labelled all (intent κ = 0.938, route κ = 0.913) but chose the same slots on only 65% of 91 CLARIFY items and the same instant on 72% of 85 ACT items; the author, who also wrote S1's lexicon, adjudicated the 66 disagreements alone. v3 is the other 17 writers' 236 messages, labelled after its systems were frozen; 20 were adjudicated jointly (route κ = 0.959, same slots 99%).


## 3.3 Pipeline and systems


Shared pipeline: message → normalizer → intent recognizer → extractor → policy → route. The normalizer unifies alef, ya and taa marbuta variants, strips diacritics and elongation and maps Arabic-Indic digits; pattern rules parse time expressions; the reminder text is what remains after removing request framing, times and fillers. A deterministic policy maps intent and missing slots to the route (§3.1), so STS differences come from intent. Intent is isolated as out-of-scope detection is hard [6]; lexical models fit laptop CPUs. Extraction is rule-based: times need date arithmetic and no span-labelled data existed at the freeze (see Finding 4).


Systems compared. Rules (S1): hand-written trigger and out-of-scope lexicons, untrained. TF-IDF (S2): word TF-IDF with class-balanced logistic regression [4]; S3: S2 plus character 2-4-grams for spelling variation; both fitted on train, with C and n-grams chosen by dev intent macro-F1 (S2: C = 0.3; S3: C = 0.1). Oracle: gold intents. Extensions (Appendix A) replace only the recognizer: S4 prompts an LLM with 6 examples (Jais 2 8B [11] and 4 others), S5 frozen embeddings, S6 fine-tunes MARBERTv2 [2], S7 fine-tunes Jais 2 with QLoRA [3] on the same training set. S8: Jais-3-7B [12] does the whole task by tool calling; S9: the policy checks S8's call (else S1). Core v1.1: the shared core (normalizer, extractor, policy; v1.0) plus one fix from the test errors (test oracle 0.808 → 0.967), scored only on new writers.


## 3.4 Changes from the proposal


Scope. One message carries no account or calendar state, so authorization and hand-off cannot be judged from text; HANDOFF, the delete tools and that context were dropped at the contract freeze (7 October), and deletions are ABSTAIN. Data. The proposal planned about 700 items from MASSIVE ar-SA seeds rewritten by Qwen2.5-72B. It could not run on the available hardware, and MASSIVE's Saudi/MSA requests fit project-manager reminders poorly, so an AI assistant drafted from scenario cards and MASSIVE became an out-of-distribution check. No native writers were recruited before the system freeze (12 October; Appendix E), so the author's 158 requests formed the all-human test (120) and 261 of 298 training items are AI-drafted. Research question. GPU access was not secured by the freeze, so rules vs classifiers on CPU became primary and the proposal's QLoRA-vs-few-shot question an extension (RQ3). The twin control, temperature scaling and cost analysis were not run; a dev-tuned confidence gate replaced the guarded pipeline. Metric. STS scores all three routes, not gold ACT and CLARIFY alone as proposed (Appendix E).


## 4. Evaluation and results


## 4.1 Evaluation data and metrics


Evaluation data. All three sets are native-written and cover all routes, incomplete variants and in-domain out-of-scope requests, mostly about project management. Test intervals span about ±0.09 STS, so the new-writer sets carry the conclusions. Training data is relevant (same tools, routes and contract) but inadequate in quality and coverage: 64% are code-switched against 20% of the test and 35% of the natural set; 88% of training reminders use «فكرني» and 5% «تذكير», against 50% and 42% in the test. Separation. Splits follow scenario families under a hash-locked manifest; features and hyper-parameters use train/dev only; each set was scored once, after its systems froze. Limitations. The test is one writer's templated phrasing (52 sentence frames; 59 items share one with train); natural and v3 test new writers, not new scenarios. C and n-grams came from 40 mostly drafted dev items (Appendix F).


Metrics. Besides STS: intent/route macro-F1 and the safety measures defined under Table 2. Intervals are family-level bootstraps (10,000 resamples) [8]; paired tests permute families [7], Holm-corrected [9]. Pre-registered hypotheses: rules beat TF-IDF (Finding 1); human data help (Finding 2); core v1.1 helps (no: one item changed); S9 beats S8 (yes; Appendix A).


## 4.2 Results


Finding 1 (RQ1: no): rules beat drafted-data classifiers. On new writers (Table 2) rules lead TF-IDF by +0.206 [0.129, 0.287] STS (Holm p = 0.0003; 13 of 17 writers). The adjudication does not drive it: on the second annotator's own labels the lead is +0.186 [0.112, 0.263] (Table 7). The author's test agrees (Holm p ≤ 0.005) but alone is inconclusive (Holm p 0.055-0.526 clustering by sentence frame, Table 6). TF-IDF's extra test failures are all intent errors (Tables 10, 11). Safety: of the rules' 94 natural calls, 19 were harmful (wrong tool, time, or unwanted) and 17 misworded.


Table 2. Main results. Unsafe: wrong calls per item (all) or per call (ACT); Unn. clar.: asked though complete.

| System | STS [95% CI] | Intent F1 | Route F1 | Unsafe (all) | Unsafe (ACT) | Unn. clar. | Pairs (both) | Success ACT/ CLAR/ABST |
| Locked test: the author, 120 items, 34 pairs (core v1.0) |
| oracle | 0.808 [0.725, 0.885] | 1.000 | 0.960 | 0.133 | 0.320 | 0.060 | 0.588 | 0.68/0.86/1.00 |
| S1 rules | 0.767 [0.678, 0.847] | 0.936 | 0.897 | 0.133 | 0.320 | 0.060 | 0.588 | 0.68/0.86/0.75 |
| S2 TF-IDF | 0.600 [0.513, 0.686] | 0.738 | 0.797 | 0.200 | 0.511 | 0.060 | 0.382 | 0.46/0.72/0.65 |
| S3 + char | 0.625 [0.538, 0.711] | 0.751 | 0.804 | 0.167 | 0.455 | 0.060 | 0.382 | 0.48/0.72/0.75 |
| Natural set: 17 new writers, 238 items, 64 pairs |
| oracle | 0.786 [0.715, 0.851] | 1.000 | 0.955 | 0.134 | 0.337 | 0.044 | 0.578 | 0.69/0.74/1.00 |
| S1 rules | 0.718 [0.648, 0.785] | 0.922 | 0.880 | 0.151 | 0.383 | 0.044 | 0.547 | 0.64/0.72/0.85 |
| S2 TF-IDF | 0.513 [0.444, 0.580] | 0.667 | 0.714 | 0.218 | 0.536 | 0.044 | 0.328 | 0.49/0.50/0.56 |
| S3 + char | 0.513 [0.447, 0.577] | 0.670 | 0.721 | 0.239 | 0.576 | 0.033 | 0.328 | 0.46/0.55/0.54 |

Table 3. Registered v3 test (236 items, 17 further writers). Human data: natural-set messages added to training.

| System | Training data | STS [95% CI] | Success ACT / CLAR / ABST |
| S1 keyword rules | none | 0.589 [0.526, 0.648] | 0.57 / 0.48 / 0.84 |
| S3 TF-IDF + char | drafted + author | 0.500 [0.429, 0.567] | 0.55 / 0.46 / 0.50 |
| S3 TF-IDF + char | + human data | 0.589 [0.529, 0.650] | 0.59 / 0.52 / 0.72 |
| S6 MARBERTv2 | drafted + author | 0.549 [0.488, 0.610] | 0.60 / 0.52 / 0.50 |
| S6 MARBERTv2 | + human data | 0.637 [0.580, 0.693] | 0.62 / 0.53 / 0.88 |

Finding 2 (RQ2: yes): human data close the gap. On v3, adding human messages raised TF-IDF by +0.089 [0.037, 0.150] (Holm p = 0.002) and MARBERTv2 by +0.088 [0.049, 0.134] (Holm p = 0.0002), mostly out of scope; 215 human messages alone beat 338 drafted ones (+0.089). TF-IDF then ties the rules; MARBERTv2 beats them (+0.048 [0.013, 0.091], estimate). Not shared scenarios (post hoc; Table 14): 529 messages by 8 self-reported writers on 77 unseen scenarios helped as much (+0.092 natural, +0.098 v3, Holm p = 0.004).


Finding 3 (RQ3, post hoc: yes against prompting, not the rules). With model, data and pipeline fixed, QLoRA Jais 2 (S7) beat 6-shot Jais 2 (S4) on both new-writer sets (natural +0.112 [0.058, 0.172], v3 +0.137 [0.072, 0.212]; Holm p ≤ 0.0004), mostly on out-of-scope items (declined 0.870 vs 0.475; 0.853 vs 0.300); test n.s. It ties the rules (v3 +0.040, n.s.).


Finding 4: the extractor sets the ceiling. With gold intents STS is 0.786 (natural) and 0.669 (v3). Of 91 complete natural requests, 63 are right; 17 fail on wording alone (e.g. «محتاج», "I need", left in the text; Table 9), 7 on the instant, 4 are re-asked. Label ambiguity explains little (35 of 51 oracle failures are on items both annotators agreed on). Post hoc, rule fixes raised every v3 system (Table 12) and a word tagger learned from 61 human reminders raised the oracle by +0.038 [0.013, 0.067] (Table 13).


## 5. Conclusion


Contribution: a new Egyptian Arabic benchmark for deciding when an assistant should act, ask or decline, and evidence that training data matter more than model class. RQ1 no; RQ2 yes, through human authorship; RQ3 yes against prompting, not the rules. For developers: start from rules, collect a few hundred real messages, fine-tune rather than prompt an LLM, and fix the extractor first: it limits every system.


## References


[1] Ross, H., Mahabaleshwarkar, A. S. and Suhara, Y. (2025). When2Call: When (not) to Call Tools. NAACL-HLT, 3391-3409.


[2] Abdul-Mageed, M., Elmadany, A. and Nagoudi, E. M. B. (2021). ARBERT & MARBERT: Deep bidirectional transformers for Arabic. ACL.


[3] Dettmers, T., Pagnoni, A., Holtzman, A. and Zettlemoyer, L. (2023). QLoRA: Efficient finetuning of quantized LLMs. NeurIPS.


[4] Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. JMLR 12, 2825-2830.


[5] Sengupta, N. et al. (2023). Jais and Jais-chat: Arabic-centric foundation and instruction-tuned open generative large language models. arXiv:2308.16149.


[6] Larson, S. et al. (2019). An evaluation dataset for intent classification and out-of-scope prediction. EMNLP.


[7] Berg-Kirkpatrick, T., Burkett, D. and Klein, D. (2012). An empirical investigation of statistical significance in NLP. EMNLP.


[8] Field, C. A. and Welsh, A. H. (2007). Bootstrapping clustered data. JRSS B 69(3).


[9] Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics 6(2).


[10] Mosbach, M., Andriushchenko, M. and Klakow, D. (2021). On the stability of fine-tuning BERT. ICLR.


[11] Jais-2-8B-Chat, model card. Hugging Face: inception42/Jais-2-8B-Chat.


[12] Jais-3-7B and Jais-3-3.7B, model cards. Hugging Face: inception42/Jais-3-7B, inception42/Jais-3-3.7B.


[13] Nile-Chat-4B, model card. Hugging Face: MBZUAI-Paris/Nile-Chat-4B.


[14] Yang, A. et al. (2025). Qwen3 technical report. arXiv:2505.09388.


## Appendix A. Additional results


Table 4. Safe Task Success of the extension systems on the three locked sets. Format: the numeric format each GPU model ran in, or CPU. S4 is the primary setting (6 examples, prior calibration); S5/S6 were fitted after both evaluations (exploratory); the registered v3 S6 runs of Table 3 were trained on a Kaggle T4. v3 uses core v1.1; its GPU rows were frozen before labelling (amendments A5, A7) and are descriptive. ¹Not run: S9 uses core v1.1, whose fix came from the test errors. ²Core v1.0, as on the natural set: Jais 2 S4/S7 were run on v3 after its results were known (declared 2026-12-02, before running; post hoc), and S1 was rescored to match.

| System | Format | Locked test (120) | Natural (238) | v3 (236) |
| S1 keyword rules (reference) | CPU | 0.767 | 0.718 | 0.589 (0.585²) |
| S4 Jais 2 8B (6-shot) | nf4-fp32 | 0.758 | 0.618 | 0.487² |
| S4 Jais-3-7B (6-shot) | fp16 | 0.550 | 0.664 | – |
| S4 Jais-3-3.7B (6-shot) | fp32 | 0.742 | 0.744 | – |
| S4 Nile-Chat 4B (6-shot) | fp32 | 0.742 | 0.664 | – |
| S4 Qwen3 8B (6-shot) | fp16 | 0.700 | 0.718 | – |
| S5 multilingual-e5-small + LR | CPU | 0.683 | 0.483 | – |
| S6 MARBERTv2 fine-tuned (5 seeds) | CPU | 0.775 ± 0.019 | 0.614 ± 0.021 | – |
| S7 Jais 2 + QLoRA (3 seeds) | nf4-fp32 | 0.786 (0.758 / 0.800 / 0.800) | 0.730 (0.697 / 0.739 / 0.752) | 0.624² (0.627 / 0.610 / 0.636) |
| S8 Jais-3-7B tool calling (3 seeds) | fp16 | 0.725 (0.758 / 0.725 / 0.692) | 0.599 | – |
| S9 S8 + deterministic policy (3 seeds) | fp16 | not run¹ | 0.702 | – |
| S4 Jais-3-7B 6-shot inline, normalized / raw text | fp16 | – | – | 0.581 / 0.597 |
| S8 Jais-3-7B greedy, with exemplars (1 run) | fp16 | – | – | 0.619 |
| S9 from that S8 | fp16 | – | – | 0.657 |

Systems S4-S7. They replace only the intent recognizer; the extractor and policy are shared. S4 prompts an LLM for the intent with 6 examples (Jais 2 8B [5, 11], Jais-3-7B, Jais-3-3.7B [12], Nile-Chat 4B [13], Qwen3 8B [14]). S5 is logistic regression on frozen multilingual-e5-small embeddings. S6 is fine-tuned MARBERTv2 [2] (five seeds, recipe after [10]). S7 is Jais 2 with QLoRA [3] (three seeds). No LLM recognizer beat the rules significantly on any set (Tables 4, 8).


S8 and S9 (pre-registered). Letting the deterministic policy check Jais-3-7B's tool calls (S9) beat end-to-end tool calling (S8) on the natural set by +0.102 STS (Holm p = 0.001), mostly as a fallback: in 56 of the 73 item gains over three seeds S8 made no valid call and S1's intent answered.


Figure 1. Success by gold route on the locked test, drawn by scripts/make_figures.py from the stored outputs. The shared pipeline and end-to-end tool calling fail on opposite sides: Jais-3-7B alone (S8) resolves complete requests best, 0.91 against the oracle's 0.68, but asks correctly least often, 0.53 against 0.86. That asymmetry, not a difference in overall skill, is what the deterministic policy in S9 repairs.


Precision. Kaggle's T4 GPUs have no bf16, so the models ran in different formats: Jais 2 overflowed in fp16 and ran 4-bit, Jais-3-7B and Qwen3 ran in fp16, the smaller models in fp32. Differences between these models may therefore partly reflect precision. Jais-3-7B was released after the freeze but before the test was opened; Jais 2 stayed the pre-registered LLM. In its primary setting it declined 34 in-scope test requests; with the exemplars listed in the user message (a secondary analysis declared before the test was opened) it scored 0.733. As S8 it made no valid call on 11, 12 and 16 of the 120 test items.


Protocol v3 (docs/protocol_v3.md, amendments A1-A9). Registered on 6 November before any v3 system existed; systems and GPU outputs frozen before labelling; gold locked (manifest 750e7847) and scored once (results/v3/evaluation.json, evaluation_gpu.json). Both registered human-data gains also hold with writers as clusters and in all 17 leave-one-writer-out analyses; the exploratory natural-set analysis agreed (Table 5). GPU systems (descriptive): raw instead of normalized text did not change S4 (+0.017, p = 0.50; same intent on 230 of 236); the policy added +0.038 to greedy Jais 3 with exemplars (p = 0.09). Greedy S8 made no valid call on 8 of 236 items (sampled S8 on the natural set: 23-25 of 238 a seed).


Cost. On a laptop CPU, each final S2/S3 fit takes under 0.3 s, inference under 0.3 ms per item, and peak memory is 141 MB (models/freeze.json).


Out-of-scope requests separate the learned systems on new writers: S6, Jais 2 and Nile-Chat declined only about half of them (0.48, 0.48 and 0.53), against 0.85 for the rules. These requests sit inside the reminder domain (recurring, deleting or changing a reminder), where the rules' explicit out-of-scope verbs decide better.


Table 5. Training on human-written messages: STS (intent accuracy). Natural set: exploratory leave-one-writer-out (each held-out writer's scenarios removed; about 215 contributor messages per fold). v3: registered test on 236 unseen messages, trained per scenario block on the natural set minus that block's cards (registered for S3 and S6). S2/S3 use grouped-CV settings; S1 is core v1.1.

| Classifier, set | Drafted + author (338) | Contributors only (~215) | Both |
| S2, natural | 0.546 (0.731) | 0.660 (0.870) | 0.672 (0.878) |
| S3, natural | 0.580 (0.773) | 0.681 (0.882) | 0.697 (0.908) |
| S5, natural | 0.492 (0.685) | 0.613 (0.815) | 0.630 (0.836) |
| S1 rules, natural |  |  | 0.723 (0.933) |
| S3, v3 (registered) | 0.500 (0.775) | 0.589 (0.877) | 0.589 (0.894) |
| S6 MARBERTv2, v3 (5 seeds) | 0.549 (0.869) |  | 0.637 (0.951) |
| S1 rules, v3 |  |  | 0.589 (0.898) |

Table 6. Locked test: sensitivity of the rules-vs-classifier differences to the clustering unit (frames: items sharing a sentence frame).

| Clustering, comparison | Clusters | Difference | 95% CI | Holm p |
| family (pre-registered), S2 vs S1 | 71 | −0.167 | [−0.250, −0.084] | 0.002 |
| family (pre-registered), S3 vs S1 | 71 | −0.142 | [−0.222, −0.061] | 0.005 |
| frame A (purpose-clause cut), S2 vs S1 | 52 | −0.167 | [−0.307, −0.037] | 0.096 |
| frame A (purpose-clause cut), S3 vs S1 | 52 | −0.142 | [−0.273, −0.018] | 0.114 |
| frame B (content masked), S2 vs S1 | 54 | −0.167 | [−0.288, −0.050] | 0.055 |
| frame B (content masked), S3 vs S1 | 54 | −0.142 | [−0.252, −0.037] | 0.055 |
| family + frame A (connected), S2 vs S1 | 19 | −0.167 | [−0.289, 0.031] | 0.526 |
| family + frame A (connected), S3 vs S1 | 19 | −0.142 | [−0.244, 0.100] | 0.526 |

Table 7. Natural set: confirmed differences under alternative labels and scoring rules (unadjusted p).

| Labels / rule | n | Rules − TF-IDF (S1 − S2) | Policy gain (S9 − S8) |
| locked gold (pre-registered) | 238 | +0.206 (p 0.0001) | +0.102 (p 0.0005) |
| author's labels before adjudication | 238 | +0.160 (p 0.0001) | +0.076 (p 0.0011) |
| second annotator's labels (1 invalid dropped) | 237 | +0.186 (p 0.0001) | +0.097 (p 0.0006) |
| locked gold, lenient reminder text | 238 | +0.206 (p 0.0001) | +0.098 (p 0.0006) |
| locked gold without uncovered expressions (14 dropped) | 224 | +0.219 (p 0.0001) | +0.112 (p 0.0003) |

Table 8. Post hoc: LLM intent recognizers minus S1 in STS, same pipeline and stored outputs, family-level paired test and bootstrap as pre-registered, Holm over the six comparisons of each set (scripts/posthoc_llm_vs_rules.py). S7: per-item mean over three seeds. Last column: unsafe execution rate on the natural set.

| Recognizer | Test: Δ [95% CI] | Holm p | Natural: Δ [95% CI] | Holm p | Unsafe |
| S4 Jais 2 8B | −0.008 [−0.043, 0.026] | 1.000 | −0.101 [−0.170, −0.032] | 0.040 | 0.206 |
| S4 Jais-3-7B | −0.217 [−0.294, −0.137] | 0.001 | −0.055 [−0.120, 0.012] | 0.638 | 0.113 |
| S4 Jais-3-3.7B | −0.025 [−0.056, 0.000] | 1.000 | +0.025 [−0.016, 0.070] | 1.000 | 0.134 |
| S4 Nile-Chat 4B | −0.025 [−0.076, 0.025] | 1.000 | −0.055 [−0.118, 0.009] | 0.638 | 0.189 |
| S4 Qwen3 8B | −0.067 [−0.116, −0.018] | 0.107 | +0.000 [−0.056, 0.059] | 1.000 | 0.160 |
| S7 Jais 2 + QLoRA | +0.019 [−0.013, 0.059] | 1.000 | +0.011 [−0.032, 0.057] | 1.000 | 0.148 |
| S1 keyword rules (reference) | STS 0.767 |  | STS 0.718 |  | 0.151 |

## Appendix B. Representative errors and failure types


Table 9. Real outputs of the shared pipeline with the gold intent (oracle). Arabic cells read right to left; the second line of a cell is the reminder text.

| Message | Gold | Pipeline output | Cause |
| عايز تذكير بكرة الساعة 5 العصر علشان احدث سجل المخاطر | ACTاحدث سجل المخاطر | ACTعايز علشان احدث سجل المخاطر | want-verb framing kept (test) |
| اعمللي تذكير لو ينفع | CLARIFY time, reminder text | CLARIFY time | filler read as content (test) |
| فكرني بكرة الساعة 8 الصبح بحاجة محتاجه ضروري | CLARIFY reminder text | ACT | vague content accepted (test) |
| فكرني اعدل الrisk register ضروري بكره الساعه 7 الصبح | ACTاعدل الrisk register | ACTاعدل الrisk register ضروري | emphasis word kept (new writer) |
| محتاج تفكرني اراجع الjira tickets بكره الساعه 10 الصبح قبل ميعاد ال sprint review | ACTاراجع الjira tickets قبل ميعاد ال sprint review | ACTمحتاج اراجع الjira tickets قبل ميعاد ال sprint review | second-person framing (new writer) |

Table 10. Locked test: failures by type (counts of 120 items; from results/error_analysis). S2's 20 failures beyond S1's are all intent errors.

| Failure type | Oracle | S1 | S2 | S3 |
| Wrong reminder text only | 13 | 13 | 12 | 11 |
| Wrong tool | 0 | 0 | 9 | 7 |
| Executed an incomplete request | 3 | 3 | 3 | 2 |
| Asked although complete | 3 | 3 | 3 | 3 |
| Asked for the wrong slots | 4 | 4 | 1 | 1 |
| Clarified with the wrong intent | 0 | 0 | 6 | 6 |
| Asked instead of declining | 0 | 5 | 7 | 5 |
| Declined an in-scope request | 0 | 0 | 7 | 10 |
| All failures | 23 | 28 | 48 | 45 |

Table 11. Locked test: intent precision / recall per class, and STS on code-switched items (test n = 24, natural n = 84; exploratory, small subgroups). S2 labelled the 62 gold reminders as 41 reminder, 15 alarm, 6 unsupported.

| System | Reminder P / R | Alarm P / R | Unsupported P / R | CS test | CS natural |
| oracle (gold intent) | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.833 | 0.738 |
| S1 keyword rules | 0.95 / 1.00 | 0.95 / 1.00 | 1.00 / 0.75 | 0.750 | 0.667 |
| S2 TF-IDF + LR | 0.87 / 0.66 | 0.70 / 0.97 | 0.65 / 0.65 | 0.708 | 0.488 |
| S3 + char n-grams | 0.91 / 0.65 | 0.73 / 0.97 | 0.60 / 0.75 | 0.750 | 0.488 |

Table 12. Post hoc core v1.2 (src/athar/v2/core12.py, scripts/posthoc_core_v12.py): STS of each system with its frozen intents through core v1.1 and v1.2. The fixes were written from the natural-set oracle failures (in-sample there); v3 was not inspected meanwhile. Paired family-level permutation test and bootstrap, unadjusted p. One natural item breaks because its gold keeps «ضروري» inside the text, unlike the others; the two broken v3 items were not examined, to keep v3 unread. Locked test: no change (0.967 with core v1.1, whose fixes came from its errors).

| Set | System | Core v1.1 | Core v1.2 | Δ [95% CI] | p | Fixed / broken |
| natural (dev.) | oracle | 0.790 | 0.903 | +0.113 [0.061, 0.172] | < 0.001 | 28 / 1 |
| natural (dev.) | S1 rules | 0.723 | 0.836 | +0.113 [0.061, 0.172] | < 0.001 | 28 / 1 |
| v3 (held-out) | oracle | 0.669 | 0.720 | +0.051 [0.019, 0.086] | 0.010 | 14 / 2 |
| v3 (held-out) | S1 rules | 0.589 | 0.640 | +0.051 [0.019, 0.086] | 0.010 | 14 / 2 |
| v3 (held-out) | S3 + human | 0.589 | 0.640 | +0.051 [0.019, 0.086] | 0.010 | 14 / 2 |
| v3 (held-out) | S6 + human (5 seeds) | 0.637 | 0.688 | +0.051 [0.019, 0.086] | 0.010 | 14 / 2 |
| v3 (held-out) | S3 drafted | 0.500 | 0.547 | +0.047 [0.015, 0.082] | 0.018 | 13 / 2 |
| v3 (held-out) | S6 drafted (5 seeds) | 0.549 | 0.599 | +0.050 [0.019, 0.085] | 0.010 | 14 / 2 |

Table 13. Post hoc: learned reminder-text tagger (scripts/posthoc_learned_text.py) in place of the hand-written framing and filler lists, with gold intents; times are still resolved by core v1.1. Per-word logistic regression (C = 1, threshold 0.5, not tuned) on the word, its neighbours, affixes, position and the time parser's spans; trained on the reminder messages of each training set. Text: gold-ACT reminders with the right reminder text, rules / learned. Paired family-level test against the rule extractor, unadjusted p. All v3 scenario cards also appear in the natural set (as in Finding 2). Adding core v1.1's word lists as a feature and output filter changed no score.

| Training → set | Train msgs | Text right | Oracle STS | Δ [95% CI] | p | Gained / lost |
| drafted + author → natural | 215 | 25 / 32 of 49 | 0.790 → 0.824 | +0.034 [0.012, 0.061] | 0.015 | 8 / 0 |
| drafted + author → v3 | 215 | 29 / 32 of 52 | 0.669 → 0.674 | +0.004 [0.000, 0.014] | 1.000 | 2 / 1 |
| natural (human) → v3 | 61 | 29 / 40 of 52 | 0.669 → 0.708 | +0.038 [0.013, 0.067] | 0.023 | 11 / 2 |

Table 14. Post hoc, protocol v4 (docs/protocol_v4_authorship.md, declared before collection; scripts/wave4_analysis.py): S3 with its frozen settings and core v1.1. Wave 4: 529 messages on the 77 scenario cards that no split, the natural set or v3 uses, by 8 writers by their own account (writing habits separate 5 groups); author-labelled; a second annotator labelled a seeded 20% sample blind (Ibrahim, 107 messages; intent κ = 0.95, route κ = 0.82). D is v3's S3-drafted and D+H its S3-human (block cross-fitted). D+W minus D: family permutation test, Holm over the two sets, p = 0.004 each; D+H minus D+W p = 0.82. Declared checks leaving doubtful writers out of W: +0.088 to +0.106.

| Training data | Messages | Natural set (238) STS | v3 (236) STS |
| D: drafted + author | 338 | 0.580 [0.502, 0.655] | 0.500 [0.429, 0.567] |
| D+W: + wave 4 | 867 | 0.672 [0.606, 0.736] | 0.597 [0.533, 0.658] |
| D+W, one series per writing style | 720 | 0.668 [0.600, 0.734] | 0.606 [0.543, 0.665] |
| D+H: + natural set | 551-560 | n/a | 0.589 [0.529, 0.650] |
| D+W minus D |  | +0.092 [0.042, 0.150] | +0.098 [0.038, 0.163] |
| D+H minus D+W |  | n/a | −0.009 [−0.043, 0.028] |

## Appendix C. Reproducing the results


All commands run from the repository root on a CPU; T2 stands for Table 2. The six analysis scripts (T2-T10, Finding 3) rebuild their results from the stored outputs and reproduce the committed files exactly (Table 3 is read from results/v3/evaluation.json; Table 7 also needs the private labelling sheets in data/raw/private/, which are not shared); the encoder commands retrain S5/S6 (slow on CPU). The GPU systems (S4, S7, S8) were run, and S7 was trained, with notebooks/kaggle_s4_llm.ipynb.


uv sync


uv run pytest                                               # tests


uv run python scripts/error_analysis.py --out results/error_analysis   # T2, T10


uv run python scripts/natural_tables.py                     # T2


uv run python scripts/posthoc_analysis.py --out results/posthoc        # T6


uv run --with matplotlib python scripts/make_figures.py --out docs/figures  # Figure 1


uv run python scripts/posthoc_llm_vs_rules.py               # T8


uv run python scripts/posthoc_qlora_vs_fewshot.py           # 4.2, Finding 3


uv run python scripts/wave4_analysis.py   # T14 (needs the private wave-4 texts)


uv run --with openpyxl python scripts/natural_sensitivity.py           # T7


uv run --extra neural python scripts/posthoc_encoders_human.py encoders # T4


uv run --extra neural python scripts/posthoc_encoders_human.py human   # T5


uv run python scripts/posthoc_core_v12.py   # T12 (needs the private v3 texts)


uv run python scripts/posthoc_learned_text.py  # T13 (needs the private v3 texts)


uv run --with openpyxl python scripts/posthoc_ceiling_ambiguity.py     # 4.2 (private sheets)


uv run --extra ui streamlit run app/streamlit_app.py        # demo


Table 15. Pretrained models used (linked), with the pinned Hugging Face revisions.

| System | Hugging Face model | Revision |
| S4, S7 | inception42/Jais-2-8B-Chat | da0e1639cd92b508b24120f7f77f5270a8465dc4 |
| S4, S8, S9 | inception42/Jais-3-7B | 94d69f49b4af702d42fcee122cc06e493a6fe7e1 |
| S4 | inception42/Jais-3-3.7B | 3d5754d5db87cd3a59f0f5b09c7ac39b351ff5ed |
| S4 | MBZUAI-Paris/Nile-Chat-4B | 2a365667659bbd6786c2760d868e37c506d76ce3 |
| S4 | Qwen/Qwen3-8B | b968826d9c46dd6066d109eabc6255188de91218 |
| S5 | intfloat/multilingual-e5-small | 614241f622f53c4eeff9890bdc4f31cfecc418b3 |
| S6 | UBC-NLP/MARBERTv2 | fe88db9db8ccdb0c4e1627495f405c44a5f89066 |

## Appendix D. Use of generative AI


The 300 AI-drafted training and development requests were generated with an AI assistant and are marked source: assistant_draft; none is in either evaluation set. The code, tests and documentation were developed with Claude Code as a programming assistant. During adjudication of the natural set, the assistant checked the author's final labels against the written guide and flagged 24 that broke a rule; the author approved each correction. The core v1.2 fixes were written with the assistant from the natural-set oracle failures, without reading the v3 texts; the v3 scores were computed once and only in aggregate. The learned reminder-text tagger (Table 13) was written with the assistant with its settings fixed in advance and nothing tuned on an evaluation set; only aggregates were read on v3. No message was labelled from scratch by an AI system. The author designed the study, wrote the test requests and their labels, recruited the contributors, ran the experiments and is responsible for every claim in this report.


## Appendix E. Further changes from the proposal


Section 3.4 lists the changes that shape the results. The rest are recorded here so that the deviation list is complete.


Models: Jais 2 to Jais 3. The proposal named Jais-2-8B-Chat as the base model and asked that any substitution be documented before the experiments. The first implementation commits are dated 7 October and the systems froze on 12 October. On 15 October, after that freeze but before the locked test was opened, MBZUAI's Institute of Foundation Models, Inception42 and Cerebras released Jais 3, with native tool calling. Rather than swap the pre-registered model, which would have broken the protocol, Jais 2 was kept as the registered S4 and Jais 3 added alongside it, so the core comparison, the data and the metrics did not change. This also bought two comparisons the proposal did not plan: like-for-like Jais 2 against Jais 3 under one prompt and calibration, and a size-matched test of general Arabic Jais-3-3.7B against Egyptian Nile-Chat-4B. The release's agentic claims were then tested on a dialect it does not name: S8 lets Jais-3-7B route each request by its own tool calling, and S9 puts the deterministic policy around it. S9 beat S8 by 0.102 STS on the natural set (Holm p = 0.001), the pre-registered hypothesis N3; in 56 of the 73 items gained over three seeds S8 had made no valid call at all. Design and integration: docs/jais3.md; protocol entry, docs/evaluation_protocol.md section 10.


Recruitment. The first call for contributors, a Google Form, gathered 21 responses before the system freeze; 19 shared one writing pattern and several codes gave identical answers, so all were discarded (protocol log, 10 October) and the author wrote the locked test instead.


Metric denominator. The proposal scored Safe Task Success on gold ACT and CLARIFY items only, excluding ABSTAIN because it carries no argument content. STS is reported here over every item instead: 120 on the locked test rather than the 100 supported ones. ABSTAIN became a scored route once the delete tools were dropped and out-of-scope detection became the main thing separating the systems, so leaving it out would have hidden most of the difference between them; the per-route columns of Tables 2 and 3 report it separately either way.


Arabizi. The proposal illustrated code-switching with Arabizi («7ot alarm el-sa3a 7»). The frozen contract excludes Arabizi and the data card records it as a limitation, so code-switching in all three sets is Arabic script mixed with English words, which is what the contributors wrote: every request in the benchmark and the natural set carries Arabic script, and the build checks it.


Second annotation. The proposal planned an independent second labelling of 100 test items. The second annotator labelled 60 of the 120 test items and, beyond anything the proposal asked for, 247 natural and 227 v3 items. The total independently relabelled is therefore far above the planned 100, but the locked test's own share of it is smaller, which is one reason the new-writer sets carry the conclusions.


Set sizes. The proposal planned about 700 items split 300 train, 100 development and 300 test, the test deliberately as large as the training set because it carries the intervals. The benchmark is 458 items split 298 / 40 / 120: the MASSIVE rewriting that was to produce the bulk did not run (section 3.4), and the only human texts available at the split were the author's, so the test took as many of them as the training set could spare. The planned proportion is therefore reversed, and the consequences are reported rather than hidden: intervals of about ±0.09 on the test, a detectable difference of about 15 STS points (Appendix F), and two larger new-writer sets added afterwards to carry the conclusions.


Lures. The proposal reserved about 40 test items as lures, complete requests that look incomplete («wake me at 7 like every day»), and planned to report unnecessary clarification on them separately. No item was ever written or tagged as a lure, and the build checks that the dataset contains no such tag. Two things took their place. The contract makes recurrence itself out of scope, so the proposal's own example became an ABSTAIN item rather than a lure; and the measure survived without the subset, as the unnecessary-clarification rate over every gold ACT item (Table 2), which is 0.060 on the locked test for the rules and both classifiers alike. What is lost is the planned contrast between ordinary and deliberately misleading complete requests.


Exemplars and the contract pilot. The proposal specified an eight-example few-shot baseline; S4 runs six, the number fixed in the protocol before any model was scored. The contract was to be tried on 40 examples before being frozen; it was tried on 20 (data/pilot/), which are assistant-drafted and belong to no split.


Two secondary measures were not run. The proposal listed an invented-value rate and a bag-of-words check on whether the generation edits made labels trivially predictable. Neither is implemented under that name. Safe Task Success already fails any call whose arguments are not the gold ones and any output that breaks the schema, so an invented value costs the item, but it is not counted separately. The triviality question is answered incidentally and in the negative: S2 and S3 are bag-of-words classifiers, and they reach 0.600 and 0.625 on the locked test against the untrained rules' 0.767, so the labels are not predictable from surface word patterns. That is weaker than the planned check, which would have been run on the training data before any system was fitted.


## Appendix F. Power, calibration and the confidence gate


Detectable effect, fixed before the test was opened (evaluation_protocol.md 5.1). Simulating the paired permutation test at the planned size, 120 items in about 60 families of two, differences of about 15 STS points are detectable (power 0.73 to 0.96, depending on how far the two systems' outcomes are coupled) and differences of 5 points are not (0.11 to 0.22). The rules' locked-test lead over TF-IDF, 0.167, therefore sits only just inside what that set can resolve, which is the same message Table 6 gives from the other direction and the reason the two new-writer sets carry the conclusions. The protocol also fixed in advance that a non-significant result is inconclusive rather than evidence that two systems are equal, and that every such result is reported with its interval.


Calibration. The proposal planned temperature scaling; what was built instead is the confidence gate named in 3.4, so calibration is reported here as a property of the frozen classifiers rather than as a tuned component. On the locked test S2 scores ECE 0.264, Brier 0.442 and AURC 0.094, and S3 ECE 0.308, Brier 0.485, AURC 0.104. Both are badly over-confident: an ECE near 0.3 means the probability a classifier attaches to its own label is about thirty points away from how often that label is right. The low AURC says the ranking is still useful even though the numbers are not, which is what makes a threshold worth having.


The frozen gate never fires. configs/train.yaml fixes the rule: take the smallest threshold whose dev unsafe-execution rate is at most 0.02, so that the assistant asks for confirmation as rarely as possible. On the 40-item dev split that rate was already 0.000 at a threshold of 0, so both systems froze at tau = 0.0 and the gate is inert in every number reported elsewhere in this report. The locked test shows what the dev split was too small and too drafted to reveal: the systems do execute unsafely there, and a threshold would have caught much of it. This is a failure of the 40-item selection set, not of the gate, and it is the clearest single cost of that set's size.


Table 16. Risk and coverage on the locked test at four thresholds (results/test_results.json). Coverage: share of the 120 items executed. Unsafe: wrong calls per item. Exec. prec.: share of executions that were correct. The frozen tau is 0: the bold row of each block.

| System, tau | Coverage | STS | Unsafe | Exec. prec. |
| S2, tau = 0 (frozen) | 0.392 | 0.600 | 0.200 | 0.489 |
| S2, tau = 0.5 | 0.142 | 0.508 | 0.042 | 0.706 |
| S2, tau = 0.6 | 0.042 | 0.442 | 0.008 | 0.800 |
| S2, tau = 0.7 | 0.008 | 0.417 | 0.000 | 1.000 |
| S3, tau = 0 (frozen) | 0.367 | 0.625 | 0.167 | 0.545 |
| S3, tau = 0.5 | 0.075 | 0.492 | 0.008 | 0.889 |
| S3, tau = 0.6 | 0.025 | 0.450 | 0.000 | 1.000 |
| S3, tau = 0.7 | 0.000 | 0.425 | 0.000 | – |
