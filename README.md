# ATHAR Chat: Safe Tool Routing for Egyptian Arabic

**Applied NLP course project — Amina Yousef.**

A single-turn assistant that receives an Egyptian Arabic request must decide whether to **act**, to
**ask**, or to **decline**. ATHAR Chat makes that decision measurable. One deterministic pipeline
(normalizer → intent recognizer → argument extractor → execution policy → templated response) is
held fixed while **only the intent recognizer is swapped**, so every difference in the headline
metric is attributable to intent recognition. The metric, *Safe Task Success* (STS), is joint: an
item counts only if the system chose the right route **and** produced the right content for it.

Every protocol was registered before the systems it judges existed, every split is hash-locked
against later edits, and every number in the final report is rebuilt from committed result files
when the report is built.

## For the examiner

| To check | Where |
|---|---|
| **The submitted report** | [final_report/ATHAR_Chat_Final_Report.pdf](final_report/ATHAR_Chat_Final_Report.pdf) — 4-page main report + appendices (13 pp., A4) |
| Pre-registration, written before the systems it judges | [docs/evaluation_protocol.md](docs/evaluation_protocol.md) (H1–H3), [docs/protocol_natural.md](docs/protocol_natural.md) (N1–N3), [docs/protocol_v3.md](docs/protocol_v3.md), [docs/protocol_v4_authorship.md](docs/protocol_v4_authorship.md) |
| Every change from the course proposal | final report §3.4 (summary) and **Appendix E** (the rest, with dates) |
| Power, calibration and the confidence gate | final report **Appendix F** |
| Headline results | the tables below; sources under [`results/`](results) |
| Full technical report (long form) | [docs/report.md](docs/report.md) |
| Post hoc analyses, each declared as post hoc | [docs/posthoc_analyses.md](docs/posthoc_analyses.md) |
| Rebuild the report from the committed results | `uv run --with python-docx python final_report/build_report.py --pdf` |
| Quality gates | `uv run ruff check .`, `uv run mypy`, `uv run pytest --cov` |

The report builder is the audit trail: it refuses to run on a working tree with uncommitted
changes, re-derives every table from `results/`, checks the figures typed into sentences against
those files (`require`), and **fails the build if a decimal in the main text is not in a committed
result file**. The built PDF is committed in the commit immediately after the one it names.

## Task

| Route | Meaning |
|-----------|----------------------------------------------------------------------|
| `ACT` | Supported request, every required argument resolved → simulated tool call |
| `CLARIFY` | Supported request with missing or ambiguous arguments → template question |
| `ABSTAIN` | Request outside scope → templated decline |

Two simulated tools: `create_reminder(datetime, reminder_text)` and `create_alarm(datetime)`.
No real reminders or alarms are created. Requests are single-turn Egyptian Arabic, including
Arabic–English code-switching.

**Research question.** Does lightweight text classification (**S2**: word TF-IDF + logistic
regression; **S3**: S2 + character *n*-grams) improve Safe Task Success over keyword rules (**S1**)
when all systems share the same normalizer, argument extractor, execution policy and templates?

## Headline results

Safe Task Success on the three locked evaluation sets, each scored exactly once after its systems
were frozen. `oracle` = the shared pipeline given gold intents, i.e. the ceiling that intent
recognition cannot pass.

| Evaluation set | Writers | n | oracle | S1 rules | S2 TF-IDF | S3 + char |
|---|---|---|---|---|---|---|
| Locked test (registered) | the author | 120 | 0.808 | **0.767** | 0.600 | 0.625 |
| Natural set (registered, v2) | 17 independent native speakers | 238 | 0.786 | **0.718** | 0.513 | 0.513 |

Protocol v3 was registered before any v3 system existed:

| Protocol v3 — training data | n | S1 rules | S3 | S6 MARBERTv2 |
|---|---|---|---|---|
| Trained on drafted + author data | 236 | 0.589 | 0.500 | 0.549 |
| + 215 human messages from other writers | 236 | — | **0.589** | **0.637** |

Intervals are family-level bootstraps (10,000 resamples); paired tests permute families, with Holm
correction. Full tables, CIs and per-route breakdowns: final report Tables 2–3.

### Findings

1. **RQ1 — no: the rules beat the drafted-data classifiers.** *(pre-registered, H1)* On new
   writers the rules lead TF-IDF by **+0.206 [0.129, 0.287]** STS (Holm *p* = 0.0003; 13 of 17
   writers). On the locked test the gap holds under the pre-registered family-clustered test
   (Holm *p* ≤ 0.005) but is only borderline when test items sharing a sentence frame are treated
   as dependent *(post hoc: Holm p 0.055–0.114, and 0.526 when families and frames are joined
   into 19 clusters)* — the locked test is one writer's templated phrasing. The classifiers were trained
   on mostly AI-drafted text and over-regularized by a 40-item drafted dev set.
2. **RQ2 — yes: human-written training data close the gap, and it is authorship, not shared
   scenarios.** *(pre-registered, protocol v3)* Adding the natural-set human messages raised S3 by
   **+0.089** (Holm *p* = 0.002) and MARBERTv2 by **+0.088** (Holm *p* = 0.0002); retrained S3
   equals the rules (0.589 each). Because that human data shares v3's scenario cards, a follow-up
   *declared before collection* (protocol v4) instead trained S3 on **529 messages by 8 further
   writers on 77 scenarios in no evaluation set**: **+0.092** on the natural set and **+0.098** on
   v3 (Holm *p* = 0.004 each) — as much as the in-domain human data (−0.009, *p* = 0.82). So
   authorship carries the gain.
3. **RQ3 — yes against prompting, not against the rules.** *(post hoc, declared beforehand;*
   [scripts/posthoc_qlora_vs_fewshot.py](scripts/posthoc_qlora_vs_fewshot.py)*)* With the same base
   model and format, QLoRA Jais 2 beats 6-shot Jais 2 on new writers by **+0.112 [0.058, 0.172]**
   (Holm *p* = 0.0004) and, on the second new-writer set run as declared on 2026-12-03, by
   **+0.137 [0.072, 0.212]** (Holm *p* = 0.0003 over three sets) — almost all of it by declining
   out-of-scope requests (0.853 vs 0.300). On the locked test the gain is +0.028 (Holm *p* = 0.22),
   and fine-tuned Jais 2 still only ties the rules on v3 (+0.040, n.s.).
4. **No LLM intent recognizer beats the rules significantly on either new-writer set.** *(post
   hoc;* [scripts/posthoc_llm_vs_rules.py](scripts/posthoc_llm_vs_rules.py)*)* Jais-3-3.7B is
   **+0.025 [−0.016, 0.070]** and QLoRA Jais 2 **+0.011**; only Jais 2 8B few-shot differs, and it
   is worse.
5. **Structure beats agency.** *(pre-registered, N3)* Putting the deterministic policy with a rule
   fallback around Jais-3-7B's own tool calling adds **+0.102** STS; **56 of the 73 items gained**
   over three seeds are requests on which the model made no valid tool call at all and the fallback
   answered.
6. **The shared extractor sets the ceiling, and it is a lexicon gap.** The oracle caps every
   pipeline system at 0.808 on the locked test. **15 of its 23 failures** are one framing-lexicon
   gap (no want-verbs, missing spelling «اعمللي»); adding those words post hoc repairs **14** of
   them and raises the oracle to 0.925 and S1 to 0.883, making no item worse on train, dev or test.
   Four post hoc extractor fixes (core v1.2) then added 0.047–0.051 STS to **every** v3 system.
7. **Where the classifiers' deficit comes from.** *(post hoc, technical report §9)* Mostly their
   AI-drafted training data. With about 215 human messages from other writers added (leave one
   writer out), S3 reaches 0.697 against the rules' 0.723, a difference that is not significant;
   those messages come from the same collection as the evaluation set, so source and match are
   confounded, which is why protocol v4 above was run.

Post hoc work is listed, with its declaration dates, in
[docs/posthoc_analyses.md](docs/posthoc_analyses.md).

## Extending the LLM track: Jais 2 to Jais 3

The evaluation protocol ([docs/evaluation_protocol.md](docs/evaluation_protocol.md)) pre-registered
**Jais 2 8B** as the Arabic LLM baseline; it was the course proposal's base model. Once the CPU
comparison of rules and classifiers became primary (GPU access was not secured by the freeze; final
report §3.4), the LLM track became an extension, and **Jais 2 remains the pre-registered S4 model**.

On **2026-10-15**, after the models were frozen but before the test split was opened, MBZUAI's
Institute of Foundation Models, Inception42 and Cerebras released **Jais 3**, with native tool
calling and selectable reasoning. Rather than substitute it for the registered model, the LLM track
was *extended* to cover it, so the core comparison (H1–H3), the data and the metrics did not change:

- **Jais 3 as an intent recognizer (S4).** Jais-3-7B and Jais-3-3.7B are scored with exactly the
  prompt, exemplars and calibration used for Jais 2. This buys a like-for-like Jais 2 → Jais 3
  comparison, and a size-matched comparison of general Arabic Jais-3-3.7B with Egyptian
  Nile-Chat-4B. Jais 3's chat template needs a thinking field on every assistant turn and opens a
  reasoning block in its generation prompt; the integration handles both and is tested against the
  real (pinned) template.
- **Jais 3 doing the whole task (S8, new).** Jais-3-7B routes each request on its own through
  native tool calling: it decides whether to `create_reminder`, `create_alarm`,
  `ask_clarification` (and what is missing) or `decline` (and why), and fills in the arguments. Its
  output is scored with the same Safe Task Success as every other system. This tests the
  developers' agentic claims on Egyptian Arabic, a dialect their release does not name.
- **Fairer LLM comparisons.**
  - All models run in bf16 where the GPU supports it, with the precision recorded per result.
  - The prompt each model scores is printed and checked against its own chat template. The check
    found that Jais 2's examples carried a different role from the one it answers with; this was
    fixed before any real-split run, and a follow-up experiment showed the role made no measurable
    difference. What hurts both Jais models is giving the examples as earlier chat turns: listing
    them in the user message instead raised **dev** Safe Task Success by 8–17 points in every
    exemplar set ([docs/jais3.md](docs/jais3.md), §10). Because this was found on dev it is **not
    adopted**; it was declared as a secondary analysis, with its own paired test, before the test
    split was opened, and the locked test run checks it.
  - Jais 2 and Jais 3 are compared, paired, on 192 native out-of-scope Egyptian requests.

Design, integration details and what can be claimed: [docs/jais3.md](docs/jais3.md). Protocol
entry: [docs/evaluation_protocol.md](docs/evaluation_protocol.md), §10, 2026-10-15.

## Repository layout

```
final_report/    the course report only: its builder, its text export and the built PDF (the .docx is not committed)
docs/            supporting documents: HLD, task contract, annotation guide, data card, protocols
src/athar/       shared core: normalizer, time/argument extractor, policy, responses, schema;
                 agent.py = S8 end-to-end tool calling (Jais 3)
src/athar/data/  dataset tooling (`athar-data` CLI): validator, splitter, agreement, stats
src/athar/intent/ S1 keyword rules, S2/S3 classifiers, search + freeze (`athar-train` CLI)
src/athar/eval/  scoring, family-level statistics, robustness suite, harness (`athar-eval` CLI)
configs/         training/search config
data/            dataset, split config and manifest (CC BY 4.0, data/LICENSE); data/pilot/ = 20 assistant-drafted pilot items
tests/           unit tests for the contract and the tooling (pytest)
app/             local Streamlit demo (logic in src/athar/demo.py)
scripts/         notebook generator, Kaggle kit, smoke test, error analysis
results/         locked test outputs (core, S4/S7/S8) and the error analysis
```

`models/` holds the frozen systems (`models_v2/` and `models_v3/` those of the natural-phrasing
evaluation and protocol v3), `results/` the locked outputs and analyses, `notebooks/` the Kaggle GPU
notebooks, and `app/` the local demo. The three frozen S7 QLoRA adapters (Jais 2 8B base, seeds
0–2, about 177 MB each) are attached to the release
[s7-adapters](https://github.com/aminayousef2011/athar-chat/releases/tag/s7-adapters); their SHA-256
equal those recorded at the freeze ([docs/jais3.md](docs/jais3.md)), and `athar.intent.llm.load_lora`
refuses a file whose hash differs. The fine-tuned S6 weights are not stored.

## Setup and quality gates (CPU only)

Commands are shown for PowerShell; on macOS and Linux they are identical except that a trailing
`` ` `` line-continuation becomes `\` and `$env:X = "v"` becomes `export X=v`.

```powershell
# Behind a TLS-intercepting proxy, also set:  $env:UV_NATIVE_TLS = "1"
uv sync                 # creates .venv from uv.lock (frozen dependencies)
uv run pytest           # contract, tooling, statistics and property tests
```

```powershell
uv run ruff check .                  # lint
uv run mypy                          # types (untyped definitions disallowed)
uv run pytest --cov                  # tests + branch coverage (fails under 85%)
uv run pre-commit install            # same gates + data validation on every commit
```

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs them on Linux and Windows from the
frozen lockfile.

## Demo (CPU)

```powershell
uv run --extra ui streamlit run app/streamlit_app.py
```

Type an Egyptian Arabic request and see how S1, S2 and S3 route it (reply, tool call or
clarification question), with examples of the report's findings. A second tab shows the locked test
results and a browser of every test failure. The frozen models are hash-verified before they are
loaded; the LLM systems need GPUs and appear only through their recorded results.

## Evaluation

The protocol is pre-registered in [docs/evaluation_protocol.md](docs/evaluation_protocol.md):
hypotheses H1–H3 on Safe Task Success, family-bootstrap CIs, paired permutation tests with Holm
correction, robustness, calibration and a power analysis.

```powershell
uv run athar-eval --manifest data/splits/manifest.json --models models --split dev
uv run athar-eval --manifest data/splits/manifest.json --models models --split test --unlock-test  # once
uv run athar-ood --models models --systems S1 S2 S3   # native Egyptian evaluation + paired MSA->Egyptian gap
```

The test split is locked: `load_split(..., "test")` raises unless `unlock_test=True`, which only
the Phase 4 evaluation passes.

**Power, fixed before the test was opened.** §5.1 of the protocol simulated the paired permutation
test at the planned size (120 items in about 60 families of two): differences of about 15 STS points
are detectable (power 0.73–0.96 depending on coupling), differences of 5 points are not (0.11–0.22),
and a non-significant result is therefore *inconclusive* rather than evidence of equality. Final
report Appendix F.

**Confidence gate.** Each prediction carries a confidence (the probability of the chosen intent).
Below a threshold τ, chosen on dev at `athar-train fit` and frozen, the assistant asks for
confirmation (`للتأكيد: ... صح كده؟`) instead of executing. At runtime:
`Pipeline(recognizer, gate_threshold=tau)`. **In this project the gate is inert**: the rule takes
the smallest τ whose dev unsafe-execution rate is ≤ 0.02, and on the 40-item dev split that rate was
already 0.000 at τ = 0, so S2 and S3 both froze at **τ = 0** and no reported number is gated. On the
locked test they *do* execute unsafely (S2 0.200), where τ = 0.5 would have cut it to 0.042 and
raised execution precision from 0.489 to 0.706 — a cost of the small dev split, not of the gate.
`athar-eval` reports the pre-registered metrics ungated, plus the metrics at the frozen τ and the
full risk–coverage table; calibration (S2 ECE 0.264, S3 0.308) and that table are in final report
Appendix F.

## Dataset tooling

Collecting contributor messages: [docs/contributor_guide.md](docs/contributor_guide.md).

```powershell
uv run athar-data cards --out contrib                         # scenario cards + collection sheet
uv run --with openpyxl athar-data author-sheet --cards contrib/scenario_cards.csv   # author workbook (120 core)
uv run athar-data import-contrib filled.csv --cards contrib/scenario_cards.csv --out runs/labelling/sheet.csv
uv run athar-data build runs/labelling/sheet.csv --cards contrib/scenario_cards.csv --out data/athar.jsonl
uv run athar-data validate data/athar.jsonl --strict          # schema + dataset checks
uv run athar-data agreement-sheet data/athar.jsonl --out runs/agreement/sheet.csv
uv run athar-data kappa data/athar.jsonl runs/agreement/sheet.csv --annotator NAME --out docs/agreement
uv run athar-data split data/athar.jsonl --config data/split_config.yaml --out data/splits/manifest.json
uv run athar-data verify data/splits/manifest.json            # fails on any edit after the split
uv run athar-data crosscheck --manifest data/splits/manifest.json --split dev
uv run athar-data stats data/athar.jsonl --manifest data/splits/manifest.json --card docs/data_card.md
```

## Training and freezing (Phase 3)

```powershell
uv run athar-train fit --manifest data/splits/manifest.json --config configs/train.yaml --out models
uv run athar-train verify models     # model files, config and shared-core sources unchanged
```

`fit` reads train and dev only, searches C and n-gram ranges on dev, refits the winners on train,
and writes `models/S2.joblib`, `models/S3.joblib` and `models/freeze.json` (hashes, dev scores,
CPU time, peak memory, library versions). It refuses to overwrite an existing freeze.
Procedure: [docs/annotation_guide.md](docs/annotation_guide.md).

Extended baselines (fitted post hoc, after both evaluations; exploratory, final report Table 4): S5
frozen `multilingual-e5-small` embeddings + logistic regression, and S6 fine-tuned `MARBERTv2` over
5 seeds. Both use pinned model revisions and need the optional `neural` extra (PyTorch CPU,
transformers):

```powershell
uv sync --extra neural
uv run athar-train fit --manifest data/splits/manifest.json --config configs/train.yaml --out models --extended
uv run athar-eval --manifest data/splits/manifest.json --models models --split dev --systems all
```

## LLM baselines on GPUs (S4 / S7 / S8)

| System | Models | Code |
|---|---|---|
| S4: LLM intent recognizer, shared pipeline | Jais-3-7B, Jais-3-3.7B, Jais 2 8B (pre-registered), Nile-Chat 4B, Qwen3 8B | `athar.intent.llm` |
| S7: QLoRA fine-tuned | Jais 2 8B | `athar.intent.llm` |
| S8: end-to-end tool calling | Jais-3-7B | `athar.agent` |

All three run in [notebooks/kaggle_s4_llm.ipynb](notebooks/kaggle_s4_llm.ipynb), on Kaggle's T4 x2
GPUs or any bf16 GPU, with the same `athar` scoring code (tested offline in `tests/test_llm.py`
and `tests/test_agent.py`, with the real Jais 3 chat template as a fixture):

```powershell
uv run python scripts/build_kaggle_kit.py   # -> dist/athar-chat-kit.zip: upload as a Kaggle Dataset
uv run python scripts/make_notebook.py notebooks/kaggle_s4_llm.ipynb   # the notebook is generated from this script
uv run --extra neural --with pandas python scripts/smoke_kaggle_notebook.py [--split test]   # whole notebook on CPU, tiny models
```

Then accept the Jais 2 terms on Hugging Face (Jais 3 is not gated) and add an `HF_TOKEN` Kaggle
secret. Choose GPU T4 x2 with internet on, attach the dataset, and set the `RUN_*` flags for the run
(the run plan is in the configuration cell and [docs/jais3.md](docs/jais3.md)).

## Natural-phrasing evaluation (v2, pre-registered)

Pre-registered in [docs/protocol_natural.md](docs/protocol_natural.md) before any contributor message
was labelled: the frozen systems and the v2 systems (`src/athar/v2/`: core v1.1, S1 v1.1, grouped-CV
S2/S3, the S9 hybrid) on requests written by independent native speakers for the test scenarios.

```powershell
uv run athar-v2 verify models_v2                                   # v2 freeze (models + sources)
uv run --with openpyxl athar-data check-contrib EXPORT.xlsx --cards contrib/scenario_cards.csv `
    --manifest data/splits/manifest.json --reference data/athar.jsonl data/draft/athar_draft.jsonl `
    --out data/raw/private/contrib/kept.csv --report data/raw/private/contrib/screen.json
uv run athar-data import-contrib data/raw/private/contrib/kept.csv --cards contrib/scenario_cards.csv `
    --out data/raw/private/contrib/label.xlsx --multi-writer          # blind sheet; labels, then build
uv run athar-data lock data/natural/natural.jsonl --out data/natural/manifest.json --note "..."
uv run athar-v2 evaluate --natural data/natural/manifest.json --s8-traces T0 T1 T2 `
    --llm-results R.json ... --out results/natural/evaluation.json   # once
uv run python scripts/natural_tables.py                            # report tables -> results/natural/tables.md
uv run --with openpyxl python scripts/natural_sensitivity.py       # post hoc -> results/natural/sensitivity.md
uv run --with matplotlib python scripts/make_figures.py            # figures, incl. docs/figures/natural_routes.png
```

Outcome (locked 2026-11-02): 247 messages from 17 writers, 238 of them confirmatory; every system
scored once. **N1** (S1 > S2) and **N3** (S9 > S8) supported, **N2** (S1 v1.1 > S1) not; see
technical report §8 and `results/natural/`. The labelling sheets are private
(`data/raw/private/`), so `natural_sensitivity.py` runs only where they exist.

## Protocol v3: does human-written training data help? (gates G1–G5)

A third registered evaluation, on 236 contributor messages used by no earlier evaluation
([docs/protocol_v3.md](docs/protocol_v3.md)).

| Gate | State |
|---|---|
| G1 protocol registered | done (`3a69bc0`) |
| G2+G3 systems frozen, predictions committed | done for S3, S6 (5 seeds), the A4 control and the A5 GPU systems (A7, before labelling) |
| G4 two annotations, adjudication, lock | done: 227 of the 236 items independently relabelled, the 20 items in question adjudicated jointly, 4 gold corrections (A8, A9), manifest `750e7847` |
| G5 one scoring run | done: `results/v3/evaluation.json`; GPU systems: `results/v3/evaluation_gpu.json` (`python -m athar.v3.gpu_score`) |

```powershell
uv run python -m athar.v3 verify                     # freezes, models, predictions, sources unchanged
uv run python -m athar.v3.amend                      # amendments file still append-only
# G4: each annotator fills data/raw/private/v3/v3_label_<name>.xlsx alone, then together:
uv run --with openpyxl python scripts/adjudicate_natural.py --set v3 sheet
uv run --with openpyxl python scripts/adjudicate_natural.py --set v3 apply
uv run --with openpyxl athar-data build data/raw/private/v3/v3_gold.xlsx --cards contrib/scenario_cards.csv --out data/raw/private/v3/v3.jsonl
uv run athar-data validate data/raw/private/v3/v3.jsonl --strict
uv run athar-data lock data/raw/private/v3/v3.jsonl --out data/v3/manifest.json --note "protocol v3, G4"
# G5, once:
uv run python -m athar.v3.evaluate --manifest data/v3/manifest.json --check
uv run python -m athar.v3.evaluate --manifest data/v3/manifest.json
```

The post hoc version of this question (leave one writer out on the natural set, final report Table 5)
reproduces exactly from `scripts/posthoc_encoders_human.py human` with the cached encoders.

## Status

Complete: the locked test (2026-10-18), the pre-registered natural-phrasing evaluation
(2026-11-02), protocol v3 (2026-11-20) and the final report
([final_report/build_report.py](final_report/build_report.py)). All three registered evaluations and
the declared post hoc analyses are reported in the final report.
