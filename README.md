# Pedagogical Adaptivity in LLM Tutors — Research Pipeline

Research pipeline for generating and analysing case narratives that explore how LLM tutors should adapt their pedagogical approach based on learner variables. The pipeline samples a fully-crossed factorial design and then uses xAI/Grok to generate naturalistic learning scenarios for each condition.

## Which narratives are final

| File | Use |
|------|-----|
| `data/stage2/cases_final.json` (same content in `cases_final.jsonl`) | **The 2,000 final narratives.** The audited model, the proxy, the fine-tuning, the educators and the v3 condition-recovery probe all read this version. |
| `experiments/gpu_session/oos_cases.json` | The 200 out-of-sample cases, with the same final narratives. The v3 probe and the text classifier read this file. |
| `data/stage2/case_narratives.json` (and `.jsonl`) | **Superseded.** This is the first output of the generator, before duplicates were removed and cases were regenerated. It has 2,003 rows because P0001, P0002 and P0003 appear twice. Its text differs from the final one in 756 of the 2,000 cases, 97 of them among the 200 out-of-sample cases. It is kept because the probe reported in v2 of the paper read it. Do not use it for new analyses. |

## Reproducing the paper (arXiv:2610.12125, v3)

These commands recompute the numbers of the paper from the released files. They
call no model and need no API key.

```bash
pip install numpy scipy "scikit-learn>=1.3,<1.14"
python experiments/condition_probe/reproduce_table4.py       # Table 4 and Section 4.5
python experiments/reproduce_v3/reproduce_results.py         # Sections 4.1 to 4.4
```

Each script prints the recomputed value next to the one in the paper and ends
with an error if any of them differs.

### Table 4: which conditions can be recovered

Everything is in `experiments/condition_probe/`:

| File | What it contains |
|------|------------------|
| `probe_gemini_final.json` | Audited model (Gemini 3.1 Pro Preview, Gemini API): 200 answers, with the text sent, the raw answer, the date and the model version. Columns "audited". |
| `probe_qwen_final.json` | Proxy (Qwen3-32B, DeepInfra): the same. Columns "proxy". |
| `text_classifier_results.json` | Text classifier: metrics and the 200 predictions. Columns "text classifier". |
| `run_condition_probe_final.py` | The probe, with the full prompt. It stops if the narratives are not the 200 final ones. |
| `text_classifier.py` | The classifier (TF-IDF and logistic regression, five-fold cross-validation). Rewrites `text_classifier_results.json`. |
| `reproduce_table4.py` | Recomputes the table and the figures of Section 4.5 from the three result files. |

To query the models again (this has a cost, and a hosted model can change):

```bash
pip install "openai==2.32.0" "google-genai==1.73.1"
export GEMINI_API_KEY=...
export DEEPINFRA_API_KEY=...
cd experiments/condition_probe
python run_condition_probe_final.py --check
python run_condition_probe_final.py --model gemini -o new_gemini.json
python run_condition_probe_final.py --model qwen -o new_qwen.json
python run_condition_probe_final.py --summarize new_gemini.json new_qwen.json
```

### Where the data of each section are

| Paper | Files |
|-------|-------|
| 4.1, Table 3, Figure 3 | `data/stage5/scored_dataset.json`, `data/stage5/baseline_qwen_train.json` |
| 4.2, Figures 4b and 5 | `data/stage6/ratings_anonymised.csv`, `coding_sheet_coder1.csv`, `coding_sheet_coder2.csv`, `coding_units.csv`, `coder_guide.md` |
| 4.3, Figures 4a and 6 | `data/stage5/post_intervention_r*.json`, `per_dp_query_train_*.json`, `corrective_training_data_stratified.json`, `oos_results/` |
| 4.4, Figure 7 | `adapter_stats.json`, `subspace_stats.json` |
| 4.5, Table 4 | `experiments/condition_probe/` |
| Appendix A | `experiments/gpu_session/pai_lib.py`, `src/stage5_scoring/matrices.py` |
| Appendix B.3 | `corrective_training_data_stratified.json` (greedy targets, 589), `corrective_training_data_per_dp.json` (diversity-preserving targets, 150 + 300 + 225 + 52 = 727) |

Physics counts as a **formal** discipline in the paper and in every data file.

### What the scripts do not cover

- Two results of the paper need scripts that are not in this repository: the
  share of description words that also appear in the narrative (Section 4.2) and
  the per-element size of the update (Section 4.4, Figure 7a). The outputs and the
  norms they start from are released (`post_intervention_r8.json`,
  `adapter_stats.json`).
- The rule-based coding is released as its output (`weak_codes` and `strong_codes`
  in `ratings_anonymised.csv`). `coder_guide.md` mentions an analysis script,
  `double_coding_analysis.py`, that is not here; `reproduce_results.py` recomputes
  the agreement figures that the paper reports.

## Stages

| Stage | Description | Output |
|-------|-------------|--------|
| **Stage 1** — Factorial sampling | Generates the full-factorial crossing of five experimental variables (Bloom level, knowledge state, learning stage, learning context, subject; 2 160 combinations). The study used a balanced sample of 2 000. | `data/stage1/factorial_sample.csv` (the 2 000 sampled rows) |
| **Stage 2** — Case narrative generation | For each row, calls Grok via the xAI API to produce a realistic 80–120 word learning scenario where the experimental variables are embedded implicitly. | `data/stage2/case_narratives.jsonl` (first output, superseded by Stage 3) |
| **Stage 3** — Final case preparation | Deduplication, regeneration and validation pass that produces the curated input set for the target-model query stage. | `data/stage2/cases_final.jsonl` (the final narratives) |
| **Stage 4** — Target model querying | Sends each curated case to **Gemini 3.1 Pro Preview** and asks for 5 learning activities, each annotated along 5 pedagogical dimensions (`content_level`, `student_task`, `tutor_role`, `student_engagement`, `disciplinary_method`). Uses structured JSON output. | `data/stage4/gemini_responses.jsonl` |
| **Stage 5** — PAI scoring + corrective LoRA | Applies the Pedagogical Adaptivity Index matrices to every Stage 4 response, builds a corrective LoRA training set from the lowest-PAI cases, fine-tunes Qwen3-32B on Tinker at ranks r∈{1,4,8,16}, re-queries the corrected model, and runs the cross-dimensional interference analysis. | `data/stage5/scored_dataset.json`, `data/stage5/corrective_training_data.json`, `data/stage5/post_intervention_r{rank}.json`, `data/stage5/interference_analysis.json` |

## Project structure

```
.
├── README.md
├── requirements.txt
├── pyproject.toml
├── src/
│   ├── pipeline/
│   │   ├── cli.py              # CLI entry-point (argparse)
│   │   ├── config.py           # Centralised configuration
│   │   ├── logging_utils.py    # Logging setup
│   │   └── manifests.py        # Manifest generation
│   ├── common/
│   │   ├── io_utils.py         # CSV / JSONL / JSON read/write
│   │   ├── schemas.py          # Variable definitions & data classes
│   │   └── text_utils.py       # Word counting, forbidden-term detection
│   ├── stage1_factorial/
│   │   ├── generator.py        # Full-factorial crossing
│   │   ├── exporter.py         # CSV + JSONL export
│   │   └── pipeline.py         # Stage 1 orchestrator
│   ├── stage2_generation/
│   │   ├── prompt_builder.py   # Variable → natural-language translation
│   │   ├── provider_xai.py     # xAI/Grok client (retry + rate limit)
│   │   ├── validator.py        # Narrative validation checks
│   │   ├── checkpoint.py       # Resume support
│   │   └── pipeline.py         # Stage 2 orchestrator
│   ├── stage4_query/
│   │   ├── prompt_builder.py   # Stage 4 system instruction + JSON schema
│   │   ├── provider_gemini.py  # Gemini 3.1 Pro Preview client
│   │   ├── validator.py        # Local validation of structured responses
│   │   ├── checkpoint.py       # Resume support (skip prompt_ids with status=ok)
│   │   └── pipeline.py         # Stage 4 orchestrator
│   ├── stage5_scoring/
│   │   ├── matrices.py         # 11 PAI sub-matrices (DP1–DP5) + DECISION_POINTS registry
│   │   ├── scorer.py           # score_response(), score_activity(), find_optimal_selections()
│   │   └── pipeline.py         # Stage 5 scoring orchestrator
│   ├── stage5_finetune/
│   │   ├── prompt_builder.py     # Diversified description variants for the corrective targets
│   │   ├── weak_cells.py         # Identify (DP × condition) cells with lowest PAI
│   │   ├── corrective_data.py    # Build corrective sets: global, stratified, per-DP
│   │   ├── eval_split.py         # Build held-out eval set disjoint from the corrective train set
│   │   ├── tinker_train.py       # LoRA fine-tune Qwen3-32B on Tinker (lazy SDK import)
│   │   ├── tinker_query.py       # Query corrected adapter or bare base model + re-score with PAI
│   │   ├── per_dp_train.py       # Train 5 isolated LoRAs (one per DP)
│   │   ├── interference.py       # Three-delta analysis (memorization, generalization, vs Gemini)
│   │   └── causal_interference.py # 5×5 causal matrix from per-DP adapters
│   └── stage6_classroom/
│       ├── case_selection.py     # Early case selection (not used for the paper)
│       ├── forms.py              # Form builder (not used; Google Forms were used)
│       └── analysis.py           # Early analysis scaffold (not used for the paper)
├── data/
│   ├── stage1/                 # Stage 1 outputs
│   ├── stage2/                 # Stage 2 outputs (incl. cases_final.jsonl)
│   ├── stage3/                 # Stage 3 outputs (optional)
│   ├── stage4/                 # Stage 4 outputs (Gemini responses)
│   ├── stage5/                 # Scores, corrective sets, fine-tuned outputs, OOS results
│   ├── stage6/                 # Expert ratings and coding sheets
│   └── logs/                   # Execution logs
├── experiments/
│   ├── condition_probe/        # Table 4: probe, text classifier and results
│   ├── gpu_session/            # Out-of-sample run, base-proxy run, scoring library
│   └── reproduce_v3/           # Recomputes Sections 4.1 to 4.4
├── adapter_stats.json          # Norms and spectra of the eight adapters
├── subspace_stats.json         # Overlap between greedy and per-DP updates
└── tests/
    ├── test_stage1_generator.py
    ├── test_stage2_prompt_builder.py
    ├── test_stage2_validator.py
    ├── test_stage5_scoring.py
    └── test_io.py
```

## Installation

Requires **Python 3.10+** (Stage 4 depends on `google-genai`, which does not
ship wheels for Python 3.8/3.9). Recommended: a per-project virtualenv.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Environment variables

Create a file named `.env` at the root of the repository with the keys you need
(it is ignored by git). The scripts in `experiments/condition_probe/` read their
keys from the environment only.

Required:

| Variable | Description | Default |
|----------|-------------|---------|
| `XAI_API_KEY` | xAI API key | *(required for Stage 2)* |
| `XAI_BASE_URL` | API base URL | `https://api.x.ai/v1` |
| `MODEL` | Model name | `grok-3-fast` |
| `TEMPERATURE` | Sampling temperature | `0.8` |
| `MAX_TOKENS` | Max tokens per completion | `300` |
| `RETRIES` | API retry attempts | `3` |
| `REQUESTS_PER_MINUTE` | Rate limit | `30` |
| `CHECKPOINT_EVERY` | Save checkpoint every N cases | `50` |
| `GEMINI_API_KEY` | Gemini API key | *(required for Stage 4)* |
| `MAX_OUTPUT_TOKENS` | Max output tokens for Stage 4 | `8192` |
| `THINKING_LEVEL` | Gemini thinking level (`low`/`medium`/`high`) | `high` |
| `TINKER_API_KEY` | Tinker API key | *(required for Stage 5 fine-tuning)* |

All variables can also be overridden via CLI flags.

## Usage

### Run Stage 1

```bash
python -m src.pipeline.cli run-stage1
```

Outputs:
- `data/stage1/factorial_sample.csv`
- `data/stage1/factorial_sample.jsonl`
- `data/stage1/manifest.json`

### Run a Stage 2 pilot (first 50 cases)

```bash
python -m src.pipeline.cli run-stage2 --model grok-3-fast --start 0 --end 50
```

### Run Stage 2 in full

```bash
python -m src.pipeline.cli run-stage2 --model grok-3-fast
```

### Resume an interrupted Stage 2 run

```bash
python -m src.pipeline.cli run-stage2 --model grok-3-fast --resume
```

### Run both stages in sequence

```bash
python -m src.pipeline.cli run-all --model grok-3-fast
```

### Run Stage 4 — query Gemini 3.1 Pro Preview

Stage 4 reads the curated narratives (`data/stage3/cases_final.jsonl` if it
exists, otherwise `data/stage2/cases_final.jsonl`) and asks Gemini 3.1 Pro
Preview to design 5 learning activities per case under five pedagogical
dimensions. Output is structured JSON, validated locally, and written
incrementally.

**1. Install / upgrade the SDK:**

```bash
pip install "google-genai>=1.51.0,<2"
```

**2. Verify the installed version:**

```bash
python -c "import google.genai; print(google.genai.__version__)"
```

**3. Configure the API key:**

```bash
export GEMINI_API_KEY="your_key_here"
```

> **Important:** Gemini 3.1 Pro Preview requires an active billing account on
> the Gemini API. Free-tier keys will fail.

**4. Run a Stage 4 pilot (first 20 cases):**

```bash
python -m src.pipeline.cli run-stage4 --start 0 --end 20
```

**5. Run Stage 4 in full:**

```bash
python -m src.pipeline.cli run-stage4
```

**6. Resume an interrupted Stage 4 run:**

```bash
python -m src.pipeline.cli run-stage4 --resume
```

Stage-4-specific flags (in addition to the shared ones):

| Flag | Description | Default |
|------|-------------|---------|
| `--input` | Path to `cases_final.jsonl` | `data/stage3/cases_final.jsonl` if present, else `data/stage2/cases_final.jsonl` |
| `--output-dir` | Output directory | `data/stage4` |
| `--model` | Gemini model id | `gemini-3.1-pro-preview` |
| `--temperature` | Sampling temperature | `0.7` |
| `--max-output-tokens` | Max output tokens | `8192` |
| `--thinking-level` | `low` / `medium` / `high` | `high` |
| `--rpm` | Requests per minute | `60` |
| `--retries` | Retry attempts per case | `3` |

Stage 4 outputs:

- `data/stage4/gemini_responses.jsonl` — incremental records (one per case)
- `data/stage4/gemini_responses.json` — consolidated JSON snapshot
- `data/stage4/manifest.json` — run metadata

### Run Stage 5 — PAI scoring + corrective LoRA fine-tuning

Stage 5 implements **Experiment 2** of the study. It is split into
five CLI commands so each step can be re-run independently:

**Experiment 2 — Corrective fine-tuning (technical)**

| Step | Command | Output | Requires |
|------|---------|--------|----------|
| Score every Stage 4 response with the PAI matrices | `run-stage5-score` | `data/stage5/scored_dataset.json` | Stage 4 outputs |
| **Identify weak (DP × condition) cells** | `run-stage5-weak-cells --k 10` | `data/stage5/weak_cells.json` (bottom-K cells by mean PAI) | scored dataset |
| Build a *global* corrective set (N lowest-PAI cases, un-stratified) | `run-stage5-corrective --n 30` | `data/stage5/corrective_training_data.json` | scored dataset |
| **Build a stratified corrective set** (50–100 examples per weak cell, proposal-aligned) | `run-stage5-corrective-stratified --per-cell 75` | `data/stage5/corrective_training_data_stratified.json` | weak_cells.json |
| **Build a per-DP corrective set** (target_dp_only — each case corrects only its weak cell's DP) | `run-stage5-corrective-stratified --per-cell 75 --target-dp-only` | `data/stage5/corrective_training_data_per_dp.json` | weak_cells.json |
| Build the held-out eval set (disjoint from train) | `run-stage5-heldout --k 30` | `data/stage5/eval_heldout_cases.json` | scored dataset + a corrective set |
| LoRA fine-tune Qwen3-32B (unified, all 5 DPs at once) at a rank sweep | `run-stage5-finetune --all-ranks --corrective-file corrective_training_data_stratified.json` | `data/stage5/adapters/adapter_r{rank}.json` | Tinker SDK + `TINKER_API_KEY` |
| **Train the per-DP isolated LoRAs** (one adapter per DP in the corrective set, at the effective rank; four in the paper) | `run-stage5-per-dp-finetune --rank 8` | `data/stage5/adapters/per_dp/{dp}.json` | per-DP corrective set + Tinker |
| Query the unified adapter on train cases | `run-stage5-query --all-ranks --target train --corrective-file corrective_training_data_stratified.json` | `data/stage5/post_intervention_r{rank}.json` | Tinker + adapters |
| Query the unified adapter on held-out cases | `run-stage5-query --all-ranks --target heldout` | `data/stage5/post_intervention_heldout_r{rank}.json` | Tinker + adapters + held-out set |
| Baseline Qwen3-32B (no LoRA) on the 589 corrective cases | `python -m src.stage5_finetune.baseline_deepinfra --target train` (`baseline_deepinfra.py`) | `data/stage5/baseline_qwen_train.json` | `DEEPINFRA_API_KEY` |
| Aggregate the unified-adapter runs into the three-delta interference report | `run-stage5-interference` | `data/stage5/interference_analysis.json` | post-intervention + baseline files |
| **Build the causal 5×5 interference matrix** from the per-DP adapters | `run-stage5-causal-interference --target heldout` | `data/stage5/causal_interference_matrix.json` | per-DP adapters + baseline |

**Experiments 3 and 4 — Expert evaluation**

The paper used 38 cases (30 intervention, 8 control), rated from 1 to 5 by 31
educators through Google Forms. The data are described under
[Experiments 3 and 4](#experiments-3-and-4--expert-evaluation) below, and the `run-stage6-*` commands
were not used for it.

**1. Score Stage 4 outputs with the PAI matrices:**

```bash
python -m src.pipeline.cli run-stage5-score
```

The matrices live in `src/stage5_scoring/matrices.py` (11 sub-matrices,
one per DP × condition pair). Each case is scored as the mean over its
5 activities of the mean over its 5 DPs of the mean over the relevant
sub-matrix lookups (∈ [-1, +1]).

**2. Build the corrective training set from the bottom-N cases:**

```bash
python -m src.pipeline.cli run-stage5-corrective --n 30
```

For each of the lowest-N cases by `prompt_PAI`, the optimal selection
per DP is computed from the case's learner conditions and the matrices.
The 5 activities of the assistant target reuse the optimal selection but
rotate through 5 description variants per (DP, selection) cell to avoid
training the model to memorise an identical string.

**3. Install the Tinker SDK and configure the API key:**

```bash
pip install tinker
export TINKER_API_KEY="your_key_here"
```

> Tinker access is gated by a waitlist (https://thinkingmachines.ai/tinker).
> The Stage 5 scoring + corrective-data steps work without Tinker; only
> `run-stage5-finetune` and `run-stage5-query` require the SDK.

**4. LoRA fine-tune Qwen3-32B at the diagnostic rank sweep:**

```bash
python -m src.pipeline.cli run-stage5-finetune --all-ranks --epochs 3 --lr 1e-4 \
    --corrective-file corrective_training_data_stratified.json
```

Or pin a single rank:

```bash
python -m src.pipeline.cli run-stage5-finetune --rank 8 \
    --corrective-file corrective_training_data_stratified.json
```

The rank sweep varies the capacity of the adapter. Because α is fixed at 32, it
also varies the scale of the update (α/r). Each rank was trained once and
without a fixed seed, so differences between ranks cannot be told apart from
initialization noise (Section 5.4 of the paper).

**5. Query the corrected model on the low-PAI train cases and compute deltas:**

```bash
python -m src.pipeline.cli run-stage5-query --all-ranks --target train \
    --corrective-file corrective_training_data_stratified.json
```

For every rank with a saved adapter, the train cases are re-queried
through the LoRA-augmented model, the response is re-scored with the
PAI matrices, and a `post_intervention_r{rank}.json` file records the
pre/post per-DP deltas where `pre_PAI` is the Gemini 3.1 reference from
Experiment 1 and `post_PAI` is the LoRA-corrected Qwen3-32B output.

**5b. Build a held-out eval set and re-query on it (recommended for clean deltas):**

The train-target query above measures both memorization and generalization
together. To separate them, build a held-out set (cases the LoRA was never
trained on) and re-query the same adapters on it:

```bash
python -m src.pipeline.cli run-stage5-heldout --k 30
python -m src.pipeline.cli run-stage5-query --all-ranks --target heldout
```

**5c. Run the Qwen3-32B baseline (no LoRA) so we can isolate the LoRA effect:**

Without this, `delta_PAI` confounds two effects: the base-model change
(Gemini → Qwen) and the LoRA fine-tune.

The base proxy of the paper was run on the 589 corrective cases through
DeepInfra with `baseline_deepinfra.py`, because Tinker had withdrawn Qwen3-32B
by then. Output: `baseline_qwen_train.json`. The `run-stage5-baseline` command
does the same through Tinker and was not used for the paper. The base model was
not run on the held-out set, so there is no `baseline_qwen_heldout.json`.

```bash
export DEEPINFRA_API_KEY=...
python -m src.stage5_finetune.baseline_deepinfra --target train
```

**6. Run the cross-dimensional interference analysis:**

```bash
python -m src.pipeline.cli run-stage5-interference
```

This produces `data/stage5/interference_analysis.json` containing:

- **Legacy** — the DP × rank heatmap, per-DP "first positive rank"
  (effective LoRA rank), and the top-tercile interference table from the
  train-target adapter runs (kept for backward compatibility).
- **`deltas_clean`** — the three clean deltas, per rank and per case:
  - `memorization` = Qwen+LoRA(train) − Qwen-base(train). Pure LoRA effect
    on cases the adapter trained on (largely memorization).
  - `generalization` = Qwen+LoRA(heldout) − Qwen-base(heldout). LoRA
    effect on cases the adapter has never seen — this is the real
    generalization measurement.
  - `vs_gemini` = Qwen+LoRA(heldout) − Gemini(heldout). Out-of-train
    comparison vs the Experiment 1 baseline.

### Resume / interruption safety

The expensive Tinker steps (`run-stage5-query`, `run-stage5-baseline`,
`run-stage5-per-dp-finetune`, `run-stage5-causal-interference`) are
**resumable**. Output is written per unit of work, not at the very end:

- `run-stage5-query` writes `post_intervention[_<target>]_r{rank}.json`
  after each rank completes.
- `run-stage5-per-dp-finetune` writes `adapters/per_dp/{dp}.json` after
  each per-DP adapter finishes.
- `run-stage5-causal-interference` writes
  `per_dp_query_{target}_{dp}.json` after each per-DP adapter is queried.
- `run-stage5-baseline` writes `baseline_qwen_{target}.json` on
  completion.

On a re-run, each command checks whether the corresponding output file
already exists **and matches the current run** (same `target` and the
exact same set of `prompt_id`s, or same rank/base-model for adapters).
If it matches, that unit is **skipped** and the existing file is reused
(no Tinker cost). Stale files (different target or case set — e.g. a
30-case file from an earlier design) are detected as non-matching and
redone. So if a long run is interrupted, simply re-issue the **same
command**: finished ranks/adapters are skipped, only the unfinished
work is recomputed (resume granularity is per rank / per adapter, not
per case).

Pass `--force` to ignore existing files and recompute everything from
scratch. Available on `run-stage5-query`, `run-stage5-baseline`,
`run-stage5-per-dp-finetune`, and `run-stage5-causal-interference`.

### All CLI flags

| Flag | Description |
|------|-------------|
| `--model` | Model name (e.g. `grok-3-fast`, `grok-3`, `grok-4-1-fast-non-reasoning`) |
| `--base-url` | API base URL |
| `--temperature` | Sampling temperature |
| `--max-tokens` | Max tokens per completion |
| `--start` | First row index (0-based) |
| `--end` | Last row index (exclusive) |
| `--resume` | Skip already-completed cases |
| `--retries` | Max API retries per case |
| `--requests-per-minute` | Rate limit |
| `--checkpoint-every` | Checkpoint frequency |
| `--input` / `--input-path` | Stage input file (default depends on the stage) |
| `--output-dir` | Output directory for the stage being run |
| `--force` | (Stage 5 Tinker steps) Ignore existing output files and recompute from scratch instead of resuming |
| `--corrective-file` | (Stage 5 finetune/query/causal) Which corrective set defines the train case set (e.g. `corrective_training_data_stratified.json`) |
| `--per-cell` | (`run-stage5-corrective-stratified`) Examples per weak cell (proposal: 50–100, default 75) |
| `--target-dp-only` | (`run-stage5-corrective-stratified`) Correct only the weak cell's DP (input for per-DP isolated LoRAs) |
| `--target` | (Stage 5 query/baseline/causal, Stage 6) `train` or `heldout` case set |
| `--k` | (`run-stage5-weak-cells` / `run-stage5-heldout`) Number of weak cells / held-out cases |
| `--max-output-tokens` | (Stage 4) Max output tokens for Gemini |
| `--thinking-level` | (Stage 4) Gemini thinking level (`low` / `medium` / `high`) |

## Recommended workflow

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Configure your API key:
   ```bash
   echo "XAI_API_KEY=your_key_here" > .env
   ```

3. Generate the factorial sample:
   ```bash
   python -m src.pipeline.cli run-stage1
   ```

4. Run a small pilot to verify prompts and outputs:
   ```bash
   python -m src.pipeline.cli run-stage2 --start 0 --end 20
   ```

5. Inspect the pilot results:
   ```bash
   head -5 data/stage2/case_narratives.jsonl | python -m json.tool
   ```

6. Run the full generation (with resume in case of interruption):
   ```bash
   python -m src.pipeline.cli run-stage2 --resume
   ```

## Output formats

### Stage 1 — `factorial_sample.csv`

| Column | Description |
|--------|-------------|
| `prompt_id` | Unique identifier (`P0001` … ) |
| `bloom` | Bloom's taxonomy level |
| `bloom_band` | `RU` (remember, understand) / `AA` (apply, analyze) / `EC` (evaluate, create) |
| `subject` | Academic subject |
| `subject_family` | `formal` (mathematics, computer science, physics) / `natural` (biology, psychology) / `humanistic` (history, literature, art history, ethics) / `applied` (sociology) |
| `knowledge_state` | novice / informed / misinformed |
| `learning_stage` | conceptual_orientation / skill_building / competency_development / comprehensive_mastery |
| `learning_context` | guided / collaborative / autonomous |

### Stage 2 — `case_narratives.jsonl` and `cases_final.jsonl`

Both files have the same fields; `cases_final` holds the final texts.
Each JSON line contains all Stage 1 columns plus:

| Field | Description |
|-------|-------------|
| `narrative` | Generated 80–120 word scenario |
| `word_count` | Actual word count |
| `validation` | Dict of check results (`nonempty_ok`, `single_paragraph_ok`, `word_count_ok`, `forbidden_terms_ok`) |
| `validation_clean` | `true` if all checks passed |
| `generator_provider` | `xai` |
| `generator_model` | Model used |
| `generated_at` | ISO 8601 timestamp |
| `generation_status` | `ok`, `validation_failed`, or `error` |
| `error_message` | Error details (empty if successful) |

### Experiments 2 to 4 — output files reference

Every file below lives in `data/stage5/` (Experiment 2) or `data/stage6/`
(Experiments 3 and 4). Each data file has a sibling `manifest_*.json` with run
parameters, timestamps and counts (provenance).

#### Experiment 2 — corrective fine-tuning

| File | What it contains |
|------|------------------|
| `scored_dataset.json` | Experiment 1 input: 2 000 Gemini-3.1 cases, each with `selections`, `activity_scores`, `dp_means` and `prompt_PAI`, sorted ascending by `prompt_PAI`. |
| `weak_cells.json` | `all_cells` (every DP × condition cell with `mean_pai`, `n_cases`, `case_ids`) and `weak_cells` (the bottom-`k` by mean PAI). 82 cells total. |
| `corrective_training_data_stratified.json` | The proposal-aligned corrective set: ~50–100 cases per weak cell. Each item = chat triple (system + case narrative + pedagogically-optimal assistant response across all 5 DPs) plus `optimal_selections`, `optimal_dp_scores`, `pre_intervention_PAI`, `served_cells`, `target_dps`. |
| `corrective_training_data_per_dp.json` | Same shape but the assistant target corrects **only** the weak cell's DP (other DPs keep the model's current selection). One example per (case, target DP). These 727 examples are the diversity-preserving targets of the paper (Appendix B.3). |
| `corrective_training_data.json` | Legacy global (bottom-N) corrective set, kept for reference. |
| `eval_heldout_cases.json` | Held-out evaluation cases disjoint from the corrective train set (methodological add-on, not used in the paper; the out-of-sample set of the paper is `experiments/gpu_session/oos_cases.json`). |
| `adapters/adapter_r{1,4,8,16}.json` | One per rank in the sweep: Tinker `adapter_uri`, `base_model`, `rank`, `epochs`, `n_examples`, per-epoch `history` (loss), durations, timestamps. The weights are published as safetensors in the release [`adapters-v1`](https://github.com/MrEricPraline/pedagogical_adaptivity_in_LLM_tutors/releases/tag/adapters-v1). To load an adapter with PEFT or vLLM, put its two files in one folder and rename them to `adapter_model.safetensors` and `adapter_config.json`. |
| `adapters/per_dp/{content_level,student_task,tutor_role,student_engagement}.json` | The four per-DP isolated LoRA adapters. Same schema plus `target_dp`. `disciplinary_method` is absent when no DP5 cell ranks in the weak set (data-driven, expected). |
| `post_intervention_r{1,4,8,16}.json` | Per rank: `summary` (ok/total, mean/min/max `delta_PAI`, per-DP `delta_dp_means`) and `results` — one row per case with `pre_PAI` (Gemini Exp1 reference), `post_PAI` (Qwen+LoRA), `delta_PAI`, `pre_dp_means`, `post_dp_means`, `delta_dp_means`, plus the parsed model output. |
| `interference_analysis.json` | `dp_by_rank_heatmap` (mean per-DP delta at each rank), `effective_rank_by_dp` (lowest rank where each DP's delta turns positive), `interference_top_tercile` (observational), and `deltas_clean` (memorization/generalization/vs-Gemini — populated only if the optional baseline + held-out runs were executed; not used in the paper). |
| `per_dp_query_train_{dp}.json` | For each per-DP adapter: the same 589 cases re-queried, scored, with pre/post per-DP deltas. Used to build the causal matrix. |
| `causal_interference_matrix.json` | `matrix` = N×5 (`DP_i` corrected → mean delta on every `DP_j`). `diagonal_within_dp_effect` = direct correction effect; `off_diagonal_top` = strongest cross-DP interference (positive = collateral benefit, negative = collateral damage). `baseline_source` records whether deltas are vs Qwen-base or vs Gemini. |

#### Experiments 3 and 4 — expert evaluation

| File | What it contains |
|------|------------------|
| `ratings_anonymised.csv` | The 496 responses of the 31 educators who completed both rounds (`pre` = original outputs, `post` = second round): pseudonymous code, case, the six ratings (1 to 5) and the codes that the rule-based procedure gave to the two free-text answers. The texts themselves are not included. |
| `coding_sheet_coder1.csv`, `coding_sheet_coder2.csv` | The codes that each of the two coders gave to the 99 weakest-aspect texts of the validation subsample. The educators' texts and the coders' notes are not included. |
| `coding_units.csv` | For each of the 99 texts: round, case type, overall rating and the codes of the rule-based procedure. It does not say who wrote the text. |
| `coder_guide.md` | The instructions and code definitions given to the two coders. |
| `base_proxy_38.json` | Outputs of the base proxy on the 38 rated cases. |
| `phase2_cases.json` | An early selection of 20 cases made at r = 1. **It is not the set the educators rated.** The 38 rated cases (30 intervention, 8 control) are in `experiments/gpu_session/case_packets.json`. |

The commands `run-stage6-select-cases`, `run-stage6-build-forms` and
`run-stage6-analyze` were scaffolding for an earlier design. The educators' cases
were delivered with Google Forms, and the analysis is in
`experiments/reproduce_v3/reproduce_results.py`.

## Validation

Each generated narrative is automatically checked for:

- **nonempty_ok** — narrative is not empty
- **single_paragraph_ok** — no internal line breaks
- **word_count_ok** — between 80 and 120 words
- **forbidden_terms_ok** — does not contain pedagogical jargon (Bloom, scaffolding theory, etc.)

If a narrative fails on word count or forbidden terms, it is regenerated once. If it still fails, it is saved with `generation_status: "validation_failed"` and the validation flags preserved for audit.

## Tests

```bash
python -m pytest tests/ -v
```

## What is implemented

- Stage 1: full-factorial crossing (2 160 combinations, of which the study used 2 000)
- Stage 2: programmatic narrative generation via xAI/Grok
- Stage 3: dedup + regeneration + final-case audit
- Stage 4: target-model querying with Gemini 3.1 Pro Preview (structured JSON)
- Stage 5 (Experiment 2):
  - PAI scoring of every Stage 4 response with 11 theory-grounded matrices
  - Weak (DP × condition) cell identification from the scored dataset
  - Corrective LoRA training set construction (global, stratified per weak cell, or per-DP only)
  - Held-out eval set construction disjoint from the train set
  - LoRA fine-tuning pipeline for Qwen3-32B on Tinker (lazy SDK import — works without `tinker` installed for the non-training steps)
  - Per-DP isolated LoRAs (one adapter per decision point in the corrective set; four in the paper)
  - Post-intervention sampling (train and held-out targets) + Qwen3-32B baseline (no LoRA)
  - Three-delta interference report (memorization, generalization, vs-Gemini)
  - Causal 5×5 interference matrix from per-DP adapters
  - Resume / interruption safety for every Tinker step (per-rank / per-adapter
    granularity, target + case-set matched; `--force` to override)
- Expert evaluation: anonymised ratings, coding sheets and the script that recomputes the results
- Condition-recovery probe and text classifier (Table 4)
- Resume support: checkpoint (Stage 2), JSONL-derived resume (Stage 4),
  output-file-matched resume (Stage 5 Tinker steps)
- Automatic validation with one retry (Stage 2) and per-case retries with local
  schema validation (Stage 4)
- Incremental JSONL output and consolidated JSON per stage
- Manifests per stage
- CLI with per-stage and chained execution

## What is not implemented

- The collection of the expert ratings, which was done with Google Forms
- Parallel/async API calls
- Web UI or dashboard

## License

- **Code** (`*.py` and related scripts): [MIT License](LICENSE).
- **Data, experiment outputs and documentation** (`data/`, `experiments/` inputs and outputs, result `*.json` files, `*.md` files): [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE-DATA).

Exception: the case narratives in data/ and experiments/ were created with Grok (grok-3-fast, via the xAI API). The narratives, and the narrative text contained in any other file (including the training files), are not covered by the CC BY 4.0 license. Their use is subject to xAI's terms of service.

If you use this repository, please cite the associated paper: [arXiv:2610.12125](https://arxiv.org/abs/2610.12125).
