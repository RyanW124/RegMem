# HaluMem-Medium evaluation

`run_halumem.py` ingests one HaluMem user in session order and answers the questions
issued after each session. It follows the revised MemConflict runner's arms:
`extract` (session-only append), `extract-exc` (append plus the same condition facts
RegMem receives), `summarize` (unverified consolidation), `regmem`, and `trustmem`
(transition check). Run `probes` first or include it in the same command. Each arm
reuses the same cached session extraction. The shared generated probes measure
final memory but never enter RegMem's gate: its tests are tied to memory items and
kept when deleting the item breaks a previously passing answer. Condition facts
are cached once per user for both `extract-exc` and `regmem`. RegMem and `trustmem`
also retry rejected updates with new facts alone before rolling back.

## Data and pilot

Use the official `HaluMem-Medium.jsonl` from pinned revision
[`cb04336aa1b732d4b24f5186c552456b4099806e`](https://huggingface.co/datasets/IAAR-Shanghai/HaluMem/commit/cb04336aa1b732d4b24f5186c552456b4099806e):

```bash
mkdir -p data/halumem
curl -fL 'https://huggingface.co/datasets/IAAR-Shanghai/HaluMem/resolve/cb04336aa1b732d4b24f5186c552456b4099806e/HaluMem-Medium.jsonl' \
  -o data/halumem/HaluMem-Medium.jsonl
```

The dataset is not copied into this repository. The runner uses only dialogue
roles, text, and timestamps as ingestion input. Reference memory points, QA
answers, and question evidence are attached to scoring output after model calls.

For a GPU-free pipeline check (the `stub` model has no meaningful accuracy):

```bash
python run_halumem.py --instance 0 --max-sessions 2 --model stub \
  --arm probes extract extract-exc summarize regmem trustmem --budget 2000 \
  --out results/halumem-smoke
```

For one real user, replace `--model stub` with `--model Qwen/Qwen3-8B` or omit
the model argument. Then submit all 20 users as a Slurm array from the RegMem
checkout. The script uses the environment you have already activated; it does
not install packages or activate one:

```bash
sbatch --array=0-19 halumem.sh --arm probes extract extract-exc summarize regmem trustmem \
  --budget 2000 --out results/halumem-full
```

One array task runs one user and all requested arms in one model process. Each
session is saved to `arms/`, shared probe and extraction inputs to `probes/`,
condition facts to `exceptions/`, and one HaluMem-compatible user record per arm
to `official/`. Rerunning the same command resumes at the next completed session.
Changed settings or data fail validation. The revised runner also rejects old
HaluMem progress logs; use a fresh `--out` (recommended) or `--overwrite` to start
the selected runs over. `--save-traces` writes detailed engine traces when needed.
The log status `new_facts_only` means the full edit failed verification but the
fallback retained the new session facts.

## Results and official scoring

Assemble all completed users and check counts:

```bash
python analyze_halumem.py --out results/halumem-full \
  --arm extract extract-exc summarize regmem trustmem --budget 2000 --expected-users 20
```

This writes per-arm `summary/*.json` diagnostics and merged
`official/*_eval_results.jsonl` files. The summaries count outcomes and questions;
they are **not** HaluMem accuracy scores.

To run [HaluMem's official LLM evaluator](https://github.com/MemTensor/HaluMem/tree/main/eval),
set up its own evaluation dependencies and API credentials, then copy the merged
results into its expected layout:

```bash
python analyze_halumem.py --out results/halumem-full --arm regmem \
  --budget 2000 --expected-users 20 --official-eval-dir /path/to/HaluMem/eval
cd /path/to/HaluMem/eval
python -c "from evaluation import main; main('regmem_b2000', 'default', user_num=20)"
```

Repeat with `extract_b2000`, `extract-exc_b2000`, `summarize_b2000`, or
`trustmem_b2000` for other arms. The official scorer reports extraction, update,
and QA metrics. It expects
both update and QA records, so use the full run for headline numbers.

RegMem presents its entire bounded memory to the QA reader and to update
grading. HaluMem's existing wrappers retrieve top-k memories instead, so compare
the RegMem arms directly and disclose this reader difference when comparing to
the published leaderboard. Generated QA sessions are ingested but excluded from
scoring, as in HaluMem's wrappers. The `official/` output retains benchmark
references for scoring; no reference is supplied to the memory policies or QA
reader.

The runner fingerprints each selected session, including its scoring labels, in
the cache and resume log. The fingerprint is used only to detect changed local
data. If an update finds no memory, the official output contains an empty
`memories_from_system` list, matching HaluMem's wrappers; the local summary
reports these as `empty_update_contexts`. HaluMem's evaluator routes such points
to its extraction metric rather than the update metric.
