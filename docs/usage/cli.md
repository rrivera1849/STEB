# CLI Usage

STEB provides a command-line interface for running evaluations and managing datasets.

## Running Evaluations

### Run the Standard Benchmark

```bash
steb "rrivera1849/LUAR-MUD"
```

This is the configuration reported in the paper. With no task or `--preset`, `steb <MODEL>` is equivalent to `steb <MODEL> --preset benchmark`.

### Run with a Preset

```bash
steb --preset fast "rrivera1849/LUAR-MUD"
steb --preset sanity "rrivera1849/LUAR-MUD"
steb --preset shared-task "rrivera1849/LUAR-MUD"
```

The `shared-task` preset runs exactly the runs that the `v1.1` boards score, each at the episode configuration the boards expect, and nothing else. See the [Shared Task Walkthrough](../shared-task.md).

Two options restrict a preset without changing its settings:

| Option | Description |
|---|---|
| `--dataset NAME [NAME ...]` | Only run these datasets of the preset |
| `--debug` | Only run the first dataset of each task (or those given with `--dataset`), print every planned run, and show progress bars |

### Run a Specific Task

```bash
steb clustering "rrivera1849/LUAR-MUD" --dataset "sms_spam" -e 1
```

### Run All Tasks

```bash
steb all "rrivera1849/LUAR-MUD"
```

Uses per-task defaults from `TASK_DEFAULTS`.

### Common Options

| Option | Description |
|---|---|
| `-e`, `--episode-sizes` | Number of atomic units to form a writing sample |
| `--n-episodes-per-class` | Number of examples per class. Pass an integer or `auto`. Default: per-task default from `TASK_DEFAULTS` |
| `--batch-size` | Batch size for embedding (default: 32) |
| `--output-folder` | Folder to save results to |
| `--force-reload` | Force reload datasets |
| `--force-rerun` | Re-run all tasks even if metrics already exist |
| `--force-rerun-oa` | Re-run the `order_alignment` task only |
| `--progress-bar` | Show a progress bar |
| `--seed` | Random seed (default: 42) |
| `--truncate` | Truncate each text to the token cap instead of chunking and mean-pooling |
| `--max-tokens` | Per-text token cap. Capped at the model's native max. Default: model max |
| `--model-type` | How to load the model: `auto` (default), `hf`, `causal` or `sentence_transformer`. See [Model Loading](#model-loading) |
| `--trust-remote-code`, `--no-trust-remote-code` | Whether code from the model repository may run (default: yes) |
| `--revision` | Hub revision (branch, tag or commit) of the model. Default: the main branch |

### Model Loading

| `--model-type` | Pooling |
|---|---|
| `auto` | Detected from the repository: last-token pooling for causal LMs, mean pooling for encoders. Repositories that only have the sentence-transformers format use their own modules |
| `hf` | Mean pooling |
| `causal` | Last-token pooling |
| `sentence_transformer` | The pooling, normalization and other modules specified by the repository |

`auto` ignores the sentence-transformers configuration of a repository that also has a top-level `config.json`, and prints a warning when that changes the pooling or leaves out a module. For example, `BAAI/bge-base-en-v1.5` specifies CLS pooling and normalization, so run it with:

```bash
steb "BAAI/bge-base-en-v1.5" --model-type sentence_transformer
```

The results folder does not depend on these options. When you change them for the same model, use `--force-rerun` or another `--output-folder`; otherwise existing results are kept.

With `--no-trust-remote-code`, no code from the model repository runs, and models that need it (e.g. `jinaai/jina-embeddings-v3`) are refused with an explanation. The exception are models whose code the STEB maintainers reviewed, listed in `steb/models/approved_remote_code.json` (currently `rrivera1849/LUAR-MUD` and `rrivera1849/LUAR-CRUD`): they run their own code at the reviewed commit, and other revisions of them are refused. See [Approving a model](../developer/adding-models.md#approving-a-model-that-needs-its-own-code). This includes models whose config names a custom `AutoModel` or tokenizer class, custom sentence-transformers modules, and pickled `tfidfngrams:` vectorizers. The option concerns models only: a few datasets are loaded with a dataset script from the Hub in either case.

How the model was loaded, including the resolved commit, is recorded under `model_loading` in the run log (`{output_folder}/logs/`).

### List Available Datasets

```bash
steb clustering --list-datasets
steb retrieval --list-datasets
```

## Utility Commands

### Check a Model

```bash
steb check "rrivera1849/LUAR-MUD"
steb check "<org/model>" --revision <commit> --dataset eWAVE --progress-bar
```

Loads the model as the shared task does, prints how it was loaded, and checks that its embeddings are finite, not constant, deterministic, and do not depend on the batch size or on the other texts in the batch. Prints `PASS` or `FAIL` per check and exits with status 1 if any check fails. It takes the [loading options](#model-loading) of the run commands. Other options: `--dataset` (also run one dataset, which can be slow on a CPU; a larger `--batch-size`, such as 64, can help), `--tolerance` (default `1e-3`, or `5e-2` for float16 and bfloat16 models) and `--debug`.

### Score Results

```bash
steb score results --model LUAR-MUD
steb score my_results --version paper --output my_scores.jsonl --json
```

Writes the tidy `scores.jsonl` for the results folders given (default: the results directory) and prints each model's scores on every board of a version (`v1.1` by default), with task, axis and column breakdowns, the boards it is complete on, and the runs that are missing or at another episode configuration. It reads only the given results and the board file shipped with STEB.

### Validate Configs

Check that all dataset `config.json` files are well-formed:

```bash
steb validate
```

### Scaffold a New Dataset

For a Hugging Face dataset:

```bash
steb new-dataset my_dataset --type huggingface
```

For a custom dataset, with a loader stub:

```bash
steb new-dataset my_dataset --type custom
```

See [Adding Datasets](../developer/adding-datasets.md) for the full workflow.

### Preview Dataset Statistics

Inspect class counts, resolved `n_episodes_per_class`, and any dropped classes for an upcoming benchmark run, without loading a model. You can preview the full benchmark preset, a single task across all supported datasets, or a single dataset:

```bash
steb preview --preset benchmark
steb preview --task clustering
steb preview --dataset corpus-of-diverse-styles
```

By default the report is written to `preview.txt`; override with `-o`.
