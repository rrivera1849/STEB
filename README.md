# STEB: Style Text Embedding Benchmark

STEB is a framework for evaluating style text embeddings across a variety of tasks and datasets. It is modular and extensible, making it straightforward to add new models, datasets, and evaluation tasks. Read the paper [here](https://arxiv.org/abs/2606.31741). STEB also includes [AuthBench](https://arxiv.org/abs/2609.06771), a large-scale multilingual authorship retrieval benchmark, as ten per-language datasets with built-in length and topic breakdowns — see [Running AuthBench in STEB](#running-authbench-in-steb) below.

**[Leaderboard](https://huggingface.co/spaces/steb-benchmark/steb-leaderboard)**: current results for every benchmarked model, with the operational and definitional STEB scores, multilingual and application scores, and results on every dataset. See [Submitting your model](#submitting-your-model) to add yours.

## Installation

STEB needs Python 3.11, 3.12 or 3.13. Python 3.14 does not work yet. Check with `python3 --version`, and use e.g. `python3.12` below if your default is another version.

```bash
python3 -m venv steb-env
source steb-env/bin/activate
pip install steb
steb download
```

STEB is tested with Transformers 4.55.4 and 5.27.1, and a new install gets the newest Transformers 5. See [Transformers versions](https://rrivera1849.github.io/STEB/getting-started/#transformers-versions) to use 4.55.4 instead.

To change the code or add datasets, install from a clone instead:

```bash
git clone https://github.com/rrivera1849/STEB.git
cd STEB
python3 -m venv venv
source venv/bin/activate
pip install -e .
```

`steb download` gets every dataset of the current benchmark version (v1.1, which uses the data of v1) from its original source, pinned to the exact version the benchmark was scored on: a checksum for each downloaded file, a commit for each GitHub repository and a revision for each Hugging Face dataset. Each dataset is checked against its pinned hash before it is kept, so a source that has changed is reported instead of silently giving other data. The list is in [`steb/downloads/manifests/v1.yaml`](https://github.com/rrivera1849/STEB/blob/main/steb/downloads/manifests/v1.yaml). It needs `git` and about 7 GB of disk space, and saves to `~/.local/share/steb/raw_datasets` by default.

Datasets we built ourselves come from [`steb-benchmark/steb-data`](https://huggingface.co/datasets/steb-benchmark/steb-data) on Hugging Face, at a pinned revision and with verified checksums.

If a download fails, the command continues with the other datasets, lists what is missing at the end and exits with status 1. Run it again to retry only the missing datasets. `steb download --verify` checks what is already downloaded, `--only <name>` limits the download to some datasets, and `--purge` deletes everything in the output directory, including files you added yourself, and downloads it again. `./download_datasets.sh` still works and runs `steb download`.

To use another location, tell STEB where to look, either via the `STEB_RAW_DATASETS_DIR` environment variable or via `config.ini` (see [Configuration](#configuration)). `steb download` then saves there too:

```bash
export STEB_RAW_DATASETS_DIR=/path/to/raw_datasets
steb download
```

## Quick Start

Run the standard STEB benchmark — the configuration reported in the paper:

```bash
steb "rrivera1849/LUAR-MUD"
```

Run a specific task on a specific dataset, for example, the PAN13 authorship verification benchmark:

```bash
steb pre_defined_pair_classification "rrivera1849/LUAR-MUD" \
    --dataset pan13_authorship_verification_english_test
```

## Running AuthBench in STEB

[AuthBench](https://arxiv.org/abs/2609.06771) is a large-scale multilingual authorship benchmark (428k documents, 10 languages, 9 genres, 4 document-length buckets). Its authorship-attribution task maps directly onto STEB's `retrieval` task and ships as ten per-language datasets: `authbench_attribution_en`, `_ar`, `_de`, `_es`, `_fr`, `_hi`, `_ja`, `_ko`, `_ru`, `_zh`.

<details>
<summary>Examples</summary>

Run retrieval on the English subset:

```bash
steb retrieval "rrivera1849/LUAR-MUD" --dataset authbench_attribution_en
```

Any other language works the same way:

```bash
steb retrieval "rrivera1849/LUAR-MUD" --dataset authbench_attribution_ja
```

Every AuthBench dataset also reports **length-bucket** and **topic-controlled retrieval** breakdowns automatically, via STEB's `submetrics` mechanism — no extra flags needed. They show up alongside the overall metrics in the run's `metrics.json`:

```json
{
  "mrr": 0.194,
  "recall@1": 0.144,
  "submetrics": {
    "length_short": { "mrr": 0.158, "recall@1": 0.102 },
    "length_extra_long": { "mrr": 0.413, "recall@1": 0.330 },
    "topic_pool_news": { "mrr": 0.184, "recall@1": 0.127 },
    "topic_pool_social_media": { "mrr": 0.256, "recall@1": 0.202 }
  }
}
```

`length_*` restricts which queries are scored to one of AuthBench's four token-length buckets (short/medium/long/extra_long) while keeping the full candidate pool, matching the paper's own per-bucket protocol. `topic_pool_*` restricts both queries and candidates to a single genre, isolating retrieval performance from topic/genre shortcuts. See `steb/steb_datasets/authbench_attribution_en/config.json` for how a dataset defines its own submetrics.

</details>

## Configuration

STEB resolves four directory paths from environment variables, a `config.ini` file, and built-in defaults. Resolution order is:

1. Environment variable
2. `./config.ini` (in the current working directory)
3. `~/.steb/config.ini` (per-user fallback)
4. Built-in default

| Variable | `config.ini` key | Default | Description |
|---|---|---|---|
| `STEB_RAW_DATASETS_DIR` | `raw_datasets_dir` | `~/.local/share/steb/raw_datasets` | Raw downloaded datasets |
| `STEB_RESULTS_DIR` | `results_dir` | `./results` | Evaluation results |
| `STEB_PROCESSED_DATA_DIR` | `processed_dataset_dir` | `~/.local/share/steb/processed_datasets` | Processed dataset cache |

### Environment variables

```bash
export STEB_RAW_DATASETS_DIR=/path/to/raw_datasets
export STEB_RESULTS_DIR=/path/to/results
export STEB_PROCESSED_DATA_DIR=/path/to/processed
```

### `config.ini`

Equivalent setup via `./config.ini` (project-local) or `~/.steb/config.ini` (user-wide):

```ini
[Application_Paths]
raw_datasets_dir = /path/to/raw_datasets
results_dir = /path/to/results
processed_dataset_dir = /path/to/processed_datasets
```

## Documentation

For the full reference — CLI flags, task descriptions, supported model types, dataset config schema, and guides for adding new models or datasets, see:

**[STEB Documentation](https://rrivera1849.github.io/STEB/)** *(also browsable as Markdown under [`docs/`](https://github.com/rrivera1849/STEB/tree/main/docs))*

## Submitting your model

To get your model on the [leaderboard](https://huggingface.co/spaces/steb-benchmark/steb-leaderboard):

1. Check that it loads and embeds correctly:

    ```bash
    steb check "<org/your-model>"
    ```

2. Run everything that is scored:

    ```bash
    steb "<org/your-model>" --preset shared-task --output-folder my_results
    ```

3. See your scores:

    ```bash
    steb score my_results
    ```

4. Log in to Hugging Face, with a token of type Write:

    ```bash
    hf auth login
    ```

5. Submit:

    ```bash
    steb submit my_results --model "<org/your-model>"
    ```

`steb submit` checks your results and opens a pull request on [`steb-benchmark/steb-results`](https://huggingface.co/datasets/steb-benchmark/steb-results).
It asks whether you are entering the [StyleMatters shared task](https://stylematters.info/shared-task.html); if not, your model is only added to the leaderboard.
The [Shared Task Walkthrough](https://rrivera1849.github.io/STEB/shared-task/) explains each step in detail, for both cases.

## Citation

If you use STEB in your research, please cite:

```bibtex
  @misc{rivera-soto-etal-2026-STEB,
    title         = {STEB: A Style Text Embedding Benchmark},
    author        = {Rivera Soto, Rafael A. and Wegmann, Anna and Aggazzotti, Cristina},
    year          = {2026},
    eprint        = {2606.31741},
    archivePrefix = {arXiv},
    primaryClass  = {cs.CL},
    url           = {https://arxiv.org/abs/2606.31741}
  }
```

## License

STEB is released under the [Apache License 2.0](https://github.com/rrivera1849/STEB/blob/main/LICENSE).
