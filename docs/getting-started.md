# Getting Started

## Installation

STEB needs Python 3.11, 3.12 or 3.13. Python 3.14 does not work yet. Check with `python3 --version`, and use e.g. `python3.12` below if your default is another version.

```bash
python3 -m venv steb-env
source steb-env/bin/activate
pip install steb
```

To change the code or add datasets, install from a clone instead:

```bash
git clone https://github.com/rrivera1849/STEB.git
cd STEB
python3 -m venv venv
source venv/bin/activate
pip install -e .
```

Two baselines, `lftk` and the TF-IDF n-gram model, also need a spaCy pipeline. They print the command that installs it if it is missing.

### Transformers versions

STEB is tested with Transformers 4.55.4 and 5.27.1. A new install gets the newest Transformers 5, which recent models such as `Qwen/Qwen3.5-0.8B-Base` need. Versions 5.0 to 5.17 are not supported.

An existing environment can keep Transformers 4 when you update STEB. To update both:

```bash
pip install -U steb transformers
```

To use Transformers 4.55.4 instead:

```bash
pip install steb "transformers==4.55.4"
```

- **Precision**: models load in float32 with both versions, with three exceptions. Models whose config names their own `AutoModel` code and quantized models get the precision that your Transformers version or their code picks, so a bfloat16 checkpoint with its own code can load in float32 with Transformers 4 and in bfloat16 with 5. The `sentence_transformer` model type uses bfloat16 on GPUs that support it.
- **`gte-base-en-v1.5` and `gte-large-en-v1.5`**: without `--revision`, STEB loads a commit that your Transformers version supports. The commits from before the authors' move to the built-in model type (`a829fd0e` and `104333d6`) only work with Transformers 4, and the later ones only with 5.18 or newer. The weights are the same.

## Downloading Datasets

Some datasets need to be downloaded before use:

```bash
steb download
```

Every dataset comes from its original source, pinned to the exact version the benchmark was scored on (a checksum per file, a commit per GitHub repository, a revision per Hugging Face dataset), and is checked against its pinned hash before it is kept. The pins are in `steb/downloads/manifests/v1.yaml`, which v1.1 shares. It needs `git`. Data are saved to `~/.local/share/steb/raw_datasets` unless you set another location (see [Configuration](#configuration)), and the log is written to `steb_download.log` there.

- **Skipping**: datasets that are already present are skipped.
- **Failures**: a failed download is retried up to three times, and an interrupted transfer is resumed. The command then continues with the other datasets, lists what is missing at the end and exits with status 1. Run it again to retry only the missing datasets.
- **Changed sources**: if a source no longer gives the pinned data, that dataset fails with a message naming it, and nothing is kept. Please report it.
- **Checking**: `steb download --verify` checks what is already downloaded against the pins, without downloading. `.DS_Store` files are ignored, so opening a folder in Finder is fine. Hugging Face datasets are not part of this check: they are loaded at their pinned revision when a run needs them, and `steb score` checks the data of every run against the board's reference.
- **Some datasets**: `steb download --only <name>...` downloads only those (install names or folder names from the manifest).
- **Incomplete folders**: an earlier version of the download script could leave a partly filled dataset folder after a failed download. Delete such a folder and run the command again.
- **`--purge`**: deletes everything in the output directory, including files you added yourself, and downloads it again.

The datasets we built ourselves come from [`steb-benchmark/steb-data`](https://huggingface.co/datasets/steb-benchmark/steb-data) on Hugging Face, at a pinned revision and with verified checksums.

## Configuration

By default, STEB looks for raw datasets in `~/.local/share/steb/raw_datasets`, where `steb download` saves them. All paths are configurable via environment variables or a `config.ini` file.

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `STEB_RESULTS_DIR` | `./results` | Where evaluation results are saved |
| `STEB_PROCESSED_DATA_DIR` | `~/.local/share/steb/processed_datasets` | Processed dataset cache |
| `STEB_RAW_DATASETS_DIR` | `~/.local/share/steb/raw_datasets` | Raw downloaded datasets |

The HuggingFace `load_dataset` cache (used for HF-format datasets in the suite) is managed by HuggingFace itself; set `HF_DATASETS_CACHE` or `HF_HOME` to relocate it.

### Config File

These can also be set in a `config.ini` file (in the current directory or `~/.steb/config.ini`):

```ini
[Application_Paths]
processed_dataset_dir = /path/to/your/processed_datasets
results_dir = /path/to/your/results
raw_datasets_dir = /path/to/your/raw_datasets
```
