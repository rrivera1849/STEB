# Getting Started

## Installation

STEB needs Python 3.11 or newer. Check with `python3 --version`, and use e.g. `python3.12` below if your default is older.

```bash
git clone https://github.com/rrivera1849/STEB.git
cd STEB
python3 -m venv venv  # Python 3.11 or newer
source venv/bin/activate
pip install -e .
```

## Downloading Datasets

Some datasets need to be downloaded before use:

```bash
./download_datasets.sh
```

Run it with the virtual environment active. It also needs `git`, `curl` and `unzip`.

- **Skipping**: datasets that are already present are skipped.
- **Failures**: a failed download is retried up to three times. The script then continues with the other datasets, lists what is missing at the end and exits with status 1. Run it again to retry only the missing datasets.
- **Incomplete folders**: an earlier version of the script could leave a partly filled dataset folder after a failed download. Delete such a folder and run the script again.
- **`--purge`**: deletes everything in the output directory, including files you added yourself, and downloads it again.

Twelve files come from [`steb-benchmark/steb-data`](https://huggingface.co/datasets/steb-benchmark/steb-data) on Hugging Face, at a pinned revision and with verified checksums. While that repository is private, log in first with an account that can read it:

```bash
hf auth login
```

## Configuration

By default, STEB looks for raw datasets in `./raw_datasets` relative to the working directory. All paths are configurable via environment variables or a `config.ini` file.

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `STEB_RESULTS_DIR` | `./results` | Where evaluation results are saved |
| `STEB_PROCESSED_DATA_DIR` | `~/.local/share/steb/processed_datasets` | Processed dataset cache |
| `STEB_RAW_DATASETS_DIR` | `./raw_datasets` | Raw downloaded datasets |

The HuggingFace `load_dataset` cache (used for HF-format datasets in the suite) is managed by HuggingFace itself; set `HF_DATASETS_CACHE` or `HF_HOME` to relocate it.

### Config File

These can also be set in a `config.ini` file (in the current directory or `~/.steb/config.ini`):

```ini
[Application_Paths]
processed_dataset_dir = /path/to/your/processed_datasets
results_dir = /path/to/your/results
raw_datasets_dir = /path/to/your/raw_datasets
```
