# Adding Datasets

## Quick Start

The fastest way to add a dataset:

Scaffold the directory and config:

```bash
steb new-dataset my_dataset --type huggingface
```

Edit the generated `config.json` (set path, split, tasks, etc.), then validate it:

```bash
steb validate
```

This creates `steb/steb_datasets/my_dataset/config.json` (and a stub `loader.py` for custom datasets). The dataset is automatically discovered once the config exists.

## Config Schema

### HuggingFace Dataset

```json
{
  "dataset_name": "my_dataset",
  "type": "huggingface",
  "record_handler": {
    "text_getter": "text",
    "label_getter": "label"
  },
  "loader_kwargs": {
    "path": "huggingface/dataset-id",
    "split": "train"
  },
  "tasks": {
    "clustering": { "processor": "clustering" },
    "all_to_all_pair_classification": { "processor": "all_to_all_pair_classification" }
  }
}
```

### Custom Dataset

For custom datasets, replace `loader_kwargs` with `data_dir` and `loader_function`:

```json
{
  "dataset_name": "my_dataset",
  "type": "custom",
  "data_dir": "my_dataset",
  "loader_function": "load_my_dataset",
  "record_handler": {
    "text_getter": "text",
    "label_getter": "label"
  },
  "tasks": {
    "clustering": { "processor": "clustering" }
  }
}
```

## Loader Location Convention

- **Shared loaders** (used by multiple datasets, e.g. PAN, Fisher): `steb/loaders/`
- **Dataset-specific loaders**: `steb/steb_datasets/<name>/loader.py`

## Checklist

1. Run `steb new-dataset <name> --type huggingface` or `steb new-dataset <name> --type custom`
2. Fill in the `tasks` field in `config.json`
3. For custom datasets, implement the loader and add the download to the manifest; for Hugging Face datasets, pin the revision there (see [Download Steps](#download-steps))
4. Run `steb validate` to check the config

## Download Steps

`steb download` reads the manifest of the current version, `steb/downloads/manifests/v1.yaml` (the format is documented in `steb/downloads/manifest.py`). Add an install there:

```yaml
  - name: my_dataset
    targets: {my_dataset: <tree hash of the installed folder>}
    sources:
      - {url: "https://example.org/my_dataset.zip", file: my_dataset.zip, sha256: <sha256 of the zip>}
    recipe: unzip
    recipe_args: {archive: my_dataset.zip}
```

- Sources are fetched into an empty work folder: `url` (with `file` and `sha256`), `github` (with a full `commit`, a `folder` and optionally a sparse `path`), or `hosted` (a file of `steb-benchmark/steb-data`, with `sha256`).
- A recipe in `steb/downloads/recipes.py` turns the sources into the targets. Leave it out if the sources already are the targets. Add a function there for anything more than extracting an archive.
- Every target must match its tree hash before it is kept. Compute it with `python -m steb.downloads.tree_hash <folder>` on the installed data, after checking that the data are right. The hash covers each file's relative path and bytes, and leaves out `.DS_Store` files, so opening a folder in Finder does not change it. Loaders that read every file in a folder should skip hidden files for the same reason.
- Datasets that no board scores go under `extras`, where pins are optional.
- A Hugging Face dataset needs no install, but a board dataset must have its revision under `huggingface:` (`HfApi().dataset_info(id).sha`). Loaders read it with `hf_revision(id)`.

A file without a stable public location can be hosted in `steb-benchmark/steb-data`. Upload it there with its origin and license in the dataset card, set `hosted_revision` in the manifest to the new commit, and add a `hosted` source with the file's SHA-256.

A new benchmark version gets its own manifest, so the data of earlier versions stay pinned.
