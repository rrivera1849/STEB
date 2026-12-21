"""
Recipes that turn an install's fetched sources into its targets.

Each recipe runs in the install's work folder, after every source has been
fetched into it, and must create every target there. The manifest names the
recipe and its keyword arguments. They do what download_datasets.sh did, so
that the installed data, and its tree hash, stay the same.
"""
import fnmatch
import gzip
import json
import logging
import os
import random
import shutil
import tarfile
import zipfile
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional

logger = logging.getLogger("steb.download")

STYLE_CHANGE_DIFFICULTIES = ("easy", "medium", "hard")
PAN_AV_PAIRS_PER_CLASS = 250
PAN18_LANGUAGE_NAMES = {"en": "english", "fr": "french", "it": "italian", "pl": "polish", "sp": "spanish"}


def run_recipe(
    name: str,
    work_dir: Path,
    args: Dict,
) -> None:
    """
    Runs a recipe by name.

    Args:
        name: Name of the recipe, a key of ``RECIPES``.
        work_dir: The install's work folder.
        args: Keyword arguments from the manifest.

    Raises:
        ValueError: If there is no recipe of that name.
    """
    if name not in RECIPES:
        raise ValueError(f"Unknown recipe {name!r}. Known recipes: {', '.join(sorted(RECIPES))}")
    logger.debug("Running recipe %s with %s", name, args)
    RECIPES[name](work_dir, **args)


#### Generic recipes


def unzip(
    work_dir: Path,
    archive: str,
) -> None:
    """
    Extracts a zip archive into the work folder.

    Args:
        work_dir: The install's work folder.
        archive: The archive, relative to the work folder.
    """
    extract_zip(work_dir / archive, work_dir)


def unzip_member(
    work_dir: Path,
    archive: str,
    member: str,
    into: str,
) -> None:
    """
    Extracts one member of a zip archive into a folder, without its path.

    Args:
        work_dir: The install's work folder.
        archive: The archive, relative to the work folder.
        member: Name (or pattern) of the member in the archive.
        into: Folder to extract it into, relative to the work folder.
    """
    extract_zip(work_dir / archive, work_dir / into, members=[member], junk_paths=True)


def hosted_tar(
    work_dir: Path,
    archive: str,
    into: str,
) -> None:
    """
    Extracts a gzipped tar archive into a folder, then removes the archive.

    Args:
        work_dir: The install's work folder.
        archive: The archive, relative to the work folder.
        into: Folder to extract it into, relative to the work folder.
    """
    with tarfile.open(work_dir / archive, "r:gz") as tar:
        tar.extractall(work_dir / into, filter="data")
    (work_dir / archive).unlink()


def gunzip_all(
    work_dir: Path,
    folder: str,
) -> None:
    """
    Decompresses every .gz file of a folder in place, removing the .gz files.

    Args:
        work_dir: The install's work folder.
        folder: The folder, relative to the work folder.
    """
    for compressed in sorted((work_dir / folder).glob("*.gz")):
        with gzip.open(compressed, "rb") as source, open(compressed.with_suffix(""), "wb") as target:
            shutil.copyfileobj(source, target)
        compressed.unlink()


#### Dataset recipes


def enron_authorship_corpus(
    work_dir: Path,
) -> None:
    """
    Extracts the Enron authorship corpus and names its folder.

    Args:
        work_dir: The install's work folder.
    """
    extract_zip(work_dir / "enron.zip", work_dir)
    (work_dir / "Enron (80 authors)").rename(work_dir / "enron_authorship_corpus")


def graded_formality(
    work_dir: Path,
) -> None:
    """
    Extracts the graded formality archive in its folder, without macOS metadata.

    Args:
        work_dir: The install's work folder.
    """
    folder = work_dir / "graded_formality"
    archive = folder / "graded_formality_generated_gpt-5-mini.zip"
    extract_zip(archive, folder)
    shutil.rmtree(folder / "__MACOSX", ignore_errors=True)
    archive.unlink()


def authbench(
    work_dir: Path,
) -> None:
    """
    Writes the raw JSONL of every AuthBench language from its pinned test split.

    Args:
        work_dir: The install's work folder.
    """
    from . import authbench as prepare

    queries, candidates, ground_truth = prepare.fetch_authbench_test_split(logger)
    for language in prepare.AUTHBENCH_LANGUAGES:
        out_dir = work_dir / prepare.dataset_name(language)
        out_dir.mkdir(parents=True, exist_ok=True)
        prepare.prepare_one_language(
            language, queries, candidates, ground_truth, logger, False, str(out_dir), None,
        )


def pan15_authorship_verification(
    work_dir: Path,
) -> None:
    """
    Extracts the PAN15 authorship verification test set (dataset 2).

    Args:
        work_dir: The install's work folder.
    """
    extract_zip(work_dir / "pan15.zip", work_dir)
    target = work_dir / "pan15-authorship-verification-test-dataset2-2015-04-19"
    extract_zip(target.with_name(target.name + ".zip"), work_dir)
    extract_zips_in(target, "*.zip")
    remove_files(target.glob("*.zip"))


def pan14_authorship_verification(
    work_dir: Path,
) -> None:
    """
    Extracts both PAN14 authorship verification test corpora into one folder.

    Args:
        work_dir: The install's work folder.
    """
    target = work_dir / "pan14-authorship-verification-test-2014-04-22"
    target.mkdir()
    extract_zip(work_dir / "pan14.zip", target)
    for corpus in ("corpus1", "corpus2"):
        extract_zip(target / f"pan14-authorship-verification-test-{corpus}-2014-04-22.zip", target)
    for corpus in ("corpus1", "corpus2"):
        extract_zips_in(target, f"*test-{corpus}*.zip")
    remove_files(target.glob("*.zip"))


def pan13_authorship_verification(
    work_dir: Path,
) -> None:
    """
    Extracts the PAN13 authorship verification test corpus 2.

    Args:
        work_dir: The install's work folder.
    """
    extract_zip(work_dir / "pan13.zip", work_dir)
    extract_zip(work_dir / "pan13-authorship-verification-test-corpus2-2013-05-29.zip", work_dir)


def pan_authorship_verification_subsample(
    work_dir: Path,
    folder: str,
) -> None:
    """
    Extracts a PAN20 or PAN21 authorship verification test set and keeps 500
    pairs (250 same author, 250 different), chosen with seed 42.

    Args:
        work_dir: The install's work folder.
        folder: The test set's folder, also the archive's name.
    """
    extract_zip(work_dir / f"{folder}.zip", work_dir)
    data_path = work_dir / folder / f"{folder}.jsonl"
    truth_path = work_dir / folder / f"{folder}-truth.jsonl"
    with open(data_path) as f:
        data = [json.loads(line) for line in f]
    with open(truth_path) as f:
        truths = [json.loads(line) for line in f]

    truth_by_id = {truth["id"]: truth for truth in truths}
    same = [pair for pair in data if truth_by_id[pair["id"]]["same"]]
    different = [pair for pair in data if not truth_by_id[pair["id"]]["same"]]
    rng = random.Random(42)
    rng.shuffle(same)
    rng.shuffle(different)
    selected = same[:PAN_AV_PAIRS_PER_CLASS] + different[:PAN_AV_PAIRS_PER_CLASS]
    selected_ids = {pair["id"] for pair in selected}

    with open(data_path, "w") as f:
        for pair in selected:
            f.write(json.dumps(pair) + "\n")
    with open(truth_path, "w") as f:
        for truth in truths:
            if truth["id"] in selected_ids:
                f.write(json.dumps(truth) + "\n")
    logger.info("  %s: kept %d pairs (%d same, %d different)", folder, len(selected), PAN_AV_PAIRS_PER_CLASS, PAN_AV_PAIRS_PER_CLASS)


def pan18_style_change(
    work_dir: Path,
) -> None:
    """
    Extracts the PAN18 style change detection validation set.

    Args:
        work_dir: The install's work folder.
    """
    extract_zip(work_dir / "pan18.zip", work_dir)
    (work_dir / "pan18-style-change-detection-validation-dataset-2018-01-31").rename(work_dir / "pan18-style-change")


def pan22_style_change(
    work_dir: Path,
) -> None:
    """
    Extracts the validation sets of the three PAN22 style change tasks.

    Args:
        work_dir: The install's work folder.
    """
    extract_zip(work_dir / "pan22.zip", work_dir)
    target = work_dir / "pan22-style-change"
    target.mkdir()
    for dataset, task in (("dataset1", "basic"), ("dataset2", "advanced"), ("dataset3", "sentence")):
        (work_dir / dataset / "validation").rename(target / task)


def pan23_style_change(
    work_dir: Path,
) -> None:
    """
    Extracts the validation sets of the three PAN23 style change difficulties.

    Args:
        work_dir: The install's work folder.
    """
    extract_zip(work_dir / "pan23.zip", work_dir)
    target = work_dir / "pan23-style-change"
    target.mkdir()
    prefix = "pan23-multi-author-analysis-dataset"
    for number, difficulty in enumerate(STYLE_CHANGE_DIFFICULTIES, start=1):
        source = work_dir / "release" / f"{prefix}{number}" / f"{prefix}{number}-validation"
        source.rename(target / difficulty)


def style_change(
    work_dir: Path,
    folder_in_zip: str,
    target: str,
) -> None:
    """
    Extracts the validation sets of a PAN24, PAN25 or PAN26 style change archive.

    Args:
        work_dir: The install's work folder.
        folder_in_zip: Folder of the archive that holds easy/, medium/ and hard/.
        target: The target folder.
    """
    extract_zip(work_dir / "style-change.zip", work_dir)
    (work_dir / target).mkdir()
    for difficulty in STYLE_CHANGE_DIFFICULTIES:
        (work_dir / folder_in_zip / difficulty / "validation").rename(work_dir / target / difficulty)


def pan18_cross_domain_authorship_attribution(
    work_dir: Path,
) -> None:
    """
    Extracts the PAN18 cross-domain authorship attribution test set (dataset 2)
    and writes one retrieval JSONL per language: the known texts of each
    candidate author joined as one target, and each unknown text as a query.

    Args:
        work_dir: The install's work folder.
    """
    extract_zip(work_dir / "pan18.zip", work_dir)
    test_name = "pan18-cross-domain-authorship-attribution-test-dataset2-2018-04-20"
    extract_zip(work_dir / f"{test_name}.zip", work_dir)
    test_dir = work_dir / test_name
    out_dir = work_dir / "pan18_cross_domain_authorship_attribution"
    out_dir.mkdir()

    with open(test_dir / "collection-info.json") as f:
        collection = json.load(f)
    problems_by_language: Dict[str, list] = {}
    for entry in collection:
        problems_by_language.setdefault(entry["language"], []).append(entry["problem-name"])

    for language, problems in sorted(problems_by_language.items()):
        records = []
        for problem in problems:
            records += pan18_problem_records(test_dir / problem, problem)
        language_name = PAN18_LANGUAGE_NAMES[language]
        language_dir = out_dir / language_name
        language_dir.mkdir()
        with open(language_dir / f"pan18_{language_name}.jsonl", "w") as f:
            for record in records:
                f.write(json.dumps(record) + "\n")
        n_queries = sum(1 for record in records if record["is_query"])
        logger.info("  %s: %d targets, %d queries", language_name, len(records) - n_queries, n_queries)


def pan18_problem_records(
    problem_dir: Path,
    problem: str,
) -> list:
    """
    Builds the retrieval records of one PAN18 attribution problem.

    Args:
        problem_dir: The problem's folder.
        problem: The problem's name, used as the label prefix.

    Returns:
        The candidate targets, then the unknown queries that have a true author.
    """
    with open(problem_dir / "ground-truth.json") as f:
        ground_truth = json.load(f)
    true_author = {entry["unknown-text"]: entry["true-author"] for entry in ground_truth["ground_truth"]}

    records = []
    for candidate in sorted(os.listdir(problem_dir)):
        candidate_dir = problem_dir / candidate
        if not candidate_dir.is_dir() or candidate == "unknown":
            continue
        known_files = sorted(name for name in os.listdir(candidate_dir) if name.endswith(".txt"))
        texts = [read_text(candidate_dir / name) for name in known_files]
        records.append({"text": "\n\n".join(texts), "label": f"{problem}_{candidate}", "is_query": False})

    unknown_dir = problem_dir / "unknown"
    for name in sorted(os.listdir(unknown_dir)):
        if not name.endswith(".txt") or true_author.get(name) is None:
            continue
        records.append({"text": read_text(unknown_dir / name), "label": f"{problem}_{true_author[name]}", "is_query": True})
    return records


def twitter_aave_sae(
    work_dir: Path,
) -> None:
    """
    Extracts the AAVE and SAE samples of Groenwold et al. (2020).

    Args:
        work_dir: The install's work folder.
    """
    extract_zip(
        work_dir / "twitter.zip",
        work_dir / "twitter_aave_sae",
        members=["EMNLP-AAVE-files/aave_samples.txt", "EMNLP-AAVE-files/sae_samples.txt"],
        junk_paths=True,
    )


def parallel_shakespeare(
    work_dir: Path,
) -> None:
    """
    Collects the aligned sentence files of the parallel Shakespeare corpus.

    Args:
        work_dir: The install's work folder.
    """
    target = work_dir / "parallel_shakespeare"
    target.mkdir()
    for aligned in sorted((work_dir / "shakespeare_repo" / "data" / "align" / "plays" / "merged").glob("*.snt.aligned")):
        aligned.rename(target / aligned.name)


def pastel(
    work_dir: Path,
) -> None:
    """
    Extracts only the v2 stories of PASTEL's data_v2.zip.

    Args:
        work_dir: The install's work folder.
    """
    extract_zip(work_dir / "pastel_repo" / "data" / "data_v2.zip", work_dir / "PASTEL" / "data", members=["v2/stories/*"])


def fce_l1(
    work_dir: Path,
) -> None:
    """
    Extracts only the learner scripts of the FCE dataset.

    Args:
        work_dir: The install's work folder.
    """
    extract_zip(work_dir / "fce.zip", work_dir / "fce_l1", members=["fce-released-dataset/dataset/*"])


def ceeces(
    work_dir: Path,
) -> None:
    """
    Extracts CEECES 1 and 2 next to their metadata files.

    Args:
        work_dir: The install's work folder.
    """
    for number in (1, 2):
        extract_zip(work_dir / f"CEECES-{number}.zip", work_dir / "ceeces" / f"CEECES{number}")


def ewave(
    work_dir: Path,
) -> None:
    """
    Keeps the examples, languages and license of the eWAVE CLDF release.

    Args:
        work_dir: The install's work folder.
    """
    extract_zip(work_dir / "ewave.zip", work_dir)
    (release,) = work_dir.glob("cldf-datasets-ewave-*")
    cldf = work_dir / "eWAVE" / "cldf"
    cldf.mkdir(parents=True)
    for name in ("examples.csv", "languages.csv"):
        (release / "cldf" / name).rename(cldf / name)
    (release / "LICENSE").rename(work_dir / "eWAVE" / "LICENSE")


#### Helpers


def extract_zip(
    archive: Path,
    destination: Path,
    members: Optional[Iterable[str]] = None,
    junk_paths: bool = False,
) -> None:
    """
    Extracts a zip archive, like ``unzip -o``.

    Args:
        archive: The archive.
        destination: Folder to extract into. Created if missing.
        members: Only extract members whose name matches one of these
            patterns ("*" also matches "/", as in unzip).
        junk_paths: Extract files without their folders, like ``unzip -j``.

    Raises:
        FileNotFoundError: If members are given and none of them matched.
    """
    destination.mkdir(parents=True, exist_ok=True)
    patterns = list(members) if members is not None else None
    with zipfile.ZipFile(archive) as zip_file:
        infos = [
            info for info in zip_file.infolist()
            if patterns is None or any(fnmatch.fnmatchcase(info.filename, pattern) for pattern in patterns)
        ]
        if patterns is not None and not infos:
            raise FileNotFoundError(f"No member of {archive.name} matches {patterns}")
        for info in infos:
            if not junk_paths:
                zip_file.extract(info, destination)
            elif not info.is_dir():
                with zip_file.open(info) as source, open(destination / Path(info.filename).name, "wb") as target:
                    shutil.copyfileobj(source, target)


def extract_zips_in(
    folder: Path,
    pattern: str,
) -> None:
    """
    Extracts every zip archive of a folder whose name matches a pattern into
    that folder, like ``unzip "<pattern>"`` run in it.

    Args:
        folder: The folder.
        pattern: Pattern of the archive names.
    """
    for archive in sorted(folder.glob(pattern)):
        extract_zip(archive, folder)


def remove_files(
    files: Iterable[Path],
) -> None:
    """
    Removes files.

    Args:
        files: The files.
    """
    for file in list(files):
        file.unlink()


def read_text(
    path: Path,
) -> str:
    """
    Reads a text file as UTF-8, replacing undecodable bytes.

    Args:
        path: The file.

    Returns:
        Its text.
    """
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


RECIPES: Dict[str, Callable[..., None]] = {
    recipe.__name__: recipe
    for recipe in (
        unzip,
        unzip_member,
        hosted_tar,
        gunzip_all,
        enron_authorship_corpus,
        graded_formality,
        authbench,
        pan15_authorship_verification,
        pan14_authorship_verification,
        pan13_authorship_verification,
        pan_authorship_verification_subsample,
        pan18_style_change,
        pan22_style_change,
        pan23_style_change,
        style_change,
        pan18_cross_domain_authorship_attribution,
        twitter_aave_sae,
        parallel_shakespeare,
        pastel,
        fce_l1,
        ceeces,
        ewave,
    )
}
