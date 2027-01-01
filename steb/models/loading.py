"""
Helpers shared by the model loaders: reading repository files, refusing
repository code when it is not trusted, and describing what a repository's own
sentence-transformers configuration asks for.
"""
import json
import os
import posixpath
from functools import partial
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import torch
from huggingface_hub import hf_hub_download, try_to_load_from_cache
from huggingface_hub.utils import (
    EntryNotFoundError,
    HFValidationError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

HF_CONFIG_FILENAME = "config.json"
TOKENIZER_CONFIG_FILENAME = "tokenizer_config.json"
ADAPTER_CONFIG_FILENAME = "adapter_config.json"
ST_MODULES_FILENAME = "modules.json"
ST_ROUTER_FILENAME = "router_config.json"
ST_WORD_EMBEDDINGS_FILENAME = "wordembedding_config.json"

APPROVED_REMOTE_CODE_PATH = os.path.join(os.path.dirname(__file__), "approved_remote_code.json")

# Hub models whose main branch moved to a model type that older transformers versions lack:
# {model: (model type, last commit that works without it)}. The weights are the same.
COMMITS_BEFORE_NEW_TYPE = {
    "Alibaba-NLP/gte-base-en-v1.5": ("gte", "a829fd0e060bb84554da0dfd354d0de0f7712b7f"),
    "Alibaba-NLP/gte-large-en-v1.5": ("gte", "104333d6af6f97649377c2afbde10a7704870c7b"),
}

ST_NAMESPACE = "sentence_transformers."
TRUSTED_ACTIVATION_NAMESPACE = "torch.nn."

# Boolean config keys of the sentence-transformers Pooling module.
ST_POOLING_MODES = {
    "pooling_mode_cls_token": "cls",
    "pooling_mode_mean_tokens": "mean",
    "pooling_mode_max_tokens": "max",
    "pooling_mode_mean_sqrt_len_tokens": "mean_sqrt_len_tokens",
    "pooling_mode_weightedmean_tokens": "weightedmean",
    "pooling_mode_lasttoken": "lasttoken",
}


class RemoteCodeError(ValueError):
    """Raised when a model needs code from its repository but that is turned off."""

    def __init__(self, model_name_or_path: str, reason: str):
        """
        Initializes the RemoteCodeError.

        Args:
            model_name_or_path: The name or path of the refused model.
            reason: What in the repository requires running its code.
        """
        super().__init__(
            f"'{model_name_or_path}' needs code from its own repository, but remote code is turned "
            f"off (--no-trust-remote-code, or trust_remote_code=False).\n"
            f"Reason: {reason}.\n"
            f"If you trust the repository, read its code and run again without "
            f"--no-trust-remote-code. To make the model work with remote code off, as the shared "
            f"task requires, publish it with an architecture and tokenizer built into transformers "
            f"or sentence-transformers, and without 'auto_map' entries in its config files, or ask "
            f"the STEB maintainers to review its code and add it to "
            f"steb/models/approved_remote_code.json."
        )


def hub_kwargs(
    trust_remote_code: bool,
    revision: Optional[str],
) -> Dict[str, Any]:
    """
    Builds the arguments every ``from_pretrained`` call must receive.

    ``revision`` is left out when unset, because transformers handles an
    explicit ``None`` differently from its default.

    Args:
        trust_remote_code: Whether code from the repository may run. Always
            passed explicitly: when missing, transformers asks interactively.
        revision: The Hub revision to load, or None for the default one.

    Returns:
        Keyword arguments for ``from_pretrained``.
    """
    kwargs = {"trust_remote_code": trust_remote_code}
    return kwargs if revision is None else {**kwargs, "revision": revision}


def precision_kwargs(
    model_name_or_path: str,
    revision: Optional[str],
) -> Dict[str, Any]:
    """
    Builds the argument that makes a model load in float32.

    float32 is the default of transformers 4, but version 5 uses the precision
    of the checkpoint, which changes the embeddings. Two kinds of models keep
    the default of the installed version:

    - Models whose config names their own AutoModel code. Some of them, such as
      jina-embeddings-v3, choose a precision unless one is passed.
    - Quantized checkpoints, whose precision depends on the quantization.

    Args:
        model_name_or_path: The name or path of the model.
        revision: The Hub revision to load, or None for the default one.

    Returns:
        Keyword arguments for the ``from_pretrained`` call of a model.
    """
    try:
        config = read_repo_json(model_name_or_path, HF_CONFIG_FILENAME, revision) or {}
    except (HFValidationError, RepositoryNotFoundError, RevisionNotFoundError):
        # Loading the model fails too, with a message that says what to do.
        return {}
    if "AutoModel" in (config.get("auto_map") or {}) or config.get("quantization_config"):
        return {}
    # Version 5 also accepts this name, and it is the only one of version 4.55.
    return {"torch_dtype": torch.float32}


def resolve_default_revision(
    model_name_or_path: str,
    revision: Optional[str],
) -> Optional[str]:
    """
    Picks the commit to load if the main branch needs a newer transformers version.

    Args:
        model_name_or_path: The name or path of the model.
        revision: The Hub revision that was requested, or None.

    Returns:
        The requested revision if there is one, else a commit that the installed
        transformers version can load, or None for the main branch and for
        local checkpoints.
    """
    if revision is not None or os.path.isdir(model_name_or_path):
        return revision
    if model_name_or_path not in COMMITS_BEFORE_NEW_TYPE:
        return None
    new_type, commit = COMMITS_BEFORE_NEW_TYPE[model_name_or_path]
    return None if new_type in CONFIG_MAPPING else commit


def apply_remote_code_approval(
    model_name_or_path: str,
    trust_remote_code: bool,
    revision: Optional[str],
    approved: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[bool, Optional[str], bool]:
    """
    Lets an approved Hub model run its own code at its reviewed commit.

    Only applies when remote code is turned off. Local checkpoints are never
    approved, because their code can differ from the reviewed commit.

    Args:
        model_name_or_path: The name or path of the model.
        trust_remote_code: Whether repository code is trusted.
        revision: The Hub revision that was requested, or None.
        approved: The approved models, as in ``approved_remote_code.json``.
            Read from that file if None.

    Returns:
        The ``trust_remote_code`` and ``revision`` to load the model with, and
        whether the approval was used.

    Raises:
        RemoteCodeError: If the model is approved, but another revision was requested.
    """
    if trust_remote_code or os.path.isdir(model_name_or_path):
        return trust_remote_code, revision, False

    if approved is None:
        approved = load_approved_remote_code()
    entry = approved.get(model_name_or_path)
    if entry is None:
        return trust_remote_code, revision, False

    pinned = entry["revision"]
    if revision not in (None, pinned):
        raise RemoteCodeError(
            model_name_or_path,
            f"its code is approved only at revision {pinned}, and revision '{revision}' was requested",
        )
    return True, pinned, True


def load_approved_remote_code(
    path: str = APPROVED_REMOTE_CODE_PATH,
) -> Dict[str, Dict[str, Any]]:
    """
    Reads the models whose repository code was reviewed.

    Args:
        path: The approval file.

    Returns:
        A dict mapping Hub model id to its entry, holding at least ``revision``.
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)["models"]


def read_repo_json(
    model_name_or_path: str,
    filename: str,
    revision: Optional[str] = None,
) -> Any:
    """
    Reads a JSON file from a local checkpoint or a Hub repository.

    Args:
        model_name_or_path: The name or path of the model.
        filename: File path relative to the root of the checkpoint.
        revision: The Hub revision to read from.

    Returns:
        The parsed content, or None if the file does not exist.
    """
    if os.path.isdir(model_name_or_path):
        path = os.path.join(model_name_or_path, filename)
        if not os.path.isfile(path):
            return None
    else:
        try:
            path = hf_hub_download(model_name_or_path, filename, revision=revision)
        except (EntryNotFoundError, LocalEntryNotFoundError):
            return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def resolve_commit_hash(
    model_name_or_path: str,
    revision: Optional[str] = None,
) -> Optional[str]:
    """
    Finds the commit of a loaded Hub model from the local Hub cache.

    Args:
        model_name_or_path: The name or path of the model.
        revision: The revision that was requested, or None for the default.

    Returns:
        The commit hash, or None for local checkpoints or when it is unknown.
    """
    if os.path.isdir(model_name_or_path):
        return None
    for filename in (HF_CONFIG_FILENAME, ST_MODULES_FILENAME, ADAPTER_CONFIG_FILENAME):
        try:
            path = try_to_load_from_cache(model_name_or_path, filename, revision=revision)
        except HFValidationError:
            return None
        if isinstance(path, str):
            # <cache>/models--org--name/snapshots/<commit>/<filename>
            return os.path.basename(os.path.dirname(path))
    return None


def refuse_remote_code(
    model_name_or_path: str,
    trust_remote_code: bool,
    revision: Optional[str] = None,
    auto_class: str = "AutoModel",
) -> None:
    """
    Raises if a model needs repository code and that is not trusted.

    Passing ``trust_remote_code=False`` to the libraries is not enough:

    - transformers silently falls back to the built-in class when the
      ``model_type`` is known, ignoring the custom model the repository asks
      for, so the model would be scored on wrong embeddings.
    - sentence-transformers before 6.0 runs module code from local directories
      whatever the setting is, and imports any class named in module configs.

    Args:
        model_name_or_path: The name or path of the model.
        trust_remote_code: Whether repository code is trusted. If True, nothing
            is checked.
        revision: The Hub revision to check.
        auto_class: The transformers auto class the model is loaded with.

    Raises:
        RemoteCodeError: If the model needs code from its repository.
    """
    if trust_remote_code:
        return

    read = partial(read_repo_json, model_name_or_path, revision=revision)
    reasons = list(_find_auto_map_code(read, "", auto_class))
    for module in read(ST_MODULES_FILENAME) or []:
        reasons.extend(_find_module_code(read, module["type"], module["path"]))
    if reasons:
        raise RemoteCodeError(model_name_or_path, "; ".join(dict.fromkeys(reasons)))

    base_model = (read(ADAPTER_CONFIG_FILENAME) or {}).get("base_model_name_or_path")
    if base_model:
        refuse_remote_code(base_model, trust_remote_code, auto_class=auto_class)


def _find_module_code(
    read: Callable[[str], Any],
    class_ref: str,
    path: str,
) -> Iterator[str]:
    """
    Finds custom code used by a sentence-transformers module.

    Args:
        read: Reads a JSON file given its path relative to the checkpoint root.
        class_ref: Dotted path of the module's class.
        path: The module's folder relative to the checkpoint root.

    Yields:
        A description of each piece of custom code.
    """
    if not class_ref.startswith(ST_NAMESPACE):
        yield f"it uses the custom sentence-transformers module '{class_ref}'"
        return

    yield from _find_auto_map_code(read, path, "AutoModel")

    config = read(posixpath.join(path, HF_CONFIG_FILENAME)) or {}
    activation = config.get("activation_function", TRUSTED_ACTIVATION_NAMESPACE)
    if class_ref.endswith(".Dense") and not activation.startswith(TRUSTED_ACTIVATION_NAMESPACE):
        yield f"module '{path}' uses the custom activation function '{activation}'"

    word_config = read(posixpath.join(path, ST_WORD_EMBEDDINGS_FILENAME)) or {}
    tokenizer_class = word_config.get("tokenizer_class", ST_NAMESPACE)
    if not tokenizer_class.startswith(ST_NAMESPACE):
        yield f"module '{path}' uses the custom tokenizer class '{tokenizer_class}'"

    # Router (formerly Asym) modules contain further modules.
    router_config = read(posixpath.join(path, ST_ROUTER_FILENAME)) or config
    for name, nested_class_ref in router_config.get("types", {}).items():
        yield from _find_module_code(read, nested_class_ref, posixpath.join(path, name))


def _find_auto_map_code(
    read: Callable[[str], Any],
    path: str,
    auto_class: str,
) -> Iterator[str]:
    """
    Finds config entries that map the classes STEB loads to repository code.

    Args:
        read: Reads a JSON file given its path relative to the checkpoint root.
        path: Folder of the configs, relative to the checkpoint root.
        auto_class: The transformers auto class the model is loaded with.

    Yields:
        A description of each piece of custom code.
    """
    config = read(posixpath.join(path, HF_CONFIG_FILENAME)) or {}
    auto_map = config.get("auto_map") or {}
    for name in (auto_class, "AutoTokenizer"):
        if name in auto_map:
            yield f"its model config maps {name} to the custom class '{auto_map[name]}'"
    if "AutoConfig" in auto_map and config.get("model_type") not in CONFIG_MAPPING:
        yield f"the installed transformers version has no built-in model type '{config.get('model_type')}'"

    tokenizer_config = read(posixpath.join(path, TOKENIZER_CONFIG_FILENAME)) or {}
    tokenizer_map = tokenizer_config.get("auto_map") or {}
    # Old tokenizer configs hold a [slow, fast] list instead of a mapping.
    if tokenizer_map and (isinstance(tokenizer_map, list) or "AutoTokenizer" in tokenizer_map):
        yield "its tokenizer config names a custom tokenizer class"


def describe_sentence_transformer_config(
    model_name_or_path: str,
    revision: Optional[str] = None,
) -> Optional[Tuple[str, List[str]]]:
    """
    Reads the pooling and extra modules a repository asks for.

    Args:
        model_name_or_path: The name or path of the model.
        revision: The Hub revision to read from.

    Returns:
        The pooling mode as named by sentence-transformers (e.g. "cls", or
        "cls+max" for a concatenation) and the class names of the modules that
        follow the pooling (e.g. ["Normalize"]). None if the repository has no
        sentence-transformers configuration with a pooling module.
    """
    modules = read_repo_json(model_name_or_path, ST_MODULES_FILENAME, revision) or []
    names = [module["type"].rsplit(".", 1)[-1] for module in modules]
    if "Pooling" not in names:
        return None

    position = names.index("Pooling")
    config_path = posixpath.join(modules[position]["path"], HF_CONFIG_FILENAME)
    config = read_repo_json(model_name_or_path, config_path, revision) or {}
    return parse_pooling_mode(config), names[position + 1:]


def parse_pooling_mode(config: Dict[str, Any]) -> str:
    """
    Parses a sentence-transformers pooling config.

    Args:
        config: The config, either with one boolean per mode (up to version 5)
            or with a single "pooling_mode" entry (newer versions).

    Returns:
        The active modes joined by "+".
    """
    modes = config.get("pooling_mode")
    if modes is None:
        modes = [name for key, name in ST_POOLING_MODES.items() if config.get(key)]
    return modes if isinstance(modes, str) else "+".join(modes)
