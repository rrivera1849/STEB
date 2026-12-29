import os
from importlib.metadata import version
from typing import Any, Dict, List, Optional

import numpy as np
from huggingface_hub import file_exists, try_to_load_from_cache
from huggingface_hub.utils import HFValidationError

from .base import DEFAULT_MAX_LENGTH, STEBModel, resolve_token_limit
from .chunking import chunk_text
from .loading import (
    HF_CONFIG_FILENAME,
    ST_MODULES_FILENAME,
    hub_kwargs,
    parse_pooling_mode,
    precision_kwargs,
    refuse_remote_code,
)

# sentence-transformers 4 removes the whitespace around every text, version 5 does not.
# Models must get the same input with both. Left to version 4 itself, whose batches would change.
STRIP_TEXTS = int(version("sentence-transformers").split(".")[0]) >= 5


def is_sentence_transformer_model(
    model_name_or_path: str,
    revision: Optional[str] = None,
) -> bool:
    """Check whether a model is a sentence-transformers-only checkpoint.

    Detection is based on the presence of ``modules.json`` (unique to the
    sentence-transformers format) combined with the absence of a top-level
    ``config.json``. Repos that have both (e.g. all-MiniLM) remain loadable
    by ``AutoModel`` and keep their existing HFModel routing; adapter-only
    repos (e.g. PEFT adapters saved via sentence-transformers) have no
    ``config.json`` and can only be loaded through this class.

    Args:
        model_name_or_path: The name or path of the model.
        revision: Optional Hub revision (branch, tag or commit) to inspect.

    Returns:
        True if the model is a sentence-transformers-only checkpoint.

    Raises:
        ConnectionError: If the Hub cannot be reached and the local cache does
            not tell which files the repository has.
    """
    if os.path.isdir(model_name_or_path):
        has_modules = os.path.isfile(os.path.join(model_name_or_path, ST_MODULES_FILENAME))
        has_config = os.path.isfile(os.path.join(model_name_or_path, HF_CONFIG_FILENAME))
        return has_modules and not has_config

    has_config = _hub_file_exists(model_name_or_path, HF_CONFIG_FILENAME, revision)
    if has_config:
        return False
    has_modules = _hub_file_exists(model_name_or_path, ST_MODULES_FILENAME, revision)
    if has_modules is False:
        return False
    if None in (has_modules, has_config):
        raise ConnectionError(
            f"Cannot tell how to load '{model_name_or_path}': the Hugging Face Hub cannot be reached, and "
            f"the local cache does not show whether the repository has the files '{ST_MODULES_FILENAME}' "
            f"and '{HF_CONFIG_FILENAME}'. Run once with access to the Hub, or choose the loader with "
            f"--model-type (model_type in Python)."
        )
    return True


def _hub_file_exists(
    repo_id: str,
    filename: str,
    revision: Optional[str] = None,
) -> Optional[bool]:
    """Check whether a Hub repository has a file, from the cache if the Hub cannot be reached.

    Args:
        repo_id: The Hub model id.
        filename: File path relative to the root of the repository.
        revision: Optional Hub revision (branch, tag or commit) to inspect.

    Returns:
        Whether the file exists, or None if neither the Hub nor the cache tells.
        False if the id is not valid or the Hub refuses access, because loading
        the model then explains the problem.
    """
    try:
        return file_exists(repo_id, filename, revision=revision)
    except HFValidationError:
        return False
    except Exception as error:
        response = getattr(error, "response", None)
        if getattr(response, "status_code", None) in (401, 403):
            return False

    # The path of the file, a marker if it is known to be absent, or None if unknown.
    cached = try_to_load_from_cache(repo_id, filename, revision=revision)
    return None if cached is None else isinstance(cached, str)


class SentenceTransformerModel(STEBModel):
    """
    Wraps a sentence-transformers checkpoint for style text embedding.

    Handles the modular sentence-transformers format (modules.json, pooling
    config, PEFT adapters) that ``AutoModel`` cannot load directly.
    """
    supported_models = []

    def __init__(
        self,
        model_name_or_path: str,
        truncate: bool = False,
        max_tokens: Optional[int] = None,
        trust_remote_code: bool = True,
        revision: Optional[str] = None,
    ):
        """
        Initializes the SentenceTransformerModel.

        Args:
            model_name_or_path: The name or path of the checkpoint.
            truncate: If True, truncate each text to the token cap instead
                of chunking and mean-pooling.
            max_tokens: Optional per-text token cap. Capped at the model's
                native maximum. ``None`` means use the model's native max.
            trust_remote_code: Whether code from the model repository may run.
            revision: Optional Hub revision (branch, tag or commit) to load.
        """
        import torch
        from sentence_transformers import SentenceTransformer

        self.model_name_or_path = model_name_or_path
        self.trust_remote_code = trust_remote_code
        self.revision = revision
        refuse_remote_code(model_name_or_path, trust_remote_code, revision)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        # bf16 on GPU keeps SDPA on the flash/memory-efficient kernels; fp32
        # with an attention mask falls back to the math backend, which
        # materializes the full attention matrix and OOMs on long chunks.
        model_kwargs = precision_kwargs(model_name_or_path, revision)
        if device == "cuda" and torch.cuda.is_bf16_supported():
            model_kwargs["torch_dtype"] = torch.bfloat16
        self.model = SentenceTransformer(
            model_name_or_path,
            device=device,
            model_kwargs=model_kwargs,
            **hub_kwargs(trust_remote_code, revision),
        )
        self.model.eval()
        self.tokenizer = self.model.tokenizer
        # The modules are read from the repository; none are added or replaced.
        self.modules = [type(module).__name__ for module in self.model]
        self.pooling = "+".join(
            parse_pooling_mode(module.get_config_dict())
            for module in self.model
            if type(module).__name__ == "Pooling"
        ) or None

        from .causal_model import MAX_CAUSAL_LENGTH

        self.truncate = truncate
        self.max_tokens = max_tokens
        # Long-context backbones (e.g. Llama 3.2 reports 131072) would make
        # chunk_text a no-op and OOM at encode time; apply the same cap that
        # CausalModel uses for auto-regressive backbones.
        model_max = self.model.get_max_seq_length() or DEFAULT_MAX_LENGTH
        model_max = min(model_max, MAX_CAUSAL_LENGTH)
        self._resolved_max_length = resolve_token_limit(model_max, max_tokens)
        self.model.max_seq_length = self._resolved_max_length
        if truncate or max_tokens is not None:
            self.effective_max_tokens = self._resolved_max_length

    def get_load_info(self) -> Dict[str, Any]:
        """
        Describes how the model was loaded, for the run log.

        Returns:
            The base information plus the sentence-transformers modules.
        """
        return {**super().get_load_info(), "modules": self.modules}

    def embed_multiple(
        self,
        episodes: List[List[str]],
        batch_size: int,
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Embeds a list of episodes, where each episode is a list of texts.

        Args:
            episodes: A list of episodes to embed.
            batch_size: The batch size to use for embedding.
            show_progress: Whether to show a progress bar.

        Returns:
            A numpy array of embeddings.
        """
        from .hf_model import _aggregate_chunks

        lengths = [len(x) for x in episodes]
        texts = [text for episode in episodes for text in episode]

        if self.truncate:
            all_chunks = list(texts)
            chunks_per_text = [1] * len(texts)
        else:
            all_chunks = []
            chunks_per_text = []
            for text in texts:
                chunks = chunk_text(text, self.tokenizer, self._resolved_max_length)
                all_chunks.extend(chunks)
                chunks_per_text.append(len(chunks))

        if STRIP_TEXTS:
            all_chunks = [chunk.strip() for chunk in all_chunks]
        all_embeddings = self.model.encode(
            all_chunks,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )

        # Aggregate chunk embeddings -> per-text, then per-text -> per-episode
        all_embeddings = _aggregate_chunks(all_embeddings, chunks_per_text)
        pooled_embeddings = _aggregate_chunks(all_embeddings, lengths)
        assert pooled_embeddings.shape[0] == len(episodes)

        return pooled_embeddings
