from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import numpy as np
from termcolor import colored
from transformers import AutoModel, AutoTokenizer

from .loading import resolve_commit_hash

DEFAULT_MAX_LENGTH = 512


def resolve_token_limit(
    model_max: int,
    max_tokens: Optional[int],
) -> int:
    """Compute the effective per-text token cap.

    Args:
        model_max: The model's native maximum sequence length.
        max_tokens: User-specified cap, or None to use the model's max.

    Returns:
        ``min(max_tokens, model_max)`` when ``max_tokens`` is set, else
        ``model_max``.
    """
    if max_tokens is None:
        return model_max
    return min(max_tokens, model_max)


def get_model_max_length(
    model: AutoModel,
    tokenizer: AutoTokenizer,
) -> int:
    """
    Determines the maximum sequence length supported by the model.

    Checks the tokenizer, then model config attributes, falling back to 512.
    Adjusts for RoBERTa-style position embedding offsets.

    Args:
        model: A HuggingFace model.
        tokenizer: The corresponding tokenizer.

    Returns:
        The maximum sequence length the model can handle.
    """
    max_len = tokenizer.model_max_length
    if max_len > 100_000:
        max_len = None
    if max_len is None:
        max_len = getattr(model.config, "max_position_embeddings", None)
    if max_len is None:
        max_len = getattr(model.config, "n_positions", None)
    if max_len is None:
        max_len = DEFAULT_MAX_LENGTH
        print(colored("Could not determine the maximum length of the model. Defaulting to 512.", "red"))

    # RoBERTa-style models assign position IDs starting at padding_idx+1 rather than 0,
    # so a sequence of length L produces max position ID L+padding_idx. This means the
    # safe max sequence length is max_position_embeddings - padding_idx - 1 (e.g. 512 for
    # RoBERTa where max_position_embeddings=514 and padding_idx=1).
    max_position_embeddings = getattr(model.config, "max_position_embeddings", None)
    if max_position_embeddings is not None:
        try:
            padding_idx = model.embeddings.position_embeddings.padding_idx
            position_padding_idx = padding_idx if padding_idx is not None else 0
        except AttributeError:
            position_padding_idx = 0
        if position_padding_idx > 0:
            max_len = min(max_len, max_position_embeddings - position_padding_idx - 1)

    return max_len


class STEBModel(ABC):
    """
    Abstract base class for text embedding models.

    Subclasses that tokenize input may set ``effective_max_tokens`` in
    their constructor to the resolved per-text token cap when the user
    has opted into truncation mode or specified an explicit ``max_tokens``
    cap. ``None`` means default chunk-and-pool behavior with no tagging.

    Attributes:
        requested_model_type: The ``model_type`` passed to ``get_model``.
        model_type: The loader that was used, as a ``model_type`` value or the
            registry name of a dedicated loader (e.g. "luar").
        pooling: How token embeddings are pooled. None if the model defines it.
        trust_remote_code: Whether repository code could run. None for models
            that are not loaded from a Hugging Face checkpoint.
        revision: The Hub revision that was requested, if any.
        remote_code_approved: Whether the model runs its own code although
            remote code was turned off, because its code was approved.
    """

    effective_max_tokens: Optional[int] = None
    requested_model_type: Optional[str] = None
    model_type: Optional[str] = None
    pooling: Optional[str] = None
    trust_remote_code: Optional[bool] = None
    revision: Optional[str] = None
    remote_code_approved: bool = False

    def get_load_info(self) -> Dict[str, Any]:
        """
        Describes how the model was loaded, for the run log.

        Returns:
            A JSON-serializable dict. Entries that do not apply to the model or
            are unknown are None.
        """
        network = getattr(self, "model", None)
        parameter = next(network.parameters(), None) if hasattr(network, "parameters") else None
        from_checkpoint = self.trust_remote_code is not None
        return {
            "requested_model_type": self.requested_model_type,
            "model_type": self.model_type,
            "loader": type(self).__name__,
            "pooling": self.pooling,
            "dtype": None if parameter is None else str(parameter.dtype),
            "max_length": getattr(self, "_resolved_max_length", None),
            "truncate": getattr(self, "truncate", None),
            "trust_remote_code": self.trust_remote_code,
            "remote_code_approved": self.remote_code_approved,
            "requested_revision": self.revision,
            "revision": (
                resolve_commit_hash(self.model_name_or_path, self.revision)
                if from_checkpoint else None
            ),
        }

    @abstractmethod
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
        pass
