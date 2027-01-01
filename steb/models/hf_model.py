from typing import List, Optional

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from .base import STEBModel, get_model_max_length, resolve_token_limit
from .chunking import chunk_text
from .loading import hub_kwargs, precision_kwargs, refuse_remote_code


def mean_pooling(
    model_output,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Averages token embeddings weighted by the attention mask.

    Args:
        model_output: The output of the model (first element is token embeddings).
        attention_mask: The attention mask indicating real vs. padding tokens.

    Returns:
        A tensor of shape (batch_size, hidden_dim) with pooled embeddings.
    """
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)


def _aggregate_chunks(
    embeddings: np.ndarray,
    chunk_counts: List[int],
) -> np.ndarray:
    """
    Mean-pools contiguous slices of embeddings according to chunk_counts.

    Args:
        embeddings: Array of shape (total_chunks, hidden_dim).
        chunk_counts: Number of chunks per group. Must sum to embeddings.shape[0].

    Returns:
        Array of shape (len(chunk_counts), hidden_dim) with one embedding per group.
    """
    pooled = []
    start = 0
    for count in chunk_counts:
        pooled.append(embeddings[start:start + count].mean(axis=0, keepdims=True))
        start += count
    return np.concatenate(pooled, axis=0)


class HFModel(STEBModel):
    """
    A generic Hugging Face model for style text embedding.
    This class serves as a fallback for any model that is not explicitly supported.
    """
    supported_models = []
    pooling = "mean"

    def __init__(
        self,
        model_name_or_path: str,
        truncate: bool = False,
        max_tokens: Optional[int] = None,
        trust_remote_code: bool = True,
        revision: Optional[str] = None,
    ):
        """
        Initializes the HFModel.

        Args:
            model_name_or_path: The name or path of the Hugging Face model.
            truncate: If True, truncate each text to the token cap instead
                of chunking and mean-pooling. Default False preserves the
                original chunk-and-pool behavior.
            max_tokens: Optional per-text token cap. Capped at the model's
                native maximum. ``None`` means use the model's native max.
            trust_remote_code: Whether code from the model repository may run.
            revision: Optional Hub revision (branch, tag or commit) to load.
        """
        self.model_name_or_path = model_name_or_path
        self.trust_remote_code = trust_remote_code
        self.revision = revision
        refuse_remote_code(model_name_or_path, trust_remote_code, revision)
        kwargs = hub_kwargs(trust_remote_code, revision)
        self.model = AutoModel.from_pretrained(
            model_name_or_path,
            **precision_kwargs(model_name_or_path, revision),
            **kwargs,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, **kwargs)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

        self.truncate = truncate
        self.max_tokens = max_tokens
        model_max = get_model_max_length(self.model, self.tokenizer)
        self._resolved_max_length = resolve_token_limit(model_max, max_tokens)
        if truncate or max_tokens is not None:
            self.effective_max_tokens = self._resolved_max_length

    @torch.inference_mode()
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
        all_embeddings = []
        lengths = [len(x) for x in episodes]
        texts = [text for episode in episodes for text in episode]

        max_length = self._resolved_max_length

        if self.truncate:
            all_chunks = list(texts)
            chunks_per_text = [1] * len(texts)
        else:
            all_chunks = []
            chunks_per_text = []
            for text in texts:
                chunks = chunk_text(text, self.tokenizer, max_length)
                all_chunks.extend(chunks)
                chunks_per_text.append(len(chunks))

        iterator = range(0, len(all_chunks), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Embedding", total=len(iterator))

        for i in iterator:
            batch = all_chunks[i:i+batch_size]
            tokenized_batch = self.tokenizer(
                batch,
                max_length=max_length,
                truncation=True,
                padding="longest",
                return_tensors="pt",
            ).to(self.device)
            features = self.model(**tokenized_batch)
            features = mean_pooling(features, tokenized_batch["attention_mask"])
            features = features.detach().cpu().numpy()
            all_embeddings.append(features)

        all_embeddings = np.concatenate(all_embeddings, axis=0)

        # Aggregate chunk embeddings -> per-text, then per-text -> per-episode
        all_embeddings = _aggregate_chunks(all_embeddings, chunks_per_text)
        pooled_embeddings = _aggregate_chunks(all_embeddings, lengths)
        assert pooled_embeddings.shape[0] == len(episodes)

        return pooled_embeddings
