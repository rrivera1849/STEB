import numpy as np
import pytest

from steb.core import get_model, _is_causal_model
from steb.models.causal_model import CausalModel, last_token_pooling


CAUSAL_MODEL_NAME = "gpt2"


@pytest.fixture(scope="module")
def causal_model():
    """Load GPT-2 once for this module."""
    return CausalModel(CAUSAL_MODEL_NAME)


class TestAutoDetection:
    """Verify that get_model auto-detects causal vs encoder models."""

    def test_gpt2_detected_as_causal(self):
        assert _is_causal_model("gpt2") is True

    def test_bert_detected_as_encoder(self):
        assert _is_causal_model("bert-base-uncased") is False

    def test_get_model_returns_causal_for_gpt2(self):
        model = get_model("gpt2")
        assert isinstance(model, CausalModel)


class TestCausalModel:
    """Test CausalModel embedding extraction with GPT-2."""

    def test_embed_single_episode(self, causal_model):
        """Single episode with one text produces a valid embedding."""
        episodes = [["Hello, world!"]]
        result = causal_model.embed_multiple(episodes, batch_size=4)

        assert isinstance(result, np.ndarray)
        assert result.shape[0] == 1
        assert result.shape[1] == causal_model.model.config.hidden_size

    def test_embed_multiple_episodes(self, causal_model):
        """Multiple episodes produce correctly shaped embeddings."""
        episodes = [
            ["The cat sat on the mat."],
            ["Dogs are great pets.", "I love animals."],
            ["Hello there."],
        ]
        result = causal_model.embed_multiple(episodes, batch_size=4)

        assert result.shape[0] == len(episodes)
        assert result.shape[1] == causal_model.model.config.hidden_size

    def test_different_texts_produce_different_embeddings(self, causal_model):
        """Semantically different texts should yield distinct embeddings."""
        episodes = [
            ["The quick brown fox jumps over the lazy dog."],
            ["Quantum physics describes the behavior of particles at atomic scales."],
        ]
        result = causal_model.embed_multiple(episodes, batch_size=4)

        # Last-token embeddings of causal LMs share a few very large dimensions,
        # so their cosine is close to 1 even for unrelated texts. Compare the
        # distance between them instead.
        relative_distance = np.linalg.norm(result[0] - result[1]) / np.linalg.norm(result[0])
        assert relative_distance > 0.1, "Unrelated texts should not have near-identical embeddings"

    def test_matches_unpadded_transformers_output(self, causal_model):
        """Batched embeddings equal the model's last hidden state on each text alone."""
        import torch

        texts = ["A short one.", "A noticeably longer text, which forces padding on the short one."]
        result = causal_model.embed_multiple([[text] for text in texts], batch_size=4)

        for embedding, text in zip(result, texts):
            inputs = causal_model.tokenizer(text, return_tensors="pt").to(causal_model.device)
            with torch.inference_mode():
                expected = causal_model.model(**inputs)[0][0, -1].cpu().numpy()
            np.testing.assert_allclose(embedding, expected, rtol=1e-2, atol=1e-2)

    def test_identical_texts_produce_identical_embeddings(self, causal_model):
        """Identical texts should produce the same embedding."""
        text = "This is a test sentence."
        episodes = [[text], [text]]
        result = causal_model.embed_multiple(episodes, batch_size=4)

        np.testing.assert_array_almost_equal(result[0], result[1])

    def test_right_padding_configured(self, causal_model):
        """last_token_pooling relies on right padding."""
        assert causal_model.tokenizer.padding_side == "right"
        assert causal_model.tokenizer.pad_token is not None

    def test_embedding_does_not_depend_on_batch(self, causal_model):
        """A short text embeds the same alone as next to a much longer text."""
        short = "I really can't believe how good that was!"
        long = " ".join(["The committee reviewed the annual report in detail."] * 20)

        alone = causal_model.embed_multiple([[short]], batch_size=4)[0]
        batched = causal_model.embed_multiple([[short], [long]], batch_size=4)[0]

        np.testing.assert_allclose(batched, alone, rtol=1e-2, atol=1e-2)


class TestLastTokenPooling:
    """Unit tests for the last_token_pooling function."""

    def test_basic_pooling(self):
        """Extracts the correct last-token embedding given an attention mask."""
        import torch

        # batch_size=2, seq_len=4, hidden_dim=3
        hidden_states = torch.tensor([
            [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 0.0]],  # last real at idx 2
            [[4.0, 0.0, 0.0], [5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [7.0, 0.0, 0.0]],  # last real at idx 3
        ])
        attention_mask = torch.tensor([
            [1, 1, 1, 0],  # 3 real tokens
            [1, 1, 1, 1],  # 4 real tokens
        ])

        class FakeOutput:
            def __init__(self, h):
                self._h = h

            def __getitem__(self, idx):
                return self._h

        result = last_token_pooling(FakeOutput(hidden_states), attention_mask)

        assert result.shape == (2, 3)
        torch.testing.assert_close(result[0], torch.tensor([3.0, 0.0, 0.0]))
        torch.testing.assert_close(result[1], torch.tensor([7.0, 0.0, 0.0]))
