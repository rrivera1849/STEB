import json
from types import SimpleNamespace

import numpy as np
import pytest
from huggingface_hub import try_to_load_from_cache

import steb.core as steb_core
import steb.models.sentence_transformer_model as st_module
from steb.core import _is_causal_model, get_model
from steb.models import get_model_registry
from steb.models import sentence_transformer_model
from steb.models.sentence_transformer_model import (
    SentenceTransformerModel,
    is_sentence_transformer_model,
)

# Tiny checkpoint from the sentence-transformers test suite (~18MB).
TINY_ST_MODEL = "sentence-transformers-testing/stsb-bert-tiny-safetensors"

# Adapter-only sentence-transformers repo with no top-level config.json.
ADAPTER_ONLY_REPO = "Blablablab/multilingual-style-representation-Llama-3.2"


class TestLocalDetection:
    """Verify detection on local checkpoint directories."""

    def test_modules_without_config_detected(self, tmp_path):
        (tmp_path / "modules.json").write_text(json.dumps([]))
        assert is_sentence_transformer_model(str(tmp_path)) is True

    def test_modules_with_config_not_detected(self, tmp_path):
        """Repos loadable by AutoModel keep their existing HFModel routing."""
        (tmp_path / "modules.json").write_text(json.dumps([]))
        (tmp_path / "config.json").write_text(json.dumps({}))
        assert is_sentence_transformer_model(str(tmp_path)) is False

    def test_plain_directory_not_detected(self, tmp_path):
        assert is_sentence_transformer_model(str(tmp_path)) is False


class TestHubDetection:
    """Verify detection on Hugging Face Hub repos."""

    def test_adapter_only_repo_detected(self):
        assert is_sentence_transformer_model(ADAPTER_ONLY_REPO) is True

    def test_regular_model_not_detected(self):
        assert is_sentence_transformer_model("gpt2") is False

    def test_nonexistent_repo_not_detected(self):
        assert is_sentence_transformer_model("nonexistent-org/nonexistent-model-xyz") is False


class TestOfflineDetection:
    """Without the Hub, the cache decides, and an unknown answer is an error, not another loader."""

    COMMIT = "a" * 40

    @pytest.fixture
    def offline_cache(self, tmp_path, monkeypatch):
        """Returns a function that fills an empty Hub cache for "org/model", with the Hub unreachable."""
        def unreachable(*args, **kwargs):
            raise ConnectionError("no network")

        def read_cache(*args, **kwargs):
            return try_to_load_from_cache(*args, cache_dir=tmp_path, **kwargs)

        def fill(present=(), absent=()):
            repo = tmp_path / "models--org--model"
            for folder, names in (("snapshots", present), (".no_exist", absent)):
                (repo / folder / self.COMMIT).mkdir(parents=True)
                for name in names:
                    (repo / folder / self.COMMIT / name).write_text("{}")
            (repo / "refs").mkdir()
            (repo / "refs" / "main").write_text(self.COMMIT)

        monkeypatch.setattr(st_module, "file_exists", unreachable)
        monkeypatch.setattr(st_module, "try_to_load_from_cache", read_cache)
        return fill

    def test_adapter_only_repo_detected(self, offline_cache):
        offline_cache(present=["modules.json"], absent=["config.json"])
        assert is_sentence_transformer_model("org/model") is True
        assert is_sentence_transformer_model("org/model", self.COMMIT) is True

    def test_cached_config_is_enough(self, offline_cache):
        """Models that AutoModel can load work offline, whatever else is cached."""
        offline_cache(present=["config.json"])
        assert is_sentence_transformer_model("org/model") is False

    def test_absent_modules_file_is_enough(self, offline_cache):
        offline_cache(absent=["modules.json"])
        assert is_sentence_transformer_model("org/model") is False

    @pytest.mark.parametrize("present", [[], ["modules.json"]])
    def test_unknown_files_raise(self, offline_cache, present):
        offline_cache(present=present)
        with pytest.raises(ConnectionError, match="--model-type"):
            get_model("org/model")

    def test_explicit_model_type_needs_no_detection(self, offline_cache, monkeypatch):
        offline_cache()
        monkeypatch.setitem(get_model_registry(), "hf", lambda name, **_: SimpleNamespace(name=name))
        assert get_model("org/model", model_type="hf").name == "org/model"

    def test_refused_access_is_left_to_the_loader(self, offline_cache, monkeypatch):
        """A gated repository keeps its own error message."""
        def refuse(*args, **kwargs):
            error = OSError("gated")
            error.response = SimpleNamespace(status_code=403)
            raise error

        monkeypatch.setattr(st_module, "file_exists", refuse)
        assert is_sentence_transformer_model("org/model") is False


class TestCausalDetectionRobustness:
    """_is_causal_model must not raise on repos without a config.json."""

    def test_adapter_only_repo_returns_false(self):
        assert _is_causal_model(ADAPTER_ONLY_REPO) is False


class TestDispatch:
    """Verify get_model routes sentence-transformers-only checkpoints."""

    def test_st_checkpoint_routes_before_causal(self, monkeypatch):
        """Detection must win over the causal check without loading weights."""
        captured = {}

        class DummySTModel:
            def __init__(self, model_name_or_path, **kwargs):
                captured["name"] = model_name_or_path

        registry = get_model_registry()
        monkeypatch.setitem(registry, "sentence_transformer", DummySTModel)
        monkeypatch.setattr(steb_core, "is_sentence_transformer_model", lambda *_: True)

        model = get_model("some/st-only-model")
        assert isinstance(model, DummySTModel)
        assert captured["name"] == "some/st-only-model"


class TestEmbedding:
    """Test SentenceTransformerModel embedding output on a tiny checkpoint."""

    @pytest.fixture(scope="class")
    @classmethod
    def st_model(cls):
        return SentenceTransformerModel(TINY_ST_MODEL)

    def test_embed_shape_matches_episodes(self, st_model):
        episodes = [
            ["The cat sat on the mat."],
            ["Dogs are great pets.", "I love animals."],
            ["Hello there.", "General Kenobi.", "You are a bold one."],
        ]

        result = st_model.embed_multiple(episodes, batch_size=4)

        assert isinstance(result, np.ndarray)
        assert result.shape[0] == len(episodes)
        assert result.shape[1] == st_model.model.get_sentence_embedding_dimension()
        assert not np.isnan(result).any()

    @pytest.mark.parametrize("strip, expected", [(True, ["a text", "another"]), (False, ["  a text \n", "another"])])
    def test_outer_whitespace_is_removed_where_the_library_keeps_it(self, st_model, monkeypatch, strip, expected):
        """Version 4 of sentence-transformers strips the texts itself, version 5 does not."""
        received = []
        monkeypatch.setattr(sentence_transformer_model, "STRIP_TEXTS", strip)
        monkeypatch.setattr(
            st_model.model, "encode", lambda texts, **_: received.extend(texts) or np.zeros((len(texts), 2)),
        )
        st_model.embed_multiple([["  a text \n"], ["another"]], batch_size=2)
        assert received == expected

    def test_strip_flag_matches_the_installed_library(self, st_model, monkeypatch):
        """STRIP_TEXTS must be set exactly if the library passes outer whitespace to the tokenizer."""
        received = []
        tokenizer_class = type(st_model.tokenizer)
        tokenize = tokenizer_class.__call__

        def record(self, *args, **kwargs):
            received.append(str((args, kwargs)))
            return tokenize(self, *args, **kwargs)

        monkeypatch.setattr(tokenizer_class, "__call__", record)
        st_model.model.encode(["  a text  "])
        assert "a text" in received[0]
        assert sentence_transformer_model.STRIP_TEXTS == ("  a text  " in received[0])

    def test_long_text_chunking(self, st_model):
        """Texts beyond the token cap are chunked and pooled, not dropped."""
        long_text = "This is a sentence about writing style. " * 500
        episodes = [[long_text], ["short text"]]

        result = st_model.embed_multiple(episodes, batch_size=4)

        assert result.shape[0] == 2
        assert not np.isnan(result).any()

    def test_long_context_backbone_capped(self, st_model):
        """Absurd native max lengths are capped like CausalModel does."""
        from steb.models.causal_model import MAX_CAUSAL_LENGTH

        assert st_model._resolved_max_length <= MAX_CAUSAL_LENGTH

    def test_truncate_mode(self):
        model = SentenceTransformerModel(TINY_ST_MODEL, truncate=True, max_tokens=64)
        assert model.effective_max_tokens <= 64

        result = model.embed_multiple([["some text " * 100]], batch_size=2)
        assert result.shape[0] == 1
