"""Tests for ``steb check``."""
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import List

import numpy as np
import pytest
from huggingface_hub import snapshot_download

import steb.cli.check as check
import steb.cli.run as cli
from steb.models.base import STEBModel

# Tiny checkpoint from the sentence-transformers test suite (~18MB), as in test_model_loading.py.
TINY_MODEL = "sentence-transformers-testing/stsb-bert-tiny-safetensors"
TINY_REVISION = "f3cb857cba53019a20df283396bcca179cf051a4"


class HashModel(STEBModel):
    """Embeds each text from a hash of the text alone, as a correct model would."""

    model_name_or_path = "hash-model"
    dimension = 16

    def embed_text(
        self,
        text: str,
    ) -> np.ndarray:
        """
        Embeds one text.

        Args:
            text: The text.

        Returns:
            A vector that depends only on the text.
        """
        seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
        return np.random.default_rng(seed).normal(size=self.dimension)

    def embed_batch(
        self,
        texts: List[str],
    ) -> np.ndarray:
        """
        Embeds one batch of texts.

        Args:
            texts: The texts of the batch.

        Returns:
            One row per text.
        """
        return np.stack([self.embed_text(text) for text in texts])

    def embed_multiple(
        self,
        episodes: List[List[str]],
        batch_size: int,
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Embeds each episode as the mean of its texts, in batches.

        Args:
            episodes: The episodes.
            batch_size: The batch size.
            show_progress: Unused.

        Returns:
            One row per episode.
        """
        texts = [text for episode in episodes for text in episode]
        rows = np.concatenate([self.embed_batch(texts[i:i + batch_size]) for i in range(0, len(texts), batch_size)])
        bounds = np.cumsum([0, *[len(episode) for episode in episodes]])
        return np.stack([rows[start:end].mean(axis=0) for start, end in zip(bounds[:-1], bounds[1:])])


class BatchDependentModel(HashModel):
    """Leaks the rest of the batch into each embedding, like padding bugs do."""

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        rows = super().embed_batch(texts)
        return rows + 0.5 * rows.mean(axis=0)


class NoisyModel(HashModel):
    """Returns another embedding on every call."""

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        return super().embed_batch(texts) + np.random.default_rng().normal(scale=0.1, size=(len(texts), self.dimension))


class ConstantModel(HashModel):
    """Gives every text the same embedding."""

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        return np.ones((len(texts), self.dimension))


class NanModel(HashModel):
    """Returns NaN for long texts."""

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        rows = super().embed_batch(texts)
        rows[[len(text) > 100 for text in texts]] = np.nan
        return rows


def _results(model: STEBModel) -> dict:
    """
    Runs the embedding checks.

    Args:
        model: The model to check.

    Returns:
        A dict mapping check name to whether it passed.
    """
    return {result.name: result.passed for result in check.run_checks(model)}


class TestEmbeddingChecks:
    """The checks pass on a correct model and fail on each kind of broken one."""

    def test_correct_model_passes(self):
        assert _results(HashModel()) == {
            "outputs": True, "deterministic": True, "batch_size": True, "batch_content": True,
        }

    def test_batch_dependence_fails(self):
        results = _results(BatchDependentModel())
        assert results["deterministic"]
        assert not results["batch_size"] and not results["batch_content"]

    def test_nondeterminism_fails(self):
        assert not _results(NoisyModel())["deterministic"]

    @pytest.mark.parametrize("model_cls, reason", [(ConstantModel, "same embedding"), (NanModel, "NaN")])
    def test_unusable_outputs_stop_the_checks(self, model_cls, reason):
        results = check.run_checks(model_cls())
        assert [(r.name, r.passed) for r in results] == [("outputs", False)]
        assert reason in results[0].detail

    def test_relative_differences(self):
        first = np.array([[1.0, 0.0], [0.0, 2.0]])
        second = np.array([[1.0, 0.0], [0.0, 1.0]])
        np.testing.assert_allclose(check.relative_differences(first, second), [0.0, 1.0])


class TestCommandLine:
    """``steb check`` loads like the run commands, prints PASS or FAIL, and sets the exit code."""

    @pytest.fixture
    def fake_model(self, monkeypatch) -> list:
        """Makes get_model return a model chosen by name, and records the options."""
        calls = []
        models = {"good": HashModel, "broken": BatchDependentModel}

        def get_model(name, **kwargs):
            calls.append(kwargs)
            return models[name]()

        monkeypatch.setattr(check, "get_model", get_model)
        return calls

    @staticmethod
    def _main(monkeypatch, *arguments) -> int:
        """
        Runs ``steb check`` with arguments.

        Args:
            monkeypatch: The pytest fixture.
            arguments: The command line arguments after ``steb check``.

        Returns:
            The exit code.
        """
        monkeypatch.setattr(sys, "argv", ["steb", "check", *arguments])
        with pytest.raises(SystemExit) as exit_info:
            cli.main()
        return exit_info.value.code

    def test_remote_code_is_off_by_default(self, monkeypatch, fake_model):
        assert self._main(monkeypatch, "good") == 0
        assert self._main(monkeypatch, "good", "--no-trust-remote-code", "--model-type", "hf", "--revision", "abc") == 0
        assert fake_model == [
            {"truncate": False, "max_tokens": None, "model_type": "auto", "trust_remote_code": True, "revision": None},
            {"truncate": False, "max_tokens": None, "model_type": "hf", "trust_remote_code": False, "revision": "abc"},
        ]

    def test_broken_model_fails(self, monkeypatch, fake_model, capsys):
        assert self._main(monkeypatch, "broken") == 1
        output = capsys.readouterr().out
        assert "FAIL  batch_size" in output
        assert "PASS  deterministic" in output

    def test_dataset_run(self, monkeypatch, fake_model, tmp_path, capsys):
        assert self._main(monkeypatch, "good", "--dataset", "dummy_clustering", "--output-folder", str(tmp_path)) == 0
        assert "PASS  dataset" in capsys.readouterr().out
        assert list(tmp_path.glob("dummy_clustering/hash-model/*/clustering/metrics.json"))

    def test_missing_model(self, monkeypatch, fake_model):
        assert self._main(monkeypatch) == 2


class TestRealModels:
    """``steb check`` on a real tiny checkpoint."""

    @pytest.fixture
    def tiny_checkpoint(self, tmp_path) -> Path:
        """A local, editable copy of the tiny model."""
        path = tmp_path / "tiny"
        shutil.copytree(snapshot_download(TINY_MODEL, revision=TINY_REVISION), path)
        return path

    def test_tiny_model_passes(self, monkeypatch, tiny_checkpoint, capsys):
        monkeypatch.setattr(sys, "argv", ["steb", "check", str(tiny_checkpoint)])
        with pytest.raises(SystemExit) as exit_info:
            cli.main()

        output = capsys.readouterr().out
        assert exit_info.value.code == 0, output
        assert "embedding_dimension    128" in output
        assert "PASS: all 5 checks passed." in output

    def test_unapproved_remote_code_fails(self, monkeypatch, tiny_checkpoint, capsys):
        config = json.loads((tiny_checkpoint / "config.json").read_text())
        config["auto_map"] = {"AutoModel": "custom_code.CustomModel"}
        (tiny_checkpoint / "config.json").write_text(json.dumps(config))
        (tiny_checkpoint / "custom_code.py").write_text("raise RuntimeError('repository code ran')\n")

        monkeypatch.setattr(sys, "argv", ["steb", "check", str(tiny_checkpoint), "--no-trust-remote-code"])
        with pytest.raises(SystemExit) as exit_info:
            cli.main()

        output = capsys.readouterr().out
        assert exit_info.value.code == 1
        assert "FAIL  load           RemoteCodeError" in output

    def test_causal_padding_bug_is_caught(self):
        """The bug fixed in the causal loader: left padding with right-padding pooling."""
        model = check.get_model("gpt2", trust_remote_code=False)
        assert _results(model)["batch_size"]

        model.tokenizer.padding_side = "left"
        results = _results(model)
        assert not results["batch_size"] and not results["batch_content"]


def test_tolerance_follows_precision():
    assert check.get_default_tolerance({"dtype": "torch.float32"}) == check.DEFAULT_TOLERANCE
    assert check.get_default_tolerance({"dtype": "torch.bfloat16"}) == check.HALF_PRECISION_TOLERANCE
    assert check.get_default_tolerance({}) == check.DEFAULT_TOLERANCE

    differences = check.relative_differences(
        BatchDependentModel().embed_multiple([[text] for text in check.CHECK_TEXTS], 1),
        BatchDependentModel().embed_multiple([[text] for text in check.CHECK_TEXTS], len(check.CHECK_TEXTS)),
    )
    assert differences.max() > check.HALF_PRECISION_TOLERANCE, "the broken model must fail at either tolerance"


def test_dataset_runs_follow_the_shared_task():
    assert check.get_dataset_runs("eWAVE") == [
        ("all_to_all_pair_classification", 1, 29),
        ("clustering", 1, 29),
    ]
    assert check.get_dataset_runs("dummy_clustering") == [
        ("clustering", 1, "auto"),
        ("all_to_all_pair_classification", 1, "auto"),
    ]
