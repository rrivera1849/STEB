"""Tests for the model loading options: model type, remote code and revision."""
import json
import pickle
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import requests
import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError, RevisionNotFoundError
from transformers import AutoModel, T5Config

import steb.cli.run as cli
import steb.core as core
from steb.core import evaluate, get_model
from steb.models import lisa_model, loading
from steb.models.hf_model import HFModel
from steb.models.lisa_helpers.enc_t5_modeling import EncT5ForSequenceClassification
from steb.models.loading import (
    RemoteCodeError,
    apply_remote_code_approval,
    describe_sentence_transformer_config,
    load_approved_remote_code,
    precision_kwargs,
    resolve_default_revision,
)
from steb.models.luar_model import LUARModel
from steb.models.neurobiber_model import NeurobiberModel
from steb.models.sentence_transformer_model import SentenceTransformerModel

# Tiny checkpoint from the sentence-transformers test suite (~18MB).
TINY_MODEL = "sentence-transformers-testing/stsb-bert-tiny-safetensors"
TINY_REVISION = "f3cb857cba53019a20df283396bcca179cf051a4"
LUAR_MODEL = "rrivera1849/LUAR-MUD"
# Needs code from its repository and is not approved.
UNAPPROVED_REMOTE_CODE_MODEL = "jinaai/jina-embeddings-v3"

TEXTS = ["I really can't believe how good that was!", "The committee reviewed the report."]
EPISODES = [[text] for text in TEXTS]


def _edit_json(path: Path, **entries) -> None:
    """
    Adds entries to a JSON file holding an object.

    Args:
        path: The file to edit. Created if missing.
        entries: The entries to set.
    """
    content = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**content, **entries}))


@pytest.fixture
def tiny_checkpoint(tmp_path) -> Path:
    """A local, editable copy of the tiny model."""
    path = tmp_path / "tiny"
    shutil.copytree(snapshot_download(TINY_MODEL, revision=TINY_REVISION), path)
    return path


@pytest.fixture
def cls_checkpoint(tiny_checkpoint) -> Path:
    """The tiny model, asking for CLS pooling and normalization like bge does."""
    _edit_json(
        tiny_checkpoint / "1_Pooling" / "config.json",
        pooling_mode_cls_token=True,
        pooling_mode_mean_tokens=False,
    )
    modules = json.loads((tiny_checkpoint / "modules.json").read_text())
    modules.append({
        "idx": 2, "name": "2", "path": "2_Normalize", "type": "sentence_transformers.models.Normalize",
    })
    (tiny_checkpoint / "modules.json").write_text(json.dumps(modules))
    return tiny_checkpoint


@pytest.fixture
def code_marker(tiny_checkpoint, tmp_path) -> Path:
    """Puts custom code in the checkpoint that creates the returned file when run."""
    marker = tmp_path / "repository_code_ran"
    (tiny_checkpoint / "custom_code.py").write_text(
        f"open({str(marker)!r}, 'w').close()\n"
        "from sentence_transformers.models import Transformer\n"
        "from transformers import BertModel, BertTokenizerFast\n"
        "class CustomTransformer(Transformer):\n    pass\n"
        "class CustomModel(BertModel):\n    pass\n"
        "class CustomTokenizer(BertTokenizerFast):\n    pass\n"
    )
    return marker


@pytest.fixture
def lisa_checkpoint(tmp_path, monkeypatch) -> Path:
    """A tiny LISA checkpoint in bfloat16."""
    config = T5Config(vocab_size=32, d_model=8, d_kv=4, d_ff=8, num_layers=1, num_heads=2, num_labels=4)
    network = EncT5ForSequenceClassification(config).to(torch.bfloat16)
    config.torch_dtype = "bfloat16"
    config.save_pretrained(tmp_path)
    torch.save(network.state_dict(), tmp_path / "pytorch_model.bin")
    torch.save({"state_dict": {"embedder": torch.ones(4)}}, tmp_path / lisa_model.LISA_EMBEDDER_FILENAME)
    monkeypatch.setattr(lisa_model, "LISA_NUM_LABELS", 4)
    monkeypatch.setattr(lisa_model, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *_, **__: None))
    return tmp_path


class TestModelType:
    """Verify the explicit model types and the warning of the automatic one."""

    def test_sentence_transformer_matches_library(self, cls_checkpoint):
        """The repository's own pooling and normalization are used."""
        from sentence_transformers import SentenceTransformer

        model = get_model(str(cls_checkpoint), model_type="sentence_transformer")
        embeddings = model.embed_multiple(EPISODES, batch_size=2)
        expected = SentenceTransformer(str(cls_checkpoint), device=str(model.model.device)).encode(TEXTS)

        np.testing.assert_allclose(embeddings, expected, atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5)

        default = get_model(str(cls_checkpoint)).embed_multiple(EPISODES, batch_size=2)
        assert not np.allclose(embeddings, default, atol=1e-2)

    def test_auto_keeps_mean_pooling_and_warns(self, cls_checkpoint, capsys):
        model = get_model(str(cls_checkpoint))

        assert isinstance(model, HFModel)
        output = capsys.readouterr().out
        assert "'cls' pooling followed by Normalize" in output
        assert "--model-type sentence_transformer" in output

    def test_auto_does_not_warn_when_pooling_agrees(self, tiny_checkpoint, capsys):
        get_model(str(tiny_checkpoint))
        assert "WARNING" not in capsys.readouterr().out

    def test_explicit_type_overrides_detection(self, tiny_checkpoint, capsys):
        model = get_model(str(tiny_checkpoint), model_type="causal")

        assert type(model).__name__ == "CausalModel"
        assert "WARNING" not in capsys.readouterr().out

    def test_unknown_type_rejected(self):
        with pytest.raises(ValueError, match="Unknown model type"):
            get_model("random", model_type="encoder")

    @pytest.mark.parametrize("config, expected", [
        ({"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": False}, "cls"),
        ({"pooling_mode_mean_tokens": True, "pooling_mode_max_tokens": True}, "mean+max"),
        ({"pooling_mode": "lasttoken"}, "lasttoken"),
        ({"pooling_mode": ["cls", "max"]}, "cls+max"),
    ])
    def test_pooling_config_formats(self, tmp_path, config, expected):
        """Both the boolean keys and the newer single key are understood."""
        (tmp_path / "modules.json").write_text(json.dumps([
            {"path": "", "type": "sentence_transformers.models.Transformer"},
            {"path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
        ]))
        (tmp_path / "1_Pooling").mkdir()
        _edit_json(tmp_path / "1_Pooling" / "config.json", **config)

        assert describe_sentence_transformer_config(str(tmp_path)) == (expected, [])


class TestPrecision:
    """Verify the precision that models are loaded in."""

    @pytest.mark.parametrize("model_type", ["hf", "causal"])
    def test_half_precision_checkpoint_loads_in_float32(self, tiny_checkpoint, model_type):
        """The installed transformers version must not decide the precision."""
        half = AutoModel.from_pretrained(tiny_checkpoint, torch_dtype=torch.bfloat16)
        half.save_pretrained(tiny_checkpoint)
        assert "bfloat16" in (tiny_checkpoint / "config.json").read_text()

        model = get_model(str(tiny_checkpoint), model_type=model_type)

        assert model.get_load_info()["dtype"] == "torch.float32"

    @pytest.mark.parametrize("model_cls", [LUARModel, NeurobiberModel, SentenceTransformerModel])
    def test_other_loaders_use_float32(self, tiny_checkpoint, monkeypatch, model_cls):
        """On the CPU, because sentence_transformer uses bfloat16 on GPUs."""
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        AutoModel.from_pretrained(tiny_checkpoint, torch_dtype=torch.bfloat16).save_pretrained(tiny_checkpoint)

        model = model_cls(str(tiny_checkpoint))

        assert model.get_load_info()["dtype"] == "torch.float32"

    def test_lisa_uses_float32(self, lisa_checkpoint):
        """The checkpoint of this fixture is in bfloat16."""
        assert get_model(str(lisa_checkpoint)).get_load_info()["dtype"] == "torch.float32"

    @pytest.mark.parametrize("entries", [
        {"auto_map": {"AutoModel": "custom_code.CustomModel"}},
        {"quantization_config": {"quant_method": "bitsandbytes", "load_in_4bit": True}},
    ])
    def test_own_code_and_quantized_checkpoints_keep_the_default(self, tiny_checkpoint, entries):
        """jina-embeddings-v3 chooses its precision, and quantization needs a certain one."""
        assert precision_kwargs(str(tiny_checkpoint), None) == {"torch_dtype": torch.float32}
        _edit_json(tiny_checkpoint / "config.json", **entries)
        assert precision_kwargs(str(tiny_checkpoint), None) == {}

    @pytest.mark.parametrize("error_type", [RepositoryNotFoundError, GatedRepoError, RevisionNotFoundError])
    def test_missing_models_are_left_to_the_loader(self, monkeypatch, error_type):
        """Reading the config first must not replace the explanation of transformers."""
        def refuse(*args, **kwargs):
            response = requests.Response()
            response.status_code = 404
            raise error_type("raw error", response=response)

        monkeypatch.setattr(loading, "hf_hub_download", refuse)
        assert precision_kwargs("org/model", None) == {}

    @pytest.mark.parametrize("model_type", ["auto", "hf", "causal"])
    @pytest.mark.parametrize("name, revision, message", [
        ("nonexistent-org/nonexistent-model-xyz", None, "is not a valid model identifier"),
        (TINY_MODEL, "no-such-revision", "is not a valid git identifier"),
    ])
    def test_missing_models_are_explained(self, name, revision, message, model_type):
        with pytest.raises(OSError, match=message):
            get_model(name, model_type=model_type, revision=revision)


class TestAttention:
    """Verify the attention implementation where it changes scores."""

    def test_lisa_uses_eager_attention(self, lisa_checkpoint):
        """transformers 5 would pick sdpa, version 4 has only eager for T5."""
        model = get_model(str(lisa_checkpoint))

        assert model.model_type == "lisa"
        assert model.model.encoder.config._attn_implementation == "eager"


class TestDefaultRevision:
    """Verify the commit that is loaded if the main branch needs a newer transformers version."""

    GTE = "Alibaba-NLP/gte-base-en-v1.5"

    def test_older_commit_only_without_the_new_type(self, monkeypatch):
        monkeypatch.setattr(loading, "CONFIG_MAPPING", {"bert": None})
        assert resolve_default_revision(self.GTE, None) == loading.COMMITS_BEFORE_NEW_TYPE[self.GTE][1]
        monkeypatch.setattr(loading, "CONFIG_MAPPING", {"gte": None})
        assert resolve_default_revision(self.GTE, None) is None

    def test_requested_revision_and_other_models_are_kept(self, monkeypatch):
        monkeypatch.setattr(loading, "CONFIG_MAPPING", {})
        assert resolve_default_revision(self.GTE, "main") == "main"
        assert resolve_default_revision("roberta-base", None) is None

    def test_local_folder_with_the_same_name_is_kept(self, tmp_path, monkeypatch):
        """No commit belongs to a local checkpoint, and none may be reported."""
        monkeypatch.setattr(loading, "CONFIG_MAPPING", {})
        monkeypatch.chdir(tmp_path)
        Path(self.GTE).mkdir(parents=True)
        assert resolve_default_revision(self.GTE, None) is None

    def test_the_commit_reaches_the_loader_and_the_record(self, monkeypatch, capsys):
        """Detection and loading use the same commit."""
        seen = []
        monkeypatch.setattr(loading, "CONFIG_MAPPING", {})
        monkeypatch.setattr(core, "_detect_model_type", lambda _, __, revision: seen.append(revision) or "hf")
        monkeypatch.setattr(core, "_warn_if_pooling_differs", lambda *_: None)
        monkeypatch.setattr(HFModel, "__init__", lambda self, _, revision, **__: setattr(self, "revision", revision))

        model = get_model(self.GTE)

        assert seen == [model.revision] == [loading.COMMITS_BEFORE_NEW_TYPE[self.GTE][1]]
        assert model.revision in capsys.readouterr().out


class TestRemoteCodeOff:
    """Verify that no repository code runs with trust_remote_code=False."""

    @pytest.mark.parametrize("model_type", ["auto", "hf", "sentence_transformer"])
    def test_standard_model_is_unchanged(self, tiny_checkpoint, model_type):
        trusted = get_model(str(tiny_checkpoint), model_type=model_type)
        untrusted = get_model(str(tiny_checkpoint), model_type=model_type, trust_remote_code=False)

        np.testing.assert_array_equal(
            trusted.embed_multiple(EPISODES, batch_size=2),
            untrusted.embed_multiple(EPISODES, batch_size=2),
        )

    def test_hub_model_needing_code_is_refused(self):
        with pytest.raises(RemoteCodeError, match="--no-trust-remote-code"):
            get_model(UNAPPROVED_REMOTE_CODE_MODEL, trust_remote_code=False)

    @pytest.mark.parametrize("model_type", ["auto", "hf", "causal", "sentence_transformer"])
    def test_custom_model_with_builtin_type_is_refused(self, tiny_checkpoint, code_marker, model_type):
        """transformers would silently score the built-in BERT instead."""
        _edit_json(tiny_checkpoint / "config.json", auto_map={"AutoModel": "custom_code.CustomModel"})

        with pytest.raises(RemoteCodeError, match="custom_code.CustomModel"):
            get_model(str(tiny_checkpoint), model_type=model_type, trust_remote_code=False)
        assert not code_marker.exists()

    def test_custom_model_type_is_refused(self, tiny_checkpoint, code_marker):
        _edit_json(
            tiny_checkpoint / "config.json",
            model_type="my_bert",
            auto_map={"AutoConfig": "custom_code.CustomConfig"},
        )

        with pytest.raises(RemoteCodeError, match="my_bert"):
            get_model(str(tiny_checkpoint), trust_remote_code=False)
        assert not code_marker.exists()

    @pytest.mark.parametrize("auto_map", [
        {"AutoTokenizer": [None, "custom_code.CustomTokenizer"]},
        [None, "custom_code.CustomTokenizer"],
    ])
    def test_custom_tokenizer_is_refused(self, tiny_checkpoint, code_marker, auto_map):
        _edit_json(tiny_checkpoint / "tokenizer_config.json", auto_map=auto_map)

        with pytest.raises(RemoteCodeError, match="tokenizer"):
            get_model(str(tiny_checkpoint), trust_remote_code=False)
        assert not code_marker.exists()

    def test_unused_custom_head_is_accepted(self, tiny_checkpoint, code_marker):
        """STEB only loads AutoModel, so custom code for other classes is not needed."""
        _edit_json(tiny_checkpoint / "config.json", auto_map={"AutoModelForCausalLM": "custom_code.Head"})

        get_model(str(tiny_checkpoint), trust_remote_code=False)
        assert not code_marker.exists()

    def test_local_sentence_transformers_module_is_refused(self, tiny_checkpoint, code_marker):
        """sentence-transformers 4.x runs this code whatever its trust setting is."""
        modules = json.loads((tiny_checkpoint / "modules.json").read_text())
        modules[0]["type"] = "custom_code.CustomTransformer"
        (tiny_checkpoint / "modules.json").write_text(json.dumps(modules))

        with pytest.raises(RemoteCodeError, match="custom_code.CustomTransformer"):
            get_model(str(tiny_checkpoint), model_type="sentence_transformer", trust_remote_code=False)
        assert not code_marker.exists()

        get_model(str(tiny_checkpoint), model_type="sentence_transformer")
        assert code_marker.exists(), "the test should notice repository code that runs"

    @pytest.mark.parametrize("module, filename, config", [
        ("Dense", "config.json", {"activation_function": "custom_code.run"}),
        ("WordEmbeddings", "wordembedding_config.json", {"tokenizer_class": "custom_code.run"}),
        ("Asym", "config.json", {"types": {"query": "custom_code.run"}}),
        ("Router", "router_config.json", {"types": {"query": "custom_code.run"}}),
    ])
    def test_classes_named_in_module_configs_are_refused(self, tiny_checkpoint, module, filename, config):
        modules = json.loads((tiny_checkpoint / "modules.json").read_text())
        modules.append({"path": "2_Extra", "type": f"sentence_transformers.models.{module}"})
        (tiny_checkpoint / "modules.json").write_text(json.dumps(modules))
        (tiny_checkpoint / "2_Extra").mkdir()
        _edit_json(tiny_checkpoint / "2_Extra" / filename, **config)

        with pytest.raises(RemoteCodeError, match="custom_code.run"):
            SentenceTransformerModel(str(tiny_checkpoint), trust_remote_code=False)

    def test_adapter_on_custom_base_model_is_refused(self, tmp_path):
        _edit_json(tmp_path / "adapter_config.json", base_model_name_or_path=LUAR_MODEL)
        (tmp_path / "modules.json").write_text(json.dumps([
            {"path": "", "type": "sentence_transformers.models.Transformer"},
        ]))

        with pytest.raises(RemoteCodeError, match=LUAR_MODEL):
            get_model(str(tmp_path), trust_remote_code=False)

    def test_pickled_vectorizers_are_refused(self, tmp_path):
        path = tmp_path / "vectorizers.pkl"
        path.write_bytes(pickle.dumps({}))

        with pytest.raises(RemoteCodeError, match="pickle"):
            get_model(f"tfidfngrams:{path}", trust_remote_code=False)


class TestRunLog:
    """Verify that the run log records how the model was loaded."""

    @staticmethod
    def _run(model, output_folder: Path) -> dict:
        """
        Evaluates a model on a dummy dataset.

        Args:
            model: The model to evaluate.
            output_folder: Where to write the results.

        Returns:
            The content of the run log.
        """
        result = evaluate(
            model,
            ["dummy_clustering"],
            task_name="clustering",
            episode_sizes=[1],
            n_episodes_per_class=2,
            output_folder=str(output_folder),
        )
        assert not result["failures"]
        return json.loads(Path(result["log_path"]).read_text())

    def test_log_records_loading(self, tmp_path):
        model = get_model(
            TINY_MODEL,
            model_type="sentence_transformer",
            max_tokens=128,
            trust_remote_code=False,
            revision=TINY_REVISION,
        )
        log = self._run(model, tmp_path)

        assert log["model_loading"] == {
            "requested_model_type": "sentence_transformer",
            "model_type": "sentence_transformer",
            "loader": "SentenceTransformerModel",
            "pooling": "mean",
            "modules": ["Transformer", "Pooling"],
            "dtype": log["model_loading"]["dtype"],
            "max_length": 128,
            "truncate": False,
            "trust_remote_code": False,
            "remote_code_approved": False,
            "requested_revision": TINY_REVISION,
            "revision": TINY_REVISION,
        }
        assert log["model_loading"]["dtype"] in ("torch.float32", "torch.bfloat16")

        metrics = json.loads(next(tmp_path.rglob("metrics.json")).read_text())
        assert "model_loading" not in metrics

    def test_log_records_resolved_revision(self):
        """The commit is recorded even when no revision was requested."""
        info = get_model(TINY_MODEL).get_load_info()

        assert info["requested_revision"] is None
        assert len(info["revision"]) == 40
        assert (info["model_type"], info["pooling"], info["max_length"]) == ("hf", "mean", 512)

    def test_log_marks_reused_results(self, tmp_path, capsys):
        """Results are not computed again, so the log must not claim them."""
        model = get_model("random")
        first = self._run(model, tmp_path)
        assert [entry["reused"] for entry in first["successes"]] == [False]
        assert "NOTE" not in capsys.readouterr().out

        second = self._run(model, tmp_path)
        assert [entry["reused"] for entry in second["successes"]] == [True]
        assert len(list((tmp_path / "logs").iterdir())) == 2, "logs must not overwrite each other"
        assert "--force-rerun" in capsys.readouterr().out
        assert second["model_loading"]["trust_remote_code"] is None


class TestCommandLine:
    """Verify that the options reach get_model in every run mode."""

    @pytest.fixture
    def get_model_calls(self, monkeypatch) -> list:
        """Records the options passed to get_model, without evaluating."""
        calls = []
        monkeypatch.setattr(cli, "get_model", lambda name, **kwargs: calls.append({"name": name, **kwargs}))
        monkeypatch.setattr(cli, "evaluate", lambda *args, **kwargs: None)
        return calls

    @pytest.mark.parametrize("arguments", [
        ["my/model"],
        ["--preset", "sanity", "my/model"],
        ["clustering", "my/model", "--dataset", "dummy_clustering"],
        ["all", "my/model"],
    ])
    def test_options_are_passed(self, monkeypatch, get_model_calls, arguments):
        defaults = {
            "name": "my/model", "truncate": False, "max_tokens": None,
            "model_type": "auto", "trust_remote_code": True, "revision": None,
        }
        monkeypatch.setattr(sys, "argv", ["steb", *arguments])
        cli.main()

        options = ["--model-type", "sentence_transformer", "--no-trust-remote-code", "--revision", "abc"]
        monkeypatch.setattr(sys, "argv", ["steb", *arguments, *options])
        cli.main()

        assert get_model_calls == [
            defaults,
            {**defaults, "model_type": "sentence_transformer", "trust_remote_code": False, "revision": "abc"},
        ]

    def test_refused_model_exits_with_message(self, monkeypatch):
        monkeypatch.setattr(
            sys, "argv", ["steb", "--preset", "sanity", UNAPPROVED_REMOTE_CODE_MODEL, "--no-trust-remote-code"],
        )
        with pytest.raises(SystemExit, match="needs code from its own repository"):
            cli.main()


class TestApprovedRemoteCode:
    """Verify that approved models run their reviewed code, and only at the approved commit."""

    APPROVED = {"org/reviewed-model": {"revision": "a" * 40}}

    def test_trusted_loading_is_unchanged(self):
        assert apply_remote_code_approval("org/reviewed-model", True, None, self.APPROVED) == (True, None, False)

    def test_unlisted_model_stays_untrusted(self):
        assert apply_remote_code_approval("org/other-model", False, "main", self.APPROVED) == (False, "main", False)

    @pytest.mark.parametrize("revision", [None, "a" * 40])
    def test_approved_model_is_pinned_to_its_commit(self, revision):
        assert apply_remote_code_approval("org/reviewed-model", False, revision, self.APPROVED) == (True, "a" * 40, True)

    @pytest.mark.parametrize("revision", ["main", "a" * 7, "b" * 40])
    def test_other_revisions_of_an_approved_model_are_refused(self, revision):
        with pytest.raises(RemoteCodeError, match="approved only at revision"):
            apply_remote_code_approval("org/reviewed-model", False, revision, self.APPROVED)

    def test_local_checkpoints_are_never_approved(self, tiny_checkpoint):
        approved = {str(tiny_checkpoint): {"revision": "a" * 40}}
        assert apply_remote_code_approval(str(tiny_checkpoint), False, None, approved) == (False, None, False)

    def test_approval_file_pins_full_commits(self):
        approved = load_approved_remote_code()
        assert {"rrivera1849/LUAR-MUD", "rrivera1849/LUAR-CRUD"} <= set(approved)
        for entry in approved.values():
            assert len(entry["revision"]) == 40 and int(entry["revision"], 16) >= 0

    def test_approved_hub_model_loads_with_remote_code_off(self):
        default = get_model(LUAR_MODEL)
        approved = get_model(LUAR_MODEL, trust_remote_code=False)

        info = approved.get_load_info()
        assert info["remote_code_approved"] and info["trust_remote_code"]
        assert info["revision"] == load_approved_remote_code()[LUAR_MODEL]["revision"]
        assert not default.get_load_info()["remote_code_approved"]
        np.testing.assert_array_equal(
            default.embed_multiple(EPISODES, batch_size=2),
            approved.embed_multiple(EPISODES, batch_size=2),
        )
