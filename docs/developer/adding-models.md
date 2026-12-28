# Adding Models

STEB supports six model types out of the box:

- **Encoder models** (`HFModel`): Bidirectional transformers (BERT, RoBERTa, etc.) using mean pooling.
- **Causal models** (`CausalModel`): Auto-regressive LMs (GPT-2, Llama, Mistral, etc.) using last-token pooling.
- **Sentence-transformers models** (`SentenceTransformerModel`): Checkpoints in the sentence-transformers-only format (a `modules.json` without a top-level `config.json`, e.g. PEFT adapter repos) that `AutoModel` cannot load directly.
- **LUAR models** (`LUARModel`): Dedicated support for LUAR-CRUD and LUAR-MUD.
- **LISA models** (`LISAModel`): Dedicated support for LISA-family checkpoints.
- **Random baseline** (`RandomModel`): Returns random vectors per episode; useful as a chance-level baseline. Invoke with `steb random`.

Model type is auto-detected from the HuggingFace config. Encoder vs. causal vs. sentence-transformers routing happens automatically in `get_model()`, and can be overridden with `--model-type` (see [Model Loading](../usage/cli.md#model-loading)).

## Adding a New Model

1. Create a new file in `steb/models/` (e.g., `steb/models/my_model.py`).
2. Inherit from `STEBModel` and implement `embed_multiple`:

    ```python
    from typing import List, Optional

    import numpy as np

    from .base import STEBModel
    from .loading import refuse_remote_code


    class MyModel(STEBModel):
        """My custom embedding model."""

        supported_models = ["my-org/my-model"]

        def __init__(
            self,
            model_name_or_path: str,
            truncate: bool = False,
            max_tokens: Optional[int] = None,
            trust_remote_code: bool = True,
            revision: Optional[str] = None,
        ):
            self.model_name_or_path = model_name_or_path
            # Recorded in the run log
            self.trust_remote_code = trust_remote_code
            self.revision = revision
            # Raises if the repository needs code that is not trusted
            refuse_remote_code(model_name_or_path, trust_remote_code, revision)
            # Load your model here

        def embed_multiple(
            self,
            episodes: List[List[str]],
            batch_size: int,
            show_progress: bool = False,
        ) -> np.ndarray:
            """Embeds a list of episodes."""
            # Your embedding logic here
            pass
    ```

3. Register in `steb/models/__init__.py` by adding to `MODEL_REGISTRY`:

    ```python
    from .my_model import MyModel

    MODEL_REGISTRY = {
        "hf": HFModel,
        "causal": CausalModel,
        "lisa": LISAModel,
        "luar": LUARModel,
        "random": RandomModel,
        "my_model": MyModel,
    }
    ```

## Approving a Model That Needs Its Own Code

With `--no-trust-remote-code`, models that run code from their repository are refused, unless the STEB maintainers reviewed that code.
Reviewed models are listed in `steb/models/approved_remote_code.json`, and run their own code at the reviewed commit only.
Requesting any other `--revision` of an approved model is refused, so a later change to the repository cannot run unreviewed code.
Local checkpoints are never approved.

To approve a model:

1. Pick the commit to approve, e.g. `python -c "from huggingface_hub import HfApi; print(HfApi().model_info('org/model').sha)"`.
2. Read every code file the model runs at that commit: the files named by `auto_map` in `config.json` and `tokenizer_config.json`, the custom sentence-transformers modules, and whatever those import from other repositories.
3. Add an entry with the full 40-character commit, the files you reviewed and the date:

    ```json
    "org/model": {
      "revision": "<full commit hash>",
      "reviewed_files": ["model.py"],
      "approved_on": "YYYY-MM-DD"
    }
    ```

4. Check that `steb <task> org/model --no-trust-remote-code` runs, and that the run log in `{output_folder}/logs/` shows `"remote_code_approved": true`.

When the repository changes, review the new commit before updating `revision`.
