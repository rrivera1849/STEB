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
