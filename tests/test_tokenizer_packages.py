"""
Checks that the packages needed to load SentencePiece tokenizers are installed.

Some models, such as microsoft/deberta-v3-base, publish only a SentencePiece
file. Transformers converts it when loading, which needs packages that
Transformers itself does not install.
"""
import json
from pathlib import Path

from transformers import AutoTokenizer


def _write_sentencepiece_repo(folder: Path) -> None:
    """
    Writes a tiny model repository with the same tokenizer files as DeBERTa-v3.

    Args:
        folder: The directory to write to.
    """
    # Imported here so that a missing package fails the test, not its collection.
    import sentencepiece

    corpus = folder / "corpus.txt"
    corpus.write_text("the quick brown fox jumps over the lazy dog\n" * 20)
    sentencepiece.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(folder / "spm"),
        vocab_size=40,
        hard_vocab_limit=False,
        pad_id=0,
        bos_id=1,
        eos_id=2,
        unk_id=3,
        pad_piece="[PAD]",
        bos_piece="[CLS]",
        eos_piece="[SEP]",
        unk_piece="[UNK]",
        minloglevel=2,
    )
    (folder / "config.json").write_text(json.dumps({"model_type": "deberta-v2"}))
    (folder / "tokenizer_config.json").write_text(json.dumps({"vocab_type": "spm"}))


def test_sentencepiece_tokenizer_loads(tmp_path):
    """A repository without tokenizer.json loads as a fast tokenizer that keeps the text."""
    _write_sentencepiece_repo(tmp_path)

    tokenizer = AutoTokenizer.from_pretrained(tmp_path)

    assert tokenizer.is_fast
    token_ids = tokenizer("the lazy fox")["input_ids"]
    assert tokenizer.unk_token_id not in token_ids
    assert tokenizer.decode(token_ids, skip_special_tokens=True) == "the lazy fox"
