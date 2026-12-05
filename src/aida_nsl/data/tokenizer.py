"""Devanagari SentencePiece BPE tokenizer wrapper for Track 1."""

from __future__ import annotations

import tempfile
import unicodedata
from pathlib import Path

import sentencepiece as spm


_DEVANAGARI_BASE_CHARS = (
    "अ आ इ ई उ ऊ ऋ ए ऐ ओ औ क ख ग घ ङ च छ ज झ ञ ट ठ ड ढ ण "
    "त थ द ध न प फ ब भ म य र ल व श ष स ह क्ष त्र ज्ञ "
    "ा ि ी ु ू ृ े ै ो ौ ं ँ ः ् ० १ २ ३ ४ ५ ६ ७ ८ ९"
)


class DevanagariBPETokenizer:
    """BPE tokenizer for Nepali Devanagari text with pad=0, bos=1, eos=2, unk=3."""

    PAD_ID = 0
    BOS_ID = 1
    EOS_ID = 2
    UNK_ID = 3

    def __init__(self, model_path: str | Path) -> None:
        self.model_path = str(model_path)
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(self.model_path)

    @property
    def vocab_size(self) -> int:
        return int(self.sp.get_piece_size())

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        norm = unicodedata.normalize("NFC", text).strip()
        ids = list(self.sp.encode(norm, out_type=int))
        if add_bos:
            ids = [self.BOS_ID] + ids
        if add_eos:
            ids = ids + [self.EOS_ID]
        return ids

    def decode(self, ids: list[int]) -> str:
        # Stop strictly at the first EOS token so trailing tokens are never concatenated
        trimmed: list[int] = []
        for raw_i in ids:
            val = int(raw_i)
            if val == self.EOS_ID:
                break
            if val not in (self.PAD_ID, self.BOS_ID):
                trimmed.append(val)
        if not trimmed:
            return ""
        text = self.sp.decode(trimmed)
        return unicodedata.normalize("NFC", " ".join(text.split())).strip()

    @classmethod
    def train(
        cls,
        phrases: list[str],
        save_prefix: str | Path,
        vocab_size: int = 192,
    ) -> "DevanagariBPETokenizer":
        save_prefix = Path(save_prefix)
        save_prefix.parent.mkdir(parents=True, exist_ok=True)
        corpus_lines = [unicodedata.normalize("NFC", str(p)).strip() for p in phrases if str(p).strip()]
        corpus_lines.append(_DEVANAGARI_BASE_CHARS)

        unique_chars = len(set("".join(corpus_lines)))
        effective_vocab = max(unique_chars + 16, min(vocab_size, max(96, len(corpus_lines) * 4)))

        with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as tf:
            for line in corpus_lines:
                tf.write(line + "\n")
            corpus_path = tf.name

        try:
            spm.SentencePieceTrainer.train(
                input=corpus_path,
                model_prefix=str(save_prefix),
                vocab_size=effective_vocab,
                model_type="bpe",
                character_coverage=1.0,
                pad_id=cls.PAD_ID,
                bos_id=cls.BOS_ID,
                eos_id=cls.EOS_ID,
                unk_id=cls.UNK_ID,
                hard_vocab_limit=False,
                minloglevel=2,
            )
        finally:
            Path(corpus_path).unlink(missing_ok=True)

        return cls(f"{save_prefix}.model")
