"""dvt.embed_text: texts embedded with the model of siglip2_base. The model
here is a fake that gives each text a vector from its length, so what is
tested is what surrounds the model."""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

import dvt
from dvt import embeddings, fetch

SCALE, BIAS = math.log(100.0), -10.0


class Tokenizer:
    seen: list[str]
    asked: dict[str, object]

    def __call__(self, texts: list[str], **asked: object) -> dict[str, torch.Tensor]:
        Tokenizer.seen = texts
        Tokenizer.asked = asked
        return {"input_ids": torch.tensor([[len(t), 1.0] for t in texts])}

    @classmethod
    def from_pretrained(cls, name: str, **_: object) -> "Tokenizer":
        assert name == embeddings.SiglipBaseStage.MODEL
        return cls()


class Model:
    logit_scale = torch.tensor([SCALE])
    logit_bias = torch.tensor([BIAS])

    def eval(self) -> "Model":
        return self

    def to(self, device: object) -> "Model":
        return self

    def get_text_features(self, input_ids: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(pooler_output=input_ids.float() * 3)

    @classmethod
    def from_pretrained(cls, name: str, **_: object) -> "Model":
        assert name == embeddings.SiglipBaseStage.MODEL
        return cls()


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embeddings, "GemmaTokenizer", Tokenizer)
    monkeypatch.setattr(embeddings, "SiglipModel", Model)

    def none(names: object = None) -> list[str]:
        return []

    monkeypatch.setattr(fetch, "missing", none)


def test_embed_text(fake: None) -> None:
    texts = dvt.embed_text(["A Dog", "a cat on a mat"])
    assert texts.columns == ["text", "embedding", "scale", "bias"]
    assert texts["text"].to_list() == ["A Dog", "a cat on a mat"]
    assert texts.schema["embedding"] == pl.Array(pl.Float32, 2)

    # lower case, padded to the length the model was trained on
    assert Tokenizer.seen == ["a dog", "a cat on a mat"]
    assert Tokenizer.asked["padding"] == "max_length"
    assert Tokenizer.asked["max_length"] == embeddings.TEXT_LENGTH

    # each embedding has a length of 1, as an image's does
    vectors = texts["embedding"].to_numpy()
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)
    assert np.allclose(vectors[0], np.array([5, 1]) / math.hypot(5, 1))

    # the scale is kept as a logarithm in the model and given as itself
    assert texts["scale"].to_list() == pytest.approx([100.0, 100.0])
    assert texts["bias"].to_list() == pytest.approx([BIAS, BIAS])


def test_one_text(fake: None) -> None:
    assert dvt.embed_text("a dog")["text"].to_list() == ["a dog"]


def test_no_text_or_no_model(fake: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no texts"):
        dvt.embed_text([])

    def all_missing(names: object = None) -> list[str]:
        return ["siglip2_base"]

    monkeypatch.setattr(fetch, "missing", all_missing)
    with pytest.raises(RuntimeError, match="dvt models fetch --annotators siglip2_base"):
        dvt.embed_text(["a dog"], models=tmp_path)
