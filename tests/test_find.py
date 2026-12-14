"""dvt.find. Its two models are fakes: a finder whose scores for each piece
of the caption are set by the test, and an outliner that fills each box. What
is tested is what surrounds them: the caption, the scores, the prompt each
box goes to, the boxes kept and the table."""

import io
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import polars as pl
import pytest
import torch
from PIL import Image

import dvt
from dvt import fetch
from dvt import grounding as finding


class Inputs(dict[str, object]):
    def to(self, device: object) -> "Inputs":
        return self


class Tokenizer:
    """One piece a word."""

    def __call__(self, text: str, add_special_tokens: bool) -> dict[str, list[int]]:
        assert not add_special_tokens
        return {"input_ids": [1] * len(text.split())}


def logit(p: float) -> float:
    return math.log(p / (1 - p))


# The caption "a dog. red car." is cut into: start, a, dog, ., red, car, ., end.
PIECES = 8

# Each candidate box (centre x, centre y, width, height, as fractions of the
# image) and the probability it gives each piece of the caption.
CANDIDATES = [
    ((0.25, 0.5, 0.5, 1.0), {2: 0.9, 3: 0.99}),  # a dog, and the full stop
    ((0.75, 0.5, 0.5, 1.0), {5: 0.8, 1: 0.4}),  # a red car
    ((0.5, 0.5, 1.0, 1.0), {0: 0.99, 7: 0.99}),  # only the marks: nothing
    ((0.25, 0.5, 0.5, 1.0), {2: 0.7}),  # the dog again, less sure
]


class FindProcessor:
    tokenizer = Tokenizer()

    def __call__(self, images: Image.Image, text: str, return_tensors: str) -> Inputs:
        assert text == "a dog. red car."
        return Inputs()


def finder() -> SimpleNamespace:
    logits = torch.full((1, len(CANDIDATES), 256), logit(0.01))
    for row, (_, said) in enumerate(CANDIDATES):
        for piece, p in said.items():
            logits[0, row, piece] = logit(p)
    boxes = torch.tensor([[box for box, _ in CANDIDATES]])
    return SimpleNamespace(logits=logits, pred_boxes=boxes)


class OutlineProcessor:
    def __call__(
        self, images: Image.Image, input_boxes: list[list[list[float]]], return_tensors: str
    ) -> Inputs:
        size = torch.tensor([[images.height, images.width]])
        return Inputs(boxes=input_boxes[0], original_sizes=size)

    def post_process_masks(
        self, masks: list[list[float]], original_sizes: torch.Tensor
    ) -> list[torch.Tensor]:
        height, width = int(original_sizes[0, 0]), int(original_sizes[0, 1])
        filled = torch.zeros((len(masks), 1, height, width), dtype=torch.bool)
        for i, (x0, y0, x1, y1) in enumerate(masks):
            filled[i, 0, round(y0) : round(y1), round(x0) : round(x1)] = True
        return [filled]


def outliner(boxes: list[list[float]], original_sizes: torch.Tensor, **_: object) -> object:
    return SimpleNamespace(pred_masks=SimpleNamespace(cpu=lambda: boxes))


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> None:
    def load(self: finding.Finder) -> None:
        self.find_processor = FindProcessor()
        self.finder = lambda: finder()
        self.outline_processor = OutlineProcessor()
        self.outliner = outliner

    monkeypatch.setattr(finding.Finder, "load", load)

    def none(names: object = None) -> list[str]:
        return []

    monkeypatch.setattr(fetch, "missing", none)


def test_wording() -> None:
    assert finding.wording("  A Red Car. ") == "a red car."


def test_caption(fake: None) -> None:
    caption, spans = finding.Finder().caption(["a dog", "Red car"])
    assert caption == "a dog. red car."
    assert spans == [(1, 3), (4, 6)]


def test_find(fake: None, tmp_path: Path) -> None:
    (tmp_path / "album").mkdir()
    assert cv2.imwrite(str(tmp_path / "album" / "a.png"), np.zeros((4, 8, 3), np.uint8))
    (tmp_path / "album" / "broken.jpg").write_bytes(b"not a picture")
    table = dvt.find(tmp_path / "album", ["a dog", "red car"])
    assert table.columns == [
        "path",
        "label",
        "score",
        "top_left_x",
        "top_left_y",
        "bottom_right_x",
        "bottom_right_y",
        "proportion",
        "mask",
    ]
    # the best word decides, the marks and the full stop count for nothing,
    # and the second box for the dog overlaps the first and goes
    assert table.select("path", "label").rows() == [("a.png", "a dog"), ("a.png", "red car")]
    assert table["score"].to_list() == pytest.approx([0.9, 0.8])
    assert table.row(0)[3:8] == pytest.approx((0.0, 0.0, 4.0, 4.0, 0.5))
    mask = np.asarray(Image.open(io.BytesIO(table["mask"][1])))
    assert mask.tolist() == [[0] * 4 + [255] * 4] * 4


def test_threshold(fake: None, tmp_path: Path) -> None:
    assert cv2.imwrite(str(tmp_path / "a.png"), np.zeros((4, 8, 3), np.uint8))
    table = dvt.find(tmp_path / "a.png", ["a dog", "red car"], threshold=0.85)
    assert table["label"].to_list() == ["a dog"]
    nothing = dvt.find(tmp_path / "a.png", ["a dog", "red car"], threshold=0.95)
    assert nothing.height == 0
    assert nothing.schema["mask"] == pl.Binary


def test_asked_wrongly(fake: None, tmp_path: Path) -> None:
    assert cv2.imwrite(str(tmp_path / "a.png"), np.zeros((4, 8, 3), np.uint8))
    (tmp_path / "film.mp4").write_bytes(b"")
    with pytest.raises(ValueError, match="no prompts"):
        dvt.find(tmp_path / "a.png", [" "])
    with pytest.raises(ValueError, match="not an image"):
        dvt.find(tmp_path / "film.mp4", ["a dog"])
    with pytest.raises(FileNotFoundError):
        dvt.find(tmp_path / "nothing.png", ["a dog"])
