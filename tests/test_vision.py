"""The stages that classify, detect, caption, map depth and segment. Their models are fakes
that answer from the first pixel of each image, so what is tested is what
surrounds a model: the batches, the rows, the tables and the loading."""

import io
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import numpy.typing as npt
import polars as pl
import pytest
import torch
from PIL import Image

import dvt
from dvt import fetch, images, pins, vision

Picture = npt.NDArray[np.uint8]

LABELS = {i: f"label {i}" for i in range(8)}


class Inputs(dict[str, object]):
    def to(self, device: object) -> "Inputs":
        return self


def firsts(pictures: list[Picture]) -> torch.Tensor:
    """The red of each image's first pixel."""
    return torch.tensor([float(picture[0, 0, 0]) for picture in pictures])


class Processor:
    def __call__(self, images: list[Picture], return_tensors: str) -> Inputs:
        return Inputs(pixel_values=firsts(images))

    def post_process_object_detection(
        self, outputs: SimpleNamespace, target_sizes: list[tuple[int, int]], threshold: float
    ) -> list[dict[str, torch.Tensor]]:
        # as many objects as the first pixel says, the first named as Pascal
        # VOC names it, each box the size of the image
        found: list[dict[str, torch.Tensor]] = []
        for n, (height, width) in zip(outputs.counts.tolist(), target_sizes, strict=True):
            k = int(n)
            found.append(
                {
                    "scores": torch.full((k,), 0.5),
                    "labels": torch.tensor([0, *range(1, k)][:k]),
                    "boxes": torch.tensor([[0.0, 0.0, float(width), float(height)]] * k),
                }
            )
        return found


class Classifier:
    config = SimpleNamespace(id2label=LABELS)

    def __call__(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        # the most likely label is the first pixel's red
        logits = torch.zeros((len(pixel_values), len(LABELS)))
        for row in range(len(pixel_values)):
            logits[row, int(pixel_values[row].item())] = 10.0
        return SimpleNamespace(logits=logits)


class Detector:
    config = SimpleNamespace(id2label={0: "pottedplant", **{i: f"thing {i}" for i in range(1, 8)}})

    def __call__(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(counts=pixel_values)


class Writer:
    """Florence-2's processor and model in one: the text written names the
    task and the first pixel's red."""

    def __call__(self, text: list[str], images: list[Image.Image], return_tensors: str) -> Inputs:
        reds = [int(np.asarray(image)[0, 0, 0]) for image in images]
        return Inputs(tasks=text, reds=reds)

    def generate(self, tasks: list[str], reds: list[int], **asked: object) -> list[str]:
        assert asked["num_beams"] == vision.FlorenceStage.BEAMS
        return [f"{task}red {red}</s>" for task, red in zip(tasks, reds, strict=True)]

    def batch_decode(self, ids: list[str], skip_special_tokens: bool) -> list[str]:
        return ids

    def post_process_generation(
        self, text: str, task: str, image_size: tuple[int, int]
    ) -> dict[str, str]:
        return {task: f" {text.removesuffix('</s>')} at {image_size} "}


def frame(red: int, width: int = 6, height: int = 4) -> Picture:
    image = np.zeros((height, width, 3), np.uint8)
    image[0, 0, 0] = red
    return image


def handled(stage: vision.HubStage, reds: list[int]) -> pl.DataFrame:
    stage.still = True
    for fnum, red in enumerate(reds):
        image = frame(red)
        stage.handle(fnum, image[..., ::-1], image)
    stage.finish()
    return pl.read_parquet(stage.path)


def test_classify(tmp_path: Path) -> None:
    stage = vision.ImageNetStage(tmp_path)
    stage.processor, stage.model = Processor(), Classifier()
    stage.BATCH = 2
    table = handled(stage, [3, 1, 6])
    assert table.columns == ["frame", "rank", "label", "score", "version"]
    assert table.height == 3 * vision.ImageNetStage.TOP
    best = table.filter(pl.col("rank") == 1)
    assert best["label"].to_list() == ["label 3", "label 1", "label 6"]
    assert best["score"].to_list() == pytest.approx([1 / (1 + 7 * np.exp(-10))] * 3)
    assert table.filter(pl.col("frame") == 0)["rank"].to_list() == [1, 2, 3, 4, 5]


def test_detect(tmp_path: Path) -> None:
    stage = vision.DFineStage(tmp_path)
    stage.processor, stage.model = Processor(), Detector()
    table = handled(stage, [2, 0, 1])
    assert table["frame"].to_list() == [0, 0, 2]
    # a Pascal VOC name becomes the COCO one
    assert table["label"].to_list() == ["potted plant", "thing 1", "potted plant"]
    assert table.row(0)[3:7] == (0.0, 0.0, 6.0, 4.0)


def test_detect_nothing(tmp_path: Path) -> None:
    stage = vision.DFineStage(tmp_path)
    stage.processor, stage.model = Processor(), Detector()
    table = handled(stage, [0, 0])
    assert table.height == 0
    assert table.schema["top_left_x"] == pl.Float32


def test_caption(tmp_path: Path) -> None:
    stage = vision.FlorenceStage(tmp_path)
    writer = Writer()
    stage.processor, stage.model = writer, writer
    table = handled(stage, [5, 7, 9, 2, 4])
    assert table.columns == ["frame", "caption", "description", "version"]
    assert table.row(1)[:3] == (
        1,
        "<CAPTION>red 7 at (6, 4)",
        "<MORE_DETAILED_CAPTION>red 7 at (6, 4)",
    )
    assert table["frame"].to_list() == [0, 1, 2, 3, 4]


def test_load(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    asked: list[tuple[str, dict[str, object]]] = []

    class Loader:
        @classmethod
        def from_pretrained(cls, name: str, **kwargs: object) -> "Loader":
            asked.append((name, kwargs))
            return cls()

        def eval(self) -> "Loader":
            return self

        def to(self, device: object) -> "Loader":
            return self

    monkeypatch.setattr(vision, "AutoImageProcessor", Loader)
    monkeypatch.setattr(vision, "DFineForObjectDetection", Loader)
    stage = vision.DFineStage(tmp_path)
    stage.still = True
    stage.start(6, 4)
    (processor, as_processor), (model, as_model) = asked
    assert processor == model == vision.DFineStage.MODEL
    assert as_processor["revision"] == as_model["revision"] == pins.HUB[stage.MODEL]
    # the weights are read at full precision, whatever they were saved at
    assert as_model["dtype"] == torch.float32
    assert "dtype" not in as_processor


def test_images(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fake(stage: vision.ImageNetStage) -> None:
        stage.processor, stage.model = Processor(), Classifier()

    monkeypatch.setattr(vision.ImageNetStage, "load_model", fake)

    def none(names: object = None) -> list[str]:
        return []

    monkeypatch.setattr(fetch, "missing", none)
    (tmp_path / "album").mkdir()
    for name, red in (("a.png", 2), ("b.png", 5)):
        # cv2 writes blue, green, red
        assert cv2.imwrite(str(tmp_path / "album" / name), frame(red)[..., ::-1])
    tables = dvt.annotate(tmp_path / "album", annotators=["dino2_imagenet"])
    best = tables["dino2_imagenet"].filter(pl.col("rank") == 1)
    assert best.select("path", "label").rows() == [("a.png", "label 2"), ("b.png", "label 5")]


def test_registered() -> None:
    for name in ("dino2_imagenet", "dfine", "florence2", "depth", "eomt"):
        assert name in images.NAMES
        assert name in fetch.MODELS


class Mapper:
    """Depth Anything's and EoMT's processor and model in one. The depth
    of a pixel is its column, times the first pixel's red; the regions are
    the left half, the top of the right half and the rest."""

    config = SimpleNamespace(id2label={0: "wall", 1: "sky", 2: "tree"})

    def __call__(self, images: list[Picture], return_tensors: str = "pt") -> Inputs:
        return Inputs(pixel_values=firsts(images))

    def post_process_depth_estimation(
        self, outputs: torch.Tensor, target_sizes: list[tuple[int, int]]
    ) -> list[dict[str, torch.Tensor]]:
        maps: list[dict[str, torch.Tensor]] = []
        for red, (height, width) in zip(map(float, outputs), target_sizes, strict=True):
            columns = torch.arange(width, dtype=torch.float32).expand(height, width)
            maps.append({"predicted_depth": columns * red})
        return maps

    def post_process_semantic_segmentation(
        self, outputs: torch.Tensor, target_sizes: list[tuple[int, int]]
    ) -> list[torch.Tensor]:
        found: list[torch.Tensor] = []
        for height, width in target_sizes:
            kinds = torch.full((height, width), 2)
            kinds[:, : width // 2] = 0
            kinds[:1, width // 2 :] = 1
            found.append(kinds)
        return found


def unpng(data: bytes) -> npt.NDArray[np.uint16]:
    return np.asarray(Image.open(io.BytesIO(data)))


def test_depth(tmp_path: Path) -> None:
    stage = vision.DepthStage(tmp_path)
    mapper = Mapper()
    stage.processor, stage.model = mapper, Segmenter(mapper.config)
    table = handled(stage, [2, 0])
    assert table.columns == ["frame", "farthest", "nearest", "depth", "version"]
    assert table.row(0)[:3] == (0, 0.0, 10.0)
    depth = unpng(table["depth"][0])
    assert depth.dtype == np.uint16
    assert depth.shape == (4, 6)
    assert depth[0].tolist() == [0, 13107, 26214, 39321, 52428, 65535]
    # a map that is the same everywhere is all 0, not divided by nothing
    assert unpng(table["depth"][1]).max() == 0


def test_segment(tmp_path: Path) -> None:
    stage = vision.EomtStage(tmp_path)
    mapper = Mapper()
    stage.processor, stage.model = mapper, Segmenter(mapper.config)
    table = handled(stage, [1])
    assert table.select("label", "proportion").rows() == [
        ("wall", 0.5),
        ("tree", pytest.approx(9 / 24)),
        ("sky", pytest.approx(3 / 24)),
    ]
    sky = unpng(table["mask"][2])
    assert sky.dtype == np.uint8
    assert sky.tolist() == [[0, 0, 0, 255, 255, 255], *[[0] * 6] * 3]


class Segmenter:
    def __init__(self, config: SimpleNamespace) -> None:
        self.config = config

    def __call__(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return pixel_values
