"""The stages that say what is in a picture, each with a model from the
Hugging Face hub: dino2_imagenet names what it shows, dfine finds the
objects in it, florence2 writes a caption and a longer description of it,
depth estimates how far away each part of it is and eomt divides it into
the regions of what it shows.

depth and eomt give a picture for each frame, which the table holds as the
bytes of a PNG file: open one with PIL.Image.open(io.BytesIO(data)).

Over a video they read the frames the embedding stages read: one every two
seconds, and the middle frame of each shot that falls between them.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

# The settings every annotator runs under, before torch is imported.
# isort: off
from . import runtime as runtime

# isort: on
import cv2
import numpy as np
import polars as pl
import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoProcessor,
    DepthAnythingForDepthEstimation,
    DFineForObjectDetection,
    Dinov2ForImageClassification,
    EomtForUniversalSegmentation,
    Florence2ForConditionalGeneration,
)

from . import config, pins
from .annotators import stamp
from .frame_ops import Box
from .log import log_status
from .noise import quiet_partial_load
from .runtime import TORCH_DEVICE
from .sampling import FrameStage

if TYPE_CHECKING:
    from cv2.typing import MatLike

    from .source import Source

Row = tuple[Any, ...]


def png(picture: np.ndarray) -> bytes:
    """The bytes of a PNG file of a grey picture, 8 or 16 bits deep."""
    ok, data = cv2.imencode(".png", picture)
    if not ok:
        raise ValueError("the picture could not be written as a PNG file")
    return data.tobytes()


class HubStage(FrameStage):
    """Gathers the RGB frames a batch at a time, hands each batch to `run`,
    and writes the rows it gives back to the stage's table."""

    needs_rgb = True
    sample_hz = 0.5
    backfill_shots = True

    # The annotator's name, which is also its table's; the hub repository
    # of its model; and the columns of its table, the frame first.
    name: str
    MODEL: str
    SCHEMA: ClassVar[dict[str, pl.DataType | type[pl.DataType]]]

    BATCH: int = 8

    def __init__(self, od: Path, source: "Source | None" = None) -> None:
        super().__init__(od, source)
        self.path = od / f"{self.name}.parquet"
        self.crop: Box | None = None
        self.rows: list[Row] = []
        self.pending_fnums: list[int] = []
        self.pending: list[np.ndarray] = []

    def done(self) -> bool:
        return self.path.exists()

    # transformers' loaders and what they load are untyped, which Any says.
    def hub(self, loader: Any, **kwargs: object) -> Any:  # noqa: ANN401
        """The model's part that `loader` reads, at the pinned revision."""
        return loader.from_pretrained(
            self.MODEL, revision=pins.HUB[self.MODEL], cache_dir=config.models(), **kwargs
        )

    def network(self, loader: Any) -> Any:  # noqa: ANN401
        """The model itself, in eval mode on TORCH_DEVICE. It is loaded at
        full precision whatever precision its weights were saved in, which
        for Florence-2 is half."""
        return self.hub(loader, dtype=torch.float32).eval().to(TORCH_DEVICE)

    def start(self, width: int, height: int) -> None:
        self.crop = None
        if self.wants_crop and not self.still:
            self.crop = self.resolve_crop(width, height, self.name)
        with quiet_partial_load():
            self.load_model()
        log_status(self.od, self.name, f"{self.label} on {TORCH_DEVICE}, batch={self.BATCH}")

    def load_model(self) -> None:
        raise NotImplementedError

    def run(self, fnums: Sequence[int], images: Sequence[np.ndarray]) -> list[Row]:
        raise NotImplementedError

    def handle(self, fnum: int, bgr: "MatLike", rgb: "MatLike | None") -> None:
        if rgb is None:
            raise ValueError(f"the {self.name} stage is handed the RGB frame, as needs_rgb asks")
        if self.crop is not None:
            t, b, left, r = self.crop
            rgb = rgb[t:b, left:r]
        self.pending_fnums.append(fnum)
        self.pending.append(np.ascontiguousarray(rgb))
        if len(self.pending) >= self.BATCH:
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        fnums, images = self.pending_fnums, self.pending
        self.pending_fnums, self.pending = [], []
        with torch.no_grad():
            self.rows.extend(self.run(fnums, images))

    def finish(self) -> None:
        self.flush()
        df = pl.DataFrame(self.rows, schema=self.SCHEMA, orient="row")
        stamp(df, self.name).write_parquet(self.path)


class ImageNetStage(HubStage):
    """The five ImageNet categories DINOv2, with a linear classifier on top,
    finds most likely, with the probability of each."""

    label = "DINOv2 ImageNet"
    name = "dino2_imagenet"
    MODEL = "facebook/dinov2-large-imagenet1k-1-layer"
    wants_crop = True

    TOP = 5

    SCHEMA: ClassVar[dict[str, pl.DataType | type[pl.DataType]]] = {
        "frame": pl.Int64,
        "rank": pl.Int32,
        "label": pl.String,
        "score": pl.Float32,
    }

    def load_model(self) -> None:
        self.processor = self.hub(AutoImageProcessor, use_fast=True)
        self.model = self.network(Dinov2ForImageClassification)

    def run(self, fnums: Sequence[int], images: Sequence[np.ndarray]) -> list[Row]:
        inputs = self.processor(images=list(images), return_tensors="pt").to(TORCH_DEVICE)
        probabilities = self.model(**inputs).logits.softmax(dim=1)
        scores, ids = probabilities.topk(self.TOP, dim=1)
        names = self.model.config.id2label
        return [
            (fnum, rank + 1, names[int(i)], float(s))
            for fnum, row_scores, row_ids in zip(fnums, scores.tolist(), ids.tolist(), strict=True)
            for rank, (s, i) in enumerate(zip(row_scores, row_ids, strict=True))
        ]


class DFineStage(HubStage):
    """Every object D-FINE finds with a score of at least 0.05, with its
    COCO category and its box, in pixels of the whole frame."""

    label = "D-FINE"
    name = "dfine"
    MODEL = "ustc-community/dfine-xlarge-coco"

    THRESHOLD = 0.05

    # The weights name six of the COCO categories as Pascal VOC does; the
    # table gives them their COCO names.
    COCO_NAMES: ClassVar[dict[str, str]] = {
        "aeroplane": "airplane",
        "motorbike": "motorcycle",
        "sofa": "couch",
        "pottedplant": "potted plant",
        "diningtable": "dining table",
        "tvmonitor": "tv",
    }

    SCHEMA: ClassVar[dict[str, pl.DataType | type[pl.DataType]]] = {
        "frame": pl.Int64,
        "score": pl.Float32,
        "label": pl.String,
        "top_left_x": pl.Float32,
        "top_left_y": pl.Float32,
        "bottom_right_x": pl.Float32,
        "bottom_right_y": pl.Float32,
    }

    def load_model(self) -> None:
        self.processor = self.hub(AutoImageProcessor, use_fast=True)
        self.model = self.network(DFineForObjectDetection)

    def run(self, fnums: Sequence[int], images: Sequence[np.ndarray]) -> list[Row]:
        inputs = self.processor(images=list(images), return_tensors="pt").to(TORCH_DEVICE)
        outputs = self.model(**inputs)
        found = self.processor.post_process_object_detection(
            outputs,
            target_sizes=[image.shape[:2] for image in images],
            threshold=self.THRESHOLD,
        )
        names = {i: self.COCO_NAMES.get(n, n) for i, n in self.model.config.id2label.items()}
        rows: list[Row] = []
        for fnum, result in zip(fnums, found, strict=True):
            for score, label, box in zip(
                result["scores"].tolist(),
                result["labels"].tolist(),
                result["boxes"].tolist(),
                strict=True,
            ):
                rows.append((fnum, score, names[int(label)], *box))
        return rows


class FlorenceStage(HubStage):
    """A one-sentence caption and a longer description from Florence-2."""

    label = "Florence-2"
    name = "florence2"
    MODEL = "florence-community/Florence-2-large-ft"
    wants_crop = True

    BATCH: int = 4
    MAX_TOKENS = 256
    BEAMS = 3

    # The column each is written to, and the task Florence-2 is asked.
    TASKS: ClassVar[dict[str, str]] = {
        "caption": "<CAPTION>",
        "description": "<MORE_DETAILED_CAPTION>",
    }

    SCHEMA: ClassVar[dict[str, pl.DataType | type[pl.DataType]]] = {
        "frame": pl.Int64,
        "caption": pl.String,
        "description": pl.String,
    }

    def load_model(self) -> None:
        self.processor = self.hub(AutoProcessor, use_fast=True)
        self.model = self.network(Florence2ForConditionalGeneration)

    def run(self, fnums: Sequence[int], images: Sequence[np.ndarray]) -> list[Row]:
        pictures = [Image.fromarray(image) for image in images]
        written: list[list[str]] = []
        for task in self.TASKS.values():
            inputs = self.processor(
                text=[task] * len(pictures), images=pictures, return_tensors="pt"
            ).to(TORCH_DEVICE)
            ids = self.model.generate(
                **inputs, max_new_tokens=self.MAX_TOKENS, num_beams=self.BEAMS, do_sample=False
            )
            texts = self.processor.batch_decode(ids, skip_special_tokens=False)
            written.append(
                [
                    str(
                        self.processor.post_process_generation(
                            text, task=task, image_size=picture.size
                        )[task]
                    ).strip()
                    for text, picture in zip(texts, pictures, strict=True)
                ]
            )
        return list(zip(fnums, *written, strict=True))


class DepthStage(HubStage):
    """How near each pixel is, from Depth Anything V2. The model gives a
    number for each pixel that is larger the nearer it is, on a scale of
    its own for each picture. The table keeps the smallest and the largest
    of them, and the map with each number put between them on a scale
    from 0, the farthest, to 65,535, the nearest: a 16-bit PNG file,
    white where it is nearest, the size of the image, or for a video of
    the picture inside any black bars around it."""

    label = "Depth Anything V2"
    name = "depth"
    MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
    wants_crop = True

    SCHEMA: ClassVar[dict[str, pl.DataType | type[pl.DataType]]] = {
        "frame": pl.Int64,
        "farthest": pl.Float32,
        "nearest": pl.Float32,
        "depth": pl.Binary,
    }

    def load_model(self) -> None:
        self.processor = self.hub(AutoImageProcessor, use_fast=True)
        self.model = self.network(DepthAnythingForDepthEstimation)

    def run(self, fnums: Sequence[int], images: Sequence[np.ndarray]) -> list[Row]:
        inputs = self.processor(images=list(images), return_tensors="pt").to(TORCH_DEVICE)
        outputs = self.model(**inputs)
        maps = self.processor.post_process_depth_estimation(
            outputs, target_sizes=[image.shape[:2] for image in images]
        )
        rows: list[Row] = []
        for fnum, result in zip(fnums, maps, strict=True):
            depth: np.ndarray = result["predicted_depth"].float().cpu().numpy()
            low, high = float(depth.min()), float(depth.max())
            scaled = (depth - low) / (high - low) if high > low else np.zeros_like(depth)
            rows.append((fnum, low, high, png(np.round(scaled * 65535).astype(np.uint16))))
        return rows


class EomtStage(HubStage):
    """The regions of each picture, from EoMT trained on ADE20K: a row a
    kind of thing found, of 150 kinds such as wall, sky, person or tree,
    with the share of the picture it covers and its mask, an 8-bit PNG
    file that is white where the thing is and black elsewhere, the size of
    the image, or for a video of the picture inside any black bars around
    it. The largest comes first."""

    label = "EoMT"
    name = "eomt"
    MODEL = "tue-mps/ade20k_semantic_eomt_large_512"
    wants_crop = True

    BATCH: int = 4

    SCHEMA: ClassVar[dict[str, pl.DataType | type[pl.DataType]]] = {
        "frame": pl.Int64,
        "label": pl.String,
        "proportion": pl.Float32,
        "mask": pl.Binary,
    }

    def load_model(self) -> None:
        self.processor = self.hub(AutoImageProcessor, use_fast=True)
        self.model = self.network(EomtForUniversalSegmentation)

    def run(self, fnums: Sequence[int], images: Sequence[np.ndarray]) -> list[Row]:
        inputs = self.processor(images=list(images), return_tensors="pt").to(TORCH_DEVICE)
        outputs = self.model(**inputs)
        found = self.processor.post_process_semantic_segmentation(
            outputs, target_sizes=[image.shape[:2] for image in images]
        )
        names = self.model.config.id2label
        rows: list[Row] = []
        for fnum, kinds in zip(fnums, found, strict=True):
            kinds = np.asarray(kinds.cpu() if isinstance(kinds, torch.Tensor) else kinds)
            ids, counts = np.unique(kinds, return_counts=True)
            for i in np.argsort(-counts, kind="stable"):
                mask = np.where(kinds == ids[i], 255, 0).astype(np.uint8)
                rows.append((fnum, names[int(ids[i])], counts[i] / kinds.size, png(mask)))
        return rows
