"""dvt.find: what each of a few written prompts describes in images.

Two models work one after the other. Grounding DINO draws a box around
everything in an image that matches one of the prompts, and labels it with
the prompt it matches best. SAM 2.1 then fills in
the outline of the thing inside each box. Unlike an annotator, what it
finds depends on the prompts it is given, so it is not one of the tables
dvt.annotate makes.
"""

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# The settings every annotator runs under, before torch is imported.
# isort: off
from . import runtime as runtime

# isort: on
import cv2
import numpy as np
import polars as pl
import torch
from PIL import Image
from torchvision.ops import batched_nms
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    Sam2Model,
    Sam2Processor,
)

from . import config, images, pins
from .noise import quiet_partial_load
from .runtime import TORCH_DEVICE
from .vision import png

FINDER = "IDEA-Research/grounding-dino-base"
OUTLINER = "facebook/sam2.1-hiera-large"

# The lowest score a box may have, as in the Explorer.
THRESHOLD = 0.3

# Of two boxes for one prompt that overlap by more than this (the area they
# share over the area they cover between them), only the better is kept.
OVERLAP = 0.5

SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "path": pl.String,
    "label": pl.String,
    "score": pl.Float32,
    "top_left_x": pl.Float32,
    "top_left_y": pl.Float32,
    "bottom_right_x": pl.Float32,
    "bottom_right_y": pl.Float32,
    "proportion": pl.Float32,
    "mask": pl.Binary,
}


# transformers' loaders and what they load are untyped, which Any says.
def hub(loader: Any, repo: str, **kwargs: object) -> Any:  # noqa: ANN401
    return loader.from_pretrained(
        repo, revision=pins.HUB[repo], cache_dir=config.models(), **kwargs
    )


def wording(prompt: str) -> str:
    """A prompt as Grounding DINO reads it: lower case, ending in a full stop."""
    return prompt.strip().rstrip(".").lower() + "."


class _NotVideo(logging.Filter):
    """Drops the warning that the SAM 2.1 checkpoint, which is saved as the
    video model, is read into the model for still images; the weights of
    the one are a part of those of the other."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "sam2_video" not in record.getMessage()


class Finder:
    def __init__(self) -> None:
        log = logging.getLogger("transformers.configuration_utils")
        quiet = _NotVideo()
        log.addFilter(quiet)
        try:
            self.load()
        finally:
            log.removeFilter(quiet)

    def load(self) -> None:
        with quiet_partial_load():
            self.find_processor = hub(AutoProcessor, FINDER, use_fast=True)
            self.finder = (
                hub(AutoModelForZeroShotObjectDetection, FINDER, dtype=torch.float32)
                .eval()
                .to(TORCH_DEVICE)
            )
            self.outline_processor = hub(Sam2Processor, OUTLINER)
            self.outliner = hub(Sam2Model, OUTLINER, dtype=torch.float32).eval().to(TORCH_DEVICE)

    def caption(self, prompts: Sequence[str]) -> tuple[str, list[tuple[int, int]]]:
        """The prompts as one caption, each ending in a full stop, and where
        the words of each fall among the pieces the caption is cut into,
        after the start mark."""
        tokenizer = self.find_processor.tokenizer
        spans: list[tuple[int, int]] = []
        at = 1
        for prompt in prompts:
            words = len(tokenizer(wording(prompt)[:-1], add_special_tokens=False)["input_ids"])
            spans.append((at, at + words))
            at += words + 1
        return " ".join(wording(prompt) for prompt in prompts), spans

    def boxes(
        self, picture: Image.Image, prompts: Sequence[str], threshold: float
    ) -> list[tuple[int, float, list[float]]]:
        """The prompt, score and box of everything that matches a prompt.

        Grounding DINO reads every prompt in one caption, so that they
        compete for each box, and scores each box against each piece of
        the caption. A box's score for a prompt is that of the prompt's
        best-matching word, and it goes to the prompt it matches best. Read
        one prompt at a time, the model matches it to whatever stands out
        in the image."""
        caption, spans = self.caption(prompts)
        inputs = self.find_processor(images=picture, text=caption, return_tensors="pt").to(
            TORCH_DEVICE
        )
        outputs = self.finder(**inputs)
        pieces = outputs.logits[0].sigmoid()
        each = torch.stack([pieces[:, a:b].amax(dim=1) for a, b in spans], dim=1)
        scores, best = each.max(dim=1)
        keep = scores >= threshold
        x, y, w, h = outputs.pred_boxes[0, keep].unbind(dim=1)
        boxes = torch.stack(
            [
                (x - w / 2) * picture.width,
                (y - h / 2) * picture.height,
                (x + w / 2) * picture.width,
                (y + h / 2) * picture.height,
            ],
            dim=1,
        ).float()
        scores, best = scores[keep].float(), best[keep]
        # boxes for different prompts never count as overlapping
        kept = batched_nms(boxes, scores, best, OVERLAP)
        return [(int(best[k]), float(scores[k]), [float(v) for v in boxes[k]]) for k in kept]

    def masks(self, picture: Image.Image, boxes: list[list[float]]) -> list[np.ndarray]:
        """The outline of the thing in each box, true inside it."""
        inputs = self.outline_processor(
            images=picture, input_boxes=[boxes], return_tensors="pt"
        ).to(TORCH_DEVICE)
        outputs = self.outliner(**inputs, multimask_output=False)
        masks = self.outline_processor.post_process_masks(
            outputs.pred_masks.cpu(), inputs["original_sizes"].cpu()
        )[0]
        return [np.asarray(mask[0], dtype=bool) for mask in masks]

    def image(self, picture: Image.Image, prompts: Sequence[str], threshold: float) -> list[Any]:
        """The rows of one image, the best match first."""
        found = [
            (prompts[which], score, box)
            for which, score, box in self.boxes(picture, prompts, threshold)
        ]
        found.sort(key=lambda row: -row[1])
        if not found:
            return []
        masks = self.masks(picture, [box for _, _, box in found])
        return [
            (prompt, score, *box, float(mask.mean()), png(np.where(mask, 255, 0).astype(np.uint8)))
            for (prompt, score, box), mask in zip(found, masks, strict=True)
        ]


def find(path: Path, prompts: Sequence[str], threshold: float = THRESHOLD) -> pl.DataFrame:
    """Every match of each prompt in an image or a directory of images, as
    dvt.find describes."""
    root, paths = images.listed(path)
    finder = Finder()
    rows: list[tuple[object, ...]] = []
    with torch.no_grad():
        for image_path in paths:
            bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            picture = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            name = image_path.relative_to(root).as_posix()
            rows += [(name, *row) for row in finder.image(picture, prompts, threshold)]
    return pl.DataFrame(rows, schema=SCHEMA, orient="row")
