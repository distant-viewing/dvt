"""The Distant Viewing Toolkit: annotators that each write a parquet table about one video or image.

    import dvt
    tables = dvt.annotate("film.mp4", out="out")
    texts = dvt.embed_text(["a dog on a beach", "a portrait"])
    found = dvt.find("posters/", ["a hat", "a dog"])
    voice = dvt.voice("film.mp4")

Nothing here knows where a corpus is kept. A Source says where one file is
and where its outputs go, config names the model directory, and run.annotate
does the work; annotate, below, is those three for one file laid out under
one directory. Importing the package loads no model and none of the
libraries that run one: dvt.tools is used on machines that have neither.
"""

from collections.abc import Collection
from typing import TYPE_CHECKING

from .tools.values import StrPath

if TYPE_CHECKING:
    import polars as pl


def annotate(
    path: StrPath,
    out: StrPath | None = None,
    annotators: Collection[str] | None = None,
    models: StrPath | None = None,
) -> "dict[str, pl.DataFrame]":
    """Annotates a video, an image or a directory of images and returns its
    tables by name.

    Everything made is kept under `out`: the tables in annotations/<name>/,
    and for a video its sound, saved frames and separated stems beside
    them. With no `out` it is made in a temporary directory and only the
    tables come back. `annotators` names the ones to run; all run when none
    are named, which for an image is the ones that read a single picture.
    `models` is the model directory, when config.configure has not named it.
    """
    from .api import annotate as annotate_one

    return annotate_one(path, out, annotators, models)


def find(
    path: StrPath,
    prompts: Collection[str],
    threshold: float = 0.3,
    models: StrPath | None = None,
) -> "pl.DataFrame":
    """Finds what each prompt describes in an image or a directory of images.

    A prompt is a word or a short phrase, such as "a hat" or "traffic
    light", or a list of them. Grounding DINO draws a box around everything
    that matches one of the prompts with a score of at least `threshold`,
    and SAM 2.1 fills in the outline of the thing inside each box. The
    prompts are read together, so each box goes to the prompt it matches
    best. The table has a row for everything found, the best match first
    within each image: the image's `path`, that prompt as its `label`, its
    `score` between 0 and 1, the corners of its box in pixels, the
    `proportion` of the image its outline covers, and the outline itself as
    the bytes of a PNG file, white inside and black outside: open it with
    PIL.Image.open(io.BytesIO(mask)). `models` is the model directory, as
    for annotate. Only images are read, not videos.
    """
    from .api import find as find_in

    return find_in(path, prompts, threshold, models)


def voice(path: StrPath) -> "pl.DataFrame":
    """Measures the voice in the soundtrack of a video or an audio file, as
    the praat annotator measures the speech that audioseg separates, but on
    the sound as it is: quicker, and with no model, but music and noise
    disturb it.

    The table has a row for every 10 ms, with the columns of praat.parquet:
    the `time` in seconds; the pitch, `f0_hz`, where there is a voice; the
    loudness, `intensity_db`; the harmonics-to-noise ratio, `hnr_db`; the
    first four formants and their bandwidths, `f1_hz` to `f4_hz` and `b1_hz`
    to `b4_hz`; the centre of gravity, spread, skewness, kurtosis and tilt
    of the spectrum; and the local jitter and shimmer of each stretch of
    voice. Missing values are null. It needs ffmpeg and the voice extra.
    """
    from .api import voice as voice_of

    return voice_of(path)


def embed_text(texts: Collection[str], models: StrPath | None = None) -> "pl.DataFrame":
    """Embeds texts, or one text, with the model of the siglip2_base
    annotator, so that they can be compared with the embeddings it gives
    images and frames.

    The table has a row a text: the `text` as given and its `embedding`,
    scaled to a length of 1 like an image's. The product of a text's
    embedding and an image's says how well the text describes the image.
    Every row also has the model's `scale` and `bias`, which turn that
    product into a probability: 1 / (1 + exp(-(scale * product + bias))).
    `models` is the model directory, as for annotate.
    """
    from .api import embed_text as embed

    return embed(texts, models)
