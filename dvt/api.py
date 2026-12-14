"""annotate: one video, image or directory of images, laid out under one directory."""

import tempfile
from collections.abc import Collection
from pathlib import Path

import polars as pl

from . import config, fetch
from .annotators import ANNOTATORS
from .tools.values import StrPath


def annotate(
    path: StrPath,
    out: StrPath | None = None,
    annotators: Collection[str] | None = None,
    models: StrPath | None = None,
) -> dict[str, pl.DataFrame]:
    """What dvt.annotate does; its docstring says what."""
    from . import images

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    still = path.is_dir() or images.is_image(path)
    known = images.NAMES if still else tuple(ANNOTATORS)
    names = list(known) if annotators is None else list(annotators)
    unknown = [n for n in names if n not in known]
    if unknown:
        kind = "an image" if still else "a video"
        raise ValueError(f"not annotators of {kind}: {', '.join(unknown)}")
    if models is not None:
        config.configure(models)
    absent = fetch.missing(names)
    if absent:
        raise RuntimeError(
            f"no model for {', '.join(absent)} in {config.models()}; "
            "`dvt models fetch` downloads them"
        )

    def made(root: Path) -> dict[str, pl.DataFrame]:
        if still:
            od = images.annotate(path, root, names)
        else:
            from . import run
            from .source import Source

            source = Source.under(path, root)
            run.load(names)
            said = run.extract(source)
            if said is not None:
                print(f"[{source.name}:audio] {said}")
            run.annotate(source, names)
            od = source.out
        return {p.stem: pl.read_parquet(p) for p in sorted(od.glob("*.parquet"))}

    if out is not None:
        return made(Path(out))
    with tempfile.TemporaryDirectory(prefix="dvt-") as scratch:
        return made(Path(scratch))


def find(
    path: StrPath,
    prompts: Collection[str],
    threshold: float = 0.3,
    models: StrPath | None = None,
) -> pl.DataFrame:
    """What dvt.find does; its docstring says what."""
    from . import images

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if not (path.is_dir() or images.is_image(path)):
        raise ValueError(f"not an image or a directory of images: {path}")
    prompts = [prompts] if isinstance(prompts, str) else [p for p in prompts if p.strip()]
    if not prompts:
        raise ValueError("no prompts to look for")
    if models is not None:
        config.configure(models)
    if fetch.missing(["find"]):
        raise RuntimeError(
            f"no model for find in {config.models()}; "
            "`dvt models fetch --annotators find` downloads them"
        )
    from .grounding import find as find_in

    return find_in(path, prompts, threshold)


# The rate the sound is measured at by dvt.voice: that of the stems audioseg
# writes, which the praat annotator measures.
VOICE_RATE = 44100


def voice(path: StrPath) -> pl.DataFrame:
    """What dvt.voice does; its docstring says what."""
    import subprocess

    import numpy as np

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    out = ["-map", "0:a:0", "-ac", "1", "-ar", str(VOICE_RATE), "-f", "f64le", "-"]
    decoded = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), *out], capture_output=True
    )
    if decoded.returncode != 0:
        raise ValueError(f"no sound could be read from {path}")
    try:
        from . import praat
    except ImportError as error:
        raise RuntimeError(
            "measuring a voice needs Praat, which comes with the voice extra: "
            'pip install "dvt[voice]"'
        ) from error
    return praat.measure(np.frombuffer(decoded.stdout, np.float64), VOICE_RATE)


def embed_text(texts: Collection[str], models: StrPath | None = None) -> pl.DataFrame:
    """What dvt.embed_text does; its docstring says what."""
    texts = [texts] if isinstance(texts, str) else list(texts)
    if not texts:
        raise ValueError("no texts to embed")
    if models is not None:
        config.configure(models)
    if fetch.missing(["siglip2_base"]):
        raise RuntimeError(
            f"no model for siglip2_base in {config.models()}; "
            "`dvt models fetch --annotators siglip2_base` downloads it"
        )
    from .embeddings import text_embeddings

    return text_embeddings(texts)
