"""Pictures for DeepSeek-V4.1-Flash-1214 on an engine that reads them itself (strata-dsv41: its own vision tower, the
pack's vision.* tensors, INFO vision=ds4).  After upstream Strata's terminal/serve/ds_pictures.py (2798a703d).

The server resizes each picture (both sides a multiple of patch * merge, at most max_tokens image tokens), puts the
picture's span of image tokens in the prompt in place of the template's one <｜deepseek_image｜>, and names a DSI1 file
with the pixels on the engine's GENI line:

    b"DSI1", int32 count, then per picture: int64 start (its span's first position in the prompt), int32 width,
    int32 height, width * height * 3 RGB bytes

The engine encodes the picture with its tower and puts the rows [start] ([cell] * n_w [newline]) * n_h [end] at the
span (n_h * (n_w + 1) + 2 tokens).  Momoe's ggml engines (momoe-metal / momoe-cuda) take pictures the other way, from
the picture reader's embeddings (server.py Vision); this file is the PC engine's.
"""
from __future__ import annotations

import io
import os
import struct
import tempfile
from pathlib import Path

PICTURE_FORMATS = ("JPEG", "PNG", "GIF", "BMP", "WEBP", "TIFF", "AVIF")
IMAGE_TOKEN = "<｜deepseek_image｜>"
PATCH, MERGE, MAX_TOKENS, MIN_PIXELS = 14, 3, 1024, 0


def span_length(width: int, height: int, patch: int = PATCH, merge: int = MERGE) -> int:
    """The image tokens one picture takes in the prompt: n_h * (n_w + 1) + 2."""
    gh, gw = height // patch, width // patch
    n_h, n_w = -(-gh // merge), -(-gw // merge)
    return n_h * (n_w + 1) + 2


def fit_size(width: int, height: int, max_tokens: int = MAX_TOKENS, min_pixels: int = MIN_PIXELS,
             patch: int = PATCH, merge: int = MERGE) -> tuple[int, int]:
    """The size a width x height picture is resized to: both sides a multiple of patch * merge, within max_tokens."""
    cell = patch * merge
    if width <= 0 or height <= 0:
        raise ValueError("the picture has no size")

    def snap(scale: float) -> tuple[int, int]:
        return max(cell, int(round(width * scale / cell)) * cell), max(cell, int(round(height * scale / cell)) * cell)

    scale = 1.0
    if width * height < min_pixels:
        scale = (min_pixels / (width * height)) ** 0.5
    w, h = snap(scale)
    while span_length(w, h, patch, merge) > max_tokens:
        scale *= 0.95
        w, h = snap(scale)
        if w == cell and h == cell:
            break
    return w, h


class DsPictures:
    """What the Service holds as `vision` for a DeepSeek-V4.1 engine that reads pictures itself."""

    elastic = False
    elastic_mib = 0

    def __init__(self, image_token: int, max_tokens: int = MAX_TOKENS, min_pixels: int = MIN_PIXELS,
                 tmp_dir=None, patch: int = PATCH, merge: int = MERGE):
        self.image_token = int(image_token)
        self.max_tokens, self.min_pixels = int(max_tokens), int(min_pixels)
        self.patch, self.merge = int(patch), int(merge)
        self.dir = Path(tmp_dir) if tmp_dir else Path(tempfile.gettempdir())

    @classmethod
    def from_info(cls, info: dict, tmp_dir=None):
        """-> DsPictures from the engine's INFO line (vision=ds4 image_token=... vision_patch=...), or None: the
        engine reads no pictures (vision=off, or an engine without a tower)."""
        info = info or {}
        if str(info.get("vision")) != "ds4":
            return None
        try:
            tok = int(info.get("image_token", -1))
            if tok < 0:
                return None
            return cls(tok, int(info.get("vision_max_tokens", MAX_TOKENS)), int(float(info.get("vision_min_pixels", MIN_PIXELS))),
                       tmp_dir, int(info.get("vision_patch", PATCH)), int(info.get("vision_merge", MERGE)))
        except (TypeError, ValueError):
            return None

    def alive(self) -> bool:
        return True

    def restart(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def stop(self) -> None:
        pass

    @staticmethod
    def decode(data: bytes):
        """-> a Pillow RGB image (upright by its EXIF tag; transparency over white)."""
        try:
            from PIL import Image, ImageOps
        except ImportError:
            raise ValueError("DeepSeek reads pictures with Pillow, which is not installed here (python -m pip install pillow)") from None
        try:
            im = Image.open(io.BytesIO(data), formats=PICTURE_FORMATS)
            im.load()
            im = ImageOps.exif_transpose(im)
        except Exception as e:  # noqa: BLE001 - any decoder failure is the picture's
            raise ValueError(f"the image could not be read ({e})") from None
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1])
            return bg
        return im if im.mode == "RGB" else im.convert("RGB")

    def _fitted_size(self, im) -> tuple[int, int]:
        return fit_size(im.width, im.height, self.max_tokens, self.min_pixels, self.patch, self.merge)

    def prepare(self, data: bytes) -> tuple[int, int, bytes]:
        """-> (width, height, RGB bytes) of the picture at the size the tower takes."""
        im = self.decode(data)
        w, h = self._fitted_size(im)
        if (w, h) != im.size:
            from PIL import Image
            im = im.resize((w, h), Image.LANCZOS)
        return w, h, im.tobytes()

    def build(self, ids: list[int], pictures: list[bytes], *, count_only: bool = False) -> tuple[list[int], str | None]:
        """Each placeholder -> its picture's span of image tokens.  count_only: the ids only (the context checks come
        first); else the pixels in a DSI1 file too (its path returned, for the GENI line; run() deletes it)."""
        marks = [i for i, t in enumerate(ids) if t == self.image_token]
        if len(marks) != len(pictures):
            raise ValueError("the prompt and its images do not match")
        out: list[int] = []
        entries = []
        last = 0
        for pos, data in zip(marks, pictures):
            out += ids[last:pos]
            if count_only:
                w, h = self._fitted_size(self.decode(data))
            else:
                w, h, rgb = self.prepare(data)
                entries.append((len(out), w, h, rgb))
            out += [self.image_token] * span_length(w, h, self.patch, self.merge)
            last = pos + 1
        out += ids[last:]
        if count_only:
            return out, None
        self.dir.mkdir(parents=True, exist_ok=True)
        fd, path = tempfile.mkstemp(prefix="momoe-ds-pics-", suffix=".dsi", dir=str(self.dir))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(b"DSI1" + struct.pack("<i", len(entries)))
                for start, w, h, rgb in entries:
                    f.write(struct.pack("<qii", start, w, h) + rgb)
        except Exception:
            try:
                os.unlink(path)
            except OSError:
                pass
            raise
        return out, path
