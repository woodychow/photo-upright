"""Generated pictures whose only clue to the way up is the lettering in them.

Used by `train_orient_model.py`. Photos with signs and labels are plentiful in
Latin script and scarce in most others, and in nearly all of them something else also shows the
way up. These pictures leave the model nothing but the letters.

`fonts` is a folder with font files and a `fonts.json` that lists them per script. The training
runs used fonts from https://github.com/google/fonts under the SIL Open Font License.
"""

from __future__ import annotations

from functools import lru_cache
import json
import pathlib
import random
from typing import Optional

import negpy
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

TRANSLATIONS = pathlib.Path(negpy.__file__).resolve().parent / "translations"
SCRIPTS = ("latin", "japanese", "chinese", "chinese_trad", "korean", "cyrillic", "arabic", "thai", "hindi", "greek", "hebrew")
VERTICAL = {"japanese": 0.35, "chinese": 0.25, "chinese_trad": 0.35, "korean": 0.08}  # share of pictures set in columns
LONG_EDGE = 640


def _double_byte(encoding: str, first: int, last: int) -> str:
    """The characters a double-byte encoding puts in a range of lead bytes, which is where the everyday ones are."""
    out = []
    for lead in range(first, last + 1):
        for trail in range(0x40, 0xFF):
            try:
                c = bytes((lead, trail)).decode(encoding)
            except UnicodeDecodeError:
                continue
            if len(c) == 1 and c.isalpha():
                out.append(c)
    return "".join(out)


def _span(first: int, last: int) -> str:
    return "".join(chr(c) for c in range(first, last + 1) if chr(c).isalpha())


@lru_cache(maxsize=None)
def letters(script: str) -> str:
    return {
        "japanese": lambda: _double_byte("shift_jis", 0x89, 0x97),
        "chinese": lambda: _double_byte("gb2312", 0xB0, 0xD7),
        "chinese_trad": lambda: _double_byte("big5", 0xA4, 0xC5),
        "korean": lambda: _double_byte("euc_kr", 0xB0, 0xC8),
        "cyrillic": lambda: _span(0x0430, 0x044F),
        "arabic": lambda: _span(0x0627, 0x063A) + _span(0x0641, 0x064A),
        "thai": lambda: _span(0x0E01, 0x0E2E),
        "hindi": lambda: _span(0x0915, 0x0939),
        "greek": lambda: _span(0x03B1, 0x03C9),
        "hebrew": lambda: _span(0x05D0, 0x05EA),
        "latin": lambda: "abcdefghijklmnopqrstuvwxyz",
    }[script]()


@lru_cache(maxsize=None)
def phrases(script: str) -> tuple[str, ...]:
    """Real wording in the languages NegPy is translated into."""
    files = {"latin": ("de", "it", "nb", "vi"), "japanese": ("ja",), "chinese": ("zh_CN",), "korean": ("ko",)}.get(script, ())
    out: list[str] = []
    for name in files:
        messages = json.loads((TRANSLATIONS / f"{name}.json").read_text(encoding="utf-8"))
        out += [*messages, *messages.values()] if name == "de" else messages.values()  # the keys are English
    return tuple(" ".join(m.split()) for m in out if len(m.strip()) >= 4 and "{" not in m and "<" not in m)


def _word(script: str, rng: random.Random) -> str:
    pick = lambda chars, n: "".join(rng.choice(chars) for _ in range(n))  # noqa: E731
    if script == "japanese":
        hiragana, katakana = _span(0x3042, 0x3093), _span(0x30A2, 0x30F3)
        p = rng.random()
        if p < 0.25:
            return pick(katakana, rng.randint(3, 6)) + ("ー" if rng.random() < 0.3 else "")
        return pick(letters(script), rng.randint(1, 3)) + (pick(hiragana, rng.randint(1, 3)) if p < 0.75 else "")
    if script in ("chinese", "chinese_trad", "korean"):
        return pick(letters(script), rng.randint(2, 4))
    if script == "thai":
        return "".join(
            rng.choice(letters(script)) + rng.choice(("", "", "ั", "ิ", "ี", "ุ", "ู", "่", "้", "า", "ำ")) for _ in range(rng.randint(3, 7))
        )
    if script == "hindi":
        return "".join(
            rng.choice(letters(script)) + rng.choice(("", "", "ा", "ि", "ी", "ु", "े", "ै", "ो", "ं")) for _ in range(rng.randint(2, 5))
        )
    return pick(letters(script), rng.randint(3, 9))


def wording(script: str, length: int, rng: random.Random) -> str:
    """About `length` characters: real phrases where there are some, made-up words otherwise."""
    joined = script in ("japanese", "chinese", "chinese_trad", "thai")  # written without spaces
    known = phrases(script)
    if known and rng.random() < 0.6:
        text = rng.choice(known)
        if len(text) > length:
            cut = rng.randrange(len(text) - length + 1)
            text = text[cut : cut + length + 1] if joined else " ".join(text[cut:].split(" ")[1:])[:length] or text[:length]
    else:
        text = _word(script, rng)
        while len(text) < length:
            text += ("" if joined and rng.random() < 0.85 else " ") + _word(script, rng)
        text = text[: max(4, length)]
    if script in ("latin", "cyrillic", "greek"):
        text = rng.choice((str, str, str.upper, str.title))(text)
    if rng.random() < 0.15:  # prices, dates and phone numbers
        text += " " + rng.choice(
            (
                f"{rng.randint(1, 999)}.{rng.randint(10, 99)}",
                f"{rng.randint(1950, 2030)}",
                f"{rng.randint(200, 999)}-{rng.randint(1000, 9999)}",
            )
        )
    return text.strip()


class Lettering:
    def __init__(self, fonts: pathlib.Path) -> None:
        listed = json.loads((fonts / "fonts.json").read_text(encoding="utf-8"))
        self.fonts = {script: [str(fonts / name) for name in names] for script, names in listed.items() if names}
        self._missing: dict[str, dict[str, bool]] = {}

    def scripts(self) -> tuple[str, ...]:
        return tuple(s for s in SCRIPTS if s in self.fonts)

    def _font(self, script: str, size: int, rng: random.Random) -> tuple[ImageFont.FreeTypeFont, str]:
        path = rng.choice(self.fonts[script])
        font = ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.RAQM)
        if "[" in path:  # a variable font: any weight will do
            axes = font.get_variation_axes()
            font.set_variation_by_axes([rng.uniform(a["minimum"], a["maximum"]) if b"eight" in a["name"] else a["default"] for a in axes])
        return font, path

    def _covered(self, text: str, path: str) -> str:
        """`text` without the characters the font has no glyph for, which would come out as boxes."""
        known = self._missing.setdefault(path, {})
        unknown = {c for c in text if c not in known and not c.isspace()}
        if unknown:
            probe = ImageFont.truetype(path, 24, layout_engine=ImageFont.Layout.BASIC)
            box = bytes(probe.getmask("\U0010fffd"))
            known |= {c: bytes(probe.getmask(c)) == box for c in unknown}
        return "".join(c for c in text if c.isspace() or not known[c]).strip()

    def picture(self, script: str, rng: random.Random, background: Optional[Image.Image] = None) -> Image.Image:
        """An upright picture with lettering in `script`. `background` must not show a way up.

        The alpha channel marks the letters, so the caller can tell how many are left after cropping.
        """
        ratio = rng.uniform(1.0, 1.6)
        w, h = (LONG_EDGE, int(LONG_EDGE / ratio)) if rng.random() < 0.5 else (int(LONG_EDGE / ratio), LONG_EDGE)
        shade = lambda lo, hi: tuple(rng.randint(lo, hi) for _ in range(3))  # noqa: E731
        base = (
            background.convert("RGB").resize((w, h), Image.Resampling.BICUBIC) if background else Image.new("RGB", (w, h), shade(20, 235))
        )

        # A sign, label or page in front of the background, or letters straight on it.
        kind = rng.choices(("sign", "page", "bare"), (0.5, 0.25, 0.25))[0]
        dark = rng.random() < 0.45
        paper, ink = (shade(0, 90), shade(170, 255)) if dark else (shade(165, 255), shade(0, 100))
        layer = Image.new("RGBA", (w, h), (*paper, 0))
        letters = Image.new("L", (w, h))
        draw = ImageDraw.Draw(layer)
        if kind == "sign":
            pw, ph = int(w * rng.uniform(0.5, 0.92)), int(h * rng.uniform(0.35, 0.92))
            x0, y0 = rng.randint(0, w - pw), rng.randint(0, h - ph)
            edge = rng.choice((None, ink))
            draw.rounded_rectangle((x0, y0, x0 + pw, y0 + ph), rng.choice((0, 0, 12, 40)), (*paper, 255), edge, rng.randint(2, 7))
        else:
            x0, y0, pw, ph = 0, 0, w, h
            if kind == "page":
                draw.rectangle((0, 0, w, h), (*paper, 255))
        pad = int(min(pw, ph) * rng.uniform(0.05, 0.12))
        area = (x0 + pad, y0 + pad, x0 + pw - pad, y0 + ph - pad)
        self._fill(
            (draw, ImageDraw.Draw(letters)),
            area,
            script,
            (*ink, 255),
            None if kind != "bare" else (*paper, 255),
            small=kind == "page",
            rng=rng,
        )

        if rng.random() < 0.5:  # seen a little from the side
            j = lambda side: rng.uniform(-0.07, 0.07) * side  # noqa: E731
            corners = (j(w), j(h), j(w), h + j(h), w + j(w), h + j(h), w + j(w), j(h))
            layer = layer.transform((w, h), Image.Transform.QUAD, corners, Image.Resampling.BICUBIC)
            letters = letters.transform((w, h), Image.Transform.QUAD, corners, Image.Resampling.BILINEAR)
        base.paste(layer, (0, 0), layer)
        if rng.random() < 0.3:
            base = base.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 1.0)))
        base.putalpha(letters)
        return base

    def _fill(
        self, draws: tuple[ImageDraw.ImageDraw, ImageDraw.ImageDraw], area, script: str, ink, outline, small: bool, rng: random.Random
    ) -> None:
        """Lines or columns of text. Nothing but the letters may show the way up, so the block sits anywhere
        in `area`, and the biggest line is not always the first."""
        x0, y0, x1, y1 = area
        columns = rng.random() < VERTICAL.get(script, 0.0)
        along, across = (y1 - y0, x1 - x0) if columns else (x1 - x0, y1 - y0)
        body = rng.uniform(0.035, 0.06)
        sizes = [
            body if small else rng.uniform(0.05, 0.22) if k == 0 else rng.uniform(0.04, 0.14)
            for k in range(rng.randint(5, 14) if small else rng.randint(1, 5))
        ]
        rng.shuffle(sizes)
        lines: list[tuple[int, float]] = []  # letter size, and where the line starts
        end = 0.0
        for share in sizes:
            size = max(16, min(int(LONG_EDGE * share), int(across * 0.9)))
            if end + size > across:
                break
            lines.append((size, end))
            end += size * rng.uniform(1.25, 1.7)
        if not lines:
            return
        shift = rng.uniform(0.0, across - (lines[-1][0] + lines[-1][1]))
        align = rng.choice((0.0, 0.5, 0.5, 1.0))
        for size, pos in lines:
            font, path = self._font(script, size, rng)
            wide = 1.0 if script in ("japanese", "chinese", "chinese_trad", "korean") else 0.55
            room = max(4, int(along / (size * wide)))
            text = self._covered(wording(script, rng.randint(max(3, room // 2), max(4, room)), rng), path)
            measure = lambda t: font.getlength(t, direction="ttb" if columns else None)  # noqa: B023, E731
            while len(text) > 2 and measure(text) > along:
                text = text[:-1].strip()
            if len(text) < 2:
                continue
            start = align * (along - measure(text))
            stroke = {"stroke_width": max(1, size // 18), "stroke_fill": outline} if outline else {}
            if columns:  # columns run from right to left
                at, anchor, direction = (x1 - shift - pos - size / 2, y0 + start), "mt", "ttb"
            else:
                at, anchor, direction = (x0 + start, y0 + shift + pos + size * 0.9), "ls", None
            draws[0].text(at, text, ink, font, anchor, direction=direction, **stroke)
            draws[1].text(at, text, 255, font, anchor, direction=direction)


def plain_background(photo: Image.Image, rng: random.Random, texture: bool) -> Image.Image:
    """A photo turned at random and, unless it is a texture, blurred until it no longer shows the way up."""
    im = photo.transpose(
        rng.choice((Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270, Image.Transpose.FLIP_LEFT_RIGHT))
    )
    if not texture:
        im.thumbnail((96, 96))
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(5, 12)))
        shift = np.asarray(im, np.float32)
        # The light side of a blurred photo is still likely to be its sky, so even the brightness out.
        rows, cols = shift.mean(axis=(1, 2), keepdims=True), shift.mean(axis=(0, 2), keepdims=True)
        im = Image.fromarray(np.clip(shift - 0.8 * (rows - rows.mean()) - 0.8 * (cols - cols.mean()), 0, 255).astype(np.uint8))
    return im
