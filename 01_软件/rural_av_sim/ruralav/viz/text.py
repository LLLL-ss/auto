"""中文文字绘制（OpenCV 不支持中文，用 PIL 只重绘文字所在的小区域）。"""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

log = logging.getLogger(__name__)


def _glyph_mask(font, text):
    mask, offset = font.getmask2(text, 'L')
    return Image.frombytes('L', mask.size, bytes(mask)), offset


class TextPainter:
    def __init__(self, fonts: list[str]):
        self.path = next((f for f in fonts if Path(f).exists()), None)
        if self.path is None:
            log.warning("未找到中文字体，界面中文可能显示为方框：%s", fonts)
        self._cache: dict[int, ImageFont.FreeTypeFont] = {}
        # Keep only glyph coverage. Background, colour and placement belong
        # to the current exposure. The cache dies with this renderer.
        self._glyphs = lru_cache(maxsize=128)(_glyph_mask)

    def font(self, size: int):
        if size not in self._cache:
            self._cache[size] = ImageFont.truetype(self.path, size) if self.path else ImageFont.load_default()
        return self._cache[size]

    def text_width(self, text: str, size: int) -> int:
        box = self.font(size).getbbox(text)
        return int(box[2] - box[0])

    def panel(self, img: np.ndarray, rect: tuple[int, int, int, int], items: list[tuple],
              bg=(0, 0, 0), alpha: float = 0.55) -> None:
        """在 img（BGR，原地修改）的 rect 区域画半透明底和文字。items: (x, y, 文本, 字号, BGR颜色)，x/y 为 img 坐标。"""
        H, W = img.shape[:2]
        x0, y0, x1, y1 = max(0, rect[0]), max(0, rect[1]), min(W, rect[2]), min(H, rect[3])
        if x1 <= x0 or y1 <= y0:
            return
        roi = img[y0:y1, x0:x1]
        if roi.dtype != np.uint8:
            roi = (roi.astype(np.float32) * (1 - alpha) + np.asarray(bg, np.float32) * alpha).astype(np.uint8)
        elif alpha:
            # Preserve the original float32 blend and truncation for each
            # possible channel value without a float copy of the entire panel.
            values = np.arange(256, dtype=np.float32)[:, None, None]
            table = (values * (1 - alpha) + np.asarray(bg, np.float32) * alpha).astype(np.uint8)
            roi = cv2.LUT(roi, table)
        pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
        for x, y, text, size, color in items:
            font = self.font(size)
            fill = tuple(int(c) for c in color[::-1])
            if not text:
                continue
            if not hasattr(font, 'getmask2') or '\n' in text or len(text) > 128:
                ImageDraw.Draw(pil).text((x - x0, y - y0), text, font=font, fill=fill)
                continue
            mask, (dx, dy) = self._glyphs(font, text)
            left, top = x - x0 + dx, y - y0 + dy
            pil.paste(fill, (left, top, left + mask.width, top + mask.height), mask)
        img[y0:y1, x0:x1] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
