from __future__ import annotations

import hashlib
import math
import os
import textwrap
from pathlib import Path
from typing import Any

from core.config import ImageConfig


def seed_from_prompt(prompt: str, scene_number: int) -> int:
    digest = hashlib.sha256(f"{scene_number}:{prompt}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16) % (2**32)


class LocalPillowImageProvider:
    """Offline deterministic cinematic storyboard keyframe renderer (PNG)."""

    name = "local_pillow"

    def __init__(self, config: ImageConfig | None = None) -> None:
        self.config = config or ImageConfig.from_env()
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

    def is_available(self) -> bool:
        return True

    def generate(
        self,
        prompt: str,
        scene_number: int,
        *,
        negative_prompt: str = "",
        seed: int | None = None,
    ) -> str:
        from PIL import Image, ImageDraw, ImageFont

        eff_seed = seed if seed is not None else seed_from_prompt(prompt, scene_number)
        width, height = self.config.width, self.config.height
        palettes = [
            ((10, 18, 34), (24, 62, 92), (82, 178, 224), (235, 246, 255)),
            ((22, 12, 28), (74, 34, 86), (222, 128, 210), (252, 236, 250)),
            ((14, 24, 22), (30, 88, 84), (108, 214, 194), (236, 255, 248)),
            ((28, 18, 10), (96, 56, 24), (244, 178, 92), (255, 244, 216)),
        ]
        top, mid, accent, hi = palettes[eff_seed % len(palettes)]

        img = Image.new("RGBA", (width, height))
        draw = ImageDraw.Draw(img)
        for y in range(height):
            t = y / max(height - 1, 1)
            a, b, r = (top, mid, t * 2.0) if t < 0.5 else (mid, accent, (t - 0.5) * 2.0)
            col = (
                int(a[0] + (b[0] - a[0]) * r),
                int(a[1] + (b[1] - a[1]) * r),
                int(a[2] + (b[2] - a[2]) * r),
                255,
            )
            draw.line((0, y, width, y), fill=col)

        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        for idx in range(4):
            phase = (eff_seed % 317) / 53.0 + idx * 1.4
            cx = int((0.2 + 0.6 * ((math.sin(phase) + 1) * 0.5)) * width)
            cy = int((0.18 + 0.55 * ((math.cos(phase * 0.8) + 1) * 0.5)) * height)
            rad = int(min(width, height) * (0.18 + 0.06 * idx))
            odraw.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=(hi[0], hi[1], hi[2], 32 + idx * 8))

        # Subtle letterbox vignette bars
        bar_h = int(height * 0.06)
        odraw.rectangle((0, 0, width, bar_h), fill=(0, 0, 0, 140))
        odraw.rectangle((0, height - bar_h, width, height), fill=(0, 0, 0, 140))

        # Scene badge & prompt snippet for visual review
        margin = max(20, width // 36)
        panel_h = min(140, int(height * 0.28))
        panel_top = height - bar_h - panel_h - margin // 2
        odraw.rounded_rectangle(
            (margin, panel_top, width - margin, panel_top + panel_h),
            radius=16,
            fill=(6, 10, 18, 175),
            outline=(255, 255, 255, 36),
            width=1,
        )
        font_title = self._load_font(max(18, min(30, height // 20)))
        font_body = self._load_font(max(12, min(18, height // 34)))
        odraw.text((margin + 18, panel_top + 14), f"Scene {scene_number} Keyframe", font=font_title, fill=(255, 255, 255, 240))
        wrapped = textwrap.fill(textwrap.shorten(prompt, width=150, placeholder="..."), width=max(32, width // 14))
        odraw.text((margin + 18, panel_top + 52), wrapped, font=font_body, fill=(224, 236, 255, 220), spacing=4)

        composed = Image.alpha_composite(img, overlay).convert("RGB")
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.config.output_dir / f"scene_{scene_number}_keyframe.png"
        composed.save(out_path)
        return str(out_path)

    @staticmethod
    def _load_font(size: int) -> Any:
        from PIL import ImageFont

        win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        for candidate in (win_fonts / "segoeui.ttf", win_fonts / "arial.ttf"):
            if candidate.exists():
                try:
                    return ImageFont.truetype(str(candidate), size=size)
                except Exception:
                    continue
        try:
            return ImageFont.truetype("DejaVuSans.ttf", size=size)
        except Exception:
            return ImageFont.load_default()
