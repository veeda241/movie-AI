from __future__ import annotations

import hashlib
import math
import os
import random
import subprocess
import textwrap
from pathlib import Path
from typing import Any

from core.config import VideoConfig


class LocalFFmpegVideoProvider:
    """Offline I2V Ken Burns + atmospheric motion MP4 renderer powered by Pillow and imageio-ffmpeg."""

    name = "local_ffmpeg"

    def __init__(self, config: VideoConfig | None = None) -> None:
        self._explicit_config = config

    @property
    def config(self) -> VideoConfig:
        return self._explicit_config or VideoConfig.from_env()

    def is_available(self) -> bool:
        return True

    def generate(
        self,
        video_prompt: str,
        scene_number: int,
        *,
        keyframe_path: str = "",
        duration_sec: float | None = None,
    ) -> str:
        import imageio_ffmpeg
        from PIL import Image, ImageDraw

        cfg = self.config
        width, height, fps = cfg.local_width, cfg.local_height, cfg.local_fps
        eff_duration = max(0.5, float(duration_sec if duration_sec is not None else cfg.local_duration_seconds))
        frame_count = max(2, int(round(fps * eff_duration)))
        seed = self._seed_from_text(video_prompt, scene_number)

        source_canvas = self._load_or_build_canvas(keyframe_path, width, height, seed)
        canvas_w, canvas_h = source_canvas.size

        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = cfg.output_dir / f"scene_{scene_number}_video.mp4"
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        command = [
            ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_path),
        ]

        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        try:
            assert process.stdin is not None
            with process.stdin:
                for index in range(frame_count):
                    progress = index / max(frame_count - 1, 1)
                    # Smooth Ken Burns pan/zoom over the overscanned keyframe
                    zoom = 1.0 + 0.08 * progress
                    crop_w = int(width / zoom)
                    crop_h = int(height / zoom)
                    max_dx = max(0, canvas_w - crop_w)
                    max_dy = max(0, canvas_h - crop_h)
                    phase_x = (math.sin(progress * math.pi + (seed % 97) / 31.0) + 1.0) * 0.5
                    phase_y = (math.cos(progress * math.pi * 0.8 + (seed % 53) / 19.0) + 1.0) * 0.5
                    left = int(max_dx * phase_x)
                    top = int(max_dy * phase_y)
                    cropped = source_canvas.crop((left, top, left + crop_w, top + crop_h)).resize(
                        (width, height), Image.Resampling.BILINEAR
                    )
                    frame = cropped.convert("RGBA")
                    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
                    draw = ImageDraw.Draw(overlay)
                    self._draw_particles(draw, width, height, video_prompt, progress, seed)
                    if not (keyframe_path and Path(keyframe_path).exists()):
                        self._draw_fallback_label(draw, width, height, video_prompt, scene_number)
                    composed = Image.alpha_composite(frame, overlay).convert("RGB")
                    process.stdin.write(composed.tobytes())

            stderr_bytes = b""
            if process.stderr is not None:
                with process.stderr:
                    stderr_bytes = process.stderr.read()
            return_code = process.wait()
            if return_code != 0:
                stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"ffmpeg exited with code {return_code}: {stderr_text or 'no stderr'}")
        finally:
            if process.stderr is not None and not process.stderr.closed:
                process.stderr.close()
            if process.poll() is None:
                process.kill()
                process.wait()

        return str(out_path)

    def _load_or_build_canvas(self, keyframe_path: str, width: int, height: int, seed: int) -> Any:
        from PIL import Image, ImageDraw

        overscan_w = int(width * 1.12)
        overscan_h = int(height * 1.12)
        if keyframe_path and Path(keyframe_path).exists():
            img = Image.open(keyframe_path).convert("RGB")
            return img.resize((overscan_w, overscan_h), Image.Resampling.LANCZOS)

        palettes = [
            ((10, 14, 26), (31, 52, 86), (105, 175, 255)),
            ((17, 11, 24), (64, 31, 78), (211, 115, 255)),
            ((12, 20, 18), (31, 80, 84), (102, 207, 198)),
            ((25, 18, 10), (86, 52, 24), (244, 175, 89)),
        ]
        top, mid, accent = palettes[seed % len(palettes)]
        canvas = Image.new("RGB", (overscan_w, overscan_h))
        draw = ImageDraw.Draw(canvas)
        for y in range(overscan_h):
            t = y / max(overscan_h - 1, 1)
            a, b, r = (top, mid, t * 2.0) if t < 0.5 else (mid, accent, (t - 0.5) * 2.0)
            draw.line(
                (0, y, overscan_w, y),
                fill=(
                    int(a[0] + (b[0] - a[0]) * r),
                    int(a[1] + (b[1] - a[1]) * r),
                    int(a[2] + (b[2] - a[2]) * r),
                ),
            )
        return canvas

    @staticmethod
    def _draw_particles(draw: Any, width: int, height: int, prompt: str, progress: float, seed: int) -> None:
        rng = random.Random(seed + int(progress * 1000))
        plower = prompt.lower()
        density = 24 + (16 if any(k in plower for k in ("rain", "storm", "snow", "fog")) else 0)
        is_rain = "rain" in plower or "storm" in plower
        for _ in range(density):
            x = rng.randint(0, width)
            y = rng.randint(0, height)
            alpha = rng.randint(35, 110)
            if is_rain:
                draw.line((x, y, x + rng.randint(-4, 4), y + rng.randint(10, 28)), fill=(230, 242, 255, alpha), width=1)
            else:
                sz = rng.randint(2, 4)
                draw.ellipse((x, y, x + sz, y + sz), fill=(255, 250, 235, alpha))

    @staticmethod
    def _draw_fallback_label(draw: Any, width: int, height: int, prompt: str, scene_number: int) -> None:
        margin = max(16, width // 32)
        panel_h = min(130, int(height * 0.28))
        panel_top = height - panel_h - margin
        draw.rounded_rectangle(
            (margin, panel_top, width - margin, height - margin),
            radius=16,
            fill=(6, 10, 18, 185),
            outline=(255, 255, 255, 30),
            width=1,
        )
        font = LocalFFmpegVideoProvider._load_font(max(12, min(18, height // 30)))
        excerpt = textwrap.fill(textwrap.shorten(prompt, width=140, placeholder="..."), width=max(28, width // 15))
        draw.text((margin + 16, panel_top + 14), f"Scene {scene_number}", font=font, fill=(255, 255, 255, 240))
        draw.text((margin + 16, panel_top + 42), excerpt, font=font, fill=(224, 234, 255, 220))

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
        return ImageFont.load_default()

    @staticmethod
    def _seed_from_text(text: str, scene_number: int) -> int:
        digest = hashlib.sha256(f"{scene_number}:{text}".encode("utf-8")).hexdigest()
        return int(digest[:16], 16)
