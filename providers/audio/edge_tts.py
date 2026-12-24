from __future__ import annotations

import importlib.util
from pathlib import Path

from core.config import AudioConfig
from core.schemas import AudioPlan


class EdgeTTSAudioProvider:
    """Synthesizes scene voiceover lines using Microsoft Edge TTS (async native)."""

    name = "edge_tts"

    def __init__(self, config: AudioConfig | None = None) -> None:
        self._explicit_config = config

    @property
    def config(self) -> AudioConfig:
        return self._explicit_config or AudioConfig.from_env()

    def is_available(self) -> bool:
        return bool(importlib.util.find_spec("edge_tts"))

    async def generate(
        self,
        audio_plan: AudioPlan,
        scene_number: int,
        *,
        duration_sec: float = 4.0,
    ) -> str:
        if not audio_plan.voice_lines:
            return ""
        import edge_tts

        cfg = self.config
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = cfg.output_dir / f"scene_{scene_number}_voice.mp3"
        combined_text = " ".join(line.text.strip() for line in audio_plan.voice_lines if line.text.strip())
        if not combined_text:
            return ""
        voice = (audio_plan.voice_lines[0].voice or "").strip() or cfg.default_voice
        communicate = edge_tts.Communicate(combined_text, voice=voice)
        await communicate.save(str(out_path))
        return str(out_path) if out_path.exists() and out_path.stat().st_size > 0 else ""
