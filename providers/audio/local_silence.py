from __future__ import annotations

import wave
from pathlib import Path

from core.config import AudioConfig
from core.schemas import AudioPlan


class LocalSilenceAudioProvider:
    """Offline WAV generator producing a clean silent track of exact scene duration."""

    name = "local_silence"

    def __init__(self, config: AudioConfig | None = None) -> None:
        self._explicit_config = config

    @property
    def config(self) -> AudioConfig:
        return self._explicit_config or AudioConfig.from_env()

    def is_available(self) -> bool:
        return True

    async def generate(
        self,
        audio_plan: AudioPlan,
        scene_number: int,
        *,
        duration_sec: float = 4.0,
    ) -> str:
        cfg = self.config
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = cfg.output_dir / f"scene_{scene_number}_audio.wav"
        sample_rate = cfg.sample_rate
        num_frames = max(1, int(round(sample_rate * max(0.5, duration_sec))))
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(b"\x00\x00" * num_frames)
        return str(out_path)
