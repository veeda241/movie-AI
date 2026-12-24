from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, cast

from huggingface_hub import InferenceClient

from core.config import VideoConfig


class HFWanVideoProvider:
    """Hugging Face InferenceClient routed video provider (prefers Wan2.2 I2V, falls back to T2V)."""

    name = "hf_wan"

    def __init__(self, config: VideoConfig | None = None) -> None:
        self._explicit_config = config

    @property
    def config(self) -> VideoConfig:
        return self._explicit_config or VideoConfig.from_env()

    def is_available(self) -> bool:
        return bool(self.config.hf_token.strip())

    def generate(
        self,
        video_prompt: str,
        scene_number: int,
        *,
        keyframe_path: str = "",
        duration_sec: float | None = None,
    ) -> str:
        cfg = self.config
        if not cfg.hf_token.strip():
            return ""

        client = InferenceClient(
            provider=cast(Any, cfg.hf_provider),
            api_key=cfg.hf_token.strip(),
            timeout=cfg.hf_timeout_seconds,
        )
        seed = self._seed_from_text(video_prompt, scene_number)

        video_bytes: bytes | None = None
        if keyframe_path and Path(keyframe_path).exists() and hasattr(client, "image_to_video"):
            try:
                image_bytes = Path(keyframe_path).read_bytes()
                result = client.image_to_video(
                    image_bytes,
                    prompt=video_prompt,
                    model=cfg.hf_model,
                    num_frames=cfg.hf_num_frames,
                    num_inference_steps=cfg.hf_num_inference_steps,
                    seed=seed,
                )
                video_bytes = self._coerce_bytes(result)
            except Exception as exc:
                print(f"[HFWan] scene {scene_number} I2V failed, trying T2V: {exc}", flush=True)

        if video_bytes is None:
            result = client.text_to_video(
                video_prompt,
                model=cfg.hf_t2v_model,
                num_frames=cfg.hf_num_frames,
                num_inference_steps=cfg.hf_num_inference_steps,
                seed=seed,
            )
            video_bytes = self._coerce_bytes(result)

        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = cfg.output_dir / f"scene_{scene_number}_video.mp4"
        out_path.write_bytes(video_bytes)
        return str(out_path)

    @staticmethod
    def _coerce_bytes(result: Any) -> bytes:
        if isinstance(result, bytes):
            return result
        if isinstance(result, bytearray):
            return bytes(result)
        raise RuntimeError(f"Unexpected remote video response type: {type(result).__name__}")

    @staticmethod
    def _seed_from_text(text: str, scene_number: int) -> int:
        digest = hashlib.sha256(f"{scene_number}:{text}".encode("utf-8")).hexdigest()
        return int(digest[:16], 16) % (2**32)
