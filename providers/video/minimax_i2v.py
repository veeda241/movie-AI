from __future__ import annotations

import base64
import mimetypes
import time
from pathlib import Path
from typing import Any

import requests

from core.config import VideoConfig


class MiniMaxI2VProvider:
    """MiniMax H3 Image-to-Video / Text-to-Video API provider."""

    name = "minimax_i2v"
    MODEL_NAME = "MiniMax-H3"

    def __init__(self, config: VideoConfig | None = None) -> None:
        self._explicit_config = config

    @property
    def config(self) -> VideoConfig:
        return self._explicit_config or VideoConfig.from_env()

    def is_available(self) -> bool:
        return bool(self.config.minimax_api_key.strip())

    def generate(
        self,
        video_prompt: str,
        scene_number: int,
        *,
        keyframe_path: str = "",
        duration_sec: float | None = None,
    ) -> str:
        cfg = self.config
        if not cfg.minimax_api_key.strip():
            return ""

        try:
            task_id = self._create_task(cfg, video_prompt, keyframe_path=keyframe_path, duration_sec=duration_sec)
            print(f"[MiniMaxI2V] scene {scene_number}: task submitted (id={task_id})", flush=True)
            download_url = self._poll_task(cfg, task_id, scene_number)
            if not download_url:
                return ""
            return self._download_video(cfg, download_url, scene_number)
        except Exception as exc:
            print(f"[MiniMaxI2V] scene {scene_number} failed: {exc}", flush=True)
            return ""

    @staticmethod
    def _encode_keyframe_data_uri(keyframe_path: str) -> str | None:
        if not keyframe_path:
            return None
        path = Path(keyframe_path)
        if not path.exists():
            return None
        mime, _ = mimetypes.guess_type(str(path))
        mime = mime or "image/png"
        b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{b64}"

    def _create_task(
        self,
        cfg: VideoConfig,
        prompt: str,
        *,
        keyframe_path: str = "",
        duration_sec: float | None = None,
    ) -> str:
        url = f"{cfg.minimax_base_url.rstrip('/')}/v2/video_generation"
        headers = {
            "Authorization": f"Bearer {cfg.minimax_api_key.strip()}",
            "Content-Type": "application/json",
        }
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        data_uri = self._encode_keyframe_data_uri(keyframe_path)
        if data_uri:
            content.append({"type": "image_url", "image_url": {"url": data_uri}})

        clamped_duration = cfg.minimax_duration
        if duration_sec is not None:
            clamped_duration = max(4, min(15, int(round(duration_sec))))

        payload: dict[str, Any] = {
            "model": self.MODEL_NAME,
            "content": content,
            "duration": clamped_duration,
            "resolution": cfg.minimax_resolution,
            "ratio": cfg.minimax_ratio,
        }
        response = requests.post(url, headers=headers, json=payload, timeout=cfg.minimax_request_timeout)
        response.raise_for_status()
        body = response.json()
        if "task_id" not in body:
            raise RuntimeError(f"MiniMax API did not return a task_id: {body}")
        return str(body["task_id"])

    def _poll_task(self, cfg: VideoConfig, task_id: str, scene_number: int) -> str:
        url = f"{cfg.minimax_base_url.rstrip('/')}/v2/query/video_generation/{task_id}"
        headers = {"Authorization": f"Bearer {cfg.minimax_api_key.strip()}"}

        for attempt in range(1, cfg.minimax_max_poll_attempts + 1):
            time.sleep(cfg.minimax_poll_interval)
            response = requests.get(url, headers=headers, timeout=cfg.minimax_request_timeout)
            response.raise_for_status()
            body = response.json()
            task = body.get("task", body)
            status = task.get("status", "unknown")

            if status == "succeeded":
                video_url = task.get("content", {}).get("url", "")
                if not video_url:
                    raise RuntimeError(f"Task succeeded but no URL in response: {task}")
                return str(video_url)

            if status in ("failed", "cancelled"):
                error_info = task.get("error", {})
                raise RuntimeError(f"Task {status}: {error_info or 'no error details'}")

        raise RuntimeError(
            f"Task did not finish within {cfg.minimax_max_poll_attempts} polls "
            f"({cfg.minimax_max_poll_attempts * cfg.minimax_poll_interval}s)"
        )

    def _download_video(self, cfg: VideoConfig, download_url: str, scene_number: int) -> str:
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = cfg.output_dir / f"scene_{scene_number}_video.mp4"
        response = requests.get(download_url, timeout=120)
        response.raise_for_status()
        out_path.write_bytes(response.content)
        return str(out_path)
