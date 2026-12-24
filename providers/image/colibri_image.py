from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import requests

from core.config import ImageConfig


def _snap_to_32(value: int, *, low: int = 256, high: int = 2048) -> int:
    clamped = max(low, min(high, int(value)))
    return max(low, (clamped // 32) * 32)


class ColibriImageProvider:
    """Generates keyframes via a running Colibri v2.4+ OpenAI-compatible server (Qwen-Image-2.1)."""

    name = "colibri_image"

    def __init__(self, config: ImageConfig | None = None) -> None:
        self._explicit_config = config

    @property
    def config(self) -> ImageConfig:
        return self._explicit_config or ImageConfig.from_env()

    def _health_url(self, base_url: str) -> str:
        root = base_url.rstrip("/")
        if root.endswith("/v1"):
            root = root[:-3]
        return f"{root}/health"

    def is_available(self) -> bool:
        cfg = self.config
        if not cfg.colibri_base_url.strip():
            return False
        if cfg.provider == "colibri_image":
            return True
        try:
            resp = requests.get(self._health_url(cfg.colibri_base_url), timeout=0.6)
            return resp.status_code < 500
        except Exception:
            return False

    def generate(
        self,
        prompt: str,
        scene_number: int,
        *,
        negative_prompt: str = "",
        seed: int | None = None,
    ) -> str:
        cfg = self.config
        base_url = cfg.colibri_base_url.rstrip("/")
        url = f"{base_url}/images/generations"
        width = _snap_to_32(cfg.width)
        height = _snap_to_32(cfg.height)

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if cfg.colibri_api_key.strip():
            headers["Authorization"] = f"Bearer {cfg.colibri_api_key.strip()}"

        payload: dict[str, Any] = {
            "model": cfg.colibri_model,
            "prompt": prompt,
            "size": f"{width}x{height}",
            "n": 1,
            "response_format": "b64_json",
        }
        if negative_prompt:
            payload["negative_prompt"] = negative_prompt
        if seed is not None:
            payload["seed"] = int(seed) % (2**32)

        resp = requests.post(url, headers=headers, json=payload, timeout=cfg.colibri_timeout_seconds)
        resp.raise_for_status()
        body = resp.json()
        items = body.get("data") or []
        if not items or not isinstance(items[0], dict):
            raise RuntimeError(f"Colibri image API returned unexpected payload: {body}")

        entry = items[0]
        if entry.get("b64_json"):
            img_bytes = base64.b64decode(entry["b64_json"])
        elif entry.get("url"):
            dl = requests.get(entry["url"], timeout=60)
            dl.raise_for_status()
            img_bytes = dl.content
        else:
            raise RuntimeError(f"Colibri image API returned neither b64_json nor url: {entry}")

        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = cfg.output_dir / f"scene_{scene_number}_keyframe.png"
        out_path.write_bytes(img_bytes)
        return str(out_path)
