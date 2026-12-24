from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import requests

from core.config import VideoConfig


def _wan22_frame_count(duration_sec: float | None, fps: int = 16, default_frames: int = 49) -> int:
    """Wan2.2-TI2V-5B VAE uses 4x temporal compression, so valid lengths are 4k + 1."""
    if duration_sec is None or duration_sec <= 0:
        return default_frames
    raw = max(5, int(round(duration_sec * fps)))
    k = max(1, round((raw - 1) / 4))
    return 4 * k + 1


class ComfyUIWanVideoProvider:
    """Local ComfyUI GGUF Image-to-Video provider targeting unsloth/Wan2.2-TI2V-5B-GGUF."""

    name = "comfyui_wan"

    def __init__(self, config: VideoConfig | None = None) -> None:
        self._explicit_config = config

    @property
    def config(self) -> VideoConfig:
        return self._explicit_config or VideoConfig.from_env()

    def is_available(self) -> bool:
        cfg = self.config
        if not cfg.comfyui_url.strip():
            return False
        if cfg.provider == "comfyui_wan":
            return True
        try:
            resp = requests.get(f"{cfg.comfyui_url.rstrip('/')}/system_stats", timeout=0.6)
            return resp.status_code == 200
        except Exception:
            return False

    def generate(
        self,
        video_prompt: str,
        scene_number: int,
        *,
        keyframe_path: str = "",
        duration_sec: float | None = None,
    ) -> str:
        cfg = self.config
        base_url = cfg.comfyui_url.rstrip("/")

        uploaded_image_name = ""
        if keyframe_path and Path(keyframe_path).exists():
            uploaded_image_name = self._upload_image(base_url, Path(keyframe_path))

        frames = _wan22_frame_count(duration_sec, fps=cfg.comfyui_fps, default_frames=cfg.comfyui_frames)
        workflow = self._build_workflow(
            cfg,
            prompt=video_prompt,
            image_name=uploaded_image_name,
            frames=frames,
            scene_number=scene_number,
        )

        prompt_id = self._queue_prompt(base_url, workflow)
        print(f"[ComfyUIWan] scene {scene_number}: queued prompt_id={prompt_id} ({frames} frames)", flush=True)
        video_info = self._poll_history(base_url, prompt_id, cfg.comfyui_poll_interval, cfg.comfyui_max_poll_attempts)
        return self._download_output(base_url, video_info, cfg.output_dir, scene_number)

    def _upload_image(self, base_url: str, image_path: Path) -> str:
        with image_path.open("rb") as handle:
            resp = requests.post(
                f"{base_url}/upload/image",
                files={"image": (image_path.name, handle, "image/png")},
                data={"overwrite": "true"},
                timeout=60,
            )
        resp.raise_for_status()
        body = resp.json()
        return str(body.get("name", image_path.name))

    def _build_workflow(
        self,
        cfg: VideoConfig,
        *,
        prompt: str,
        image_name: str,
        frames: int,
        scene_number: int,
    ) -> dict[str, Any]:
        if cfg.comfyui_workflow_path and Path(cfg.comfyui_workflow_path).exists():
            raw = Path(cfg.comfyui_workflow_path).read_text(encoding="utf-8")
            replaced = (
                raw.replace("{{PROMPT}}", json.dumps(prompt)[1:-1])
                .replace("{{IMAGE_NAME}}", image_name)
                .replace("{{FRAMES}}", str(frames))
                .replace("{{SEED}}", str(random.randint(1, 2**31 - 1)))
                .replace("{{UNET_NAME}}", cfg.comfyui_unet_name)
                .replace("{{VAE_NAME}}", cfg.comfyui_vae_name)
                .replace("{{CLIP_NAME}}", cfg.comfyui_clip_name)
            )
            return json.loads(replaced)

        seed = random.randint(1, 2**31 - 1)
        clip_loader_node = (
            "CLIPLoaderGGUF" if cfg.comfyui_clip_name.lower().endswith(".gguf") else "CLIPLoader"
        )
        clip_inputs: dict[str, Any] = {"clip_name": cfg.comfyui_clip_name, "type": "wan"}
        if clip_loader_node == "CLIPLoader":
            clip_inputs["device"] = "default"
        workflow: dict[str, Any] = {
            "1": {
                "class_type": "UnetLoaderGGUF",
                "inputs": {"unet_name": cfg.comfyui_unet_name},
            },
            "2": {
                "class_type": clip_loader_node,
                "inputs": clip_inputs,
            },
            "3": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": cfg.comfyui_vae_name},
            },
            "4": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": prompt, "clip": ["2", 0]},
            },
            "5": {
                "class_type": "CLIPTextEncode",
                "inputs": {
                    "text": "blurry, distorted, low quality, jittery motion, watermark, text overlay",
                    "clip": ["2", 0],
                },
            },
            "6": {
                "class_type": "Wan22ImageToVideoLatent",
                "inputs": {
                    "vae": ["3", 0],
                    "width": cfg.comfyui_width,
                    "height": cfg.comfyui_height,
                    "length": frames,
                    "batch_size": 1,
                },
            },
            "7": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["1", 0],
                    "positive": ["4", 0],
                    "negative": ["5", 0],
                    "latent_image": ["6", 0],
                    "seed": seed,
                    "steps": cfg.comfyui_steps,
                    "cfg": cfg.comfyui_cfg,
                    "sampler_name": "uni_pc",
                    "scheduler": "simple",
                    "denoise": 1.0,
                },
            },
            "8": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["7", 0], "vae": ["3", 0]},
            },
            "9": {
                "class_type": "CreateVideo",
                "inputs": {"images": ["8", 0], "fps": cfg.comfyui_fps},
            },
            "10": {
                "class_type": "SaveVideo",
                "inputs": {
                    "video": ["9", 0],
                    "filename_prefix": f"movie_ai_scene_{scene_number}",
                    "format": "auto",
                    "codec": "auto",
                },
            },
        }
        if image_name:
            workflow["11"] = {
                "class_type": "LoadImage",
                "inputs": {"image": image_name},
            }
            workflow["6"]["inputs"]["start_image"] = ["11", 0]
        return workflow

    def _queue_prompt(self, base_url: str, workflow: dict[str, Any]) -> str:
        resp = requests.post(
            f"{base_url}/prompt",
            json={"prompt": workflow},
            timeout=30,
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"ComfyUI rejected workflow (HTTP {resp.status_code}): {resp.text[:400]}")
        body = resp.json()
        prompt_id = body.get("prompt_id")
        if not prompt_id:
            raise RuntimeError(f"ComfyUI did not return prompt_id: {body}")
        return str(prompt_id)

    def _poll_history(
        self,
        base_url: str,
        prompt_id: str,
        poll_interval: int,
        max_attempts: int,
    ) -> dict[str, str]:
        for _ in range(max_attempts):
            time.sleep(poll_interval)
            resp = requests.get(f"{base_url}/history/{prompt_id}", timeout=30)
            resp.raise_for_status()
            history = resp.json()
            entry = history.get(prompt_id)
            if not entry:
                continue
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI execution error: {status}")
            outputs = entry.get("outputs", {})
            for node_out in outputs.values():
                if not isinstance(node_out, dict):
                    continue
                for bucket in ("videos", "gifs", "images"):
                    items = node_out.get(bucket) or []
                    for item in items:
                        if isinstance(item, dict) and item.get("filename"):
                            fname = str(item["filename"])
                            if bucket in ("videos", "gifs") or fname.lower().endswith((".mp4", ".webm", ".mov", ".mkv")):
                                return {
                                    "filename": fname,
                                    "subfolder": str(item.get("subfolder", "")),
                                    "type": str(item.get("type", "output")),
                                }
        raise RuntimeError(f"ComfyUI job {prompt_id} timed out after {max_attempts * poll_interval}s")

    def _download_output(
        self,
        base_url: str,
        video_info: dict[str, str],
        output_dir: Path,
        scene_number: int,
    ) -> str:
        resp = requests.get(
            f"{base_url}/view",
            params=video_info,
            timeout=120,
        )
        resp.raise_for_status()
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"scene_{scene_number}_video.mp4"
        out_path.write_bytes(resp.content)
        return str(out_path)
