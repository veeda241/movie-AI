from __future__ import annotations

import importlib.util
from typing import Any

from core.config import ImageConfig


class LocalDiffusersImageProvider:
    """Runs SDXL locally via Diffusers with low-VRAM offloading support (e.g. RTX 3050 6GB)."""

    name = "local_diffusers"

    def __init__(self, config: ImageConfig | None = None) -> None:
        self.config = config or ImageConfig.from_env()
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        self._pipeline: Any | None = None

    def is_available(self) -> bool:
        return bool(importlib.util.find_spec("diffusers") and importlib.util.find_spec("torch"))

    def generate(
        self,
        prompt: str,
        scene_number: int,
        *,
        negative_prompt: str = "",
        seed: int | None = None,
    ) -> str:
        try:
            import torch
            from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, StableDiffusionXLPipeline
        except ImportError as exc:
            raise RuntimeError(
                "Local Diffusers image generation needs optional dependencies. Install with "
                "`pip install -r requirements-model.txt`."
            ) from exc

        if self._pipeline is None:
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            vae = None
            if self.config.vae_id:
                vae = AutoencoderKL.from_pretrained(self.config.vae_id, torch_dtype=dtype)

            pipe = StableDiffusionXLPipeline.from_pretrained(
                self.config.model_id,
                vae=vae,
                torch_dtype=dtype,
                use_safetensors=True,
            )
            if self.config.scheduler.lower() in {"dpm-solver++", "dpmpp", "dpm"}:
                pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                    pipe.scheduler.config,
                    algorithm_type="dpmsolver++",
                )
            if self.config.lora_path:
                pipe.load_lora_weights(self.config.lora_path)

            if torch.cuda.is_available():
                pipe.enable_attention_slicing()
                if self.config.low_vram_offload and hasattr(pipe, "enable_model_cpu_offload"):
                    pipe.enable_model_cpu_offload()
                else:
                    pipe = pipe.to("cuda")
            else:
                pipe = pipe.to("cpu")

            self._pipeline = pipe

        generator = None
        if seed is not None:
            device = "cuda" if getattr(self._pipeline.device, "type", "cpu") == "cuda" else "cpu"
            generator = torch.Generator(device=device).manual_seed(seed)

        image = self._pipeline(
            prompt=prompt,
            negative_prompt=negative_prompt or self.config.negative_prompt,
            width=self.config.width,
            height=self.config.height,
            num_inference_steps=self.config.num_inference_steps,
            guidance_scale=self.config.guidance_scale,
            generator=generator,
        ).images[0]

        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.config.output_dir / f"scene_{scene_number}_keyframe.png"
        image.save(out_path)
        return str(out_path)
