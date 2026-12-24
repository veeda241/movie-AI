from __future__ import annotations

from typing import Any, cast

from huggingface_hub import InferenceClient

from core.config import ImageConfig


class HFSDXLImageProvider:
    """Generates keyframes remotely via Hugging Face InferenceClient (SDXL / Flux)."""

    name = "hf_sdxl"

    def __init__(self, config: ImageConfig | None = None) -> None:
        self.config = config or ImageConfig.from_env()
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

    def is_available(self) -> bool:
        return bool(self.config.hf_token.strip())

    def generate(
        self,
        prompt: str,
        scene_number: int,
        *,
        negative_prompt: str = "",
        seed: int | None = None,
    ) -> str:
        if not self.is_available():
            return ""

        client = InferenceClient(
            provider=cast(Any, self.config.hf_provider),
            api_key=self.config.hf_token.strip(),
            timeout=120,
        )
        image = client.text_to_image(
            prompt,
            model=self.config.model_id,
            negative_prompt=negative_prompt or self.config.negative_prompt,
            width=self.config.width,
            height=self.config.height,
            num_inference_steps=self.config.num_inference_steps,
            guidance_scale=self.config.guidance_scale,
            seed=seed,
        )
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.config.output_dir / f"scene_{scene_number}_keyframe.png"
        image.save(out_path)
        return str(out_path)
