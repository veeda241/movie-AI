from __future__ import annotations

import asyncio

from core.llm import LLMClient
from core.schemas import CameraPlan, ProductionBible, SceneBeat, ScriptBlock


class CinematographerAgent:
    """Designs per-scene CameraPlan (shots + I2V motion prompt) anchored to the ProductionBible."""

    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm or LLMClient()

    def _build_scene_prompt(
        self,
        script: ScriptBlock,
        beat: SceneBeat | None = None,
        bible: ProductionBible | None = None,
    ) -> str:
        bible_text = f"Production Bible Style: {bible.style_prompt_fragment(beat.characters_present if beat else None)}\n" if bible else ""
        beat_text = f"Beat: {beat.model_dump_json()}\n" if beat else ""
        return (
            "You are a cinematographer preparing an Image-to-Video (I2V) shot plan.\n"
            f"{bible_text}{beat_text}"
            f"Scene Script:\n{script.model_dump_json()}\n\n"
            "Return a CameraPlan JSON object with:\n"
            "- scene_number (int)\n"
            "- shots: 3 to 5 ShotSpec objects with shot_type, angle, lens, camera_movement, duration_sec (>0)\n"
            "- motion_prompt: vivid camera & subject motion description suitable for I2V video generation."
        )

    def run_scene(
        self,
        script: ScriptBlock,
        beat: SceneBeat | None = None,
        bible: ProductionBible | None = None,
    ) -> CameraPlan:
        plan: CameraPlan = self.llm.generate_json(
            self._build_scene_prompt(script, beat, bible),
            schema=CameraPlan,
        )
        return plan.model_copy(update={"scene_number": script.scene_number})

    async def arun_scene(
        self,
        script: ScriptBlock,
        beat: SceneBeat | None = None,
        bible: ProductionBible | None = None,
        semaphore: asyncio.Semaphore | None = None,
    ) -> CameraPlan:
        plan: CameraPlan = await self.llm.agenerate_json(
            self._build_scene_prompt(script, beat, bible),
            schema=CameraPlan,
            semaphore=semaphore,
        )
        return plan.model_copy(update={"scene_number": script.scene_number})
