from __future__ import annotations

import asyncio

from core.llm import LLMClient
from core.schemas import DirectorOutput


class DirectorAgent:
    """Produces a global ProductionBible and ordered SceneBeat list from a movie idea."""

    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm or LLMClient()

    def _build_prompt(self, movie_idea: str) -> str:
        return (
            f"You are an acclaimed film director. Given this movie idea:\n'{movie_idea}'\n\n"
            "Create:\n"
            "1. A cohesive 'bible' (ProductionBible) defining visual_style, color_palette (3-5 colors), "
            "lighting_style, aspect_ratio (default '16:9'), global_negative_prompt, title, logline, and "
            "characters (each with name, fixed visual appearance_tokens, wardrobe, and voice_hint).\n"
            "2. A 'scenes' array of 3 to 5 sequential SceneBeat objects covering setup, confrontation, "
            "and resolution. Each scene must include scene_number (starting at 1), title, mood, "
            "pacing (slow/medium/fast), arc_position, setting, characters_present, and visual_summary."
        )

    def run(self, movie_idea: str) -> DirectorOutput:
        idea = movie_idea.strip()
        if not idea:
            raise ValueError("Movie idea must not be empty.")
        output: DirectorOutput = self.llm.generate_json(self._build_prompt(idea), schema=DirectorOutput)
        if not output.scenes:
            raise ValueError("DirectorAgent returned zero scenes.")
        return output

    async def arun(self, movie_idea: str, semaphore: asyncio.Semaphore | None = None) -> DirectorOutput:
        idea = movie_idea.strip()
        if not idea:
            raise ValueError("Movie idea must not be empty.")
        output: DirectorOutput = await self.llm.agenerate_json(
            self._build_prompt(idea),
            schema=DirectorOutput,
            semaphore=semaphore,
        )
        if not output.scenes:
            raise ValueError("DirectorAgent returned zero scenes.")
        return output
