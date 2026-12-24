from __future__ import annotations

import asyncio
import json

from core.llm import LLMClient
from core.schemas import ProductionBible, SceneBeat, ScriptBlock


class ScreenwriterAgent:
    """Writes structured ScriptBlocks aligned with the ProductionBible and SceneBeats."""

    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm or LLMClient()

    def _build_prompt(self, beats: list[SceneBeat], bible: ProductionBible | None = None) -> str:
        bible_section = (
            f"Production Bible:\n{bible.model_dump_json(indent=2)}\n\n" if bible is not None else ""
        )
        beats_json = json.dumps([b.model_dump(mode="json") for b in beats], ensure_ascii=False, indent=2)
        return (
            "You are a film screenwriter.\n"
            f"{bible_section}"
            f"Given these SceneBeats:\n{beats_json}\n\n"
            "Write a ScriptBlock for every scene. Return a JSON array where each element has: "
            "scene_number (int matching the beat), setting (str), action_lines (list of str), "
            "and dialogue (list of {character, line, emotion}). Keep character names consistent with the bible."
        )

    def run(self, beats: list[SceneBeat], bible: ProductionBible | None = None) -> list[ScriptBlock]:
        if not beats:
            raise ValueError("ScreenwriterAgent requires at least one SceneBeat.")
        return self.llm.generate_json(self._build_prompt(beats, bible), schema=list[ScriptBlock])

    async def arun(
        self,
        beats: list[SceneBeat],
        bible: ProductionBible | None = None,
        semaphore: asyncio.Semaphore | None = None,
    ) -> list[ScriptBlock]:
        if not beats:
            raise ValueError("ScreenwriterAgent requires at least one SceneBeat.")
        return await self.llm.agenerate_json(
            self._build_prompt(beats, bible),
            schema=list[ScriptBlock],
            semaphore=semaphore,
        )
