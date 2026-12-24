from __future__ import annotations

import asyncio

from core.llm import LLMClient
from core.schemas import AudioPlan, ProductionBible, SceneBeat, ScriptBlock


class AudioAgent:
    """Designs per-scene voiceover, SFX, ambience, and music cues."""

    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm or LLMClient()

    def _build_scene_prompt(
        self,
        script: ScriptBlock,
        beat: SceneBeat | None = None,
        bible: ProductionBible | None = None,
    ) -> str:
        voice_hints = ""
        if bible and bible.characters:
            hints = [f"{c.name}: {c.voice_hint}" for c in bible.characters if c.voice_hint]
            if hints:
                voice_hints = "Character voice hints: " + "; ".join(hints) + "\n"
        mood = f"Scene mood: {beat.mood}\n" if beat and beat.mood else ""
        return (
            "You are a film sound designer and voice director.\n"
            f"{mood}{voice_hints}"
            f"Scene Script:\n{script.model_dump_json()}\n\n"
            "Return an AudioPlan JSON object with:\n"
            "- scene_number (int)\n"
            "- voice_lines: list of {character, text, voice, start_sec}\n"
            "- cues: list of {cue_type ('sfx'|'ambience'|'music'), description, start_sec, duration_sec, volume (0..1)}\n"
            "- music_prompt: short score description matching the mood."
        )

    def run_scene(
        self,
        script: ScriptBlock,
        beat: SceneBeat | None = None,
        bible: ProductionBible | None = None,
    ) -> AudioPlan:
        plan: AudioPlan = self.llm.generate_json(
            self._build_scene_prompt(script, beat, bible),
            schema=AudioPlan,
        )
        return plan.model_copy(update={"scene_number": script.scene_number})

    async def arun_scene(
        self,
        script: ScriptBlock,
        beat: SceneBeat | None = None,
        bible: ProductionBible | None = None,
        semaphore: asyncio.Semaphore | None = None,
    ) -> AudioPlan:
        plan: AudioPlan = await self.llm.agenerate_json(
            self._build_scene_prompt(script, beat, bible),
            schema=AudioPlan,
            semaphore=semaphore,
        )
        return plan.model_copy(update={"scene_number": script.scene_number})
