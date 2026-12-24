from __future__ import annotations

import asyncio
import json

from core.llm import LLMClient
from core.schemas import CameraPlan, EditDecision, EditPlan, SceneBeat, ScriptBlock


class EditorAgent:
    """Produces a movie-level EditPlan with per-scene EditDecision durations, pacing, and transitions."""

    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm or LLMClient()

    def _build_prompt(
        self,
        beats: list[SceneBeat],
        scripts: list[ScriptBlock],
        camera_plans: list[CameraPlan],
    ) -> str:
        payload = {
            "beats": [b.model_dump(mode="json") for b in beats],
            "scripts": [s.model_dump(mode="json") for s in scripts],
            "camera_plans": [c.model_dump(mode="json") for c in camera_plans],
        }
        return (
            "You are a film editor assembling the final cut list.\n"
            f"Pipeline Data:\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
            "Return an EditPlan JSON object with:\n"
            "- decisions: list of EditDecision objects, one per scene, each with:\n"
            "  scene_number (int), order (int starting at 1), cut_points (list of floats), "
            "transition_type ('cut'|'fade'|'crossfade'|'dissolve'), pacing ('slow'|'medium'|'fast'), "
            "duration_sec (float > 0 for THIS scene only), notes (str)\n"
            "- total_runtime_sec (float: sum of decision duration_sec)\n"
            "- style_notes (str)."
        )

    def run(
        self,
        beats: list[SceneBeat],
        scripts: list[ScriptBlock],
        camera_plans: list[CameraPlan],
    ) -> EditPlan:
        plan: EditPlan = self.llm.generate_json(
            self._build_prompt(beats, scripts, camera_plans),
            schema=EditPlan,
        )
        return self._normalize_plan(plan, beats)

    async def arun(
        self,
        beats: list[SceneBeat],
        scripts: list[ScriptBlock],
        camera_plans: list[CameraPlan],
        semaphore: asyncio.Semaphore | None = None,
    ) -> EditPlan:
        plan: EditPlan = await self.llm.agenerate_json(
            self._build_prompt(beats, scripts, camera_plans),
            schema=EditPlan,
            semaphore=semaphore,
        )
        return self._normalize_plan(plan, beats)

    @staticmethod
    def _normalize_plan(plan: EditPlan, beats: list[SceneBeat]) -> EditPlan:
        by_scene = {d.scene_number: d for d in plan.decisions}
        decisions: list[EditDecision] = []
        for idx, beat in enumerate(beats, start=1):
            decision = by_scene.get(beat.scene_number)
            if decision is None:
                decision = EditDecision(
                    scene_number=beat.scene_number,
                    order=idx,
                    transition_type="fade",
                    pacing=beat.pacing or "medium",
                    duration_sec=4.0,
                )
            decisions.append(decision)
        decisions.sort(key=lambda d: (d.order, d.scene_number))
        total = round(sum(d.duration_sec for d in decisions), 3)
        return plan.model_copy(update={"decisions": decisions, "total_runtime_sec": total})
