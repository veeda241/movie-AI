from __future__ import annotations

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from agents.audio import AudioAgent
from agents.cinematographer import CinematographerAgent
from agents.director import DirectorAgent
from agents.editor import EditorAgent
from agents.screenwriter import ScreenwriterAgent
from assembly.ffmpeg_stitcher import AssemblyEngine
from core.config import PipelineConfig
from core.llm import LLMClient
from core.schemas import (
    AudioPlan,
    CameraPlan,
    EditDecision,
    ProjectState,
    ScenePacket,
    ScriptBlock,
    StageStatus,
    build_image_prompt,
    build_video_prompt,
)
from core.state import RegenStage, StateStore
from providers import (
    AudioProvider,
    ImageProvider,
    VideoProvider,
    build_audio_provider,
    build_image_provider,
    build_video_provider,
)
from providers.image.local_pillow import seed_from_prompt

ProgressCallback = Callable[[str], None]


class Orchestrator:
    """Async DAG orchestrator with checkpointing, mandatory I2V keyframes, parallel scenes, audio, and FFmpeg assembly."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        *,
        llm: LLMClient | None = None,
        image_provider: ImageProvider | None = None,
        video_provider: VideoProvider | None = None,
        audio_provider: AudioProvider | None = None,
        assembly_engine: AssemblyEngine | None = None,
    ) -> None:
        self.config = config or PipelineConfig.from_env()
        self.output_dir = Path(self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.state_store = StateStore(self.output_dir)

        self.llm = llm or LLMClient(self.config.llm)
        self.director = DirectorAgent(self.llm)
        self.screenwriter = ScreenwriterAgent(self.llm)
        self.cinematographer = CinematographerAgent(self.llm)
        self.audio_agent = AudioAgent(self.llm)
        self.editor = EditorAgent(self.llm)

        self.image_provider = image_provider or build_image_provider(self.config.image)
        self.video_provider = video_provider or build_video_provider(self.config.video)
        self.audio_provider = audio_provider or build_audio_provider(self.config.audio)
        self.assembly_engine = assembly_engine or AssemblyEngine(self.config.assembly)

        self.last_state: ProjectState | None = None
        self.last_organizer_output: dict[str, Any] = {}

    def run(
        self,
        movie_idea: str,
        progress_callback: ProgressCallback | None = None,
        *,
        resume: bool = False,
        approve_keyframes: bool = False,
    ) -> ProjectState:
        coro = self.arun(
            movie_idea,
            progress_callback=progress_callback,
            resume=resume,
            approve_keyframes=approve_keyframes,
        )
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        with ThreadPoolExecutor(max_workers=1) as executor:
            return executor.submit(asyncio.run, coro).result()

    async def arun(
        self,
        movie_idea: str,
        progress_callback: ProgressCallback | None = None,
        *,
        resume: bool = False,
        approve_keyframes: bool = False,
    ) -> ProjectState:
        idea = movie_idea.strip()
        state = self._init_or_load_state(idea, resume=resume)
        if approve_keyframes:
            for pkt in state.scenes.values():
                if pkt.image_path and Path(pkt.image_path).exists():
                    pkt.keyframe_approved = True
            self.state_store.save_checkpoint(state)

        sem = asyncio.Semaphore(max(1, self.config.max_concurrency))

        try:
            # Stage 1: Story & Production Bible (sequential)
            await self._stage_story_and_bible(state, sem, progress_callback)

            # Stage 2: Per-Scene Planning (parallel Cinematographer + AudioAgent)
            await self._stage_scene_planning(state, sem, progress_callback)

            # Stage 2b: Edit Plan (movie-wide pacing/durations/transitions before media render)
            await self._stage_edit_plan(state, sem, progress_callback)

            # Stage 3: Keyframe Generation (parallel, mandatory I2V anchor)
            await self._stage_keyframes(state, sem, progress_callback)

            # Optional Keyframe Approval Gate
            if self.config.require_keyframe_review and any(
                not p.keyframe_approved for p in state.ordered_scenes()
            ):
                state.stages["keyframes"] = StageStatus.AWAITING_REVIEW
                self.state_store.save_checkpoint(state)
                self._finish_refs(state)
                self._emit(
                    progress_callback,
                    "[Gate] Keyframes ready for review. Approve them to continue to I2V video rendering.",
                )
                return state

            # Stage 4: I2V Video & Voice Synthesis (parallel)
            await self._stage_media_generation(state, sem, progress_callback)

            # Stage 5: Final FFmpeg Assembly
            await self._stage_assembly(state, progress_callback)

            self._finish_refs(state)
            self._emit(progress_callback, "[Done] Pipeline complete")
            return state
        except Exception as exc:
            state.error = str(exc)
            # Only overwrite project_state.json if this run made progress (avoids clobbering a prior good checkpoint on auth errors)
            if state.bible is not None or state.beats:
                self.state_store.save_checkpoint(state)
            self._finish_refs(state)
            raise

    def regenerate_scene(
        self,
        scene_number: int,
        from_stage: RegenStage = "keyframe",
        progress_callback: ProgressCallback | None = None,
    ) -> ProjectState:
        state = self.state_store.load()
        if state is None:
            raise RuntimeError("No checkpointed project_state.json found to regenerate from.")
        self._emit(progress_callback, f"[Regen] Invalidating scene {scene_number} from '{from_stage}'")
        self.state_store.invalidate_scene(state, scene_number, from_stage=from_stage)
        return self.run(
            state.movie_idea,
            progress_callback=progress_callback,
            resume=True,
            approve_keyframes=(from_stage in {"video", "audio", "assembly"}),
        )

    def _init_or_load_state(self, movie_idea: str, *, resume: bool) -> ProjectState:
        if resume:
            existing = self.state_store.load()
            if existing is not None:
                if movie_idea and not existing.movie_idea:
                    existing.movie_idea = movie_idea
                existing.error = ""
                return existing
        if not movie_idea:
            raise ValueError("Movie idea must not be empty.")
        state = ProjectState(movie_idea=movie_idea)
        return state

    async def _stage_story_and_bible(
        self,
        state: ProjectState,
        sem: asyncio.Semaphore,
        cb: ProgressCallback | None,
    ) -> None:
        if state.bible is None or not state.beats:
            state.stages["story"] = StageStatus.RUNNING
            self._emit(cb, "[1/5] DirectorAgent: generating ProductionBible and scene beats")
            director_out = await self.director.arun(state.movie_idea, semaphore=sem)
            state.bible = director_out.bible
            state.beats = director_out.scenes
            self.state_store.save(state)
            self._emit(cb, f"[1/5] DirectorAgent done -> '{state.bible.title}' ({len(state.beats)} scenes)")

        if not state.scripts or len(state.scripts) < len(state.beats):
            self._emit(cb, "[1/5] ScreenwriterAgent: drafting scene scripts")
            script_blocks = await self.screenwriter.arun(state.beats, state.bible, semaphore=sem)
            state.scripts = {block.scene_number: block for block in script_blocks}
            # Ensure every beat has at least an empty ScriptBlock
            for beat in state.beats:
                state.scripts.setdefault(
                    beat.scene_number,
                    ScriptBlock(scene_number=beat.scene_number, setting=beat.setting),
                )
            self.state_store.save(state)
            self._emit(cb, "[1/5] ScreenwriterAgent done")

        state.stages["story"] = StageStatus.COMPLETED
        self.state_store.save(state)

    async def _stage_scene_planning(
        self,
        state: ProjectState,
        sem: asyncio.Semaphore,
        cb: ProgressCallback | None,
    ) -> None:
        pending_beats = [
            b
            for b in state.beats
            if b.scene_number not in state.camera_plans or b.scene_number not in state.audio_plans
        ]
        if not pending_beats:
            state.stages["planning"] = StageStatus.COMPLETED
            return

        state.stages["planning"] = StageStatus.RUNNING
        self._emit(cb, f"[2/5] Planning {len(pending_beats)} scenes in parallel (camera + audio)")

        async def _plan_one(beat: Any) -> None:
            sn = beat.scene_number
            script = state.scripts[sn]
            tasks: list[Any] = []
            need_cam = sn not in state.camera_plans
            need_aud = sn not in state.audio_plans
            if need_cam:
                tasks.append(self.cinematographer.arun_scene(script, beat, state.bible, semaphore=sem))
            if need_aud:
                tasks.append(self.audio_agent.arun_scene(script, beat, state.bible, semaphore=sem))
            results = await asyncio.gather(*tasks)
            idx = 0
            if need_cam:
                cam_plan: CameraPlan = results[idx]
                state.camera_plans[sn] = cam_plan
                idx += 1
            if need_aud:
                aud_plan: AudioPlan = results[idx]
                state.audio_plans[sn] = aud_plan
            self._emit(cb, f"[2/5] Scene {sn}: camera + audio plan ready")

        await asyncio.gather(*(_plan_one(beat) for beat in pending_beats))
        state.stages["planning"] = StageStatus.COMPLETED
        self.state_store.save(state)

    async def _stage_edit_plan(
        self,
        state: ProjectState,
        sem: asyncio.Semaphore,
        cb: ProgressCallback | None,
    ) -> None:
        if state.edit_plan is None:
            self._emit(cb, "[2/5] EditorAgent: building cut list, pacing & transitions")
            scripts_list = [state.scripts[b.scene_number] for b in state.beats if b.scene_number in state.scripts]
            cams_list = [state.camera_plans[b.scene_number] for b in state.beats if b.scene_number in state.camera_plans]
            state.edit_plan = await self.editor.arun(state.beats, scripts_list, cams_list, semaphore=sem)

        decisions_by_scene: dict[int, EditDecision] = {
            d.scene_number: d for d in state.edit_plan.decisions
        }
        for idx, beat in enumerate(state.beats, start=1):
            sn = beat.scene_number
            existing = state.scenes.get(sn)
            decision = decisions_by_scene.get(
                sn,
                EditDecision(scene_number=sn, order=idx, transition_type="fade", pacing=beat.pacing or "medium", duration_sec=4.0),
            )
            packet = ScenePacket(
                scene_number=sn,
                title=beat.title,
                mood=beat.mood,
                setting=beat.setting,
                beat=beat,
                script=state.scripts.get(sn),
                camera_plan=state.camera_plans.get(sn),
                audio_plan=state.audio_plans.get(sn),
                edit_decision=decision,
                image_path=existing.image_path if existing else "",
                video_path=existing.video_path if existing else "",
                audio_path=existing.audio_path if existing else "",
                keyframe_approved=existing.keyframe_approved if existing else False,
                status=existing.status if existing else StageStatus.PENDING,
            )
            packet.image_prompt = build_image_prompt(packet, state.bible)
            packet.video_prompt = build_video_prompt(packet, state.bible)
            state.scenes[sn] = packet

        self.state_store.save_checkpoint(state)
        self._emit(
            cb,
            f"[2/5] EditPlan ready -> {len(state.scenes)} scenes, total runtime {state.edit_plan.total_runtime_sec:.1f}s",
        )

    async def _stage_keyframes(
        self,
        state: ProjectState,
        sem: asyncio.Semaphore,
        cb: ProgressCallback | None,
    ) -> None:
        ordered = state.ordered_scenes()
        missing = [p for p in ordered if not (p.image_path and Path(p.image_path).exists())]
        if not missing:
            state.stages["keyframes"] = StageStatus.COMPLETED
            return

        state.stages["keyframes"] = StageStatus.RUNNING
        self._emit(cb, f"[3/5] Generating {len(missing)} keyframes in parallel (I2V anchors)")
        negative = state.bible.global_negative_prompt if state.bible else ""

        async def _gen_keyframe(packet: ScenePacket) -> None:
            async with sem:
                seed = seed_from_prompt(packet.image_prompt, packet.scene_number)
                path = await asyncio.to_thread(
                    self.image_provider.generate,
                    packet.image_prompt,
                    packet.scene_number,
                    negative_prompt=negative,
                    seed=seed,
                )
                packet.image_path = path
                if not self.config.require_keyframe_review:
                    packet.keyframe_approved = True
                self.state_store.save_scene_packet(packet)
                self._emit(cb, f"[3/5] Scene {packet.scene_number}: keyframe saved -> {path}")

        await asyncio.gather(*(_gen_keyframe(p) for p in missing))
        state.stages["keyframes"] = StageStatus.COMPLETED
        self.state_store.save_checkpoint(state)

    async def _stage_media_generation(
        self,
        state: ProjectState,
        sem: asyncio.Semaphore,
        cb: ProgressCallback | None,
    ) -> None:
        ordered = state.ordered_scenes()
        state.stages["media"] = StageStatus.RUNNING
        self._emit(cb, f"[4/5] Rendering I2V videos & audio for {len(ordered)} scenes in parallel")

        async def _render_scene(packet: ScenePacket) -> None:
            duration = packet.edit_decision.duration_sec if packet.edit_decision else 4.0
            need_video = not (packet.video_path and Path(packet.video_path).exists())
            need_audio = (
                self.config.enable_audio
                and self.audio_provider.is_available()
                and not (packet.audio_path and Path(packet.audio_path).exists())
            )
            if not need_video and not need_audio:
                packet.status = StageStatus.COMPLETED
                return

            packet.status = StageStatus.RUNNING
            async with sem:
                tasks: list[Any] = []
                if need_video:
                    tasks.append(
                        asyncio.to_thread(
                            self.video_provider.generate,
                            packet.video_prompt,
                            packet.scene_number,
                            keyframe_path=packet.image_path,
                            duration_sec=duration,
                        )
                    )
                if need_audio:
                    aud_plan = packet.audio_plan or AudioPlan(scene_number=packet.scene_number)
                    tasks.append(
                        self.audio_provider.generate(
                            aud_plan,
                            packet.scene_number,
                            duration_sec=duration,
                        )
                    )
                results = await asyncio.gather(*tasks)
                idx = 0
                if need_video:
                    packet.video_path = str(results[idx] or "")
                    idx += 1
                    self._emit(
                        cb,
                        f"[4/5] Scene {packet.scene_number}: video -> {packet.video_path or 'none'}",
                    )
                if need_audio:
                    packet.audio_path = str(results[idx] or "")
                    self._emit(
                        cb,
                        f"[4/5] Scene {packet.scene_number}: audio -> {packet.audio_path or 'none'}",
                    )
            packet.status = StageStatus.COMPLETED if packet.video_path else StageStatus.FAILED
            self.state_store.save_scene_packet(packet)

        await asyncio.gather(*(_render_scene(p) for p in ordered))
        state.stages["media"] = StageStatus.COMPLETED
        self.state_store.save_checkpoint(state)

    async def _stage_assembly(
        self,
        state: ProjectState,
        cb: ProgressCallback | None,
    ) -> None:
        if not self.config.enable_assembly:
            state.stages["assembly"] = StageStatus.SKIPPED
            self.state_store.save(state)
            return

        if state.final_movie_path and Path(state.final_movie_path).exists():
            state.stages["assembly"] = StageStatus.COMPLETED
            return

        ordered = state.ordered_scenes()
        if not any(p.video_path and Path(p.video_path).exists() for p in ordered):
            state.stages["assembly"] = StageStatus.SKIPPED
            self.state_store.save(state)
            self._emit(cb, "[5/5] Assembly skipped (no playable scene videos)")
            return

        state.stages["assembly"] = StageStatus.RUNNING
        self._emit(cb, "[5/5] AssemblyEngine: stitching clips, transitions & audio into final_movie.mp4")
        final_path = await asyncio.to_thread(self.assembly_engine.assemble, ordered)
        state.final_movie_path = final_path
        state.stages["assembly"] = StageStatus.COMPLETED
        self.state_store.save_checkpoint(state)
        self._emit(cb, f"[5/5] Final movie saved -> {final_path}")

    def _finish_refs(self, state: ProjectState) -> None:
        self.last_state = state
        ordered = state.ordered_scenes()
        edit_plan = state.edit_plan
        sequence = [
            {
                "scene_number": packet.scene_number,
                "title": packet.title,
                "order": packet.edit_decision.order if packet.edit_decision else idx,
                "duration_sec": packet.edit_decision.duration_sec if packet.edit_decision else 4.0,
                "transition_type": packet.edit_decision.transition_type if packet.edit_decision else "cut",
                "video_prompt": packet.video_prompt,
                "image_path": packet.image_path,
                "video_path": packet.video_path,
                "audio_path": packet.audio_path,
            }
            for idx, packet in enumerate(ordered, start=1)
        ]
        self.last_organizer_output = {
            "project_id": state.project_id,
            "title": state.bible.title if state.bible else "Untitled Movie",
            "sequence": sequence,
            "final_runtime_sec": (
                edit_plan.total_runtime_sec if edit_plan else sum(s["duration_sec"] for s in sequence)
            ),
            "style_notes": (
                edit_plan.style_notes if edit_plan else (state.bible.visual_style if state.bible else "")
            ),
            "final_movie_path": state.final_movie_path,
        }

    @staticmethod
    def _emit(cb: ProgressCallback | None, message: str) -> None:
        print(message, flush=True)
        if cb is not None:
            cb(message)
