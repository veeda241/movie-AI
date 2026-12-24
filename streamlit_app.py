from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import streamlit as st

from core.config import (
    AssemblyConfig,
    AudioConfig,
    ImageConfig,
    LLMConfig,
    PipelineConfig,
    VideoConfig,
)
from core.schemas import ProjectState, ScenePacket, StageStatus
from core.state import RegenStage, StateStore
from pipeline.orchestrator import Orchestrator

APP_TITLE = "Movie AI Studio"
APP_SUBTITLE = (
    "Event-driven, schema-validated Image-to-Video (I2V) pipeline with ProductionBible, "
    "parallel scene generation, audio synthesis, checkpointing, and FFmpeg final assembly."
)
OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def _ensure_state() -> None:
    if "project_state" not in st.session_state:
        st.session_state.project_state = None
    if "organizer_output" not in st.session_state:
        st.session_state.organizer_output = {}
    if "processing_log" not in st.session_state:
        st.session_state.processing_log = []
    if "movie_idea" not in st.session_state:
        st.session_state.movie_idea = ""
    if "last_error" not in st.session_state:
        st.session_state.last_error = ""


def _missing_env_vars() -> list[str]:
    return [name for name in ("HF_TOKEN",) if not os.environ.get(name, "").strip()]


def _build_config(
    *,
    image_provider: str,
    video_provider: str,
    audio_provider: str,
    max_concurrency: int,
    require_review: bool,
    enable_audio: bool,
    enable_assembly: bool,
    llm_base_url: str = "",
    hf_token: str = "",
    hf_text_model: str = "",
    minimax_api_key: str = "",
    colibri_base_url: str = "",
    comfyui_url: str = "",
) -> PipelineConfig:
    llm = LLMConfig.from_env()
    img = ImageConfig.from_env()
    vid = VideoConfig.from_env()
    aud = AudioConfig.from_env()
    asm = AssemblyConfig.from_env()
    eff_base = llm_base_url.strip() or llm.base_url
    eff_hf = hf_token.strip() or llm.api_key
    eff_model = hf_text_model.strip() or llm.model
    eff_mm = minimax_api_key.strip() or vid.minimax_api_key
    eff_colibri = colibri_base_url.strip() or img.colibri_base_url
    eff_comfy = comfyui_url.strip() or vid.comfyui_url
    return PipelineConfig(
        output_dir=OUTPUT_DIR,
        max_concurrency=max_concurrency,
        require_keyframe_review=require_review,
        enable_audio=enable_audio,
        enable_assembly=enable_assembly,
        llm=LLMConfig(**{**llm.__dict__, "base_url": eff_base.rstrip("/"), "api_key": eff_hf, "model": eff_model}),
        image=ImageConfig(**{**img.__dict__, "provider": image_provider, "hf_token": eff_hf, "colibri_base_url": eff_colibri.rstrip("/"), "output_dir": OUTPUT_DIR / "images"}),
        video=VideoConfig(**{**vid.__dict__, "provider": video_provider, "hf_token": eff_hf, "minimax_api_key": eff_mm, "comfyui_url": eff_comfy.rstrip("/"), "output_dir": OUTPUT_DIR / "videos"}),
        audio=AudioConfig(**{**aud.__dict__, "provider": audio_provider, "output_dir": OUTPUT_DIR / "audio"}),
        assembly=AssemblyConfig(**{**asm.__dict__, "output_dir": OUTPUT_DIR}),
    )


def _read_json_file(file_path: Path) -> Any:
    if not file_path.exists():
        return None
    try:
        return json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        st.warning(f"Failed to parse JSON from '{file_path}': {exc}")
        return None


def _render_bible(state: ProjectState) -> None:
    if not state.bible:
        return
    bible = state.bible
    with st.expander(f"Production Bible — {bible.title}", expanded=True):
        st.write(f"**Logline:** {bible.logline or state.movie_idea}")
        c1, c2, c3 = st.columns(3)
        c1.write(f"**Visual style:** {bible.visual_style}")
        c2.write(f"**Lighting:** {bible.lighting_style}")
        c3.write(f"**Aspect ratio:** {bible.aspect_ratio}")
        if bible.color_palette:
            st.write("**Color palette:** " + ", ".join(bible.color_palette))
        if bible.characters:
            st.markdown("**Characters**")
            st.json([c.model_dump(mode="json") for c in bible.characters])


def _render_summary(state: ProjectState) -> None:
    ordered = state.ordered_scenes()
    runtime = state.edit_plan.total_runtime_sec if state.edit_plan else 0.0
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Scenes", len(ordered))
    col2.metric("Runtime", f"{runtime:.1f}s")
    col3.metric("Keyframes", sum(1 for p in ordered if p.image_path and Path(p.image_path).exists()))
    col4.metric("Videos", sum(1 for p in ordered if p.video_path and Path(p.video_path).exists()))

    if state.final_movie_path and Path(state.final_movie_path).exists():
        st.subheader("Final Assembled Movie")
        st.video(state.final_movie_path)
        st.caption(state.final_movie_path)

    if state.edit_plan and state.edit_plan.style_notes:
        st.info(state.edit_plan.style_notes)


def _render_scene_packet(packet: ScenePacket, config: PipelineConfig) -> None:
    with st.expander(f"Scene {packet.scene_number}: {packet.title} [{packet.status.value}]", expanded=True):
        left, right = st.columns([1.2, 1])

        with left:
            st.write(f"**Mood:** {packet.mood}  |  **Setting:** {packet.setting}")
            if packet.edit_decision:
                st.write(
                    f"**Edit:** order {packet.edit_decision.order}, "
                    f"{packet.edit_decision.duration_sec:.1f}s, "
                    f"{packet.edit_decision.pacing} pacing, "
                    f"{packet.edit_decision.transition_type} transition"
                )
            st.write(f"**Image prompt:** {packet.image_prompt}")
            st.write(f"**Video (I2V motion) prompt:** {packet.video_prompt}")

            b1, b2, b3 = st.columns(3)
            if b1.button("Regen keyframe", key=f"rk_{packet.scene_number}", use_container_width=True):
                _trigger_regen(config, packet.scene_number, "keyframe")
            if b2.button("Regen video", key=f"rv_{packet.scene_number}", use_container_width=True):
                _trigger_regen(config, packet.scene_number, "video")
            if b3.button("Regen audio", key=f"ra_{packet.scene_number}", use_container_width=True):
                _trigger_regen(config, packet.scene_number, "audio")

            if packet.script:
                st.markdown("**Script**")
                st.json(packet.script.model_dump(mode="json"))
            if packet.camera_plan:
                st.markdown("**Camera plan**")
                st.json(packet.camera_plan.model_dump(mode="json"))
            if packet.audio_plan:
                st.markdown("**Audio plan**")
                st.json(packet.audio_plan.model_dump(mode="json"))

        with right:
            st.subheader("Media")
            if packet.image_path and Path(packet.image_path).exists():
                st.image(packet.image_path, caption=f"Keyframe — {packet.image_path}", use_container_width=True)
            else:
                st.info("No keyframe generated yet.")

            if packet.video_path and Path(packet.video_path).exists():
                st.video(packet.video_path)
                st.caption(packet.video_path)
            else:
                st.info("No video generated yet.")

            if packet.audio_path and Path(packet.audio_path).exists():
                st.audio(packet.audio_path)
                st.caption(packet.audio_path)

            with st.expander("Raw packet JSON", expanded=False):
                st.json(packet.to_dict())


def _trigger_regen(config: PipelineConfig, scene_number: int, from_stage: RegenStage) -> None:
    st.session_state.processing_log = []
    progress_log = st.session_state.processing_log

    def update(msg: str) -> None:
        progress_log.append(msg)

    try:
        orch = Orchestrator(config=config)
        state = orch.regenerate_scene(scene_number, from_stage=from_stage, progress_callback=update)
        st.session_state.project_state = state
        st.session_state.organizer_output = orch.last_organizer_output
        st.session_state.last_error = ""
        st.rerun()
    except Exception as exc:
        st.session_state.last_error = str(exc)


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    _ensure_state()

    st.title(APP_TITLE)
    st.write(APP_SUBTITLE)

    with st.sidebar:
        st.header("Pipeline Settings")
        llm_backend = st.selectbox("LLM backend", ["Hugging Face Router", "Local Colibri (v2.4.0)"])
        image_provider = st.selectbox(
            "Image provider",
            ["auto", "colibri_image", "hf_sdxl", "local_diffusers", "local_pillow"],
        )
        video_provider = st.selectbox(
            "Video provider",
            ["auto", "comfyui_wan", "minimax", "hf_wan", "local_ffmpeg"],
        )
        audio_provider = st.selectbox("Audio provider", ["auto", "edge_tts", "local_silence"])
        max_concurrency = st.slider("Max parallel scenes", min_value=1, max_value=6, value=3)
        require_review = st.checkbox("Pause for keyframe review before I2V", value=False)
        enable_audio = st.checkbox("Generate audio / TTS", value=True)
        enable_assembly = st.checkbox("Assemble final_movie.mp4 (FFmpeg)", value=True)

        st.divider()
        st.subheader("Endpoints & API Keys (session only)")
        is_colibri_llm = llm_backend.startswith("Local Colibri")
        default_llm_url = "http://127.0.0.1:8080/v1" if is_colibri_llm else os.environ.get("HF_ROUTER_URL", "https://router.huggingface.co/v1")
        default_llm_model = os.environ.get("HF_TEXT_MODEL", "bonsai-9b" if is_colibri_llm else "meta-llama/Llama-3.1-8B-Instruct")
        llm_base_url_input = st.text_input(
            "LLM Base URL",
            value=default_llm_url,
            key=f"llm_url_{'colibri' if is_colibri_llm else 'hf'}",
        )
        hf_token_input = st.text_input(
            "HF_TOKEN" if not is_colibri_llm else "API Key (optional for Colibri)",
            value=os.environ.get("HF_TOKEN", "") if not is_colibri_llm else "colibri-local",
            type="password",
            help="Needs 'Make calls to Inference Providers' permission for Hugging Face.",
            key=f"llm_key_{'colibri' if is_colibri_llm else 'hf'}",
        )
        hf_model_input = st.text_input(
            "HF_TEXT_MODEL",
            value=default_llm_model,
            key=f"llm_model_{'colibri' if is_colibri_llm else 'hf'}",
        )
        colibri_url_input = st.text_input(
            "Colibri Image URL (Qwen-Image-2.1)",
            value=os.environ.get("COLIBRI_BASE_URL", "http://127.0.0.1:8080/v1"),
        )
        comfyui_url_input = st.text_input(
            "ComfyUI URL (Wan2.2 TI2V GGUF)",
            value=os.environ.get("COMFYUI_URL", "http://127.0.0.1:8000"),
        )
        minimax_key_input = st.text_input(
            "MINIMAX_API_KEY (optional)",
            value=os.environ.get("MINIMAX_API_KEY", ""),
            type="password",
        )
        if not is_colibri_llm and not hf_token_input.strip():
            st.warning("Missing environment variables: HF_TOKEN")
        if minimax_key_input.strip():
            st.success("MiniMax I2V: enabled")
        else:
            st.info("MINIMAX_API_KEY unset (will use ComfyUI Wan2.2 / HF Wan / local FFmpeg I2V).")

        store = StateStore(OUTPUT_DIR)
        if store.exists() and st.button("Load checkpoint", use_container_width=True):
            loaded = store.load()
            if loaded is not None:
                st.session_state.project_state = loaded
                st.session_state.movie_idea = loaded.movie_idea
                st.rerun()

        if st.button("Clear results", use_container_width=True):
            st.session_state.project_state = None
            st.session_state.organizer_output = {}
            st.session_state.processing_log = []
            st.session_state.last_error = ""
            st.session_state.movie_idea = ""
            st.rerun()

    config = _build_config(
        image_provider=image_provider,
        video_provider=video_provider,
        audio_provider=audio_provider,
        max_concurrency=max_concurrency,
        require_review=require_review,
        enable_audio=enable_audio,
        enable_assembly=enable_assembly,
        llm_base_url=llm_base_url_input,
        hf_token=hf_token_input,
        hf_text_model=hf_model_input,
        minimax_api_key=minimax_key_input,
        colibri_base_url=colibri_url_input,
        comfyui_url=comfyui_url_input,
    )

    st.session_state.movie_idea = st.text_area(
        "Movie idea",
        value=st.session_state.movie_idea,
        height=120,
        placeholder="A disgraced astronaut returns to Earth to uncover why the moon is broadcasting her childhood memories.",
    )

    run_clicked = st.button("Generate movie", type="primary", use_container_width=True)

    st.subheader("Agent Processing")
    status_placeholder = st.empty()
    log_placeholder = st.empty()
    if st.session_state.processing_log:
        status_placeholder.info(st.session_state.processing_log[-1])
        log_placeholder.code("\n".join(st.session_state.processing_log), language="text")
    else:
        status_placeholder.caption("Pipeline status and parallel stage logs will appear here.")

    if run_clicked:
        idea = st.session_state.movie_idea.strip()
        if not idea:
            st.session_state.last_error = "Enter a movie idea before running the pipeline."
        else:
            st.session_state.last_error = ""
            st.session_state.processing_log = []
            progress_log = st.session_state.processing_log

            def update_progress(message: str) -> None:
                progress_log.append(message)
                status_placeholder.info(message)
                log_placeholder.code("\n".join(progress_log), language="text")

            with st.spinner("Running async DAG pipeline..."):
                try:
                    orch = Orchestrator(config=config)
                    state = orch.run(idea, progress_callback=update_progress)
                    st.session_state.project_state = state
                    st.session_state.organizer_output = orch.last_organizer_output
                except Exception as exc:
                    st.session_state.last_error = str(exc)
                    update_progress(f"Pipeline failed: {exc}")

    if st.session_state.last_error:
        st.error(st.session_state.last_error)

    state: ProjectState | None = st.session_state.project_state
    if state is not None:
        if state.stages.get("keyframes") == StageStatus.AWAITING_REVIEW:
            st.warning("Keyframes are awaiting approval before video rendering.")
            if st.button("Approve keyframes & render videos", type="primary"):
                orch = Orchestrator(config=config)
                progress_log = st.session_state.processing_log

                def _cb(msg: str) -> None:
                    progress_log.append(msg)

                state = orch.run(
                    state.movie_idea,
                    progress_callback=_cb,
                    resume=True,
                    approve_keyframes=True,
                )
                st.session_state.project_state = state
                st.session_state.organizer_output = orch.last_organizer_output
                st.rerun()

        _render_summary(state)
        _render_bible(state)

        for packet in state.ordered_scenes():
            _render_scene_packet(packet, config)

        with st.expander("Sequence manifest & checkpoint JSON", expanded=False):
            st.json(st.session_state.organizer_output or {})
            checkpoint = _read_json_file(OUTPUT_DIR / "project_state.json")
            if checkpoint is not None:
                st.markdown("**project_state.json**")
                st.json(checkpoint)
    else:
        st.info("Run the pipeline (or load a checkpoint) to generate keyframes, I2V clips, audio, and final_movie.mp4.")


if __name__ == "__main__":
    main()
