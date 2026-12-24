from __future__ import annotations

import asyncio
import json
import os
import time
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agents import (
    AudioAgent,
    CinematographerAgent,
    DirectorAgent,
    EditorAgent,
    ScreenwriterAgent,
)
from assembly.ffmpeg_stitcher import AssemblyEngine
from core.config import (
    AssemblyConfig,
    AudioConfig,
    ImageConfig,
    LLMConfig,
    ModelFamily,
    PipelineConfig,
    VideoConfig,
)
from core.llm import LLMClient, extract_json_block
from core.schemas import (
    AudioCue,
    AudioPlan,
    CameraPlan,
    CharacterSpec,
    DialogueLine,
    DirectorOutput,
    EditDecision,
    EditPlan,
    ProductionBible,
    SceneBeat,
    ScenePacket,
    ScriptBlock,
    ShotSpec,
    StageStatus,
    VoiceLine,
)
from core.state import StateStore
from core.schemas import (
    build_image_prompt,
    build_video_prompt,
)
from pipeline.orchestrator import Orchestrator
from providers.audio import LocalSilenceAudioProvider
from providers.image import (
    ColibriImageProvider,
    HFSDXLImageProvider,
    LocalDiffusersImageProvider,
    LocalPillowImageProvider,
)
from providers.video import (
    ComfyUIWanVideoProvider,
    HFWanVideoProvider,
    LocalFFmpegVideoProvider,
    MiniMaxI2VProvider,
)


def _sample_director_output() -> DirectorOutput:
    return DirectorOutput(
        bible=ProductionBible(
            title="Echoes of Mare Tranquillitatis",
            logline="A disgraced astronaut hears her childhood memories broadcast from the moon.",
            visual_style="anamorphic 35mm sci-fi noir",
            color_palette=["deep teal", "lunar silver", "warm amber"],
            lighting_style="high-contrast moonlight with warm console rim light",
            aspect_ratio="16:9",
            characters=[
                CharacterSpec(
                    name="Maya",
                    appearance_tokens="woman in her 30s, dark braided hair, faint scar over left eyebrow",
                    wardrobe="weathered charcoal flight jacket",
                    voice_hint="calm alto",
                )
            ],
        ),
        scenes=[
            SceneBeat(
                scene_number=1,
                title="The Signal",
                mood="mysterious",
                pacing="slow",
                arc_position="setup",
                setting="Abandoned lunar observatory, night",
                characters_present=["Maya"],
                visual_summary="Maya dusts off a dormant radio console bathed in pale moonlight.",
            ),
            SceneBeat(
                scene_number=2,
                title="The Broadcast",
                mood="tense",
                pacing="fast",
                arc_position="confrontation",
                setting="Rain-streaked mission control room",
                characters_present=["Maya"],
                visual_summary="Crimson warning lamps flash across Maya's face as static resolves into a child's voice.",
            ),
        ],
    )


def _sample_scripts() -> list[ScriptBlock]:
    return [
        ScriptBlock(
            scene_number=1,
            setting="Abandoned lunar observatory, night",
            action_lines=["Dust drifts through silver beams.", "A green oscilloscope blooms to life."],
            dialogue=[DialogueLine(character="Maya", line="That frequency shouldn't exist.", emotion="awe")],
        ),
        ScriptBlock(
            scene_number=2,
            setting="Rain-streaked mission control room",
            action_lines=["Alarms strobe across glass."],
            dialogue=[DialogueLine(character="Maya", line="Don't cut the feed!", emotion="urgent")],
        ),
    ]


def _sample_camera_plan(sn: int) -> CameraPlan:
    return CameraPlan(
        scene_number=sn,
        shots=[
            ShotSpec(shot_type="wide", angle="low", lens="24mm", camera_movement="slow dolly", duration_sec=0.8),
            ShotSpec(shot_type="close-up", angle="eye-level", lens="85mm", camera_movement="subtle push-in", duration_sec=0.6),
        ],
        motion_prompt=f"Slow cinematic camera push into scene {sn} with drifting atmospheric particles.",
    )


def _sample_audio_plan(sn: int) -> AudioPlan:
    return AudioPlan(
        scene_number=sn,
        voice_lines=[VoiceLine(character="Maya", text=f"Scene {sn} voiceover line.", start_sec=0.0)],
        cues=[AudioCue(cue_type="ambience", description="low hum", start_sec=0.0, duration_sec=1.2, volume=0.4)],
        music_prompt="minimal ambient synth pulse",
    )


def _sample_edit_plan() -> EditPlan:
    return EditPlan(
        decisions=[
            EditDecision(
                scene_number=1,
                order=1,
                cut_points=[0.0, 0.8],
                transition_type="fade",
                pacing="slow",
                duration_sec=1.2,
            ),
            EditDecision(
                scene_number=2,
                order=2,
                cut_points=[0.0, 0.6],
                transition_type="cut",
                pacing="fast",
                duration_sec=1.0,
            ),
        ],
        total_runtime_sec=2.2,
        style_notes="Measured noir opening into sharp tension.",
    )


class _FakeLLM:
    """Deterministic fake LLM returning validated schema instances."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def generate_json(self, prompt: str, schema=None):
        self.calls.append(prompt[:40])
        if schema is DirectorOutput:
            return _sample_director_output()
        if schema == list[ScriptBlock]:
            return _sample_scripts()
        if schema is CameraPlan:
            sn = 1 if '"scene_number":1' in prompt or '"scene_number": 1' in prompt else 2
            return _sample_camera_plan(sn)
        if schema is AudioPlan:
            sn = 1 if '"scene_number":1' in prompt or '"scene_number": 1' in prompt else 2
            return _sample_audio_plan(sn)
        if schema is EditPlan:
            return _sample_edit_plan()
        raise AssertionError(f"Unexpected schema: {schema}")

    async def agenerate_json(self, prompt: str, schema=None, semaphore=None):
        if semaphore is not None:
            async with semaphore:
                await asyncio.sleep(0.01)
                return self.generate_json(prompt, schema)
        return self.generate_json(prompt, schema)


# ---------------------------------------------------------------------------
# Core tests: config, schemas, llm, state
# ---------------------------------------------------------------------------

def test_dynamic_env_config_loading(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HF_TEXT_MODEL", "custom/model-a")
    monkeypatch.setenv("MINIMAX_API_KEY", "")
    assert LLMConfig.from_env().model == "custom/model-a"
    assert VideoConfig.from_env().family == ModelFamily.WAN_I2V

    monkeypatch.setenv("HF_TEXT_MODEL", "custom/model-b")
    monkeypatch.setenv("MINIMAX_API_KEY", "mm_live")
    assert LLMConfig.from_env().model == "custom/model-b"
    assert VideoConfig.from_env().family == ModelFamily.MINIMAX_H3


def test_edit_decision_legacy_key_normalization_and_runtime_isolation():
    dec = EditDecision.model_validate({"scene_number": 1, "transition": "dissolve", "total_duration_sec": 3.5})
    assert dec.transition_type == "dissolve"
    assert dec.duration_sec == 3.5
    plan = EditPlan(decisions=[dec, EditDecision(scene_number=2, order=2, duration_sec=2.5)])
    assert plan.total_runtime_sec == 6.0
    assert plan.decisions[1].duration_sec == 2.5


def test_extract_json_block_ignores_prose_brackets():
    text = 'Note [1]: see the object below.\n{"scene_number": 1, "note": "array [a, b]"}\nThanks [2]!'
    block = extract_json_block(text)
    assert block is not None
    assert json.loads(block) == {"scene_number": 1, "note": "array [a, b]"}


def test_llm_client_retries_429_and_repairs_invalid_json(monkeypatch: pytest.MonkeyPatch):
    r429 = MagicMock(status_code=429, text="rate limit exceeded")
    r_bad = MagicMock(status_code=200)
    r_bad.json.return_value = {"choices": [{"message": {"content": "not json"}}]}
    r_ok = MagicMock(status_code=200)
    r_ok.json.return_value = {"choices": [{"message": {"content": '{"scene_number": 1, "shots": [], "motion_prompt": "pan"}'}}]}
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    with patch("core.llm.requests.post", side_effect=[r429, r_bad, r_ok]), patch(
        "core.llm.time.sleep"
    ) as sleep_mock:
        plan = LLMClient().generate_json("make camera plan", schema=CameraPlan)
    assert isinstance(plan, CameraPlan)
    assert plan.motion_prompt == "pan"
    assert sleep_mock.call_count == 1


def test_state_store_checkpoint_and_single_scene_invalidation(tmp_path: Path):
    store = StateStore(tmp_path)
    out = _sample_director_output()
    p1 = ScenePacket(scene_number=1, title="One", image_path="k1.png", video_path="v1.mp4", audio_path="a1.wav", keyframe_approved=True, status=StageStatus.COMPLETED)
    p2 = ScenePacket(scene_number=2, title="Two", image_path="k2.png", video_path="v2.mp4", audio_path="a2.wav", keyframe_approved=True, status=StageStatus.COMPLETED)
    from core.schemas import ProjectState

    state = ProjectState(movie_idea="test", bible=out.bible, beats=out.scenes, scenes={1: p1, 2: p2}, final_movie_path="final.mp4")
    store.save_checkpoint(state)
    loaded = store.load()
    assert loaded is not None and loaded.bible.title == out.bible.title

    store.invalidate_scene(loaded, 2, from_stage="keyframe")
    reloaded = store.load()
    assert reloaded.scenes[1].video_path == "v1.mp4"
    assert reloaded.scenes[1].keyframe_approved is True
    assert reloaded.scenes[2].image_path == ""
    assert reloaded.scenes[2].video_path == ""
    assert reloaded.scenes[2].keyframe_approved is False
    assert reloaded.final_movie_path == ""


def test_prompt_conditioning_injects_bible_and_edit_without_double_periods():
    out = _sample_director_output()
    pkt = ScenePacket(
        scene_number=1,
        title="The Signal",
        mood="mysterious",
        setting="Observatory.",
        beat=out.scenes[0],
        script=_sample_scripts()[0],
        camera_plan=_sample_camera_plan(1),
        edit_decision=_sample_edit_plan().decisions[0],
    )
    img_prompt = build_image_prompt(pkt, out.bible)
    vid_prompt = build_video_prompt(pkt, out.bible)
    assert "anamorphic 35mm sci-fi noir" in img_prompt
    assert "deep teal" in img_prompt
    assert "dark braided hair" in img_prompt
    assert "slow pacing" in vid_prompt
    assert "fade transitions" in vid_prompt
    assert ".." not in img_prompt
    assert ".." not in vid_prompt


# ---------------------------------------------------------------------------
# Provider tests
# ---------------------------------------------------------------------------

def test_image_providers(tmp_path: Path):
    cfg = ImageConfig(provider="local_pillow", width=320, height=180, output_dir=tmp_path / "img")
    pillow_path = LocalPillowImageProvider(cfg).generate("Moonlit observatory", 1, seed=7)
    assert Path(pillow_path).exists() and Path(pillow_path).stat().st_size > 1000

    # HF provider reports unavailable without token
    assert not HFSDXLImageProvider(ImageConfig(hf_token="", output_dir=tmp_path / "hf")).is_available()

    # Local Diffusers raises clear message when diffusers is missing
    with pytest.raises(RuntimeError, match="requirements-model.txt"):
        LocalDiffusersImageProvider(cfg).generate("prompt", 1)


def test_minimax_i2v_sends_keyframe_data_uri(tmp_path: Path):
    kf = tmp_path / "kf.png"
    kf.write_bytes(b"\x89PNG\r\n\x1a\nfakepng")
    cfg = VideoConfig(minimax_api_key="mm_key", minimax_poll_interval=0, output_dir=tmp_path / "vid")
    provider = MiniMaxI2VProvider(cfg)

    post_resp = MagicMock()
    post_resp.json.return_value = {"task_id": "t-1"}
    poll_resp = MagicMock()
    poll_resp.json.return_value = {"task": {"status": "succeeded", "content": {"url": "https://cdn/out.mp4"}}}
    dl_resp = MagicMock()
    dl_resp.content = b"MP4DATA"

    with patch("providers.video.minimax_i2v.requests.post", return_value=post_resp) as post_mock, patch(
        "providers.video.minimax_i2v.requests.get", side_effect=[poll_resp, dl_resp]
    ):
        out = provider.generate("slow push in", 1, keyframe_path=str(kf), duration_sec=6.0)

    assert Path(out).read_bytes() == b"MP4DATA"
    sent_payload = post_mock.call_args.kwargs["json"]
    assert sent_payload["duration"] == 6
    assert any(item.get("type") == "image_url" and item["image_url"]["url"].startswith("data:image/png;base64,") for item in sent_payload["content"])


def test_hf_wan_prefers_i2v_then_falls_back_to_t2v(tmp_path: Path):
    kf = tmp_path / "kf.png"
    kf.write_bytes(b"PNG")
    cfg = VideoConfig(hf_token="hf_tok", output_dir=tmp_path / "vid")
    provider = HFWanVideoProvider(cfg)

    fake_client = MagicMock()
    fake_client.image_to_video.return_value = b"I2V_MP4"
    with patch("providers.video.hf_wan.InferenceClient", return_value=fake_client):
        out = provider.generate("motion", 1, keyframe_path=str(kf))
    assert Path(out).read_bytes() == b"I2V_MP4"
    fake_client.image_to_video.assert_called_once()

    fake_client.image_to_video.side_effect = RuntimeError("i2v unsupported")
    fake_client.text_to_video.return_value = b"T2V_MP4"
    with patch("providers.video.hf_wan.InferenceClient", return_value=fake_client):
        out2 = provider.generate("motion", 2, keyframe_path=str(kf))
    assert Path(out2).read_bytes() == b"T2V_MP4"


def test_local_ffmpeg_i2v_no_resource_warning(tmp_path: Path):
    img_cfg = ImageConfig(width=320, height=180, output_dir=tmp_path / "img")
    kf = LocalPillowImageProvider(img_cfg).generate("Rainy street", 1, seed=1)
    vid_cfg = VideoConfig(
        local_width=320, local_height=180, local_fps=10, local_duration_seconds=0.8, output_dir=tmp_path / "vid"
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        out = LocalFFmpegVideoProvider(vid_cfg).generate("slow zoom in rain", 1, keyframe_path=kf, duration_sec=0.8)
    assert Path(out).exists() and Path(out).stat().st_size > 1000
    assert not [w for w in caught if issubclass(w.category, ResourceWarning)]


# ---------------------------------------------------------------------------
# End-to-end Orchestrator + Assembly + Review Gate + Single-Scene Regen
# ---------------------------------------------------------------------------

def _build_local_orchestrator(tmp_path: Path, *, require_review: bool = False) -> tuple[Orchestrator, _FakeLLM]:
    cfg = PipelineConfig(
        output_dir=tmp_path,
        max_concurrency=2,
        require_keyframe_review=require_review,
        enable_audio=True,
        enable_assembly=True,
        llm=LLMConfig(api_key="hf_fake"),
        image=ImageConfig(provider="local_pillow", width=320, height=180, output_dir=tmp_path / "images"),
        video=VideoConfig(provider="local_ffmpeg", local_width=320, local_height=180, local_fps=10, local_duration_seconds=0.8, output_dir=tmp_path / "videos"),
        audio=AudioConfig(provider="local_silence", output_dir=tmp_path / "audio"),
        assembly=AssemblyConfig(width=320, height=180, fps=10, crossfade_duration=0.2, output_dir=tmp_path),
    )
    fake_llm = _FakeLLM()
    orch = Orchestrator(
        config=cfg,
        llm=fake_llm,  # type: ignore[arg-type]
        image_provider=LocalPillowImageProvider(cfg.image),
        video_provider=LocalFFmpegVideoProvider(cfg.video),
        audio_provider=LocalSilenceAudioProvider(cfg.audio),
        assembly_engine=AssemblyEngine(cfg.assembly),
    )
    return orch, fake_llm


def test_orchestrator_full_e2e_produces_final_movie(tmp_path: Path):
    orch, _ = _build_local_orchestrator(tmp_path)
    logs: list[str] = []
    state = orch.run("Astronaut hears moon broadcast", progress_callback=logs.append)

    assert state.bible is not None
    assert state.edit_plan is not None
    assert state.edit_plan.total_runtime_sec == 2.2
    # Final scene duration MUST remain 1.0 (not overwritten with total runtime!)
    assert state.scenes[2].edit_decision.duration_sec == 1.0
    assert state.scenes[1].edit_decision.duration_sec == 1.2

    final_movie = Path(state.final_movie_path)
    assert final_movie.exists() and final_movie.stat().st_size > 2000
    assert (tmp_path / "project_state.json").exists()
    assert (tmp_path / "scene_1_packet.json").exists()
    assert (tmp_path / "scene_2_packet.json").exists()

    import imageio.v2 as iio
    reader = iio.get_reader(final_movie)
    meta = reader.get_meta_data()
    reader.close()
    assert meta["size"] == (320, 180)
    assert meta["duration"] == pytest.approx(2.2, abs=0.35)


def test_orchestrator_review_gate_and_single_scene_regeneration(tmp_path: Path):
    orch, _ = _build_local_orchestrator(tmp_path, require_review=True)

    # First run pauses at keyframe gate without rendering videos
    paused = orch.run("Astronaut hears moon broadcast")
    assert paused.stages["keyframes"] == StageStatus.AWAITING_REVIEW
    assert paused.final_movie_path == ""
    assert all(Path(p.image_path).exists() for p in paused.ordered_scenes())
    assert all(p.video_path == "" for p in paused.ordered_scenes())

    # Resume with approval renders videos & stitches final movie
    done = orch.run("", resume=True, approve_keyframes=True)
    assert done.stages["assembly"] == StageStatus.COMPLETED
    assert Path(done.final_movie_path).exists()
    s1_vid_mtime = Path(done.scenes[1].video_path).stat().st_mtime_ns
    time.sleep(0.05)

    # Regenerate ONLY scene 2 keyframe -> scene 1 video untouched, scene 2 re-rendered & restitched
    regen = orch.regenerate_scene(2, from_stage="keyframe")
    assert Path(regen.final_movie_path).exists()
    assert Path(regen.scenes[1].video_path).stat().st_mtime_ns == s1_vid_mtime
    assert Path(regen.scenes[2].video_path).exists()


def test_streamlit_ui_renders_cleanly(monkeypatch: pytest.MonkeyPatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("HF_TOKEN", "")
    repo_root = Path(__file__).resolve().parents[1]
    at = AppTest.from_file(str(repo_root / "streamlit_app.py")).run(timeout=15)
    assert not at.exception
    assert any("HF_TOKEN" in w.value for w in at.warning)
    gen_btn = [b for b in at.button if b.label == "Generate movie"][0]
    gen_btn.click().run(timeout=15)
    assert not at.exception
    assert any("Enter a movie idea" in e.value for e in at.error)


def test_failed_story_stage_preserves_existing_checkpoint(tmp_path: Path):
    orch, _ = _build_local_orchestrator(tmp_path)
    done = orch.run("Original movie")
    assert done.bible is not None
    orig_title = done.bible.title

    class _FailingLLM:
        async def agenerate_json(self, prompt, schema=None, semaphore=None):
            raise RuntimeError("HF_TOKEN lacks permission")

    failing_orch = Orchestrator(
        config=orch.config,
        llm=_FailingLLM(),  # type: ignore[arg-type]
        image_provider=orch.image_provider,
        video_provider=orch.video_provider,
        audio_provider=orch.audio_provider,
        assembly_engine=orch.assembly_engine,
    )
    with pytest.raises(RuntimeError, match="lacks permission"):
        failing_orch.run("New idea that fails auth")

    reloaded = orch.state_store.load()
    assert reloaded is not None and reloaded.bible is not None
    assert reloaded.bible.title == orig_title
    assert Path(reloaded.final_movie_path).exists()


def test_colibri_image_provider_snaps_size_and_decodes_b64(tmp_path: Path):
    import base64

    fake_png = b"\x89PNG\r\n\x1a\ncolibri"
    cfg = ImageConfig(
        provider="colibri_image",
        width=760,
        height=430,
        colibri_base_url="http://127.0.0.1:8080/v1",
        colibri_model="qwen-image-2.1",
        output_dir=tmp_path / "colibri_img",
    )
    provider = ColibriImageProvider(cfg)
    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {"data": [{"b64_json": base64.b64encode(fake_png).decode("ascii")}]}

    with patch("providers.image.colibri_image.requests.post", return_value=mock_resp) as post_mock:
        out = provider.generate("moonlit tower", 1, negative_prompt="blurry", seed=99)

    assert Path(out).read_bytes() == fake_png
    payload = post_mock.call_args.kwargs["json"]
    # 760 -> 736, 430 -> 416 (both multiples of 32 per Colibri image_engine.py)
    assert payload["size"] == "736x416"
    assert payload["model"] == "qwen-image-2.1"
    assert payload["seed"] == 99


def test_comfyui_wan_i2v_uploads_keyframe_queues_and_downloads(tmp_path: Path):
    from providers.video.comfyui_wan import _wan22_frame_count

    assert (_wan22_frame_count(2.0, fps=16) - 1) % 4 == 0
    assert _wan22_frame_count(3.0, fps=16) == 49

    kf = tmp_path / "scene_1_keyframe.png"
    kf.write_bytes(b"FAKEPNG")
    cfg = VideoConfig(
        provider="comfyui_wan",
        comfyui_url="http://127.0.0.1:8000",
        comfyui_poll_interval=0,
        output_dir=tmp_path / "comfy_vid",
    )
    provider = ComfyUIWanVideoProvider(cfg)

    upload_resp = MagicMock(status_code=200)
    upload_resp.json.return_value = {"name": "scene_1_keyframe.png"}
    prompt_resp = MagicMock(status_code=200)
    prompt_resp.json.return_value = {"prompt_id": "abc-123"}
    hist_resp = MagicMock(status_code=200)
    hist_resp.json.return_value = {
        "abc-123": {
            "status": {"status_str": "success"},
            "outputs": {"10": {"videos": [{"filename": "movie_ai_scene_1_00001_.mp4", "subfolder": "", "type": "output"}]}},
        }
    }
    dl_resp = MagicMock(status_code=200, content=b"WAN22_MP4")

    with patch("providers.video.comfyui_wan.requests.post", side_effect=[upload_resp, prompt_resp]) as post_mock, patch(
        "providers.video.comfyui_wan.requests.get", side_effect=[hist_resp, dl_resp]
    ):
        out = provider.generate("slow dolly push in", 1, keyframe_path=str(kf), duration_sec=3.0)

    assert Path(out).read_bytes() == b"WAN22_MP4"
    workflow = post_mock.call_args_list[1].kwargs["json"]["prompt"]
    assert workflow["1"]["inputs"]["unet_name"] == "Wan2.2-TI2V-5B-Q4_K_M.gguf"
    assert workflow["2"]["class_type"] == "CLIPLoaderGGUF"
    assert workflow["2"]["inputs"]["clip_name"] == "umt5-xxl-encoder-Q4_K_M.gguf"
    assert workflow["6"]["inputs"]["length"] == 49
    assert workflow["6"]["inputs"]["start_image"] == ["11", 0]
    assert workflow["11"]["inputs"]["image"] == "scene_1_keyframe.png"
