from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StageStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    AWAITING_REVIEW = "awaiting_review"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class _LenientModel(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class CharacterSpec(_LenientModel):
    name: str
    appearance_tokens: str = ""
    wardrobe: str = ""
    voice_hint: str = ""

    def prompt_fragment(self) -> str:
        parts = [self.name]
        if self.appearance_tokens.strip():
            parts.append(self.appearance_tokens.strip())
        if self.wardrobe.strip():
            parts.append(f"wearing {self.wardrobe.strip()}")
        return ", ".join(parts)


class ProductionBible(_LenientModel):
    title: str = "Untitled Movie"
    logline: str = ""
    visual_style: str = "cinematic live-action film, 35mm anamorphic lens"
    color_palette: list[str] = Field(default_factory=lambda: ["deep teal", "warm amber"])
    lighting_style: str = "motivated dramatic key lighting with soft rim light"
    aspect_ratio: str = "16:9"
    global_negative_prompt: str = (
        "low quality, blurry, deformed hands, distorted face, watermark, logo, text overlay"
    )
    characters: list[CharacterSpec] = Field(default_factory=list)

    def character_tokens_for(self, names: list[str] | None = None) -> str:
        if not self.characters:
            return ""
        wanted = {n.strip().lower() for n in names} if names else None
        selected = [
            c.prompt_fragment()
            for c in self.characters
            if wanted is None or c.name.strip().lower() in wanted
        ]
        if not selected:
            return ""
        return "Characters: " + "; ".join(selected)

    def style_prompt_fragment(self, characters_present: list[str] | None = None) -> str:
        parts: list[str] = []
        if self.visual_style.strip():
            parts.append(self.visual_style.strip().rstrip("."))
        if self.color_palette:
            parts.append("Palette: " + ", ".join(c.strip() for c in self.color_palette if c.strip()))
        if self.lighting_style.strip():
            parts.append("Lighting: " + self.lighting_style.strip().rstrip("."))
        char_text = self.character_tokens_for(characters_present)
        if char_text:
            parts.append(char_text)
        return ". ".join(parts)


class SceneBeat(_LenientModel):
    scene_number: int = Field(ge=1)
    title: str
    mood: str = ""
    pacing: str = "medium"
    arc_position: str = "setup"
    setting: str = ""
    characters_present: list[str] = Field(default_factory=list)
    visual_summary: str = ""


class DirectorOutput(_LenientModel):
    bible: ProductionBible = Field(default_factory=ProductionBible)
    scenes: list[SceneBeat] = Field(default_factory=list)


class DialogueLine(_LenientModel):
    character: str
    line: str
    emotion: str = ""


class ScriptBlock(_LenientModel):
    scene_number: int = Field(ge=1)
    setting: str = ""
    action_lines: list[str] = Field(default_factory=list)
    dialogue: list[DialogueLine] = Field(default_factory=list)


class ShotSpec(_LenientModel):
    shot_type: str = "medium shot"
    angle: str = "eye-level"
    lens: str = "35mm"
    camera_movement: str = "static"
    duration_sec: float = Field(default=3.0, gt=0)


class CameraPlan(_LenientModel):
    scene_number: int = Field(ge=1)
    shots: list[ShotSpec] = Field(default_factory=list)
    motion_prompt: str = ""


class VoiceLine(_LenientModel):
    character: str
    text: str
    voice: str = ""
    start_sec: float = Field(default=0.0, ge=0)


class AudioCue(_LenientModel):
    cue_type: Literal["sfx", "ambience", "music"] = "ambience"
    description: str
    start_sec: float = Field(default=0.0, ge=0)
    duration_sec: float = Field(default=4.0, gt=0)
    volume: float = Field(default=0.5, ge=0.0, le=1.0)


class AudioPlan(_LenientModel):
    scene_number: int = Field(ge=1)
    voice_lines: list[VoiceLine] = Field(default_factory=list)
    cues: list[AudioCue] = Field(default_factory=list)
    music_prompt: str = ""


class EditDecision(_LenientModel):
    scene_number: int = Field(ge=1)
    order: int = Field(default=1, ge=1)
    cut_points: list[float] = Field(default_factory=list)
    transition_type: str = "cut"
    pacing: str = "medium"
    duration_sec: float = Field(default=4.0, gt=0)
    notes: str = ""

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_keys(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            if "transition_type" not in data and "transition" in data:
                data["transition_type"] = data["transition"]
            if "duration_sec" not in data and "total_duration_sec" in data:
                data["duration_sec"] = data["total_duration_sec"]
        return data


class EditPlan(_LenientModel):
    decisions: list[EditDecision] = Field(default_factory=list)
    total_runtime_sec: float = Field(default=0.0, ge=0)
    style_notes: str = ""

    @model_validator(mode="after")
    def _sync_runtime(self) -> "EditPlan":
        if self.decisions and self.total_runtime_sec <= 0:
            self.total_runtime_sec = round(sum(d.duration_sec for d in self.decisions), 3)
        return self


class ScenePacket(_LenientModel):
    scene_number: int = Field(ge=1)
    title: str
    mood: str = ""
    setting: str = ""
    beat: SceneBeat | None = None
    script: ScriptBlock | None = None
    camera_plan: CameraPlan | None = None
    audio_plan: AudioPlan | None = None
    edit_decision: EditDecision | None = None
    image_prompt: str = ""
    video_prompt: str = ""
    image_path: str = ""
    video_path: str = ""
    audio_path: str = ""
    keyframe_approved: bool = False
    status: StageStatus = StageStatus.PENDING
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @property
    def shots(self) -> list[ShotSpec]:
        return self.camera_plan.shots if self.camera_plan else []


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ProjectState(_LenientModel):
    project_id: str = "default"
    movie_idea: str = ""
    bible: ProductionBible | None = None
    beats: list[SceneBeat] = Field(default_factory=list)
    scripts: dict[int, ScriptBlock] = Field(default_factory=dict)
    camera_plans: dict[int, CameraPlan] = Field(default_factory=dict)
    audio_plans: dict[int, AudioPlan] = Field(default_factory=dict)
    edit_plan: EditPlan | None = None
    scenes: dict[int, ScenePacket] = Field(default_factory=dict)
    stages: dict[str, StageStatus] = Field(default_factory=dict)
    final_movie_path: str = ""
    error: str = ""
    updated_at: str = Field(default_factory=_utc_now_iso)

    def touch(self) -> None:
        self.updated_at = _utc_now_iso()

    def ordered_scenes(self) -> list[ScenePacket]:
        if self.edit_plan and self.edit_plan.decisions:
            order_map = {d.scene_number: d.order for d in self.edit_plan.decisions}
            return sorted(
                self.scenes.values(),
                key=lambda s: (order_map.get(s.scene_number, s.scene_number), s.scene_number),
            )
        return sorted(self.scenes.values(), key=lambda s: s.scene_number)


def _join_sentences(parts: list[str]) -> str:
    cleaned = [p.strip().rstrip(".") for p in parts if p and p.strip()]
    return (". ".join(cleaned) + ".") if cleaned else ""


def _summarize_shots(shots: list[Any]) -> str:
    fragments: list[str] = []
    for shot in shots[:4]:
        if isinstance(shot, dict):
            vals = (shot.get("shot_type", ""), shot.get("angle", ""), shot.get("lens", ""), shot.get("camera_movement", ""))
        else:
            vals = (
                getattr(shot, "shot_type", ""),
                getattr(shot, "angle", ""),
                getattr(shot, "lens", ""),
                getattr(shot, "camera_movement", ""),
            )
        fragment = ", ".join(str(v).strip() for v in vals if str(v).strip())
        if fragment:
            fragments.append(fragment)
    return ("Camera plan: " + "; ".join(fragments)) if fragments else ""


def _summarize_edit_plan(edit_plan: EditDecision | dict[str, Any] | None) -> str:
    if edit_plan is None:
        return ""
    if isinstance(edit_plan, dict):
        pacing = str(edit_plan.get("pacing", "")).strip()
        transition = str(edit_plan.get("transition_type") or edit_plan.get("transition") or "").strip()
    else:
        pacing = str(edit_plan.pacing or "").strip()
        transition = str(edit_plan.transition_type or "").strip()
    parts = [p for p in (f"{pacing} pacing" if pacing else "", f"{transition} transitions" if transition else "") if p]
    return ("Edit rhythm: " + ", ".join(parts)) if parts else ""


def build_image_prompt(packet: ScenePacket, bible: ProductionBible | None = None) -> str:
    parts: list[str] = []
    if bible is not None:
        chars = packet.beat.characters_present if packet.beat else None
        style_frag = bible.style_prompt_fragment(chars)
        if style_frag:
            parts.append(style_frag)
    if packet.beat and packet.beat.visual_summary:
        parts.append(packet.beat.visual_summary)
    elif packet.title:
        parts.append(packet.title)
    if packet.setting:
        parts.append(f"Setting: {packet.setting}")
    if packet.mood:
        parts.append(f"Mood: {packet.mood}")
    if packet.script and packet.script.action_lines:
        parts.append("Action: " + " ".join(line.strip().rstrip(".") for line in packet.script.action_lines[:2]))
    shot_lang = _summarize_shots(packet.shots)
    if shot_lang:
        parts.append(shot_lang)
    parts.append("Cinematic keyframe still, crisp focal subject, cohesive film lighting")
    return _join_sentences(parts)


def build_video_prompt(packet: ScenePacket, bible: ProductionBible | None = None) -> str:
    parts: list[str] = []
    if packet.camera_plan and packet.camera_plan.motion_prompt:
        parts.append(packet.camera_plan.motion_prompt)
    elif packet.beat and packet.beat.visual_summary:
        parts.append(packet.beat.visual_summary)
    elif packet.video_prompt:
        parts.append(packet.video_prompt)
    if bible is not None and bible.visual_style:
        parts.append(bible.visual_style)
    if packet.setting:
        parts.append(f"Setting: {packet.setting}")
    if packet.mood:
        parts.append(f"Mood: {packet.mood}")
    shot_lang = _summarize_shots(packet.shots)
    if shot_lang:
        parts.append(shot_lang)
    edit_lang = _summarize_edit_plan(packet.edit_decision)
    if edit_lang:
        parts.append(edit_lang)
    parts.append("Smooth temporal motion, consistent character identity from keyframe, cinematic camera")
    return _join_sentences(parts)
