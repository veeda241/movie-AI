from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Literal

from core.schemas import ProjectState, ScenePacket, StageStatus

RegenStage = Literal["planning", "keyframe", "video", "audio", "assembly"]


_WRITE_LOCK = threading.RLock()


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _WRITE_LOCK:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(content)
            for attempt in range(5):
                try:
                    os.replace(tmp_name, path)
                    return
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.05 * (attempt + 1))
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise


class StateStore:
    """Atomic JSON checkpoint store for ProjectState and per-scene packets."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.output_dir / "project_state.json"

    def exists(self) -> bool:
        return self.state_path.exists()

    def load(self) -> ProjectState | None:
        if not self.state_path.exists():
            return None
        raw = self.state_path.read_text(encoding="utf-8")
        return ProjectState.model_validate_json(raw)

    def save(self, state: ProjectState) -> Path:
        state.touch()
        _atomic_write_text(
            self.state_path,
            state.model_dump_json(indent=2),
        )
        return self.state_path

    def save_scene_packet(self, packet: ScenePacket) -> Path:
        packet_path = self.output_dir / f"scene_{packet.scene_number}_packet.json"
        _atomic_write_text(
            packet_path,
            json.dumps(packet.to_dict(), indent=2, ensure_ascii=False),
        )
        return packet_path

    def save_checkpoint(self, state: ProjectState) -> Path:
        path = self.save(state)
        for packet in state.scenes.values():
            self.save_scene_packet(packet)
        return path

    def invalidate_scene(
        self,
        state: ProjectState,
        scene_number: int,
        from_stage: RegenStage = "keyframe",
    ) -> None:
        """Clear downstream artifacts for a single scene without discarding other scenes."""
        packet = state.scenes.get(scene_number)
        if packet is None:
            raise KeyError(f"Scene {scene_number} not found in project state.")

        if from_stage == "planning":
            state.camera_plans.pop(scene_number, None)
            state.audio_plans.pop(scene_number, None)
            packet.camera_plan = None
            packet.audio_plan = None
            packet.image_prompt = ""
            packet.video_prompt = ""
            packet.image_path = ""
            packet.keyframe_approved = False
            packet.video_path = ""
            packet.audio_path = ""
        elif from_stage == "keyframe":
            packet.image_path = ""
            packet.keyframe_approved = False
            packet.video_path = ""
        elif from_stage == "video":
            packet.video_path = ""
        elif from_stage == "audio":
            packet.audio_path = ""

        packet.status = StageStatus.PENDING
        packet.error = ""
        state.final_movie_path = ""
        state.stages["assembly"] = StageStatus.PENDING
        if from_stage in {"planning", "keyframe"}:
            state.stages["keyframes"] = StageStatus.PENDING
        if from_stage in {"planning", "keyframe", "video", "audio"}:
            state.stages["media"] = StageStatus.PENDING

        self.save_checkpoint(state)

    def clear(self) -> None:
        if self.state_path.exists():
            self.state_path.unlink()
        for packet_file in self.output_dir.glob("scene_*_packet.json"):
            packet_file.unlink()
