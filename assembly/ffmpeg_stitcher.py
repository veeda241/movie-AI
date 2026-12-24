from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from core.config import AssemblyConfig
from core.schemas import ScenePacket


class AssemblyEngine:
    """Normalizes scene clips, mixes/pads audio, applies transitions, and stitches final_movie.mp4."""

    def __init__(self, config: AssemblyConfig | None = None) -> None:
        self._explicit_config = config

    @property
    def config(self) -> AssemblyConfig:
        return self._explicit_config or AssemblyConfig.from_env()

    def assemble(self, ordered_scenes: list[ScenePacket], output_name: str = "final_movie.mp4") -> str:
        import imageio_ffmpeg

        cfg = self.config
        playable = [s for s in ordered_scenes if s.video_path and Path(s.video_path).exists()]
        if not playable:
            raise ValueError("AssemblyEngine received no existing scene video files to stitch.")

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        final_path = cfg.output_dir / output_name

        with tempfile.TemporaryDirectory(prefix="movie_ai_asm_") as tmp_dir:
            tmp = Path(tmp_dir)
            normalized_paths: list[Path] = []
            for idx, scene in enumerate(playable):
                seg_path = tmp / f"seg_{idx:03d}_scene_{scene.scene_number}.mp4"
                self._normalize_segment(ffmpeg_exe, cfg, scene, seg_path)
                normalized_paths.append(seg_path)

            concat_list = tmp / "concat.txt"
            lines = []
            for seg in normalized_paths:
                escaped = str(seg.resolve()).replace("\\", "/").replace("'", "'\\''")
                lines.append(f"file '{escaped}'")
            concat_list.write_text("\n".join(lines), encoding="utf-8")

            cmd = [
                ffmpeg_exe,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(final_path),
            ]
            self._run_ffmpeg(cmd, "concat")

        return str(final_path)

    def _normalize_segment(
        self,
        ffmpeg_exe: str,
        cfg: AssemblyConfig,
        scene: ScenePacket,
        out_path: Path,
    ) -> None:
        duration = (
            float(scene.edit_decision.duration_sec)
            if scene.edit_decision and scene.edit_decision.duration_sec > 0
            else 4.0
        )
        transition = (
            (scene.edit_decision.transition_type or "cut").strip().lower()
            if scene.edit_decision
            else "cut"
        )
        fade_len = min(max(0.1, cfg.crossfade_duration), max(0.1, duration * 0.25))

        vf_parts = [
            f"scale={cfg.width}:{cfg.height}:force_original_aspect_ratio=decrease",
            f"pad={cfg.width}:{cfg.height}:(ow-iw)/2:(oh-ih)/2:black",
            "setsar=1",
            f"fps={cfg.fps}",
            "format=yuv420p",
        ]
        if transition in {"fade", "dissolve", "crossfade"} and duration >= 0.8:
            fade_out_start = max(0.0, duration - fade_len)
            vf_parts.append(f"fade=t=in:st=0:d={fade_len:.3f}")
            vf_parts.append(f"fade=t=out:st={fade_out_start:.3f}:d={fade_len:.3f}")

        has_audio = bool(scene.audio_path and Path(scene.audio_path).exists())
        cmd = [ffmpeg_exe, "-y", "-loglevel", "error", "-i", str(Path(scene.video_path).resolve())]

        if has_audio:
            cmd.extend(["-i", str(Path(scene.audio_path).resolve())])
            af_parts = [f"apad=whole_dur={duration:.3f}", f"atrim=0:{duration:.3f}", "aresample=48000"]
            if transition in {"fade", "dissolve", "crossfade"} and duration >= 0.8:
                fade_out_start = max(0.0, duration - fade_len)
                af_parts.append(f"afade=t=in:st=0:d={fade_len:.3f}")
                af_parts.append(f"afade=t=out:st={fade_out_start:.3f}:d={fade_len:.3f}")
            cmd.extend(
                [
                    "-filter_complex",
                    f"[0:v]{','.join(vf_parts)}[v];[1:a]{','.join(af_parts)}[a]",
                    "-map",
                    "[v]",
                    "-map",
                    "[a]",
                ]
            )
        else:
            cmd.extend(
                [
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc=channel_layout=stereo:sample_rate=48000",
                    "-filter_complex",
                    f"[0:v]{','.join(vf_parts)}[v]",
                    "-map",
                    "[v]",
                    "-map",
                    "1:a",
                    "-shortest",
                ]
            )

        cmd.extend(
            [
                "-t",
                f"{duration:.3f}",
                "-c:v",
                cfg.video_codec,
                "-preset",
                "veryfast",
                "-c:a",
                cfg.audio_codec,
                "-ar",
                "48000",
                "-ac",
                "2",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
        )
        self._run_ffmpeg(cmd, f"normalize scene {scene.scene_number}")

    @staticmethod
    def _run_ffmpeg(cmd: list[str], step_label: str) -> None:
        result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=False)
        if result.returncode != 0:
            stderr = result.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"FFmpeg failed during {step_label} (exit {result.returncode}): {stderr}")
