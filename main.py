from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Support direct `python main.py` from any working directory
_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pipeline.orchestrator import Orchestrator


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Movie AI — async I2V multi-agent movie pipeline")
    parser.add_argument("--idea", default="", help="Movie idea prompt (skips interactive input)")
    parser.add_argument("--resume", action="store_true", help="Resume from project_state.json checkpoint")
    parser.add_argument("--approve-keyframes", action="store_true", help="Approve pending keyframes and continue")
    parser.add_argument("--regen-scene", type=int, default=0, help="Regenerate a single scene number")
    parser.add_argument(
        "--from-stage",
        choices=["planning", "keyframe", "video", "audio", "assembly"],
        default="keyframe",
        help="Stage to invalidate when using --regen-scene",
    )
    args = parser.parse_args(argv)

    orchestrator = Orchestrator()
    try:
        if args.regen_scene > 0:
            state = orchestrator.regenerate_scene(args.regen_scene, from_stage=args.from_stage)
        else:
            idea = args.idea.strip()
            if not idea and not args.resume:
                idea = input("Enter your movie idea: ").strip()
            state = orchestrator.run(
                idea,
                resume=args.resume,
                approve_keyframes=args.approve_keyframes,
            )
    except (RuntimeError, ValueError, KeyError) as exc:
        print(f"\nPipeline failed: {exc}")
        raise SystemExit(1) from exc

    ordered = state.ordered_scenes()
    runtime = state.edit_plan.total_runtime_sec if state.edit_plan else 0.0
    title = state.bible.title if state.bible else "Untitled Movie"
    print(f"\nMovie: {title} | {len(ordered)} scenes | runtime: {runtime:.1f}s")
    for packet in ordered:
        print(
            f"  Scene {packet.scene_number}: {packet.title} | "
            f"keyframe={packet.image_path or 'none'} | "
            f"video={packet.video_path or 'none'} | "
            f"audio={packet.audio_path or 'none'}"
        )
    if state.final_movie_path:
        print(f"\nFinal movie: {state.final_movie_path}")


if __name__ == "__main__":
    main()
