from __future__ import annotations

from typing import Protocol, runtime_checkable

from core.schemas import AudioPlan


@runtime_checkable
class ImageProvider(Protocol):
    name: str

    def is_available(self) -> bool: ...

    def generate(
        self,
        prompt: str,
        scene_number: int,
        *,
        negative_prompt: str = "",
        seed: int | None = None,
    ) -> str: ...


@runtime_checkable
class VideoProvider(Protocol):
    name: str

    def is_available(self) -> bool: ...

    def generate(
        self,
        video_prompt: str,
        scene_number: int,
        *,
        keyframe_path: str = "",
        duration_sec: float | None = None,
    ) -> str: ...


@runtime_checkable
class AudioProvider(Protocol):
    name: str

    def is_available(self) -> bool: ...

    async def generate(
        self,
        audio_plan: AudioPlan,
        scene_number: int,
        *,
        duration_sec: float = 4.0,
    ) -> str: ...


class FallbackImageProvider:
    """Tries configured image providers in priority order."""

    def __init__(self, providers: list[ImageProvider]) -> None:
        self.providers = providers
        self.name = "fallback-image"

    def is_available(self) -> bool:
        return any(p.is_available() for p in self.providers)

    def generate(
        self,
        prompt: str,
        scene_number: int,
        *,
        negative_prompt: str = "",
        seed: int | None = None,
    ) -> str:
        last_error: Exception | None = None
        for provider in self.providers:
            if not provider.is_available():
                continue
            try:
                path = provider.generate(
                    prompt,
                    scene_number,
                    negative_prompt=negative_prompt,
                    seed=seed,
                )
                if path:
                    return path
            except Exception as exc:
                last_error = exc
                print(f"[ImageProvider:{provider.name}] scene {scene_number} failed: {exc}", flush=True)
        if last_error:
            raise RuntimeError(f"All image providers failed for scene {scene_number}: {last_error}") from last_error
        return ""


class FallbackVideoProvider:
    """Tries configured video providers in priority order."""

    def __init__(self, providers: list[VideoProvider]) -> None:
        self.providers = providers
        self.name = "fallback-video"

    def is_available(self) -> bool:
        return any(p.is_available() for p in self.providers)

    def generate(
        self,
        video_prompt: str,
        scene_number: int,
        *,
        keyframe_path: str = "",
        duration_sec: float | None = None,
    ) -> str:
        for provider in self.providers:
            if not provider.is_available():
                continue
            try:
                path = provider.generate(
                    video_prompt,
                    scene_number,
                    keyframe_path=keyframe_path,
                    duration_sec=duration_sec,
                )
                if path:
                    return path
            except Exception as exc:
                print(f"[VideoProvider:{provider.name}] scene {scene_number} failed: {exc}", flush=True)
        return ""


class FallbackAudioProvider:
    """Tries configured audio providers in priority order."""

    def __init__(self, providers: list[AudioProvider]) -> None:
        self.providers = providers
        self.name = "fallback-audio"

    def is_available(self) -> bool:
        return any(p.is_available() for p in self.providers)

    async def generate(
        self,
        audio_plan: AudioPlan,
        scene_number: int,
        *,
        duration_sec: float = 4.0,
    ) -> str:
        for provider in self.providers:
            if not provider.is_available():
                continue
            try:
                path = await provider.generate(
                    audio_plan,
                    scene_number,
                    duration_sec=duration_sec,
                )
                if path:
                    return path
            except Exception as exc:
                print(f"[AudioProvider:{provider.name}] scene {scene_number} failed: {exc}", flush=True)
        return ""
