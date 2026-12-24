from __future__ import annotations

from core.config import AudioConfig, ImageConfig, VideoConfig
from providers.audio import EdgeTTSAudioProvider, LocalSilenceAudioProvider
from providers.base import (
    AudioProvider,
    FallbackAudioProvider,
    FallbackImageProvider,
    FallbackVideoProvider,
    ImageProvider,
    VideoProvider,
)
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


def build_image_provider(config: ImageConfig | None = None) -> ImageProvider:
    cfg = config or ImageConfig.from_env()
    mode = cfg.provider.lower()
    if mode == "colibri_image":
        return FallbackImageProvider([ColibriImageProvider(cfg), LocalPillowImageProvider(cfg)])
    if mode == "hf_sdxl":
        return FallbackImageProvider([HFSDXLImageProvider(cfg), LocalPillowImageProvider(cfg)])
    if mode == "local_diffusers":
        return FallbackImageProvider([LocalDiffusersImageProvider(cfg), LocalPillowImageProvider(cfg)])
    if mode == "local_pillow":
        return LocalPillowImageProvider(cfg)
    return FallbackImageProvider(
        [
            ColibriImageProvider(cfg),
            HFSDXLImageProvider(cfg),
            LocalDiffusersImageProvider(cfg),
            LocalPillowImageProvider(cfg),
        ]
    )


def build_video_provider(config: VideoConfig | None = None) -> VideoProvider:
    cfg = config or VideoConfig.from_env()
    mode = cfg.provider.lower()
    if mode == "comfyui_wan":
        return FallbackVideoProvider([ComfyUIWanVideoProvider(cfg), LocalFFmpegVideoProvider(cfg)])
    if mode == "minimax":
        return FallbackVideoProvider([MiniMaxI2VProvider(cfg), LocalFFmpegVideoProvider(cfg)])
    if mode == "hf_wan":
        return FallbackVideoProvider([HFWanVideoProvider(cfg), LocalFFmpegVideoProvider(cfg)])
    if mode == "local_ffmpeg":
        return LocalFFmpegVideoProvider(cfg)
    return FallbackVideoProvider(
        [
            ComfyUIWanVideoProvider(cfg),
            MiniMaxI2VProvider(cfg),
            HFWanVideoProvider(cfg),
            LocalFFmpegVideoProvider(cfg),
        ]
    )


def build_audio_provider(config: AudioConfig | None = None) -> AudioProvider:
    cfg = config or AudioConfig.from_env()
    mode = cfg.provider.lower()
    if mode == "local_silence":
        return LocalSilenceAudioProvider(cfg)
    if mode == "edge_tts":
        return FallbackAudioProvider([EdgeTTSAudioProvider(cfg), LocalSilenceAudioProvider(cfg)])
    return FallbackAudioProvider([EdgeTTSAudioProvider(cfg), LocalSilenceAudioProvider(cfg)])


__all__ = [
    "AudioProvider",
    "ColibriImageProvider",
    "ComfyUIWanVideoProvider",
    "EdgeTTSAudioProvider",
    "FallbackAudioProvider",
    "FallbackImageProvider",
    "FallbackVideoProvider",
    "HFSDXLImageProvider",
    "HFWanVideoProvider",
    "ImageProvider",
    "LocalDiffusersImageProvider",
    "LocalFFmpegVideoProvider",
    "LocalPillowImageProvider",
    "LocalSilenceAudioProvider",
    "MiniMaxI2VProvider",
    "VideoProvider",
    "build_audio_provider",
    "build_image_provider",
    "build_video_provider",
]
