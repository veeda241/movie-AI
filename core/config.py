from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "output"


class ModelFamily(StrEnum):
    STABLE_DIFFUSION_XL = "stable-diffusion-xl"
    FLUX = "flux"
    ANIMATEDIFF = "animatediff"
    COGVIDEOX = "cogvideox"
    MOTIF_VIDEO = "motif-video"
    MINIMAX_H3 = "minimax-h3"
    WAN_I2V = "wan-i2v"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip()


@dataclass(frozen=True)
class LLMConfig:
    api_key: str = ""
    base_url: str = "https://router.huggingface.co/v1"
    model: str = "meta-llama/Llama-3.1-8B-Instruct"
    max_tokens: int = 1800
    temperature: float = 0.0
    top_p: float = 1.0
    timeout_seconds: int = 300
    max_retries: int = 3
    retry_base_delay_seconds: float = 2.0

    @classmethod
    def from_env(cls) -> "LLMConfig":
        return cls(
            api_key=_env_str("HF_TOKEN", ""),
            base_url=_env_str("HF_ROUTER_URL", cls.base_url).rstrip("/"),
            model=_env_str("HF_TEXT_MODEL", cls.model),
            max_tokens=_env_int("HF_TEXT_MAX_TOKENS", cls.max_tokens),
            temperature=_env_float("HF_TEXT_TEMPERATURE", cls.temperature),
            top_p=_env_float("HF_TEXT_TOP_P", cls.top_p),
            timeout_seconds=_env_int("HF_TEXT_TIMEOUT", cls.timeout_seconds),
            max_retries=_env_int("HF_TEXT_MAX_RETRIES", cls.max_retries),
            retry_base_delay_seconds=_env_float("HF_TEXT_RETRY_DELAY", cls.retry_base_delay_seconds),
        )


@dataclass(frozen=True)
class ImageConfig:
    provider: str = "auto"  # auto | colibri_image | hf_sdxl | local_diffusers | local_pillow
    family: ModelFamily = ModelFamily.STABLE_DIFFUSION_XL
    hf_token: str = ""
    hf_provider: str = "auto"
    model_id: str = "stabilityai/stable-diffusion-xl-base-1.0"
    vae_id: str | None = "madebyollin/sdxl-vae-fp16-fix"
    lora_path: str | None = None
    scheduler: str = "dpm-solver++"
    width: int = 1024
    height: int = 576
    num_inference_steps: int = 28
    guidance_scale: float = 6.5
    low_vram_offload: bool = True
    colibri_base_url: str = "http://127.0.0.1:8080/v1"
    colibri_model: str = "qwen-image-2.1"
    colibri_api_key: str = ""
    colibri_timeout_seconds: int = 300
    negative_prompt: str = (
        "low quality, blurry, distorted anatomy, deformed hands, unreadable text, watermark, logo"
    )
    output_dir: Path = field(default_factory=lambda: DEFAULT_OUTPUT_DIR / "images")

    @classmethod
    def from_env(cls) -> "ImageConfig":
        family_raw = _env_str("IMAGE_MODEL_FAMILY", cls.family.value)
        try:
            family = ModelFamily(family_raw)
        except ValueError:
            family = cls.family
        return cls(
            provider=_env_str("IMAGE_PROVIDER", cls.provider).lower(),
            family=family,
            hf_token=_env_str("HF_TOKEN", ""),
            hf_provider=_env_str("HF_IMAGE_PROVIDER", cls.hf_provider),
            model_id=_env_str("IMAGE_MODEL_ID", cls.model_id),
            vae_id=os.environ.get("IMAGE_VAE_ID", cls.vae_id or "").strip() or None,
            lora_path=os.environ.get("IMAGE_LORA_PATH", "").strip() or None,
            scheduler=_env_str("IMAGE_SCHEDULER", cls.scheduler),
            width=_env_int("IMAGE_WIDTH", cls.width),
            height=_env_int("IMAGE_HEIGHT", cls.height),
            num_inference_steps=_env_int("IMAGE_STEPS", cls.num_inference_steps),
            guidance_scale=_env_float("IMAGE_GUIDANCE", cls.guidance_scale),
            low_vram_offload=_env_bool("IMAGE_LOW_VRAM_OFFLOAD", cls.low_vram_offload),
            colibri_base_url=_env_str("COLIBRI_BASE_URL", cls.colibri_base_url).rstrip("/"),
            colibri_model=_env_str("COLIBRI_IMAGE_MODEL", cls.colibri_model),
            colibri_api_key=_env_str("COLIBRI_API_KEY", ""),
            colibri_timeout_seconds=_env_int("COLIBRI_IMAGE_TIMEOUT", cls.colibri_timeout_seconds),
            negative_prompt=_env_str("IMAGE_NEGATIVE_PROMPT", cls.negative_prompt),
        )


@dataclass(frozen=True)
class VideoConfig:
    provider: str = "auto"  # auto | minimax | comfyui_wan | hf_wan | local_ffmpeg
    family: ModelFamily = ModelFamily.MINIMAX_H3
    model_id: str = "MiniMax-H3"
    hf_provider: str = "fal-ai"
    hf_model: str = "Wan-AI/Wan2.2-I2V-A14B"
    hf_t2v_model: str = "Wan-AI/Wan2.2-T2V-A14B"
    hf_token: str = ""
    hf_num_frames: int = 8
    hf_num_inference_steps: int = 10
    hf_timeout_seconds: int = 180
    minimax_api_key: str = ""
    minimax_base_url: str = "https://api.minimax.io"
    minimax_duration: int = 5
    minimax_resolution: str = "768P"
    minimax_ratio: str = "16:9"
    minimax_poll_interval: int = 10
    minimax_max_poll_attempts: int = 60
    minimax_request_timeout: int = 30
    comfyui_url: str = "http://127.0.0.1:8000"
    comfyui_unet_name: str = "Wan2.2-TI2V-5B-Q4_K_M.gguf"
    comfyui_vae_name: str = "Wan2.2_VAE.safetensors"
    comfyui_clip_name: str = "umt5-xxl-encoder-Q4_K_M.gguf"
    comfyui_width: int = 1280
    comfyui_height: int = 704
    comfyui_frames: int = 49
    comfyui_fps: int = 16
    comfyui_steps: int = 20
    comfyui_cfg: float = 5.0
    comfyui_poll_interval: int = 5
    comfyui_max_poll_attempts: int = 240
    comfyui_workflow_path: str = ""
    local_width: int = 960
    local_height: int = 540
    local_fps: int = 24
    local_duration_seconds: float = 4.0
    guidance_scale: float = 6.0
    temporal_strategy: str = "image-to-video"
    output_dir: Path = field(default_factory=lambda: DEFAULT_OUTPUT_DIR / "videos")

    @classmethod
    def from_env(cls) -> "VideoConfig":
        minimax_key = _env_str("MINIMAX_API_KEY", "")
        default_family = ModelFamily.MINIMAX_H3 if minimax_key else ModelFamily.WAN_I2V
        default_model = "MiniMax-H3" if minimax_key else cls.hf_model
        family_raw = _env_str("VIDEO_MODEL_FAMILY", default_family.value)
        try:
            family = ModelFamily(family_raw)
        except ValueError:
            family = default_family

        return cls(
            provider=_env_str("VIDEO_PROVIDER", cls.provider).lower(),
            family=family,
            model_id=_env_str("VIDEO_MODEL_ID", default_model),
            hf_provider=_env_str("HF_VIDEO_PROVIDER", cls.hf_provider),
            hf_model=_env_str("HF_VIDEO_I2V_MODEL", cls.hf_model),
            hf_t2v_model=_env_str("HF_VIDEO_MODEL", cls.hf_t2v_model),
            hf_token=_env_str("HF_TOKEN", ""),
            hf_num_frames=_env_int("HF_VIDEO_REMOTE_FRAMES", cls.hf_num_frames),
            hf_num_inference_steps=_env_int("HF_VIDEO_REMOTE_STEPS", cls.hf_num_inference_steps),
            hf_timeout_seconds=_env_int("HF_VIDEO_REMOTE_TIMEOUT", cls.hf_timeout_seconds),
            minimax_api_key=minimax_key,
            minimax_base_url=_env_str("MINIMAX_API_BASE", cls.minimax_base_url).rstrip("/"),
            minimax_duration=_env_int("MINIMAX_DURATION", cls.minimax_duration),
            minimax_resolution=_env_str("MINIMAX_RESOLUTION", cls.minimax_resolution),
            minimax_ratio=_env_str("MINIMAX_RATIO", cls.minimax_ratio),
            minimax_poll_interval=_env_int("MINIMAX_POLL_INTERVAL", cls.minimax_poll_interval),
            minimax_max_poll_attempts=_env_int("MINIMAX_MAX_POLL_ATTEMPTS", cls.minimax_max_poll_attempts),
            minimax_request_timeout=_env_int("MINIMAX_REQUEST_TIMEOUT", cls.minimax_request_timeout),
            comfyui_url=_env_str("COMFYUI_URL", cls.comfyui_url).rstrip("/"),
            comfyui_unet_name=_env_str("COMFYUI_UNET_NAME", cls.comfyui_unet_name),
            comfyui_vae_name=_env_str("COMFYUI_VAE_NAME", cls.comfyui_vae_name),
            comfyui_clip_name=_env_str("COMFYUI_CLIP_NAME", cls.comfyui_clip_name),
            comfyui_width=_env_int("COMFYUI_WIDTH", cls.comfyui_width),
            comfyui_height=_env_int("COMFYUI_HEIGHT", cls.comfyui_height),
            comfyui_frames=_env_int("COMFYUI_FRAMES", cls.comfyui_frames),
            comfyui_fps=_env_int("COMFYUI_FPS", cls.comfyui_fps),
            comfyui_steps=_env_int("COMFYUI_STEPS", cls.comfyui_steps),
            comfyui_cfg=_env_float("COMFYUI_CFG", cls.comfyui_cfg),
            comfyui_poll_interval=_env_int("COMFYUI_POLL_INTERVAL", cls.comfyui_poll_interval),
            comfyui_max_poll_attempts=_env_int("COMFYUI_MAX_POLL_ATTEMPTS", cls.comfyui_max_poll_attempts),
            comfyui_workflow_path=_env_str("COMFYUI_WORKFLOW_PATH", ""),
            local_width=_env_int("HF_LOCAL_VIDEO_WIDTH", cls.local_width),
            local_height=_env_int("HF_LOCAL_VIDEO_HEIGHT", cls.local_height),
            local_fps=_env_int("HF_LOCAL_VIDEO_FPS", cls.local_fps),
            local_duration_seconds=_env_float("HF_LOCAL_VIDEO_SECONDS", cls.local_duration_seconds),
            guidance_scale=_env_float("VIDEO_GUIDANCE", cls.guidance_scale),
            temporal_strategy=_env_str("VIDEO_TEMPORAL_STRATEGY", cls.temporal_strategy),
        )


@dataclass(frozen=True)
class AudioConfig:
    provider: str = "auto"  # auto | edge_tts | local_silence | disabled
    default_voice: str = "en-US-AriaNeural"
    sample_rate: int = 24000
    output_dir: Path = field(default_factory=lambda: DEFAULT_OUTPUT_DIR / "audio")

    @classmethod
    def from_env(cls) -> "AudioConfig":
        return cls(
            provider=_env_str("AUDIO_PROVIDER", cls.provider).lower(),
            default_voice=_env_str("TTS_DEFAULT_VOICE", cls.default_voice),
            sample_rate=_env_int("AUDIO_SAMPLE_RATE", cls.sample_rate),
        )


@dataclass(frozen=True)
class AssemblyConfig:
    width: int = 960
    height: int = 540
    fps: int = 24
    video_codec: str = "libx264"
    audio_codec: str = "aac"
    crossfade_duration: float = 0.35
    output_dir: Path = field(default_factory=lambda: DEFAULT_OUTPUT_DIR)

    @classmethod
    def from_env(cls) -> "AssemblyConfig":
        return cls(
            width=_env_int("ASSEMBLY_WIDTH", cls.width),
            height=_env_int("ASSEMBLY_HEIGHT", cls.height),
            fps=_env_int("ASSEMBLY_FPS", cls.fps),
            video_codec=_env_str("ASSEMBLY_VIDEO_CODEC", cls.video_codec),
            audio_codec=_env_str("ASSEMBLY_AUDIO_CODEC", cls.audio_codec),
            crossfade_duration=_env_float("ASSEMBLY_CROSSFADE_SEC", cls.crossfade_duration),
        )


@dataclass(frozen=True)
class PipelineConfig:
    output_dir: Path = field(default_factory=lambda: DEFAULT_OUTPUT_DIR)
    max_concurrency: int = 3
    require_keyframe_review: bool = False
    enable_audio: bool = True
    enable_assembly: bool = True
    llm: LLMConfig = field(default_factory=LLMConfig.from_env)
    image: ImageConfig = field(default_factory=ImageConfig.from_env)
    video: VideoConfig = field(default_factory=VideoConfig.from_env)
    audio: AudioConfig = field(default_factory=AudioConfig.from_env)
    assembly: AssemblyConfig = field(default_factory=AssemblyConfig.from_env)

    @classmethod
    def from_env(cls, output_dir: Path | None = None) -> "PipelineConfig":
        root = output_dir or DEFAULT_OUTPUT_DIR
        image_cfg = ImageConfig.from_env()
        video_cfg = VideoConfig.from_env()
        audio_cfg = AudioConfig.from_env()
        assembly_cfg = AssemblyConfig.from_env()
        return cls(
            output_dir=root,
            max_concurrency=max(1, _env_int("PIPELINE_MAX_CONCURRENCY", 3)),
            require_keyframe_review=_env_bool("PIPELINE_REQUIRE_KEYFRAME_REVIEW", False),
            enable_audio=_env_bool("PIPELINE_ENABLE_AUDIO", True),
            enable_assembly=_env_bool("PIPELINE_ENABLE_ASSEMBLY", True),
            llm=LLMConfig.from_env(),
            image=ImageConfig(**{**image_cfg.__dict__, "output_dir": root / "images"}),
            video=VideoConfig(**{**video_cfg.__dict__, "output_dir": root / "videos"}),
            audio=AudioConfig(**{**audio_cfg.__dict__, "output_dir": root / "audio"}),
            assembly=AssemblyConfig(**{**assembly_cfg.__dict__, "output_dir": root}),
        )


@dataclass(frozen=True)
class FineTuneConfig:
    base_model_id: str = "stabilityai/stable-diffusion-xl-base-1.0"
    dataset_dir: Path = Path("data/images")
    output_dir: Path = Path("output/lora")
    resolution: int = 1024
    train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-4
    max_train_steps: int = 1200
    rank: int = 16
    validation_prompt: str = "cinematic production still, dramatic lighting"

    def to_accelerate_args(self) -> list[str]:
        return [
            f"--pretrained_model_name_or_path={self.base_model_id}",
            f"--train_data_dir={self.dataset_dir}",
            f"--output_dir={self.output_dir}",
            f"--resolution={self.resolution}",
            f"--train_batch_size={self.train_batch_size}",
            f"--gradient_accumulation_steps={self.gradient_accumulation_steps}",
            f"--learning_rate={self.learning_rate}",
            f"--max_train_steps={self.max_train_steps}",
            f"--rank={self.rank}",
            f"--validation_prompt={self.validation_prompt}",
        ]
