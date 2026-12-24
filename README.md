# movie-AI

Event-driven, schema-validated **Image-to-Video (I2V)** multi-agent movie pipeline built with **Pydantic v2**, **asyncio**, pluggable image/video/audio providers, JSON checkpointing, **FFmpeg final assembly**, and a **Streamlit** dashboard.

## Architecture

```text
movie-AI/
├── core/
│   ├── config.py            # Dynamic env-backed configs (LLM, Image, Video, Audio, Assembly, Pipeline)
│   ├── schemas.py           # Pydantic v2 models (ProductionBible, ScenePacket, EditPlan) & prompt builders
│   ├── state.py             # JSON checkpointing & single-scene regeneration
│   └── llm.py               # Unified OpenAI-compatible LLM client (structured JSON + exponential backoff)
├── agents/                  # Pure prompt -> Pydantic schema logic (no I/O)
│   ├── director.py
│   ├── screenwriter.py
│   ├── cinematographer.py
│   ├── editor.py
│   └── audio.py
├── providers/               # Pluggable backends implementing base protocols
│   ├── base.py              # ImageProvider, VideoProvider, AudioProvider protocols
│   ├── image/               # colibri_image.py, hf_sdxl.py, local_diffusers.py, local_pillow.py
│   ├── video/               # comfyui_wan.py, minimax_i2v.py, hf_wan.py, local_ffmpeg.py
│   └── audio/               # edge_tts.py, local_silence.py
├── assembly/
│   └── ffmpeg_stitcher.py   # Concatenates clips, transitions, and audio into final_movie.mp4
├── pipeline/
│   └── orchestrator.py      # Async DAG runner coordinating stages & progress callbacks
├── main.py                  # CLI entrypoint
└── streamlit_app.py         # Streamlit dashboard
```

### Execution Flow

1. **Stage 1 — Story & Bible (sequential):** `DirectorAgent` produces a global `ProductionBible` (visual style, palette, lighting, aspect ratio, fixed character tokens) and `SceneBeat[]`; `ScreenwriterAgent` writes `ScriptBlock[]`.
2. **Stage 2 — Scene Planning & Edit Plan (parallel):** `CinematographerAgent` and `AudioAgent` run concurrently per scene under `asyncio.Semaphore`, followed by `EditorAgent` producing per-scene `EditDecision` durations/transitions and movie-wide `total_runtime_sec`.
3. **Stage 3 — Keyframes (parallel, mandatory I2V anchor):** Generates `scene_N_keyframe.png` conditioned on the `ProductionBible`. Optional pause for user approval (`PIPELINE_REQUIRE_KEYFRAME_REVIEW=true`).
4. **Stage 4 — I2V Video & Audio (parallel):** Passes `scene_N_keyframe.png` + motion prompt into `MiniMaxI2VProvider` → `HFWanVideoProvider` → `LocalFFmpegVideoProvider`, alongside `EdgeTTSAudioProvider` → `LocalSilenceAudioProvider`.
5. **Stage 5 — Final Assembly:** `AssemblyEngine` normalizes clips, applies transitions, mixes/pads audio, and stitches `movie_pipeline/output/final_movie.mp4`.

Every stage writes an atomic checkpoint to `movie_pipeline/output/project_state.json`, allowing resume and single-scene regeneration.

## Setup

```powershell
python -m pip install -r requirements.txt
# Optional local SDXL/Diffusers image generation:
python -m pip install -r requirements-model.txt
```

### Key Environment Variables

```powershell
# Required for text agents
$env:HF_TOKEN = "your-hugging-face-token"
$env:HF_TEXT_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"

# Optional MiniMax H3 I2V (primary video provider when set)
$env:MINIMAX_API_KEY = "your-minimax-api-key"

# Optional provider toggles
$env:IMAGE_PROVIDER = "auto"      # auto | colibri_image | hf_sdxl | local_diffusers | local_pillow
$env:VIDEO_PROVIDER = "auto"      # auto | comfyui_wan | minimax | hf_wan | local_ffmpeg
$env:AUDIO_PROVIDER = "auto"      # auto | edge_tts | local_silence
$env:PIPELINE_MAX_CONCURRENCY = "3"
$env:PIPELINE_REQUIRE_KEYFRAME_REVIEW = "false"

# Optional full-local stack (Colibri v2.4.0 CUDA + ComfyUI Wan2.2-TI2V-5B-GGUF)
$env:HF_ROUTER_URL = "http://127.0.0.1:8080/v1"     # Colibri OpenAI server (use port 8080 to avoid ComfyUI on 8000)
$env:COLIBRI_BASE_URL = "http://127.0.0.1:8080/v1"  # Qwen-Image-2.1 keyframes
$env:COMFYUI_URL = "http://127.0.0.1:8000"          # ComfyUI Wan2.2 TI2V GGUF video
$env:COMFYUI_UNET_NAME = "Wan2.2-TI2V-5B-Q4_K_M.gguf"
$env:COMFYUI_VAE_NAME = "Wan2.2_VAE.safetensors"
$env:COMFYUI_CLIP_NAME = "umt5-xxl-encoder-Q4_K_M.gguf"
```

To download the Wan2.2-TI2V-5B GGUF weights, VAE, and quantized `umt5-xxl` encoder into ComfyUI (resumable via `curl -C -`):

```powershell
.\scripts\download_wan22_models.ps1
```

## Run

```powershell
# Streamlit UI
python -m streamlit run streamlit_app.py

# CLI
python main.py
python main.py --idea "A lighthouse keeper hears messages from the future."

# Resume or regenerate a single scene
python main.py --resume
python main.py --regen-scene 2 --from-stage keyframe
```

## Tests

```powershell
python -m pytest -v
```
