# movie-AI

Fully local, event-driven, schema-validated **Image-to-Video (I2V)** multi-agent movie pipeline built with **Pydantic v2**, **asyncio**, pluggable image/video/audio providers, atomic JSON checkpointing, **FFmpeg final assembly**, and a **Streamlit** dashboard.

Runs **100% offline** on a 6 GB GPU using **Colibri `v2.4.0` CUDA (`Ternary-Bonsai-2-9B`)** for the planning agents and **ComfyUI-GGUF (`Wan2.2-TI2V-5B-GGUF`)** for AI video—with optional cloud fallbacks for Hugging Face Router and MiniMax H3.

---

## Architecture

```text
movie-AI/
├── core/
│   ├── config.py            # Dynamic env-backed configs (LLM, Image, Video, Audio, Assembly, Pipeline)
│   ├── schemas.py           # Pydantic v2 models (ProductionBible, ScenePacket, EditPlan) & prompt builders
│   ├── state.py             # Atomic JSON checkpointing (project_state.json) & single-scene regeneration
│   └── llm.py               # Unified OpenAI-compatible client (Colibri / HF Router + JSON repair & backoff)
├── agents/                  # Pure prompt -> Pydantic schema logic (no I/O)
│   ├── director.py          # Global ProductionBible + ordered SceneBeats
│   ├── screenwriter.py      # Dialogue & action ScriptBlocks
│   ├── cinematographer.py   # Per-scene CameraPlan + I2V motion prompt
│   ├── audio.py             # Per-scene voiceover, SFX, ambience & music cues
│   └── editor.py            # EditPlan (cut points, pacing, transition_type, per-scene duration_sec)
├── providers/               # Pluggable backends implementing base protocols
│   ├── base.py              # ImageProvider, VideoProvider, AudioProvider protocols & fallback chains
│   ├── image/               # colibri_image.py, hf_sdxl.py, local_diffusers.py, local_pillow.py
│   ├── video/               # comfyui_wan.py, minimax_i2v.py, hf_wan.py, local_ffmpeg.py
│   └── audio/               # edge_tts.py, local_silence.py
├── assembly/
│   └── ffmpeg_stitcher.py   # Normalizes clips, pads/mixes audio, applies transitions -> final_movie.mp4
├── pipeline/
│   └── orchestrator.py      # Async DAG runner (Semaphore concurrency, review gate, single-scene regen)
├── configs/
│   ├── generative_model.example.json
│   └── models_manifest.json # Exact sources & sizes for all local GGUF/VAE weights
├── scripts/
│   ├── download_wan22_models.ps1
│   ├── move_bonsai_to_project.ps1
│   └── print_lora_command.py
├── tests/
│   └── test_pipeline.py
├── main.py                  # CLI entrypoint
└── streamlit_app.py         # Streamlit dashboard
```

### Pipeline Stages

1. **Stage 1 — Story & Bible (sequential):** `DirectorAgent` creates a global `ProductionBible` (visual style, color palette, lighting, aspect ratio, fixed character appearance tokens) and `SceneBeat[]`; `ScreenwriterAgent` writes `ScriptBlock[]`.
2. **Stage 2 — Scene Planning & Edit Plan (parallel):** `CinematographerAgent` and `AudioAgent` run concurrently per scene under `asyncio.Semaphore`, followed by `EditorAgent` producing per-scene `EditDecision` durations/transitions and movie-wide `total_runtime_sec`.
3. **Stage 3 — Keyframes (parallel, mandatory I2V anchor):** Generates `output/images/scene_N_keyframe.png` conditioned on the `ProductionBible`. Supports pausing for user approval (`PIPELINE_REQUIRE_KEYFRAME_REVIEW=true`).
4. **Stage 4 — I2V Video & Audio (parallel):** Feeds `scene_N_keyframe.png` + motion prompt into `ComfyUIWanVideoProvider` → `MiniMaxI2VProvider` → `HFWanVideoProvider` → `LocalFFmpegVideoProvider` (Ken Burns I2V), alongside `EdgeTTSAudioProvider` → `LocalSilenceAudioProvider`.
5. **Stage 5 — Final Assembly:** `AssemblyEngine` normalizes resolution/FPS/codec, applies `fade`/`dissolve`/`crossfade` transitions, mixes/pads stereo audio, and exports `output/final_movie.mp4`.

Every stage writes an atomic checkpoint to `output/project_state.json`, enabling `--resume` and single-scene regeneration without re-running the whole script.

---

## Local Models (`models/` — gitignored)

Because the model weights total **~10.30 GB** (exceeding GitHub's 100 MB git limit and 2 GB LFS Free / Release asset limit), they are excluded from git and cataloged in [`configs/models_manifest.json`](configs/models_manifest.json):

| Model | Role | Source Repo | Local Path | Size |
| --- | --- | --- | --- | --- |
| `Ternary-Bonsai-2-9B-Q2_0.gguf` | Local LLM agents (Colibri CUDA) | `prism-ml/Ternary-Bonsai-2-9B-gguf` | `models/llm/bonsai-9b/` | `2.38 GB` |
| `Wan2.2-TI2V-5B-Q4_K_M.gguf` | I2V / T2V video DiT (ComfyUI-GGUF) | `unsloth/Wan2.2-TI2V-5B-GGUF` | `models/unet/` | `3.20 GB` |
| `Wan2.2_VAE.safetensors` | Wan2.2 video VAE (ComfyUI) | `unsloth/Wan2.2-TI2V-5B-GGUF` | `models/vae/` | `1.31 GB` |
| `umt5-xxl-encoder-Q4_K_M.gguf` | Wan2.2 text encoder (`CLIPLoaderGGUF`) | `city96/umt5-xxl-encoder-gguf` | `models/text_encoders/` | `3.40 GB` |

Download the Wan2.2 weights (resumable via `curl.exe -C -`):

```powershell
.\scripts\download_wan22_models.ps1
```

To let **ComfyUI** read directly from `models/`, add `extra_model_paths.yaml` in your ComfyUI directory:

```yaml
movie_ai:
    base_path: C:/path/to/movie-AI/models
    unet: unet
    diffusion_models: unet
    vae: vae
    text_encoders: text_encoders
    clip: text_encoders
```

---

## Setup

```powershell
python -m pip install -r requirements.txt
# Optional local Diffusers SDXL image generation:
python -m pip install -r requirements-model.txt
```

---

## Quick Start (100% Offline with Colibri CUDA)

**Terminal 1 — Start Colibri `v2.4.0` CUDA (`bonsai-9b` on port `8080`):**

```powershell
& "$env:USERPROFILE\colibri\colibri-v2.4.0-windows-x86_64\coli.cmd" serve `
  --model "models\llm\bonsai-9b" `
  --port 8080 --model-id bonsai-9b --gpu 0
```

*(Verified on RTX 3050 6 GB Laptop GPU: all 32 layers resident on GPU, ~17 ms/token decode, full 3-scene `movie-AI` pipeline completes in ~2 minutes.)*

**Terminal 2 — Run the CLI pipeline:**

```powershell
$env:HF_ROUTER_URL = "http://127.0.0.1:8080/v1"
$env:HF_TOKEN = "colibri-local"
$env:HF_TEXT_MODEL = "bonsai-9b"
$env:IMAGE_PROVIDER = "local_pillow"    # or colibri_image / hf_sdxl / local_diffusers / auto
$env:VIDEO_PROVIDER = "local_ffmpeg"    # or comfyui_wan (with ComfyUI on :8000) / minimax / auto
$env:AUDIO_PROVIDER = "local_silence"   # or edge_tts / auto
$env:PIPELINE_MAX_CONCURRENCY = "1"     # keep 1 for Colibri's single-slot scheduler

python main.py --idea "A lighthouse keeper hears messages from the future."
```

**Or launch the Streamlit Studio:**

```powershell
python -m streamlit run streamlit_app.py
```

Open `http://localhost:8501`, select **`Local Colibri (v2.4.0)`** in the sidebar, and click **Generate movie** (or **Load checkpoint** to inspect the latest run in `output/project_state.json`).

### Resume & Single-Scene Regeneration

```powershell
python main.py --resume
python main.py --approve-keyframes --resume
python main.py --regen-scene 2 --from-stage keyframe
```

---

## Cloud Providers (Optional)

| Env Var | Purpose |
| --- | --- |
| `HF_TOKEN` | Hugging Face Router token (requires **"Make calls to Inference Providers"** permission) |
| `HF_ROUTER_URL` | Override OpenAI-compatible base URL (default `https://router.huggingface.co/v1`) |
| `HF_TEXT_MODEL` | LLM model ID (default `meta-llama/Llama-3.1-8B-Instruct`, or `bonsai-9b` on Colibri) |
| `MINIMAX_API_KEY` | Enables MiniMax H3 Image-to-Video API |
| `COMFYUI_URL` | ComfyUI server URL (default `http://127.0.0.1:8000`; keep Colibri on `8080` to avoid port conflicts) |
| `COLIBRI_BASE_URL` | Colibri OpenAI server URL for `qwen-image-2.1` keyframes (default `http://127.0.0.1:8080/v1`) |
| `PIPELINE_REQUIRE_KEYFRAME_REVIEW` | Set `true` to pause after keyframe generation before video rendering |

---

## Tests

```powershell
python -m pytest -v
```

---

## Attribution & License

- Licensed under the terms in [`LICENSE`](LICENSE).
- Created using Bonsai by Prism ML (`prism-ml/Ternary-Bonsai-2-9B-gguf`, Apache-2.0).
- Video weights from `unsloth/Wan2.2-TI2V-5B-GGUF` (Apache-2.0) and `city96/umt5-xxl-encoder-gguf` (Apache-2.0).
