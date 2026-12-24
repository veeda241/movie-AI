# movie-AI

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![Pydantic v2](https://img.shields.io/badge/Pydantic-v2-E92063.svg)](https://docs.pydantic.dev/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![FFmpeg](https://img.shields.io/badge/Assembly-FFmpeg-007808.svg)](https://ffmpeg.org/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

**Open-source, local-first, schema-validated Image-to-Video (I2V) multi-agent movie pipeline.**

Turn a one-sentence idea into a visually consistent, multi-scene short movie (`final_movie.mp4`) using a global **Production Bible**, mandatory **keyframe-to-video (I2V)** generation, **asyncio** scene parallelism, **atomic JSON checkpointing**, pluggable local/cloud backends, and **FFmpeg post-production assembly**—complete with a **Streamlit Studio** UI.

Runs **100% offline** on a 6 GB laptop GPU using **Colibri `v2.4.0` CUDA (`Ternary-Bonsai-2-9B`)** and **ComfyUI-GGUF (`Wan2.2-TI2V-5B-GGUF`)**, with optional cloud fallbacks for **Hugging Face Router** and **MiniMax H3**.

---

## Features

- **Global `ProductionBible`:** Locks visual style, color palette, lighting, aspect ratio, and fixed character appearance tokens across every scene.
- **Mandatory Keyframe → I2V Flow:** Generates `scene_N_keyframe.png` first (with optional user approval gate) before animating each scene into video.
- **Typed Pydantic v2 Schemas:** Strict validation at the LLM boundary with balanced JSON extraction, automatic repair retries, and exponential backoff (`429`/`502`/`503`/`504`).
- **Async DAG Orchestration & Checkpointing:** Runs per-scene planning, keyframes, video, and audio concurrently under `asyncio.Semaphore`; saves `output/project_state.json` after every stage for `--resume` and **single-scene regeneration**.
- **Pluggable Provider Architecture:** Swap local and cloud backends behind clean protocols (`ImageProvider`, `VideoProvider`, `AudioProvider`) with automatic fallback chains.
- **Real FFmpeg Final Assembly:** Normalizes resolution/FPS/codec, pads or trims stereo audio, applies `fade`/`dissolve`/`crossfade` transitions, and exports `output/final_movie.mp4`.
- **Example Included:** See [`examples/lighthouse_echo/`](examples/lighthouse_echo/) for a verified 100% offline run (`The Lighthouse Echo` — `final_movie.mp4`, keyframes, scene packets, and `project_state.json`).

---

## Architecture

```mermaid
flowchart TD
    UI["Streamlit Studio / CLI"] --> Engine["Async Orchestrator + StateStore (project_state.json)"]

    subgraph Stage1["Stage 1: Story & Bible (Sequential)"]
        Dir["DirectorAgent -> ProductionBible + SceneBeats"] --> Scr["ScreenwriterAgent -> ScriptBlocks"]
    end

    subgraph Stage2["Stage 2: Per-Scene Planning (Parallel)"]
        Cin["CinematographerAgent -> CameraPlan & Motion"]
        Aud["AudioAgent -> Voiceover & SFX Cues"]
        Cin --> Ed["EditorAgent -> EditPlan & Cut Durations"]
        Aud --> Ed
    end

    subgraph Stage3["Stage 3: Keyframes (Parallel, I2V Anchors)"]
        KF["ImageProvider (Colibri Qwen-Image / SDXL / Diffusers / Pillow)"]
        KF --> Gate{"Optional User Review Gate"}
    end

    subgraph Stage4["Stage 4: Video & Voice (Parallel)"]
        Vid["VideoProvider (ComfyUI Wan2.2 / MiniMax I2V / HF Wan / FFmpeg I2V)"]
        TTS["AudioProvider (Edge TTS / Local WAV)"]
    end

    subgraph Stage5["Stage 5: Post-Production"]
        FF["FFmpeg AssemblyEngine -> final_movie.mp4"]
    end

    Engine --> Stage1 --> Stage2 --> Stage3 --> Gate --> Stage4 --> Stage5
```

### Project Layout

```text
movie-AI/
├── core/
│   ├── config.py            # Dynamic env-backed configs (LLM, Image, Video, Audio, Assembly, Pipeline)
│   ├── schemas.py           # Pydantic v2 models (ProductionBible, ScenePacket, EditPlan) & prompt builders
│   ├── state.py             # Atomic JSON checkpointing & single-scene invalidation
│   └── llm.py               # OpenAI-compatible LLM client (Colibri / HF Router + JSON repair & backoff)
├── agents/                  # Pure prompt -> Pydantic schema agents
│   ├── director.py
│   ├── screenwriter.py
│   ├── cinematographer.py
│   ├── audio.py
│   └── editor.py
├── providers/               # Pluggable backends with fallback chains
│   ├── base.py              # ImageProvider, VideoProvider, AudioProvider protocols
│   ├── image/               # colibri_image.py, hf_sdxl.py, local_diffusers.py, local_pillow.py
│   ├── video/               # comfyui_wan.py, minimax_i2v.py, hf_wan.py, local_ffmpeg.py
│   └── audio/               # edge_tts.py, local_silence.py
├── assembly/
│   └── ffmpeg_stitcher.py   # Clip normalization, audio padding/mixing, transitions -> final_movie.mp4
├── pipeline/
│   └── orchestrator.py      # Async DAG runner, review gate, resume & single-scene regen
├── configs/
│   ├── generative_model.example.json
│   └── models_manifest.json # Exact upstream repos, filenames, sizes & licenses
├── examples/
│   └── lighthouse_echo/     # Verified offline run output (MP4, keyframes, state & scene JSONs)
├── scripts/
│   ├── download_wan22_models.ps1
│   ├── move_bonsai_to_project.ps1
│   └── print_lora_command.py
├── tests/
│   └── test_pipeline.py
├── main.py                  # CLI entrypoint
└── streamlit_app.py         # Streamlit dashboard
```

---

## Installation

```bash
git clone https://github.com/veeda241/movie-AI.git
cd movie-AI
python -m pip install -r requirements.txt

# Optional: local Diffusers SDXL image generation
python -m pip install -r requirements-model.txt
```

> **Windows note:** FFmpeg is bundled automatically via `imageio-ffmpeg`, so no separate system FFmpeg install is required.

---

## Local Models (`models/` — gitignored)

Model weights (~**10.30 GB** total) exceed GitHub's file-size limits and are listed in [`configs/models_manifest.json`](configs/models_manifest.json):

| Model | Role | Upstream Repo | Local Path | Size | License |
| --- | --- | --- | --- | --- | --- |
| `Ternary-Bonsai-2-9B-Q2_0.gguf` | Local LLM agents (Colibri CUDA) | [`prism-ml/Ternary-Bonsai-2-9B-gguf`](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf) | `models/llm/bonsai-9b/` | `2.38 GB` | Apache-2.0 |
| `Wan2.2-TI2V-5B-Q4_K_M.gguf` | I2V / T2V video DiT (ComfyUI-GGUF) | [`unsloth/Wan2.2-TI2V-5B-GGUF`](https://huggingface.co/unsloth/Wan2.2-TI2V-5B-GGUF) | `models/unet/` | `3.20 GB` | Apache-2.0 |
| `Wan2.2_VAE.safetensors` | Wan2.2 video VAE (ComfyUI) | [`unsloth/Wan2.2-TI2V-5B-GGUF`](https://huggingface.co/unsloth/Wan2.2-TI2V-5B-GGUF) | `models/vae/` | `1.31 GB` | Apache-2.0 |
| `umt5-xxl-encoder-Q4_K_M.gguf` | Quantized text encoder (`CLIPLoaderGGUF`) | [`city96/umt5-xxl-encoder-gguf`](https://huggingface.co/city96/umt5-xxl-encoder-gguf) | `models/text_encoders/` | `3.40 GB` | Apache-2.0 |

### Download Wan2.2 Weights (Windows, resumable)

```powershell
.\scripts\download_wan22_models.ps1
```

To let **ComfyUI** load directly from `movie-AI/models/`, add `extra_model_paths.yaml` in your ComfyUI folder:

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

## Quick Start

### Option A — 100% Offline with Colibri `v2.4.0` CUDA

1. Install [Colibri `v2.4.0`](https://github.com/JustVugg/colibri/releases) (base + CUDA overlay on RTX GPUs), run `coli setup`, and pick `bonsai-9b`.
2. Start Colibri on port **`8080`** (keeps port `8000` free for ComfyUI):

```powershell
coli serve --model "models\llm\bonsai-9b" --port 8080 --model-id bonsai-9b --gpu 0
```

*(Verified on RTX 3050 6 GB Laptop GPU: all 32 layers on GPU, ~17 ms/token decode, full 3-scene pipeline in ~2 minutes.)*

3. Run the CLI:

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

### Option B — Streamlit Studio UI

```powershell
python -m streamlit run streamlit_app.py
```

Open `http://localhost:8501`, pick your **LLM backend** (`Local Colibri (v2.4.0)` or `Hugging Face Router`), choose providers, and click **Generate movie**—or click **Load checkpoint** to inspect a saved run.

### Resume & Single-Scene Regeneration

```powershell
python main.py --resume
python main.py --approve-keyframes --resume
python main.py --regen-scene 2 --from-stage keyframe
```

---

## Configuration Reference

| Env Var | Default | Purpose |
| --- | --- | --- |
| `HF_TOKEN` | — | Hugging Face Router token (requires *"Make calls to Inference Providers"*); not required for `127.0.0.1`/`localhost` |
| `HF_ROUTER_URL` | `https://router.huggingface.co/v1` | OpenAI-compatible LLM base URL (Colibri, Ollama, LM Studio, Groq, etc.) |
| `HF_TEXT_MODEL` | `meta-llama/Llama-3.1-8B-Instruct` | Text model ID (use `bonsai-9b` with Colibri) |
| `MINIMAX_API_KEY` | — | Enables MiniMax H3 Image-to-Video API |
| `IMAGE_PROVIDER` | `auto` | `auto`, `colibri_image`, `hf_sdxl`, `local_diffusers`, `local_pillow` |
| `VIDEO_PROVIDER` | `auto` | `auto`, `comfyui_wan`, `minimax`, `hf_wan`, `local_ffmpeg` |
| `AUDIO_PROVIDER` | `auto` | `auto`, `edge_tts`, `local_silence` |
| `COMFYUI_URL` | `http://127.0.0.1:8000` | ComfyUI server URL for `Wan2.2-TI2V-5B-GGUF` |
| `COLIBRI_BASE_URL` | `http://127.0.0.1:8080/v1` | Colibri server URL for `qwen-image-2.1` keyframes |
| `PIPELINE_MAX_CONCURRENCY` | `3` | Max concurrent scene tasks (`1` recommended for local Colibri) |
| `PIPELINE_REQUIRE_KEYFRAME_REVIEW` | `false` | Pause after Stage 3 for manual keyframe approval before video rendering |

---

## Testing

```bash
python -m pytest -v
```

---

## Roadmap

- [ ] Local neural TTS provider (Piper / Kokoro) for offline dialogue synthesis
- [ ] Background music / SFX audio mixing layer in `AssemblyEngine`
- [ ] Subtitle (`.srt`) generation & burn-in from `ScriptBlock` dialogue
- [ ] Character reference image / IP-Adapter support for keyframe consistency
- [ ] Cross-platform shell download script (`download_wan22_models.sh`)

---

## Contributing

Contributions, bug reports, and new provider plugins are welcome! See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) before opening a pull request.

---

## License & Attribution

- **Project-owned code:** Released under the **MIT License** — see [`LICENSE`](LICENSE). Earlier versions distributed under GPL-3.0 retain their original licensing rights. Third-party software, models and assets retain their respective licenses.
- **Model Attribution:**
  - Created using Bonsai by Prism ML (`prism-ml/Ternary-Bonsai-2-9B-gguf`, Apache-2.0).
  - Video weights by Wan Team / QuantStack / Unsloth (`unsloth/Wan2.2-TI2V-5B-GGUF`, Apache-2.0).
  - Quantized text encoder by city96 (`city96/umt5-xxl-encoder-gguf`, Apache-2.0).
  - Local MoE/GGUF inference runtime powered by [Colibri](https://github.com/JustVugg/colibri).
