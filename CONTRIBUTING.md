# Contributing to movie-AI

Thank you for your interest in contributing to **movie-AI**! Contributions of all sizes—bug fixes, new providers, documentation, and tests—are welcome.

## Development Setup

```bash
git clone https://github.com/veeda241/movie-AI.git
cd movie-AI
python -m pip install -r requirements.txt
python -m pytest -v
```

## How to Contribute

1. **Fork** the repository and create a branch from `main` (e.g. `feat/kokoro-tts-provider`).
2. **Keep changes focused** and follow the existing architecture:
   - Pydantic schemas and prompt builders live in `core/schemas.py`.
   - Agents (`agents/`) should stay pure (prompt → Pydantic model, no disk I/O).
   - New image/video/audio backends should implement the protocols in `providers/base.py` and register in `providers/__init__.py`.
3. **Add or update tests** in `tests/test_pipeline.py` so offline CI runs stay fast and green without requiring API keys or large model downloads.
4. **Never commit secrets, model weights, or generated outputs** (`models/`, `output/`, API tokens).
5. **Run checks** before opening your PR:
   ```bash
   python -m compileall -q core agents providers assembly pipeline scripts tests main.py streamlit_app.py
   python -m pytest -v
   ```
6. **Open a Pull Request** describing what changed, why, and how you tested it.

## License

By contributing, you agree that your contributions will be licensed under the repository's **GPL-3.0** license (see [`LICENSE`](LICENSE)).
