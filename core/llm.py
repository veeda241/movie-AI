from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any, TypeVar

import requests
from pydantic import TypeAdapter, ValidationError

from core.config import LLMConfig

T = TypeVar("T")

_RETRYABLE_STATUS_CODES = {429, 502, 503, 504}
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def extract_generated_text(response_data: Any) -> str:
    choices = getattr(response_data, "choices", None)
    if choices:
        first_choice = choices[0]
        message = getattr(first_choice, "message", None)
        if message is None:
            raise RuntimeError("HF chat completion returned an unexpected response shape.")
        content = getattr(message, "content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            chunks: list[str] = []
            for item in content:
                if isinstance(item, str):
                    chunks.append(item)
                elif isinstance(item, dict):
                    if "text" in item:
                        chunks.append(str(item["text"]))
                    elif "content" in item:
                        chunks.append(str(item["content"]))
                    else:
                        chunks.append(json.dumps(item))
                else:
                    chunks.append(str(item))
            return "".join(chunks)
        return str(content)

    if isinstance(response_data, list):
        if not response_data:
            raise RuntimeError("HF text generation returned an empty response.")
        first_item = response_data[0]
        if isinstance(first_item, dict) and "generated_text" in first_item:
            return str(first_item["generated_text"])
        return json.dumps(first_item)

    if isinstance(response_data, dict):
        if "error" in response_data:
            raise RuntimeError(str(response_data["error"]))
        if "choices" in response_data and response_data["choices"]:
            first_choice = response_data["choices"][0]
            message = first_choice.get("message", {}) if isinstance(first_choice, dict) else {}
            content = message.get("content", "") if isinstance(message, dict) else ""
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "".join(
                    str(item.get("text", item.get("content", ""))) if isinstance(item, dict) else str(item)
                    for item in content
                )
            return str(content)
        if "generated_text" in response_data:
            return str(response_data["generated_text"])
        return json.dumps(response_data)

    raise RuntimeError(f"Unexpected HF text generation response type: {type(response_data).__name__}")


def extract_json_block(text: str) -> str | None:
    """Extract the first balanced JSON object or array-of-objects from text, ignoring prose footnotes like [1]."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = _FENCE_RE.sub("", cleaned).strip()

    fallback: str | None = None
    length = len(cleaned)
    i = 0
    while i < length:
        ch = cleaned[i]
        if ch in "{[":
            end = _scan_balanced(cleaned, i)
            if end is not None:
                candidate = cleaned[i : end + 1]
                try:
                    parsed = json.loads(candidate)
                except json.JSONDecodeError:
                    pass
                else:
                    if isinstance(parsed, dict):
                        return candidate
                    if isinstance(parsed, list) and (not parsed or any(isinstance(item, dict) for item in parsed)):
                        return candidate
                    if fallback is None:
                        fallback = candidate
        i += 1
    return fallback


def _scan_balanced(text: str, start: int) -> int | None:
    stack: list[str] = []
    in_string = False
    escape = False
    pairs = {"{": "}", "[": "]"}

    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch in pairs:
            stack.append(pairs[ch])
        elif ch in "}]":
            if not stack or stack[-1] != ch:
                return None
            stack.pop()
            if not stack:
                return idx
    return None


def _is_retryable(exc: Exception) -> bool:
    status_code = getattr(getattr(exc, "response", None), "status_code", None)
    if status_code in _RETRYABLE_STATUS_CODES:
        return True
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("429", "503", "502", "504", "rate limit", "temporarily unavailable", "loading"))


class LLMClient:
    """Unified Hugging Face LLM client with structured JSON extraction, Pydantic validation, and backoff."""

    def __init__(self, config: LLMConfig | None = None) -> None:
        self._explicit_config = config

    @property
    def config(self) -> LLMConfig:
        return self._explicit_config or LLMConfig.from_env()

    def _post_chat_completion(self, cfg: LLMConfig, user_prompt: str) -> Any:
        token = cfg.api_key.strip()
        base = cfg.base_url.rstrip("/")
        is_local = "127.0.0.1" in base or "localhost" in base
        if not token and not is_local:
            raise RuntimeError("HF_TOKEN is not set. Set a valid Hugging Face token and rerun the pipeline.")

        url = f"{base}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        payload = {
            "model": cfg.model,
            "messages": [
                {"role": "system", "content": "You are a strict JSON generator. Output only raw valid JSON."},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": cfg.max_tokens,
            "temperature": cfg.temperature,
            "top_p": cfg.top_p,
        }
        response = requests.post(url, headers=headers, json=payload, timeout=cfg.timeout_seconds)
        if response.status_code == 403 and "inference providers" in response.text.lower():
            raise RuntimeError(
                "HF_TOKEN lacks 'Make calls to Inference Providers' permission (HTTP 403). "
                "Update or regenerate your token at https://huggingface.co/settings/tokens."
            )
        if response.status_code >= 400:
            err = requests.HTTPError(
                f"HTTP {response.status_code} from {url} for model '{cfg.model}': {response.text[:300]}",
                response=response,
            )
            raise err
        return response.json()

    def generate_json(self, prompt: str, schema: Any | None = None) -> Any:
        cfg = self.config
        schema_hint = ""
        adapter: TypeAdapter[Any] | None = None
        if schema is not None:
            adapter = TypeAdapter(schema)
            try:
                schema_hint = f"\n\nJSON Schema:\n{json.dumps(adapter.json_schema(), ensure_ascii=False)}"
            except Exception:
                schema_hint = ""

        current_prompt = (
            f"{prompt}{schema_hint}\n\n"
            "Return only valid JSON matching the requested schema. Do not include markdown fences or commentary."
        )

        last_error: Exception | None = None
        for attempt in range(1, cfg.max_retries + 1):
            try:
                response = self._post_chat_completion(cfg, current_prompt)
                raw_text = extract_generated_text(response).strip()
            except Exception as exc:
                last_error = exc
                if _is_retryable(exc) and attempt < cfg.max_retries:
                    delay = cfg.retry_base_delay_seconds * (2 ** (attempt - 1))
                    print(
                        f"[LLMClient] transient error ({exc}), retrying in {delay:.1f}s "
                        f"({attempt}/{cfg.max_retries})",
                        flush=True,
                    )
                    time.sleep(delay)
                    continue
                detail = str(exc).strip() or type(exc).__name__
                raise RuntimeError(f"HF text generation failed: {detail}") from exc

            parsed = self._parse_json(raw_text)
            if parsed is None:
                last_error = ValueError(f"HF model returned invalid JSON: {raw_text[:400]}")
                if attempt < cfg.max_retries:
                    current_prompt = (
                        f"{prompt}{schema_hint}\n\n"
                        "Your previous reply was not valid JSON. Return ONLY raw valid JSON now."
                    )
                    continue
                raise last_error

            if adapter is not None:
                try:
                    return adapter.validate_python(parsed)
                except ValidationError as exc:
                    last_error = exc
                    if attempt < cfg.max_retries:
                        current_prompt = (
                            f"{prompt}{schema_hint}\n\n"
                            f"Your previous JSON failed schema validation: {exc.errors()[:3]}\n"
                            "Return corrected raw valid JSON only."
                        )
                        continue
                    raise ValueError(f"HF model output failed schema validation: {exc}") from exc

            return parsed

        raise RuntimeError(f"HF text generation failed after retries: {last_error}")

    async def agenerate_json(
        self,
        prompt: str,
        schema: Any | None = None,
        semaphore: asyncio.Semaphore | None = None,
    ) -> Any:
        if semaphore is not None:
            async with semaphore:
                return await asyncio.to_thread(self.generate_json, prompt, schema)
        return await asyncio.to_thread(self.generate_json, prompt, schema)

    @staticmethod
    def _parse_json(raw_text: str) -> Any | None:
        cleaned = _FENCE_RE.sub("", raw_text.strip()).strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            candidate = extract_json_block(cleaned)
            if candidate is None:
                return None
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                return None
