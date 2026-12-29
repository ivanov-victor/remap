from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class LLMRunner(Protocol):
    name: str

    def run_json(self, prompt: str, schema_cls: type[T], timeout: int = 180) -> T: ...


_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_ENVELOPE_KEYS = ("result", "response", "content", "text")


def extract_json_payload(raw: str) -> Any:
    text = raw.strip()
    if not text:
        raise ValueError("Empty LLM response")

    # 1. Try direct JSON (unwrapping CLI envelope objects when present)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            for key in _ENVELOPE_KEYS:
                val = parsed.get(key)
                if isinstance(val, str) and (
                    parsed.get("type") == "result" or len(parsed) == 1 or "response" in parsed
                ):
                    try:
                        return extract_json_payload(val)
                    except ValueError:
                        pass
        return parsed
    except json.JSONDecodeError:
        pass

    # 2. Try fenced code blocks
    for m in _FENCE_RE.finditer(text):
        inner = m.group(1).strip()
        try:
            return json.loads(inner)
        except json.JSONDecodeError:
            continue

    # 3. Try locating outermost JSON object or array
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = text.find(open_ch)
        end = text.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue

    raise ValueError(f"Could not extract valid JSON from response (len={len(text)})")


def _parse_and_validate[M: BaseModel](raw: str, schema_cls: type[M]) -> M:
    payload = extract_json_payload(raw)
    return schema_cls.model_validate(payload)


class AgyCLIRunner:
    name = "antigravity"

    def __init__(self, model: str | None = None) -> None:
        self.model = model
        self._bin = shutil.which("agy")
        if not self._bin:
            raise LLMError("`agy` (Antigravity CLI) not found on PATH.")

    def _invoke(self, prompt: str, schema_cls: type[BaseModel], timeout: int) -> str:
        with tempfile.TemporaryDirectory(prefix="remap-agy-") as tmpdir:
            schema_path = Path(tmpdir) / "schema.json"
            schema_path.write_text(
                json.dumps(schema_cls.model_json_schema(), ensure_ascii=False),
                encoding="utf-8",
            )
            cmd = [
                self._bin,
                "-p",
                "--output-format",
                "json",
                "--disable-slash-commands",
                "--json-schema",
                str(schema_path),
                "--print-timeout",
                f"{timeout}s",
            ]
            if self.model:
                cmd.extend(["--model", self.model])
            try:
                res = subprocess.run(
                    cmd,
                    input=prompt,
                    capture_output=True,
                    text=True,
                    timeout=timeout + 15,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise LLMError(f"agy CLI timed out after {timeout}s") from exc
            except OSError as exc:
                raise LLMError(f"Failed to execute agy CLI: {exc}") from exc

            if res.returncode != 0:
                err = (res.stderr or res.stdout).strip()[:400]
                raise LLMError(f"agy CLI failed (exit {res.returncode}): {err}")
            return res.stdout

    def run_json(self, prompt: str, schema_cls: type[T], timeout: int = 180) -> T:
        raw = self._invoke(prompt, schema_cls, timeout)
        try:
            return _parse_and_validate(raw, schema_cls)
        except (ValueError, ValidationError) as first_err:
            retry_prompt = (
                f"{prompt}\n\n"
                "YOUR PREVIOUS RESPONSE FAILED JSON SCHEMA VALIDATION:\n"
                f"{str(first_err)[:800]}\n"
                "Return ONLY valid JSON matching the requested schema, with no prose."
            )
            raw2 = self._invoke(retry_prompt, schema_cls, timeout)
            try:
                return _parse_and_validate(raw2, schema_cls)
            except (ValueError, ValidationError) as second_err:
                raise LLMError(f"Invalid JSON from agy CLI after retry: {second_err}") from second_err


class CodexCLIRunner:
    name = "codex"

    def __init__(self, model: str | None = None) -> None:
        self.model = model
        found = shutil.which("codex")
        if not found:
            raise LLMError("`codex` CLI not found on PATH.")
        self._bin = found

    def _executable(self) -> str:
        raw = Path(self._bin)
        try:
            resolved = raw.resolve()
        except OSError:
            return self._bin
        if resolved.name == raw.name:
            return str(resolved)
        return self._bin

    def _invoke(self, prompt: str, timeout: int) -> str:
        with tempfile.TemporaryDirectory(prefix="remap-codex-") as tmpdir:
            out_path = Path(tmpdir) / "last_msg.txt"
            cmd = [self._executable(), "exec", "--skip-git-repo-check", "-o", str(out_path)]
            if self.model:
                cmd.extend(["-m", self.model])
            cmd.append("-")
            try:
                res = subprocess.run(
                    cmd,
                    input=prompt,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise LLMError(f"codex CLI timed out after {timeout}s") from exc
            except OSError as exc:
                raise LLMError(f"Failed to execute codex CLI: {exc}") from exc

            if res.returncode != 0:
                err = (res.stderr or res.stdout).strip()[:400]
                raise LLMError(f"codex CLI failed (exit {res.returncode}): {err}")
            if out_path.is_file():
                return out_path.read_text(encoding="utf-8", errors="replace")
            return res.stdout

    def run_json(self, prompt: str, schema_cls: type[T], timeout: int = 180) -> T:
        raw = self._invoke(prompt, timeout)
        try:
            return _parse_and_validate(raw, schema_cls)
        except (ValueError, ValidationError) as first_err:
            retry_prompt = (
                f"{prompt}\n\n"
                "YOUR PREVIOUS RESPONSE FAILED JSON SCHEMA VALIDATION:\n"
                f"{str(first_err)[:800]}\n"
                "Return ONLY valid JSON matching the requested schema, with no prose."
            )
            raw2 = self._invoke(retry_prompt, timeout)
            try:
                return _parse_and_validate(raw2, schema_cls)
            except (ValueError, ValidationError) as second_err:
                raise LLMError(f"Invalid JSON from codex CLI after retry: {second_err}") from second_err


def resolve_runner(backend: str = "auto", model: str | None = None) -> LLMRunner:
    choice = backend.lower().strip()
    if choice in ("agy", "antigravity"):
        return AgyCLIRunner(model=model)
    if choice == "codex":
        return CodexCLIRunner(model=model)
    if choice == "auto":
        if shutil.which("agy"):
            return AgyCLIRunner(model=model)
        if shutil.which("codex"):
            return CodexCLIRunner(model=model)
        raise LLMError(
            "Neither `agy` (Antigravity CLI) nor `codex` CLI was found on PATH. "
            "Install and authenticate one of them, or pass --backend agy|codex."
        )
    raise LLMError(f"Unknown backend '{backend}'. Expected auto, agy, or codex.")
