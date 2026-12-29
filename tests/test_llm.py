from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from remap.llm import AgyCLIRunner, CodexCLIRunner, extract_json_payload, resolve_runner


class _Demo(BaseModel):
    answer: int


def test_extract_json_payload_unwraps_envelopes_and_fences() -> None:
    assert extract_json_payload(json.dumps({"type": "result", "result": '{"answer": 42}'})) == {"answer": 42}
    assert extract_json_payload(json.dumps({"response": '```json\n{"answer": 7}\n```'})) == {"answer": 7}
    assert extract_json_payload('Here you go:\n{"answer": 9}') == {"answer": 9}


def test_agy_runner_invokes_expected_cli_flags(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    monkeypatch.setattr("shutil.which", lambda name: "/usr/local/bin/agy" if name == "agy" else None)

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured["input"] = kwargs.get("input")
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=json.dumps({"response": '{"answer": 123}'}),
            stderr="",
        )

    monkeypatch.setattr("subprocess.run", fake_run)

    runner = resolve_runner("auto")
    assert isinstance(runner, AgyCLIRunner)
    out = runner.run_json("compute it", _Demo)
    assert out.answer == 123
    assert captured["input"] == "compute it"
    assert "-p" in captured["cmd"]
    assert "--output-format" in captured["cmd"]
    assert "--disable-slash-commands" in captured["cmd"]
    assert "--json-schema" in captured["cmd"]


def test_codex_runner_resolves_symlink_binary(tmp_path: Path, monkeypatch: Any) -> None:
    real_bin = tmp_path / "releases" / "bin" / "codex"
    real_bin.parent.mkdir(parents=True)
    real_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    real_bin.chmod(0o755)

    link_bin = tmp_path / "local" / "bin" / "codex"
    link_bin.parent.mkdir(parents=True)
    link_bin.symlink_to(real_bin)

    captured: dict[str, Any] = {}
    monkeypatch.setattr("shutil.which", lambda name: str(link_bin) if name == "codex" else None)

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_text(json.dumps({"answer": 99}), encoding="utf-8")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr("subprocess.run", fake_run)

    runner = resolve_runner("codex", model="gpt-6-luna")
    assert isinstance(runner, CodexCLIRunner)
    out = runner.run_json("hi", _Demo)
    assert out.answer == 99
    assert captured["cmd"][0] == str(real_bin.resolve())
    assert "-m" in captured["cmd"]
    assert "gpt-6-luna" in captured["cmd"]


def test_codex_runner_keeps_symlink_for_renamed_launcher(tmp_path: Path, monkeypatch: Any) -> None:
    shim_bin = tmp_path / "tools" / "shim"
    shim_bin.parent.mkdir(parents=True)
    shim_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    shim_bin.chmod(0o755)

    link_bin = tmp_path / "local" / "bin" / "codex"
    link_bin.parent.mkdir(parents=True)
    link_bin.symlink_to(shim_bin)

    captured: dict[str, Any] = {}
    monkeypatch.setattr("shutil.which", lambda name: str(link_bin) if name == "codex" else None)

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_text(json.dumps({"answer": 77}), encoding="utf-8")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr("subprocess.run", fake_run)

    runner = resolve_runner("codex")
    out = runner.run_json("hi", _Demo)
    assert out.answer == 77
    assert captured["cmd"][0] == str(link_bin)
