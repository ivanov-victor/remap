from __future__ import annotations

import json
import subprocess
from typing import Any

from pydantic import BaseModel

from remap.llm import AgyCLIRunner, extract_json_payload, resolve_runner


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
