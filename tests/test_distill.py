from __future__ import annotations

from remap.distill import distill_session, redact_secrets, verify_quote
from remap.models import DiscoveredSession, RawTurn


def test_redact_secrets_masks_tokens_and_headers() -> None:
    sample = (
        "OPENAI_API_KEY=sk-proj-abc1234567890defghijkl\n"
        "GH=ghp_123456789012345678901234567890\n"
        "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcDEF1234567890\n"
        "DB_PASSWORD='super_secret_password_99'\n"
    )
    redacted = redact_secrets(sample)
    assert "sk-proj-" not in redacted
    assert "ghp_" not in redacted
    assert "eyJhbGci" not in redacted
    assert "super_secret_password_99" not in redacted
    assert "[REDACTED]" in redacted


def test_distill_compresses_noise_and_collects_errors() -> None:
    huge_output = "OK\n" + ("x" * 20_000)
    session = DiscoveredSession(
        id="antigravity:s1",
        harness="antigravity",
        repo_root="/repo",
        cwd="/repo",
        path="/tmp/s1.jsonl",
        mtime=1000.0,
        match_tier=1,
        turns=[
            RawTurn(role="user", text="Run tests please"),
            RawTurn(role="tool", tool_name="Bash", tool_input="pytest", tool_ok=False, text="command not found sk-ant-secret01234567890123456789"),
            RawTurn(role="user", text="Use uv run pytest instead"),
            RawTurn(role="tool", tool_name="Bash", tool_input="uv run pytest", tool_ok=True, text=huge_output),
            RawTurn(role="assistant", text="Tests pass now."),
        ],
    )
    d = distill_session(session)
    assert len(d.trace_text) < 500
    assert "sk-ant-" not in d.trace_text
    assert "[tool] Bash(\"pytest\") -> FAIL:" in d.trace_text
    assert "[tool] Bash(\"uv run pytest\") -> OK" in d.trace_text
    assert len(d.tool_errors) == 1
    assert "sk-ant-" not in d.tool_errors[0]


def test_verify_quote_strict_vs_paraphrase() -> None:
    trace = "USER: No, never run pytest directly,\nalways use   uv run pytest\nASSISTANT: ok"
    assert verify_quote("always use uv run pytest", trace)
    assert verify_quote("never run pytest directly, always use uv run pytest", trace)
    assert not verify_quote("please execute pytest via uv runner", trace)
    assert not verify_quote("short", trace)


def test_redact_truncated_and_unclosed_pem_private_key() -> None:
    pem_body = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQ\n" * 40
    full_pem = f"Here is the key:\n-----BEGIN RSA PRIVATE KEY-----\n{pem_body}-----END RSA PRIVATE KEY-----\nDone."
    unclosed_pem = f"Log snippet:\n-----BEGIN PRIVATE KEY-----\n{pem_body[:300]}"
    session = DiscoveredSession(
        id="antigravity:pem",
        harness="antigravity",
        repo_root="/repo",
        cwd="/repo",
        path="/tmp/pem.jsonl",
        mtime=1000.0,
        match_tier=1,
        turns=[
            RawTurn(role="user", text=full_pem),
            RawTurn(role="tool", tool_name="Bash", tool_input="cat id_rsa", tool_ok=False, text=unclosed_pem),
        ],
    )
    d = distill_session(session)
    assert "MIIEvQIBADAN" not in d.trace_text
    assert "BEGIN RSA PRIVATE KEY" not in d.trace_text
    assert "BEGIN PRIVATE KEY" not in d.trace_text
    assert "[REDACTED_PRIVATE_KEY]" in d.trace_text
    assert len(d.tool_errors) == 1
    assert "MIIEvQIBADAN" not in d.tool_errors[0]
    assert "[REDACTED_PRIVATE_KEY]" in d.tool_errors[0]


def test_redact_json_secrets_and_high_entropy() -> None:
    high_entropy = "aB3dE5fG7hI9jK1lM3nO5pQ7rS9tU1vW3xY5"
    sample = f'{{"password": "mysecret123", "api_key": "abcdefgh1234", "custom": "{high_entropy}"}}'
    redacted = redact_secrets(sample)
    assert "mysecret123" not in redacted
    assert "abcdefgh1234" not in redacted
    assert high_entropy not in redacted
    assert '"password": "[REDACTED]"' in redacted
    assert '"api_key": "[REDACTED]"' in redacted
    assert '"custom": "[REDACTED]"' in redacted
