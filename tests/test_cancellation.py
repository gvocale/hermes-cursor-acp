"""Exercise Hermes' non-HTTP client abort with a real, offline ACP subprocess."""

import logging
import sys
import textwrap
import threading
import time

import pytest

from test_local_fixes import _load_plugin


@pytest.mark.parametrize("phase", ["prompt", "retry-backoff", "startup"])
def test_hermes_abort_releases_cursor_request(tmp_path, monkeypatch, caplog, phase):
    from agent.client_lifecycle import ClientLifecycleMixin

    class RequestOwner(ClientLifecycleMixin):
        provider = "cursor-acp"
        model = "cursor-acp"
        base_url = "acp://cursor"

    fake_agent = tmp_path / "fake_agent.py"
    fake_agent.write_text(textwrap.dedent("""
        import json
        from pathlib import Path
        import sys
        import time

        for line in sys.stdin:
            request = json.loads(line)
            method = request["method"]
            result = {"sessionId": "offline"} if method == "session/new" else {}
            if method == "session/prompt":
                Path("prompt-received").touch()
                if sys.argv[1] != "retry-backoff":
                    time.sleep(30)
                print(json.dumps({
                    "jsonrpc": "2.0",
                    "method": "session/update",
                    "params": {"sessionId": "offline", "update": {
                        "sessionUpdate": "agent_message_chunk",
                        "content": {"type": "text", "text": "Error: RetriableError: [unavailable]"},
                    }},
                }), flush=True)
                result = {"stopReason": "end_turn"}
            print(json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}), flush=True)
    """))
    monkeypatch.setenv("HERMES_CURSOR_ACP_TRANSIENT_RETRIES", "1")
    monkeypatch.setenv("HERMES_CURSOR_ACP_TRANSIENT_BACKOFF", "4")
    monkeypatch.setenv("HERMES_CURSOR_ACP_MODE", "")
    caplog.set_level(logging.WARNING)
    plugin = _load_plugin()
    client_type = plugin._make_client_class()
    spawn_started = threading.Event()
    release_spawn = threading.Event()
    children = []

    class StartupGatedClient(client_type):
        def _spawn(self):
            spawn_started.set()
            if not release_spawn.wait(timeout=10):
                raise TimeoutError("ACP startup fixture was never released")
            proc = super()._spawn()
            children.append(proc)
            return proc

    create_client = StartupGatedClient if phase == "startup" else plugin.cursor_acp.create_client
    client = create_client(
        command=sys.executable, args=[str(fake_agent), phase], acp_cwd=str(tmp_path),
    )
    owner = RequestOwner()
    owner._store_request_slot("_request_client_cache", client, {})
    stream = client.chat.completions.create(
        messages=[{"role": "user", "content": "Offline cancellation fixture"}],
        stream=True,
        timeout=15,
    )
    prompt_received = tmp_path / "prompt-received"
    try:
        if phase == "startup":
            assert spawn_started.wait(timeout=5)
        else:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                if prompt_received.exists() and (
                    phase == "prompt" or "retrying in this session in 4.0s" in caplog.text
                ):
                    break
                if not stream._worker.is_alive():
                    next(stream)
                    pytest.fail("ACP worker exited before the fixture stalled")
                time.sleep(0.01)
            else:
                pytest.fail(f"ACP fixture did not reach {phase}")

        with client._active_process_lock:
            children.extend(client._active_processes)
        start = time.monotonic()
        owner._abort_request_openai_client(client, reason="stream_interrupt_abort")
        release_spawn.set()
        stream._worker.join(timeout=2)
        elapsed = time.monotonic() - start
        assert not stream._worker.is_alive(), f"ACP worker still running after {elapsed:.2f}s in {phase}"
        assert elapsed < 2
        proc, = children
        assert proc.poll() is not None
        if phase == "startup":
            assert not prompt_received.exists()
        assert not client._active_processes
        assert owner._request_client_cache["poisoned"]
        with pytest.raises((ConnectionError, RuntimeError)):
            next(stream)
        print(f"{phase}: Stop reaped the ACP subprocess and released the worker in {elapsed:.3f}s")
    finally:
        release_spawn.set()
        stream.close()
        client.close()
        stream._worker.join(timeout=5)
