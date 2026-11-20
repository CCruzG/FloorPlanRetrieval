"""Adapter conversion in tools/run_placement_agent.py. No network, no index needed."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO))

import run_placement_agent as R  # noqa: E402


def test_sdk_to_dict():
    resp = NS(content=[NS(type="text", text="thinking"),
                       NS(type="tool_use", id="tu_1", name="set_t", input={"wall": "w", "t": 0.4}),
                       NS(type="thinking", thinking="skip")],
              stop_reason="tool_use", usage=NS(input_tokens=120, output_tokens=33))
    d = R.sdk_to_dict(resp)
    assert d == {"content": [{"type": "text", "text": "thinking"},
                             {"type": "tool_use", "id": "tu_1", "name": "set_t",
                              "input": {"wall": "w", "t": 0.4}}],
                 "stop_reason": "tool_use",
                 "usage": {"input_tokens": 120, "output_tokens": 33}}


def test_retry_then_success():
    import anthropic
    ok = NS(content=[], stop_reason="end_turn", usage=NS(input_tokens=1, output_tokens=1))
    calls = []

    class C:
        class messages:
            @staticmethod
            def create(**kw):
                calls.append(kw)
                if len(calls) < 3:
                    raise anthropic.RateLimitError(
                        "x", response=__import__("httpx").Response(
                            429, request=__import__("httpx").Request("POST", "http://x")),
                        body=None)
                return ok
    m = R.AnthropicModel("m", client=C(), sleep=lambda s: None)
    assert m("sys", [], [])["stop_reason"] == "end_turn" and len(calls) == 3
    assert calls[0]["model"] == "m" and calls[0]["max_tokens"] == 16000
