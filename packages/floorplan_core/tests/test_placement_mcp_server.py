"""Tool dispatch of tools/placement_mcp_server.py with a fake session. No network, no index."""
import base64
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO))

import pytest  # noqa: E402

pytest.importorskip("mcp")
import placement_mcp_server as M  # noqa: E402

PNG = base64.b64encode(b"\x89PNG").decode()


class FakeSession:
    def __init__(self):
        self.calls, self.ended, self.tr, self.lim = [], None, {"status": None}, None

    def call(self, name, params, why):
        self.calls.append((name, params, why))
        if name == "finish":
            self.ended = ("stuck", "x")
        if name == "set_t":
            return {"content": [{"type": "text", "text": "ok"},
                                {"type": "image", "source": {"type": "base64",
                                 "media_type": "image/png", "data": PNG}}]}
        return {"content": [{"type": "text", "text": "Rejected"}], "is_error": True}

    def limit(self):
        return self.lim

    def finish_run(self, status, reason):
        self.tr = {"status": status, "reason": reason}
        return self.tr


def test_tool_list_matches_agent_tools():
    names = [t["name"] for t in M.tool_defs()]
    assert names[0] == "get_start" and "finish" in names and "set_line" in names
    assert all("why" in t["input_schema"]["properties"] for t in M.tool_defs()[1:])


def test_dispatch_and_close():
    s, closed = FakeSession(), []
    h = M.Handler(s, [{"type": "text", "text": "start"}], closed.append)
    c, err = h.dispatch("get_start", {})
    assert c == [{"type": "text", "text": "start"}] and not err
    c, err = h.dispatch("set_t", {"wall": "w", "t": 0.4, "why": "because"})
    assert s.calls[-1] == ("set_t", {"wall": "w", "t": 0.4}, "because")
    assert c[1] == {"type": "image", "data": PNG, "mimeType": "image/png"} and not err
    c, err = h.dispatch("move_node", {"why": "w"})
    assert err and not h.closed
    c, err = h.dispatch("nope", {})
    assert err
    c, err = h.dispatch("finish", {"status": "stuck", "reason": "x", "why": "y"})
    assert h.closed and closed[0]["status"] == "stuck" and M.ENDED_TEXT in c[-1]["text"]
    c, err = h.dispatch("set_t", {"why": "late"})
    assert err and len(s.calls) == 3


def test_budget_limit_closes():
    s = FakeSession()
    s.lim = ("budget", "16 tool calls")
    h = M.Handler(s, None)
    h.dispatch("set_t", {"why": "w"})
    assert h.closed and s.tr["status"] == "budget"
