"""Stdio MCP server that lets the Claude Code CLI drive the placement agent (2026-11-20).
One server process = one run. Tools are the placement tools of placement_agent._tools()
(same names, same schemas, `why` required) plus `get_start`, which returns the first message
(text + PNG). `finish` or a budget limit closes the run: the transcript is written, the model
is told the run has ended. If the process stops before that, it closes the run as
`no_tool_call`. The runner (tools/run_placement_agent.py --via-cli) starts this server.

  .venv/bin/python tools/placement_mcp_server.py --case tp002-u2 --out DIR [--result FILE]
"""
import argparse
import asyncio
import contextlib
import json
import signal
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from packages.floorplan_core import placement_agent as A  # noqa: E402

ENDED_TEXT = "The run has ended. No further tool calls are accepted. Stop now."
GET_START = {"name": "get_start",
             "description": "Return the unit state, the rule handover and the plan image. "
                            "Call this first, once.",
             "input_schema": {"type": "object", "properties": {}, "required": []}}


def tool_defs():
    return [GET_START] + A._tools()


def _to_mcp(blocks):
    """Anthropic-format blocks -> list of MCP content dicts."""
    out = []
    for b in blocks:
        if b.get("type") == "image":
            s = b["source"]
            out.append({"type": "image", "data": s["data"], "mimeType": s["media_type"]})
        else:
            out.append({"type": "text", "text": b.get("text", "")})
    return out


class Handler:
    """Tool dispatch; holds the Session. `on_close(transcript)` runs once when the run ends."""

    def __init__(self, session, first, on_close=None, factory=None):
        # `factory() -> (session, first)` builds the session on the first call: the case build
        # takes seconds, and the CLI marks a server that is slow to answer as failed.
        self.session, self.first, self.on_close, self.factory = session, first, on_close, factory
        self.closed = False

    def _ensure(self):
        if self.session is None and self.factory:
            self.session, self.first = self.factory()
            if self.first is None:  # no_handover: the run closed in start()
                self.closed = True
                if self.on_close:
                    self.on_close(self.session.tr)

    def close(self, status, reason):
        if self.session is None:
            return None
        if not self.closed:
            self.closed = True
            tr = self.session.finish_run(status, reason)
            if self.on_close:
                self.on_close(tr)
        return self.session.tr

    def dispatch(self, name, args):
        """-> (content dicts, is_error)."""
        self._ensure()
        S = self.session
        if self.closed and not (name == "get_start" and self.first is None):
            return [{"type": "text", "text": ENDED_TEXT}], True
        if name == "get_start":
            if self.first is None:  # no_handover or solved_by_search: closed in start()
                tr = self.session.tr
                return [{"type": "text", "text": f"No model step needed ({tr['status']}: "
                         f"{tr['reason']}). " + ENDED_TEXT}], False
            return _to_mcp(self.first), False
        known = {t["name"] for t in A._tools()}
        if name not in known:
            return [{"type": "text", "text": f"unknown tool {name}"}], True
        params, why = A._split_why(args)
        block = S.call(name, params, why)
        content = _to_mcp(block["content"])
        err = bool(block.get("is_error"))
        end = S.ended or S.limit()
        if end:
            self.close(*end)
            content.append({"type": "text", "text": ENDED_TEXT})
        return content, err


def build(case, out_dir, no_image=False, no_rule=False, model_name=None, inputs_file=None,
          no_search=False, pass_file=None):
    import run_placement_agent as R
    with contextlib.redirect_stdout(sys.stderr):  # stdout carries the protocol
        # inputs_file: base inputs from the app request (JSON), instead of a named case
        inputs = (json.loads(Path(inputs_file).read_text()) if inputs_file
                  else R.build_cases([case])[case])
        S = A.Session(inputs, with_image=not no_image, use_rule=not no_rule, case=case,
                      out_dir=out_dir, model_name=model_name,
                      use_search=not no_search,
                      agent_pass=json.loads(Path(pass_file).read_text()) if pass_file else None)
        first = S.start()
    return S, first


async def serve(handler):
    from mcp import types
    from mcp.server import Server
    from mcp.server.stdio import stdio_server

    server = Server("placement")

    @server.list_tools()
    async def _list():
        return [types.Tool(name=t["name"], description=t["description"],
                           inputSchema=t["input_schema"]) for t in tool_defs()]

    @server.call_tool(validate_input=False)
    async def _call(name, arguments):
        content, err = await asyncio.to_thread(handler.dispatch, name, arguments or {})
        res = []
        for c in content:
            if c["type"] == "image":
                res.append(types.ImageContent(type="image", data=c["data"],
                                              mimeType=c["mimeType"]))
            else:
                res.append(types.TextContent(type="text", text=c["text"]))
        return types.CallToolResult(content=res, isError=err)

    async with stdio_server() as (r, w):
        await server.run(r, w, server.create_initialization_options())


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--result", default=None, help="JSON file written when the run closes")
    p.add_argument("--model-name", default=None)
    p.add_argument("--no-image", action="store_true")
    p.add_argument("--no-rule", action="store_true")
    p.add_argument("--no-search", action="store_true")
    p.add_argument("--pass-file", default=None,
                   help="JSON {start_steps, before_sensors}: agent pass from the plan after the fix")
    p.add_argument("--inputs", default=None, help="JSON file with the base inputs (app route)")
    a = p.parse_args(argv)

    def on_close(tr):
        if a.result:
            Path(a.result).write_text(json.dumps(
                {"status": tr["status"], "transcript_path": tr.get("transcript_path")}))

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    h = Handler(None, None, on_close,
                factory=lambda: build(a.case, a.out, a.no_image, a.no_rule, a.model_name,
                                       a.inputs, a.no_search, a.pass_file))
    try:
        asyncio.run(serve(h))
    finally:  # CLI gone without finish: close the run
        if not h.closed:
            h.close("no_tool_call", "the CLI ended without a finish call")


if __name__ == "__main__":
    main()
