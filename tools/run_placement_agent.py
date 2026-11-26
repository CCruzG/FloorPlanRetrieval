"""Run the placement agent on named cases (C5 wiring). The brain is
packages/floorplan_core/placement_agent.py; this file holds the CLI, the case builder and the
Anthropic adapter. Not wired into any gate. --dry-run uses a scripted model, no network.

  .venv/bin/python tools/run_placement_agent.py --case all --dry-run
  .venv/bin/python tools/run_placement_agent.py --case 001b --case tp002-u2 --runs 2
  .venv/bin/python tools/run_placement_agent.py --via-cli --case tp002-u2 --runs 1
"""
import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

CASES = ["001b", "005b", "tp002-u1", "tp002-u2", "tp002-u3"]
DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_OUT = REPO / "data/outputs/agent"
RETRIES = 3


# -- cases -----------------------------------------------------------------------------

def build_cases(names):
    """-> {case: base_inputs}. Same builders as the tests (tools/diag_placement_rule.py)."""
    import diag_placement_rule as D
    D.S = D.load_server()
    out, units = {}, None
    for n in names:
        if n in ("001b", "005b"):
            out[n] = D.boundary_inputs(D.S, f"test_boundary_{n}")
        else:
            if units is None:
                units = D.plate_inputs(D.S)
            out[n] = units[int(n[-1]) - 1]
    return out


# -- model adapter ---------------------------------------------------------------------

def _get(o, k, default=None):
    return o.get(k, default) if isinstance(o, dict) else getattr(o, k, default)


def sdk_to_dict(resp):
    """Anthropic SDK Message -> the dict placement_agent.run expects."""
    content = []
    for b in _get(resp, "content") or []:
        t = _get(b, "type")
        if t == "text":
            content.append({"type": "text", "text": _get(b, "text") or ""})
        elif t == "tool_use":
            content.append({"type": "tool_use", "id": _get(b, "id"), "name": _get(b, "name"),
                            "input": dict(_get(b, "input") or {})})
    u = _get(resp, "usage")
    return {"content": content, "stop_reason": _get(resp, "stop_reason"),
            "usage": {"input_tokens": int(_get(u, "input_tokens", 0) or 0),
                      "output_tokens": int(_get(u, "output_tokens", 0) or 0)}}


def _retryable(exc, anthropic):
    if isinstance(exc, anthropic.RateLimitError):
        return True
    status = getattr(exc, "status_code", None)
    return isinstance(exc, anthropic.APIStatusError) and status in (429, 529)


class AnthropicModel:
    def __init__(self, model, max_tokens=16000, client=None, sleep=time.sleep, extra=None):
        import anthropic
        self._anthropic = anthropic
        self.client = client or anthropic.Anthropic()
        self.name, self.max_tokens, self.sleep = model, max_tokens, sleep
        self.extra = dict(extra or {})  # extra create() kwargs, e.g. thinking controls

    def __call__(self, system, messages, tools):
        for attempt in range(RETRIES + 1):
            try:
                r = self.client.messages.create(model=getattr(self, "api_model", self.name),
                                                system=system, messages=messages,
                                                tools=tools, max_tokens=self.max_tokens,
                                                **self.extra)
                return sdk_to_dict(r)
            except Exception as exc:  # noqa: BLE001
                if attempt < RETRIES and _retryable(exc, self._anthropic):
                    self.sleep(2 ** (attempt + 1))
                    continue
                raise


class DryModel:
    name = "dry-run"

    def __call__(self, system, messages, tools):
        return {"content": [{"type": "tool_use", "id": "tu_dry", "name": "finish",
                             "input": {"status": "stuck", "reason": "dry run"}}],
                "stop_reason": "tool_use", "usage": {"input_tokens": 0, "output_tokens": 0}}


# -- CLI route (2026-11-20) ------------------------------------------------------------

MCP_PREFIX = "mcp__placement__"
STRIP_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL")
CLI_FLAGS = ["--strict-mcp-config", "--tools", "", "--allowedTools", MCP_PREFIX + "*",
             "--max-turns", "20", "--output-format", "stream-json", "--verbose",
             # --bare is not used: it never reads OAuth or the keychain (subscription login).
             "--setting-sources", "", "--disable-slash-commands", "--no-chrome",
             "--no-session-persistence"]
START_PROMPT = ("Call get_start once to receive the programme audit, the unit state, the rule handover and the "
                "plan image. Then call diagnose, repair the placement with the tools and end with finish.")


def check_init(init):
    """Fail loudly when the CLI would bill an API key or offers a tool outside the server."""
    src = str(init.get("apiKeySource"))
    if any(w in src.lower() for w in ("key", "api", "token")):
        raise RuntimeError(f"apiKeySource is {src!r}: this run would bill an API key")
    bad = [t for t in init.get("tools") or [] if not str(t).startswith(MCP_PREFIX)]
    if bad:
        raise RuntimeError(f"tools outside {MCP_PREFIX}*: {bad}")
    if not init.get("tools"):
        raise RuntimeError("init message lists no tools: the MCP server did not connect")


def cli_command(tmp, model):
    return (["claude", "-p", START_PROMPT, "--mcp-config", str(tmp / "mcp.json"),
             "--system-prompt-file", str(tmp / "system_prompt.txt"), "--model", model]
            + CLI_FLAGS)


def run_cli(case, inputs, a, out_dir, init_only=False, timeout_s=None, agent_pass=None):
    """One run through `claude -p` and the MCP server. -> same dict as run_case.
    A case name outside CASES (the app route uses "app") passes `inputs` to the server as a
    JSON file. `timeout_s` kills the CLI after that many seconds and raises TimeoutError.
    `agent_pass` (A1, 2026-11-26): {"start_steps", "before_sensors"}; the run starts from the plan
    after the fix, with no rule and no search (the server and the fallback session get it)."""
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core import placement_agent as A
    t0 = time.perf_counter()
    tmp = Path(tempfile.mkdtemp())  # system temp: no CLAUDE.md in its ancestors
    result_file = tmp / "result.json"
    srv = [sys.executable, str(REPO / "tools/placement_mcp_server.py"), "--case", case,
           "--out", str(out_dir), "--result", str(result_file), "--model-name", a.model]
    if a.no_image:
        srv.append("--no-image")
    if a.no_rule:
        srv.append("--no-rule")
    no_search = bool(getattr(a, "no_search", False))
    if no_search:
        srv.append("--no-search")
    if agent_pass:
        (tmp / "pass.json").write_text(json.dumps(agent_pass, default=str))
        srv += ["--pass-file", str(tmp / "pass.json")]
    elif not a.no_rule and not no_search:  # a search that solves the unit needs no CLI run
        S0 = A.Session(inputs, with_image=False, case=case, out_dir=out_dir, model_name=a.model)
        if S0.start() is None and S0.tr["status"] == "solved_by_search":
            return _result(case, inputs, S0.tr)
    if case not in CASES:
        (tmp / "inputs.json").write_text(json.dumps(inputs, default=str))
        srv += ["--inputs", str(tmp / "inputs.json")]
    (tmp / "mcp.json").write_text(json.dumps(
        {"mcpServers": {"placement": {"command": srv[0], "args": srv[1:]}}}))
    (tmp / "system_prompt.txt").write_text(A.SYSTEM_PROMPT)
    (tmp / "first_message.txt").write_text(START_PROMPT)
    env = {k: v for k, v in os.environ.items() if k not in STRIP_ENV}
    cmd = cli_command(tmp, a.model)
    cli = {"cmd": cmd[:2] + ["<prompt>"] + cmd[3:], "tmp_dir": str(tmp)}
    proc = subprocess.Popen(cmd, cwd=tmp, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)
    err = None
    timed_out = []
    timer = None
    if timeout_s:
        def _kill():
            timed_out.append(True)
            proc.kill()
        timer = threading.Timer(timeout_s, _kill)
        timer.daemon = True
        timer.start()
    try:
        for ln in proc.stdout:
            try:
                m = json.loads(ln)
            except ValueError:
                continue
            if m.get("type") == "system" and m.get("subtype") == "init":
                cli["init"] = {k: m.get(k) for k in (
                    "apiKeySource", "model", "tools", "mcp_servers", "slash_commands", "skills",
                    "plugins", "agents", "permissionMode", "claude_code_version")}
                try:
                    check_init(m)
                except RuntimeError as exc:
                    err = exc
                    proc.kill()
                    break
                if init_only:
                    proc.kill()
                    break
            elif m.get("type") == "result":
                cli["result"] = {k: m.get(k) for k in (
                    "subtype", "is_error", "num_turns", "total_cost_usd", "usage", "duration_ms",
                    "result")}
    finally:
        if timer:
            timer.cancel()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if timed_out:
        shutil.rmtree(tmp, ignore_errors=True)
        raise TimeoutError(f"the CLI run exceeded {timeout_s} s")
    if err or init_only:
        print(json.dumps(cli.get("init"), indent=1), flush=True)
        if err:
            raise err
        return cli
    cli["returncode"] = proc.returncode
    cli["stderr_tail"] = (proc.stderr.read() or "")[-1500:]
    for _ in range(40):  # the server closes the run when the CLI drops the pipe
        if result_file.exists():
            break
        time.sleep(0.25)
    if result_file.exists():
        tr = json.loads(Path(json.loads(result_file.read_text())["transcript_path"]).read_text())
    else:  # server died without closing: close the run here, no model steps kept
        S = A.Session(inputs, with_image=not a.no_image, use_rule=not a.no_rule, case=case,
                      out_dir=out_dir, model_name=a.model, agent_pass=agent_pass)
        S.start()
        tr = S.tr if S.done else S.finish_run("no_tool_call", "the CLI ended without a finish call")
    cli["wall_s"] = round(time.perf_counter() - t0, 2)
    tr["cli"] = cli
    res = cli.get("result") or {}
    u = res.get("usage") or {}
    # All input the model read: new + cache writes + cache reads (the CLI caches its prompt,
    # so input_tokens alone is near zero).
    tr["input_tokens"] = sum(int(u.get(k) or 0) for k in (
        "input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    tr["output_tokens"] = int(u.get("output_tokens") or 0)
    if tr.get("transcript_path"):
        Path(tr["transcript_path"]).write_text(json.dumps(tr, indent=2, default=str))
    shutil.rmtree(tmp, ignore_errors=True)
    return _result(case, inputs, tr)


def _result(case, inputs, tr):
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core import placement_agent as A
    before = (tr["rule"]["sensors_before"] if tr["rule"]
              else A._summary(G.run_steps(inputs, [])["sensors"]))
    ho = (tr["rule"] or {}).get("handover") or {}
    return {"case": case, "tr": tr, "before": before,
            "replay_ok": A.replay(inputs, tr) == tr["final_sensors"],
            "handover": ho.get("reason"),
            "calls": sum(len(t["tool_calls"]) for t in tr["turns"]),
            "model_steps": len(tr["steps"]) - tr["n_rule_steps"]}


# -- reporting -------------------------------------------------------------------------

def _pt(s):
    return f"{s['passed']}/{s['total']}"


def run_case(case, inputs, model, a, out_dir):
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core import placement_agent as A
    tr = A.run(inputs, model, budget=None, with_image=not a.no_image, use_rule=not a.no_rule,
               case=case, out_dir=out_dir, model_name=getattr(model, "name", None),
               use_search=not getattr(a, "no_search", False))
    return _result(case, inputs, tr)


def _cli_part(tr):
    c = tr.get("cli")
    if not c:
        return ""
    res = c.get("result") or {}
    return (f"cost ${res.get('total_cost_usd')} turns {res.get('num_turns')} "
            f"cli_wall {c.get('wall_s')}s apiKeySource {(c.get('init') or {}).get('apiKeySource')} ")


def line(r, n):
    tr = r["tr"]
    return (f"{r['case']} run {n} {tr['status']} checks {_pt(r['before'])}->"
            f"{_pt(tr['final_sensors'])} fixed {tr['checks_fixed'] or '-'} "
            f"broken {tr['checks_broken'] or '-'} model_steps {r['model_steps']} "
            f"calls {r['calls']} tokens {tr['input_tokens']}/{tr['output_tokens']} "
            f"wall {tr['wall_time_s']}s {_cli_part(tr)}{tr.get('transcript_path')} "
            f"{'replay ok' if r['replay_ok'] else 'REPLAY MISMATCH'}")


def table(rows):
    h = ("| case | run | status | before | after | fixed | broken | model steps | calls | "
         "in tok | out tok | wall s | replay |\n|" + "---|" * 13)
    body = []
    for r, n in rows:
        tr = r["tr"]
        body.append(f"| {r['case']} | {n} | {tr['status']} | {_pt(r['before'])} | "
                    f"{_pt(tr['final_sensors'])} | {', '.join(tr['checks_fixed']) or '-'} | "
                    f"{', '.join(tr['checks_broken']) or '-'} | {r['model_steps']} | {r['calls']} | "
                    f"{tr['input_tokens']} | {tr['output_tokens']} | {tr['wall_time_s']} | "
                    f"{'ok' if r['replay_ok'] else 'MISMATCH'} |")
    return h + "\n" + "\n".join(body) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--case", action="append", required=True,
                   help=f"one of {CASES} or all; repeatable")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--no-image", action="store_true")
    p.add_argument("--no-rule", action="store_true")
    p.add_argument("--no-search", action="store_true",
                   help="skip the search stage between the rule and the model")
    p.add_argument("--max-tokens", type=int, default=16000)
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--base-url", default=None,
                   help="Anthropic-compatible endpoint, e.g. http://localhost:11434 for Ollama "
                        "(no API key needed; 900 s timeout per call)")
    p.add_argument("--think", choices=["default", "off", "low"], default="default",
                   help="local endpoint only: off = thinking disabled; low = Ollama think level "
                        "low. Default leaves the model's own level (qwen3.8: medium)")
    p.add_argument("--via-cli", action="store_true",
                   help="drive the agent with `claude -p` through tools/placement_mcp_server.py "
                        "(subscription billing; API key variables are removed)")
    p.add_argument("--cli-init-only", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    names = []
    for c in a.case:
        for n in (CASES if c == "all" else [c]):
            if n not in CASES:
                p.error(f"unknown case {n}")
            if n not in names:
                names.append(n)
    if a.via_cli:
        model = None
    elif a.dry_run:
        model = DryModel()
    elif a.base_url:
        import anthropic
        client = anthropic.Anthropic(base_url=a.base_url, api_key="local", timeout=900)
        extra = {"off": {"thinking": {"type": "disabled"}},
                 "low": {"extra_body": {"think": "low"}}}.get(a.think, {})
        model = AnthropicModel(a.model, a.max_tokens, client=client, extra=extra)
        if a.think != "default":
            model.name = f"{a.model} think={a.think}"
            model.api_model = a.model
    else:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit("ANTHROPIC_API_KEY is not set. Set it or use --dry-run.")
        model = AnthropicModel(a.model, a.max_tokens)
    out_dir = Path(a.out)
    inputs = build_cases(names)
    rows = []
    for case in names:
        for n in range(1, a.runs + 1):
            if a.via_cli:
                r = run_cli(case, inputs[case], a, out_dir, init_only=a.cli_init_only)
                if a.cli_init_only:
                    return []
            else:
                r = run_case(case, inputs[case], model, a, out_dir)
            rows.append((r, n))
            print(line(r, n), f"| rule handover: {r['handover']}", flush=True)
    t = table(rows)
    print("\n" + t)
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / f"{datetime.date.today().isoformat()}_summary.md"
    head = f"\n## {datetime.datetime.now():%H:%M} {'dry run, ' if a.dry_run else ''}{a.model}\n\n"
    with open(f, "a") as fh:
        fh.write(head + t)
    return rows


if __name__ == "__main__":
    main()
