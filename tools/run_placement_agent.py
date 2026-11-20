"""Run the placement agent on named cases (C5 wiring). The brain is
packages/floorplan_core/placement_agent.py; this file holds the CLI, the case builder and the
Anthropic adapter. Not wired into any gate. --dry-run uses a scripted model, no network.

  .venv/bin/python tools/run_placement_agent.py --case all --dry-run
  .venv/bin/python tools/run_placement_agent.py --case 001b --case tp002-u2 --runs 2
"""
import argparse
import datetime
import os
import sys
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


# -- reporting -------------------------------------------------------------------------

def _pt(s):
    return f"{s['passed']}/{s['total']}"


def run_case(case, inputs, model, a, out_dir):
    from packages.floorplan_core import graph_tools as G
    from packages.floorplan_core import placement_agent as A
    tr = A.run(inputs, model, budget=None, with_image=not a.no_image, use_rule=not a.no_rule,
               case=case, out_dir=out_dir, model_name=getattr(model, "name", None))
    before = (tr["rule"]["sensors_before"] if tr["rule"]
              else A._summary(G.run_steps(inputs, [])["sensors"]))
    ok = A.replay(inputs, tr) == tr["final_sensors"]
    ho = (tr["rule"] or {}).get("handover") or {}
    return {"case": case, "tr": tr, "before": before, "replay_ok": ok,
            "handover": ho.get("reason"),
            "calls": sum(len(t["tool_calls"]) for t in tr["turns"]),
            "model_steps": len(tr["steps"]) - tr["n_rule_steps"]}


def line(r, n):
    tr = r["tr"]
    return (f"{r['case']} run {n} {tr['status']} checks {_pt(r['before'])}->"
            f"{_pt(tr['final_sensors'])} fixed {tr['checks_fixed'] or '-'} "
            f"broken {tr['checks_broken'] or '-'} model_steps {r['model_steps']} "
            f"calls {r['calls']} tokens {tr['input_tokens']}/{tr['output_tokens']} "
            f"wall {tr['wall_time_s']}s {tr.get('transcript_path')} "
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
    p.add_argument("--max-tokens", type=int, default=16000)
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--base-url", default=None,
                   help="Anthropic-compatible endpoint, e.g. http://localhost:11434 for Ollama "
                        "(no API key needed; 900 s timeout per call)")
    p.add_argument("--think", choices=["default", "off", "low"], default="default",
                   help="local endpoint only: off = thinking disabled; low = Ollama think level "
                        "low. Default leaves the model's own level (qwen3.8: medium)")
    a = p.parse_args(argv)
    names = []
    for c in a.case:
        for n in (CASES if c == "all" else [c]):
            if n not in CASES:
                p.error(f"unknown case {n}")
            if n not in names:
                names.append(n)
    if a.dry_run:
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
