"""Command line for Dynamics Grounding: ``python -m gtta.dg --help``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import consolidate, extract, load, openai_llm, render, save, synthesize_goals


def _llm(args):
    return openai_llm(args.model, base_url=args.base_url)


def cmd_goals(args) -> None:
    description = Path(args.description).read_text(encoding="utf-8")
    goals = synthesize_goals(args.env, description, args.n, _llm(args))
    Path(args.out).write_text(json.dumps(goals, indent=2), encoding="utf-8")
    print(f"wrote {len(goals)} goals to {args.out}")


def cmd_extract(args) -> None:
    """Input: JSONL, one trajectory per line:
    {"env": ..., "goal": ..., "steps": [{"action": ..., "observation": ...}, ...]}"""
    llm, rules = _llm(args), []
    for line in Path(args.trajectories).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        traj = json.loads(line)
        steps = [(s["action"], s["observation"]) for s in traj["steps"]]
        rules += extract(traj["env"], traj["goal"], steps, llm, source=args.model)
    save(rules, args.out, style=args.style)
    print(f"wrote {len(rules)} rules to {args.out}")


def cmd_consolidate(args) -> None:
    llm, dynamics = _llm(args), load(args.rules)
    cleaned = {}
    for env, rules in dynamics.items():
        cleaned[env] = consolidate(rules, llm, style=args.style)
        print(f"{env}: {len(rules)} -> {len(cleaned[env])}", file=sys.stderr)
    save(cleaned, args.out, style=args.style)


def cmd_render(args) -> None:
    print(render(load(args.rules), envs=args.env or None, style=args.style))


def cmd_convert(args) -> None:
    dynamics = load(args.rules)
    save(dynamics, args.out, style=args.style)
    print(f"wrote {sum(len(r) for r in dynamics.values())} rules to {args.out}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m gtta.dg", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, func, help_text, needs_llm=False):
        p = sub.add_parser(name, help=help_text)
        p.set_defaults(func=func)
        if needs_llm:
            p.add_argument("--model", required=True, help="model name on an OpenAI-compatible endpoint")
            p.add_argument("--base-url", default=None, help="endpoint URL (default: OpenAI)")
        return p

    p = add("goals", cmd_goals, "synthesize exploration goals", needs_llm=True)
    p.add_argument("--env", required=True)
    p.add_argument("--description", required=True, help="text file describing the environment (e.g. function docs)")
    p.add_argument("-n", type=int, default=10)
    p.add_argument("--out", required=True)

    p = add("extract", cmd_extract, "extract rules from exploration trajectories", needs_llm=True)
    p.add_argument("trajectories", help="JSONL file of trajectories")
    p.add_argument("--out", required=True, help=".jsonl or .json")
    p.add_argument("--style", choices=["bfcl", "webarena"], default="bfcl")

    p = add("consolidate", cmd_consolidate, "filter trivial and repetitive rules", needs_llm=True)
    p.add_argument("rules", help=".jsonl or .json rules file")
    p.add_argument("--out", required=True)
    p.add_argument("--style", choices=["bfcl", "webarena"], default="webarena")

    p = add("render", cmd_render, "print rules as prompt text")
    p.add_argument("rules")
    p.add_argument("--env", action="append", help="environment to include (repeatable)")
    p.add_argument("--style", choices=["plain", "bfcl", "webarena"], default="plain")

    p = add("convert", cmd_convert, "convert between .json and .jsonl")
    p.add_argument("rules")
    p.add_argument("--out", required=True)
    p.add_argument("--style", choices=["bfcl", "webarena"], default="webarena")

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
