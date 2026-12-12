"""Dynamics Grounding, step 3: extract and filter environment dynamics.

Reads the result files written by ``bfcl generate`` with
``USE_EXPLORATION_PROMPT=True`` and writes two files, keyed by environment
class name:

- ``environment_dynamics.json``: every extracted rule
- ``environment_dynamics_cleaned.json``: after filtering; use it as ``ENV_DYNAMICS_PATH``

Example (needs ``OPENAI_API_KEY``)::

    python example_scripts/extract_dynamics.py \\
        --results results/explore/gpt-4.1-2025-04-14 \\
        --out-dir results/dynamics \\
        --extract-model gpt-4o --filter-model o3
"""

import argparse
import json
import re
from pathlib import Path

from gtta import dg

CLASS_OF_ENVIRONMENT = {
    "travel_booking": "TravelAPI",
    "gorilla_file_system": "GorillaFileSystem",
    "trading_bot": "TradingBot",
    "message_api": "MessageAPI",
    "posting_api": "TwitterAPI",
    "math_api": "MathAPI",
    "ticket_api": "TicketAPI",
    "vehicle_control": "VehicleControlAPI",
}


def read_trajectory(entry: dict) -> tuple[str, list[tuple[str, str]]]:
    """Return ``(goal, [(action, observation), ...])`` from one exploration result."""
    turn = entry["inference_log"][1]
    goal = turn["begin_of_turn_query"][-1]["content"].replace("Goal: ", "").strip()
    steps = []
    for step_key, step_data in turn.items():
        if step_key == "begin_of_turn_query":
            continue
        assistant = [m for m in step_data if m["role"] == "assistant"]
        tool = [m for m in step_data if m["role"] == "tool"]
        if assistant and tool:  # steps that failed to decode have no tool message
            steps.append((str(assistant[0]["content"]), "\n".join(str(m["content"]) for m in tool)))
    return goal, steps


def extract_all(args, extract_llm) -> dict[str, list[dg.Rule]]:
    paths = sorted(Path(args.results).glob("*_result.json"))
    if not paths:
        raise SystemExit(f"no *_result.json files in {args.results}")

    dynamics: dict[str, list[dg.Rule]] = {}
    for path in paths:
        environment = re.search(r"multi_turn_(.*)_result\.json", path.name).group(1)
        class_name = CLASS_OF_ENVIRONMENT[environment]
        rules = dynamics.setdefault(class_name, [])
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            goal, steps = read_trajectory(entry)
            if not steps:
                print(f"{entry['id']}: no executed steps, skipped")
                continue
            try:
                rules += dg.extract(class_name, goal, steps, extract_llm, source=args.extract_model)
            except ValueError as error:
                print(f"{entry['id']}: could not parse the extracted dynamics: {error}")
        print(f"{class_name}: {len(rules)} rules extracted")
    return dynamics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=None, help="directory with *_result.json exploration files")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--extract-model", default="gpt-4o")
    parser.add_argument("--filter-model", default="o3")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint (default: OpenAI)")
    parser.add_argument(
        "--filter-only",
        action="store_true",
        help="skip extraction and filter the environment_dynamics.json already in --out-dir",
    )
    args = parser.parse_args()

    if not args.filter_only and not args.results:
        parser.error("--results is required unless --filter-only is given")
    extract_llm = dg.openai_llm(args.extract_model, base_url=args.base_url)
    filter_llm = dg.openai_llm(args.filter_model, base_url=args.base_url)
    out_dir = Path(args.out_dir)

    if args.filter_only:
        dynamics = dg.group(dg.load(out_dir / "environment_dynamics.json"))
    else:
        dynamics = extract_all(args, extract_llm)
        dg.save(dynamics, out_dir / "environment_dynamics.json", style="bfcl")

    cleaned: dict[str, list[dg.Rule]] = {}
    for class_name, rules in dynamics.items():
        try:
            cleaned[class_name] = dg.consolidate(rules, filter_llm, style="bfcl")
        except ValueError as error:
            print(f"{class_name}: could not parse the filtered dynamics, keeping all rules: {error}")
            cleaned[class_name] = rules
        print(f"{class_name}: {len(rules)} -> {len(cleaned[class_name])} rules after filtering")
    dg.save(cleaned, out_dir / "environment_dynamics_cleaned.json", style="bfcl")
    print(f"wrote {out_dir / 'environment_dynamics_cleaned.json'}")


if __name__ == "__main__":
    main()
