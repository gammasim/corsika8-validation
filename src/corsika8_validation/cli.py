"""Command line interface ``c8val``.

``run`` and ``report`` are implemented here. The other subcommands dispatch to
the module's ``main(argv)``, imported only when used.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

from .cases import ConfigError
from .gates import EXIT_CODES
from .report import write_report
from .runner import run_case, run_suite

LAZY = {
    "summarize": "summary",
    "compare": "compare",
    "segments": "segments",
    "inputs": "site_inputs",
    "cards": "cards",
    "execute": "execute",
    "submit": "htcondor",
    "merge": "merge",
    "lightpool": "lightpool",
    "plot": "plots",
    "tracks": "tracks",
    "muon-rings": "muon_rings",
    "atmosphere": "atmosphere_compare",
    "response": "response",
}


def _dispatch(name: str, argv: list[str]) -> int:
    module_name = f"corsika8_validation.{LAZY[name]}"
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        print(f"c8val {name}: cannot load {module_name}: {exc}", file=sys.stderr)
        return 2
    entry = getattr(module, "main", None)
    if entry is None:
        print(f"c8val {name}: {module_name} has no main(argv)", file=sys.stderr)
        return 2
    result = entry(argv)
    return 0 if result is None else int(result)


def parser() -> argparse.ArgumentParser:
    lazy = ", ".join(LAZY)
    result = argparse.ArgumentParser(
        prog="c8val",
        description="CORSIKA8 versus CORSIKA7 Cherenkov validation.",
        epilog=f"Further subcommands dispatch to their modules: {lazy}. "
        "Run 'c8val SUBCOMMAND --help' for their options.",
    )
    commands = result.add_subparsers(dest="command", required=True)
    execution = commands.add_parser("run", help="run a case or a suite")
    choice = execution.add_mutually_exclusive_group(required=True)
    choice.add_argument("--case", type=Path, help="case JSON file")
    choice.add_argument("--suite", type=Path, help="suite JSON file")
    execution.add_argument("--out", required=True, type=Path, help="output directory")
    rendered = commands.add_parser("report", help="write a Markdown report")
    rendered.add_argument("results", type=Path, metavar="RESULTS_DIR")
    rendered.add_argument(
        "--out", required=True, type=Path, help="Markdown file to write"
    )
    return result


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in LAZY:
        try:
            return _dispatch(argv[0], argv[1:])
        except ConfigError as exc:
            print(f"c8val: {exc}", file=sys.stderr)
            return 2
    args = parser().parse_args(argv)
    try:
        if args.command == "run":
            if args.case:
                summary = run_case(args.case, args.out)
            else:
                summary = run_suite(args.suite, args.out)
            for entry in summary["cases"]:
                print(f"{entry['id']}\t{entry['status']}\t{entry['message']}".rstrip())
            print(f"overall\t{summary['overall']}\t{args.out}/summary.json")
            return EXIT_CODES[summary["overall"]]
        path = write_report(args.results, args.out)
        print(path)
        return 0
    except (ConfigError, OSError, ValueError) as exc:
        print(f"c8val: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
