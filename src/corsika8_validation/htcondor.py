"""Write (and optionally submit) HTCondor jobs, one per seed block.

``c8val submit --case CASE [--case ...] --codes c7 c8 [--blocks N] [--only-missing] [--dry-run]``
"""

from __future__ import annotations

import argparse
import datetime as dt
import shutil
import subprocess
import sys
from pathlib import Path

from .cards import ConfigError, find_case, load_case, validate_case
from .execute import Env, block_dir, is_done, resolve_revision
from .seeds import n_blocks

REQUEST_MEMORY = "4GB"  # PROPOSAL tables and one 50-shower block
REQUEST_DISK = "10GB"
MAX_RUNTIME_HOURS = 12
ENV_KEYS = (
    "C8VAL_WORKSPACE",
    "C8VAL_IMAGES",
    "C8VAL_RAW",
    "C8VAL_TABLES",
    "C8VAL_PROPOSAL",
)
TEMPLATE = "block.sub.template"
JOB_SCRIPT = "block.sh"


def job_order(cases: list[dict]) -> list[dict]:
    """Short cases first: ordered by energy * showers (stable for equal cost)."""
    return sorted(cases, key=lambda c: float(c["energy_gev"]) * float(c["showers"]))


def jobs_for(
    cases: list[dict], codes: list[str], blocks: dict[str, int | None]
) -> list[tuple[dict, str, int]]:
    """(case, code, block) in submission order; ``blocks`` maps case id to the block count or None."""
    out = []
    for case in job_order(cases):
        total = n_blocks(int(case["showers"]), int(case["block_size"]))
        count = blocks.get(case["id"])
        count = total if count is None else min(count, total)
        for code in codes:
            for block in range(count):
                out.append((case, code, block))
    return out


def _env_values(env: Env) -> dict[str, str]:
    return {
        "C8VAL_REPO": str(env.repo),
        "C8VAL_WORKSPACE": str(env.workspace),
        "C8VAL_IMAGES": str(env.images),
        "C8VAL_RAW": str(env.raw),
        "C8VAL_TABLES": str(env.tables),
        "C8VAL_PROPOSAL": str(env.proposal),
    }


def log_dir_of(env: Env, revision: str, case_id: str) -> Path:
    return env.raw / revision / case_id / "condor"


def render_submit(
    jobs: list[tuple[dict, str, int]], *, env: Env, revision: str, template: Path
) -> str:
    """Submit file text for the jobs (paths are absolute: the pool does not transfer files)."""
    values = _env_values(env)
    for k, v in values.items():
        if " " in v or '"' in v or "'" in v:
            raise ConfigError(
                f"{k} contains spaces or quotes; HTCondor environment cannot carry it"
            )
    environment = " ".join(f"{k}={v}" for k, v in values.items())
    lines = []
    for case, code, block in jobs:
        name = f"{code}-block-{block:03d}"
        log_dir = log_dir_of(env, revision, case["id"])
        lines += [
            f"arguments = {case['id']} {code} {block} {revision}",
            f"output = {log_dir / (name + '.out')}",
            f"error = {log_dir / (name + '.err')}",
            f"log = {log_dir / 'condor.log'}",
            "queue",
        ]
    text = template.read_text().format(
        executable=env.repo / "containers" / "htcondor" / JOB_SCRIPT,
        environment=environment,
        memory=REQUEST_MEMORY,
        disk=REQUEST_DISK,
        max_hours=MAX_RUNTIME_HOURS,
        max_seconds=MAX_RUNTIME_HOURS * 3600,
        jobs="\n".join(lines),
    )
    return text


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="c8val submit", description=__doc__.splitlines()[0]
    )
    ap.add_argument(
        "--case", action="append", required=True, help="case file or id (repeatable)"
    )
    ap.add_argument(
        "--codes",
        nargs="+",
        default=["c7", "c8"],
        choices=["c7", "c7-generic", "c7-opt", "c8"],
    )
    ap.add_argument(
        "--blocks",
        type=int,
        default=None,
        help="number of blocks per case and code (default all)",
    )
    ap.add_argument("--revision", default=None)
    ap.add_argument(
        "--only-missing",
        action="store_true",
        help="skip blocks whose provenance is done",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="print the submit file, write and submit nothing",
    )
    args = ap.parse_args(argv)
    env = Env.from_environ()
    try:
        cases = []
        for arg in args.case:
            case = load_case(find_case(arg, env.repo / "cases"))
            validate_case(case)
            cases.append(case)
        revision = resolve_revision(env, args.revision)
        jobs = jobs_for(cases, args.codes, {c["id"]: args.blocks for c in cases})
        if args.only_missing:
            jobs = [
                j
                for j in jobs
                if not is_done(block_dir(env, revision, j[0]["id"], j[1], j[2]))
            ]
        if not jobs:
            print("no jobs to submit")
            return 0
        text = render_submit(
            jobs,
            env=env,
            revision=revision,
            template=env.repo / "containers" / "htcondor" / TEMPLATE,
        )
    except ConfigError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    if args.dry_run:
        print(text, end="")
        print(f"# {len(jobs)} jobs", file=sys.stderr)
        return 0
    for case in cases:
        log_dir_of(env, revision, case["id"]).mkdir(parents=True, exist_ok=True)
    sub_dir = env.raw / revision / "condor"
    sub_dir.mkdir(parents=True, exist_ok=True)
    # a new file per submission: an old submit file is never picked up again by mistake
    stamp = dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    sub = sub_dir / f"blocks-{stamp}.sub"
    sub.write_text(text)
    print(f"wrote {len(jobs)} jobs to {sub}")
    if shutil.which("condor_submit") is None:
        # e.g. inside the analysis image: submit from the host
        print(f"condor_submit not found here; submit with: condor_submit {sub}")
        return 0
    subprocess.run(["condor_submit", str(sub)], check=True)
    return 0
