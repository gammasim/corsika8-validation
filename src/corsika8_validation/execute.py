"""Run one seed block of one code in its Apptainer image (local, or the two job stages).

Layout: ``$C8VAL_RAW/<revision>/<case_id>/<code>/block-NNN/``. The block directory holds the
card or argv, the copied atmosphere, ``apptainer.nul`` (the apptainer arguments, NUL
separated, for the job script), ``run.log``, ``provenance.json`` and ``summary.parquet``.

Stages: ``all`` (local: prepare, run with os.wait4 timing, finish); ``prepare`` and
``finish`` (used by containers/htcondor/block.sh: the code image is run by the job shell,
the analysis image does prepare and finish, so no apptainer runs inside a container).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path

from .cards import (
    C7_ATMOSPHERE_WORKSPACE,
    C7_CARD_NAME,
    C7_TABLES_DIR,
    C8_PROPOSAL_DIR,
    BlockInputs,
    ConfigError,
    UnmatchedConfig,
    build_block,
    find_case,
    load_case,
)

REPO = Path(__file__).resolve().parents[2]
DEFAULT_IMAGES = "/lustre/fs24/group/cta/users/maierg/corsika8/images"
DEFAULT_RAW = "/lustre/fs24/group/cta/users/maierg/corsika8/raw"
# image file per code, relative to C8VAL_IMAGES (used when containers/images.json has no entry)
IMAGE_FILES = {
    "c7": "corsika7-avx2-509b9ffa.sif",
    "c7-opt": "corsika7-avx2-509b9ffa.sif",
    "c7-generic": "corsika7-generic-509b9ffa.sif",
    "c8": "corsika8-347765a9.sif",
}
ANALYSIS_IMAGE = "analysis.sif"
PROVENANCE = "provenance.json"
SUMMARY = "summary.parquet"
APPTAINER_NUL = "apptainer.nul"
#: C8 development builds (scripts/c8-dev.sh): mount points in the dev image and the binary.
DEV_SRC = "/workdir/corsika"
DEV_BUILD = "/workdir/corsika-build"
DEV_BINARY_IN_BUILD = "applications/c8_air_shower"
TIMING = "timing.txt"
RUN_LOG = "run.log"


class ExecuteError(RuntimeError):
    """Execution failure or refused action (exit status ERROR)."""


@dataclass(frozen=True)
class Env:
    repo: Path
    workspace: Path
    images: Path
    raw: Path
    tables: Path
    proposal: Path

    @classmethod
    def from_environ(cls) -> Env:
        raw = Path(os.environ.get("C8VAL_RAW", DEFAULT_RAW))
        workspace = Path(os.environ.get("C8VAL_WORKSPACE", REPO.parent))
        return cls(
            repo=REPO,
            workspace=workspace,
            images=Path(os.environ.get("C8VAL_IMAGES", DEFAULT_IMAGES)),
            raw=raw,
            tables=Path(
                os.environ.get(
                    "C8VAL_TABLES",
                    str(
                        workspace
                        / ".."
                        / ".."
                        / "corsika7-interaction-tables"
                        / "interaction-tables"
                    ),
                )
            ),
            proposal=Path(
                os.environ.get("C8VAL_PROPOSAL", str(raw / ".." / "proposal-tables"))
            ),
        )


def family_of(code: str) -> str:
    return "c8" if code == "c8" else "c7"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now_iso() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


# ---- images -------------------------------------------------------------------------
def load_images(env: Env) -> dict:
    """Image sets by revision: ``revisions`` of containers/images.json,
    {revision: {code: {"path", "sha256", "source_revisions"}}}. The ``images`` block of the same
    file (flat keys for case requirements) is not used here."""
    path = env.repo / "containers" / "images.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    return data.get("revisions", data)


def resolve_revision(env: Env, revision: str | None) -> str:
    if revision:
        return revision
    images = load_images(env)
    if not images:
        raise ExecuteError("no --revision given and containers/images.json is missing")
    return list(images)[-1]  # the newest entry is the last one


def _extra_argv(entry: dict, revision: str, code: str) -> list[str]:
    """C8 arguments appended to every C8 block argv of a revision (``extra_argv``)."""
    if "extra_argv" not in entry:
        return []
    if family_of(code) != "c8":
        raise ExecuteError(f"extra_argv is only allowed for C8 ({revision}/{code})")
    extra = entry["extra_argv"]
    if not isinstance(extra, list) or not all(isinstance(a, str) for a in extra):
        raise ExecuteError(f"extra_argv of {revision}/{code} must be a list of strings")
    return list(extra)


def image_info(env: Env, revision: str, code: str) -> dict:
    entry = load_images(env).get(revision, {}).get(code, {})
    path = (
        Path(entry["path"])
        if "path" in entry
        else env.images / IMAGE_FILES.get(code, f"{code}.sif")
    )
    if not path.is_absolute():
        path = env.images / path
    if not path.is_file():
        raise ExecuteError(f"image for {code} not found: {path}")
    sha = entry.get("sha256") or sha256_file(path)  # computed, not cached, when missing
    info = {
        "key": code,
        "file": str(path),
        "sha256": sha,
        "source_revisions": entry.get("source_revisions", {}),
        "extra_argv": _extra_argv(entry, revision, code),
    }
    if "dev_build" in entry:
        # a C8 development build (scripts/c8-dev.sh): <dir>/src and <dir>/build are bound over
        # the image's /workdir tree and the build-tree binary is run
        dev = Path(entry["dev_build"])
        binary = dev / "build" / DEV_BINARY_IN_BUILD
        if code != "c8" or not binary.is_file():
            raise ExecuteError(f"dev build for {code} not usable: {binary}")
        info["dev_build"] = str(dev)
        info["dev_binary_sha256"] = sha256_file(binary)
    return info


# ---- paths and provenance -----------------------------------------------------------
def site_resolved_inputs(env: Env, revision: str, case: dict) -> Path:
    """Default resolved inputs of a site case: ``$C8VAL_RAW/<revision>/<case_id>/resolved-inputs.json``.

    Created from the simulation-models checkout (c8val inputs) when missing; written to a
    temporary name and renamed, so concurrent jobs see a complete file.
    """
    path = env.raw / revision / case["id"] / "resolved-inputs.json"
    if path.exists():
        return path
    from . import site_inputs

    inp = case["inputs"]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".resolved-inputs.{os.getpid()}.json")
    rc = site_inputs.main(
        [
            "--site",
            inp["site"],
            "--model-version",
            str(inp["model_version"]),
            "--out",
            str(tmp),
        ]
    )
    if rc not in (0, 3):
        raise ExecuteError(f"c8val inputs failed for {case['id']} (exit {rc})")
    os.replace(tmp, path)
    return path


def block_dir(env: Env, revision: str, case_id: str, code: str, block: int) -> Path:
    return env.raw / revision / case_id / code / f"block-{block:03d}"


def read_provenance(bd: Path) -> dict | None:
    p = bd / PROVENANCE
    return json.loads(p.read_text()) if p.exists() else None


def is_done(bd: Path) -> bool:
    prov = read_provenance(bd)
    return bool(prov and prov.get("status") == "done" and (bd / SUMMARY).exists())


def write_provenance(bd: Path, data: dict) -> None:
    tmp = bd / (PROVENANCE + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, bd / PROVENANCE)


# ---- prepare ------------------------------------------------------------------------
@dataclass
class Plan:
    case_id: str
    code: str
    block: int
    revision: str
    block_dir: Path
    inputs: BlockInputs
    image: dict
    apptainer_args: list[str]
    resolved: dict | None = None  # {"path", "sha256"} in site mode


def apptainer_args(
    env: Env, inputs: BlockInputs, bd: Path, image: str, dev_build: str | None = None
) -> list[str]:
    """``apptainer`` arguments (without the program name) that run the code for one block.

    With ``dev_build`` (C8 only) the build-tree binary of that development build is run.
    """
    binds = [f"{bd}:{bd}"]
    if inputs.family == "c7":
        binds.append(f"{env.tables}:{C7_TABLES_DIR.rstrip('/')}:ro")
        cmd = ["bash", "-c", f"exec {inputs.binary} < {C7_CARD_NAME}"]
    else:
        binds.append(f"{env.proposal}:{C8_PROPOSAL_DIR}")
        binary = inputs.binary
        if dev_build is not None:
            binds.append(f"{dev_build}/src:{DEV_SRC}:ro")
            binds.append(f"{dev_build}/build:{DEV_BUILD}:ro")
            binary = f"{DEV_BUILD}/{DEV_BINARY_IN_BUILD}"
        cmd = [binary, *inputs.argv]
    args = ["exec", "--cleanenv"]
    for b in binds:
        args += ["--bind", b]
    return args + ["--pwd", str(bd), image, *cmd]


def prepare(
    case: dict,
    code: str,
    block: int,
    *,
    env: Env,
    revision: str,
    bd: Path | None = None,
    resolved_path: Path | None = None,
) -> Plan:
    """Write the block inputs and a provenance stub (status ``prepared``); nothing is run."""
    resolved = None
    if resolved_path is not None:
        resolved = json.loads(Path(resolved_path).read_text())
    inputs = build_block(case, code, block, resolved=resolved)
    image = image_info(env, revision, code)
    extra_argv = image["extra_argv"]
    if extra_argv:
        inputs = replace(inputs, argv=[*inputs.argv, *extra_argv])
    bd = bd or block_dir(env, revision, case["id"], code, block)
    if bd.exists():
        if is_done(bd):
            raise ExecuteError(f"{bd} is done; use --force to overwrite")
        shutil.rmtree(bd)  # incomplete block: start again
    bd.mkdir(parents=True)
    if inputs.card is not None:
        (bd / C7_CARD_NAME).write_text(inputs.card)
    if inputs.atmosphere_name is not None:
        src = (
            Path(inputs.atmosphere_source)
            if inputs.atmosphere_source
            else env.workspace / C7_ATMOSPHERE_WORKSPACE
        )
        if not src.is_file():
            raise UnmatchedConfig(f"atmosphere file missing: {src}")
        shutil.copyfile(src, bd / inputs.atmosphere_name)
        atm = {"file": str(src), "sha256": sha256_file(src)}
    else:
        atm = None
    res = None
    if resolved_path is not None:
        res = {"path": str(resolved_path), "sha256": sha256_file(Path(resolved_path))}
    args = apptainer_args(env, inputs, bd, image["file"], image.get("dev_build"))
    (bd / APPTAINER_NUL).write_bytes(b"\0".join(a.encode() for a in args) + b"\0")
    prov = {
        "case_id": case["id"],
        "code": code,
        "family": inputs.family,
        "block": block,
        "revision": revision,
        "seed": inputs.seed,
        "shower_ids": [inputs.shower_ids.start, inputs.shower_ids.stop],
        "image": image,
        "binary": inputs.binary,
        "argv": inputs.argv,
        "extra_argv": extra_argv,
        "card": (
            {
                "name": C7_CARD_NAME,
                "sha256": hashlib.sha256(inputs.card.encode()).hexdigest(),
            }
            if inputs.card is not None
            else None
        ),
        "atmosphere": atm,
        "resolved_inputs": res,
        "overrides": inputs.overrides,
        "c7_time_shift_ns": inputs.time_shift_ns,
        **(
            {
                "c7_start_height_m": inputs.c7_start_height_m,
                "c8_injection_height_m": inputs.c8_injection_height_m,
            }
            if inputs.c7_start_height_m is not None
            else {}
        ),
        "start_mode": inputs.start_mode,
        "apptainer_argv": ["apptainer", *args],
        "status": "prepared",
        "prepared_time": now_iso(),
    }
    write_provenance(bd, prov)
    return Plan(case["id"], code, block, revision, bd, inputs, image, args, res)


# ---- run ----------------------------------------------------------------------------
def run_wait(args: list[str], cwd: Path, log: Path) -> tuple[int, float, float]:
    """Run apptainer; returns (exit code, wall s, CPU s) from the child's rusage (os.wait4)."""
    t0 = time.time()
    with open(log, "ab") as out:
        proc = subprocess.Popen(
            ["apptainer", *args],
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
        )
        _, status, ru = os.wait4(proc.pid, 0)
    wall = time.time() - t0
    proc.returncode = os.waitstatus_to_exitcode(status)
    return proc.returncode, wall, ru.ru_utime + ru.ru_stime


def read_timing(path: Path) -> tuple[float, float]:
    """Parse the bash ``time`` report written as TIMEFORMAT='%R %U %S' (real user sys)."""
    fields = path.read_text().split()
    wall, user, sys_ = (float(v) for v in fields[-3:])
    return wall, user + sys_


def summarize(env: Env, plan_bd: Path, code: str, case_id: str, block: int) -> bool:
    cmd = [
        sys.executable,
        "-m",
        "corsika8_validation",
        "summarize",
        "--code",
        code,
        "--run-dir",
        str(plan_bd),
        "--case",
        case_id,
        "--block",
        str(block),
        "--out",
        str(plan_bd),
    ]
    pp = str(env.repo / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
    rc = subprocess.run(
        cmd, check=False, env={**os.environ, "PYTHONPATH": pp}
    ).returncode
    return rc == 0 and (plan_bd / SUMMARY).exists()


def _wants_lightpool(env: Env, case_id: str) -> bool:
    """Light-pool observables are summarised for cases with ``analysis.lightpool``."""
    case = load_case(find_case(case_id, env.repo / "cases"))
    return "lightpool" in case.get("analysis", {})


def summarize_lightpool(
    env: Env, plan_bd: Path, code: str, case_id: str, block: int
) -> bool:
    family = "c8" if code == "c8" else "c7"
    cmd = [
        sys.executable,
        "-m",
        "corsika8_validation",
        "lightpool",
        "summarize",
        "--code",
        family,
        "--run-dir",
        str(plan_bd),
        "--case",
        case_id,
        "--block",
        str(block),
        "--out",
        str(plan_bd),
    ]
    pp = str(env.repo / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
    rc = subprocess.run(
        cmd, check=False, env={**os.environ, "PYTHONPATH": pp}
    ).returncode
    return rc == 0 and (plan_bd / "lightpool.parquet").exists()


def finish(
    env: Env,
    plan: Plan,
    *,
    exit_code: int,
    wall_s: float,
    cpu_s: float,
    start: str,
    end: str,
) -> str:
    """Write the final provenance, summarize, set status; returns the status."""
    bd = plan.block_dir
    prov = read_provenance(bd) or {}
    ok = exit_code == 0 and summarize(env, bd, plan.code, plan.case_id, plan.block)
    if ok and _wants_lightpool(env, plan.case_id):
        ok = summarize_lightpool(env, bd, plan.code, plan.case_id, plan.block)
    prov.update(
        {
            "start_time": start,
            "end_time": end,
            "host": socket.gethostname(),
            "wall_s": round(wall_s, 3),
            "cpu_s": round(cpu_s, 3),
            "exit_code": exit_code,
            "status": "done" if ok else "failed",
        }
    )
    write_provenance(bd, prov)
    return prov["status"]


def run_local(env: Env, plan: Plan) -> tuple[int, float, float, str, str]:
    start = now_iso()
    rc, wall, cpu = run_wait(
        plan.apptainer_args, plan.block_dir, plan.block_dir / RUN_LOG
    )
    return rc, wall, cpu, start, now_iso()


def execute_block(
    case: dict,
    code: str,
    block: int,
    *,
    env: Env,
    revision: str,
    force: bool = False,
    verify_repeat: bool = False,
    resolved_path: Path | None = None,
) -> dict:
    """Run one block locally. Returns a result dict (status and, with verify, the comparison)."""
    if shutil.which("apptainer") is None:
        raise ExecuteError("apptainer not found on PATH")
    bd = block_dir(env, revision, case["id"], code, block)
    if verify_repeat:
        if not is_done(bd):
            raise ExecuteError(f"{bd} is not done: --verify-repeat needs a done block")
        tmp_parent = bd.parent
        tmp = Path(
            tempfile.mkdtemp(prefix=f".verify-block-{block:03d}-", dir=tmp_parent)
        )
        plan = prepare(
            case,
            code,
            block,
            env=env,
            revision=revision,
            bd=tmp,
            resolved_path=resolved_path,
        )
        rc, wall, cpu, start, end = run_local(env, plan)
        status = finish(
            env, plan, exit_code=rc, wall_s=wall, cpu_s=cpu, start=start, end=end
        )
        orig, new = bd / SUMMARY, tmp / SUMMARY
        same = (
            status == "done"
            and orig.exists()
            and new.exists()
            and sha256_file(orig) == sha256_file(new)
        )
        if same:
            shutil.rmtree(tmp)
        return {
            "block_dir": str(bd),
            "repeat_dir": str(tmp),
            "status": status,
            "bit_identical": same,
            "wall_s": wall,
            "cpu_s": cpu,
        }
    if is_done(bd):
        if not force:
            raise ExecuteError(f"{bd} is done; use --force to overwrite")
        shutil.rmtree(bd)
    plan = prepare(
        case, code, block, env=env, revision=revision, resolved_path=resolved_path
    )
    rc, wall, cpu, start, end = run_local(env, plan)
    status = finish(
        env, plan, exit_code=rc, wall_s=wall, cpu_s=cpu, start=start, end=end
    )
    return {
        "block_dir": str(bd),
        "status": status,
        "exit_code": rc,
        "wall_s": wall,
        "cpu_s": cpu,
    }


# ---- CLI ----------------------------------------------------------------------------
def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="c8val execute", description="Run one seed block."
    )
    ap.add_argument("--case", required=True, help="case file or case id")
    ap.add_argument(
        "--code", required=True, choices=["c7", "c7-generic", "c7-opt", "c8"]
    )
    ap.add_argument("--block", required=True, type=int)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify-repeat", action="store_true")
    ap.add_argument(
        "--stage",
        choices=["all", "prepare", "finish"],
        default="all",
        help="prepare/finish are the job-side stages (see containers/htcondor/block.sh)",
    )
    ap.add_argument("--resolved-inputs", default=None)
    ap.add_argument(
        "--exit-code",
        type=int,
        default=None,
        help="finish: exit status of the code run",
    )
    ap.add_argument(
        "--timing", default=None, help="finish: bash time report of the code run"
    )
    args = ap.parse_args(argv)
    env = Env.from_environ()
    try:
        case = load_case(find_case(args.case, env.repo / "cases"))
        revision = resolve_revision(env, args.revision)
        resolved = Path(args.resolved_inputs) if args.resolved_inputs else None
        if resolved is None and case.get("inputs", {}).get("mode") == "site":
            resolved = site_resolved_inputs(env, revision, case)
        if args.stage == "prepare":
            plan = prepare(
                case,
                args.code,
                args.block,
                env=env,
                revision=revision,
                resolved_path=resolved,
            )
            print(plan.block_dir)
            return 0
        if args.stage == "finish":
            if args.exit_code is None or args.timing is None:
                raise ExecuteError("finish needs --exit-code and --timing")
            bd = block_dir(env, revision, case["id"], args.code, args.block)
            wall, cpu = read_timing(Path(args.timing))
            prov = read_provenance(bd)
            if prov is None:
                raise ExecuteError(f"{bd} has no provenance (run prepare first)")
            plan = Plan(
                case["id"], args.code, args.block, revision, bd, None, prov["image"], []
            )
            now = now_iso()
            status = finish(
                env,
                plan,
                exit_code=args.exit_code,
                wall_s=wall,
                cpu_s=cpu,
                start=prov.get("prepared_time", now),
                end=now,
            )
            print(f"status {status}: {bd}")
            return 0 if status == "done" else 1
        result = execute_block(
            case,
            args.code,
            args.block,
            env=env,
            revision=revision,
            force=args.force,
            verify_repeat=args.verify_repeat,
            resolved_path=resolved,
        )
    except UnmatchedConfig as e:
        print(f"BLOCKED: {e}", file=sys.stderr)
        return 3
    except (ConfigError, ExecuteError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=1))
    if args.verify_repeat:
        return 0 if result["bit_identical"] else 1
    return 0 if result["status"] == "done" else 2
