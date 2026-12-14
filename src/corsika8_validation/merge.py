"""Merge the complete seed blocks of a case: ``c8val merge --case CASE [--revision KEY] --out DIR``.

Complete block: ``provenance.json`` with status ``done``, ``summary.parquet`` and
``showers.parquet``. Output in DIR: ``summary.parquet`` and ``showers.parquet`` (all codes,
the ``code`` column tells them apart) and ``merge.json`` (blocks used, missing and
incomplete blocks, showers, CPU and wall time per code).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .cards import ConfigError, find_case, load_case
from .execute import SUMMARY, Env, read_provenance, resolve_revision
from .seeds import n_blocks

SHOWERS = "showers.parquet"
EXTRA_TABLES = ("lightpool.parquet", "lightpool_hists.parquet")
KNOWN_CODES = ("c7", "c7-generic", "c7-opt", "c8")
_BLOCK_RE = re.compile(r"^block-(\d{3})$")


class MergeError(RuntimeError):
    """Duplicate or inconsistent blocks: the merge is rejected."""


@dataclass
class CodeMerge:
    code: str
    used: list[int] = field(default_factory=list)
    incomplete: dict[int, str] = field(default_factory=dict)
    seeds: dict[int, int] = field(default_factory=dict)
    showers: int = 0
    cpu_s: float = 0.0
    wall_s: float = 0.0


def block_number(path: Path) -> int | None:
    m = _BLOCK_RE.match(path.name)
    return int(m.group(1)) if m else None


def check_block(bd: Path) -> tuple[dict | None, str | None]:
    """(provenance, None) for a complete block, (None, reason) otherwise."""
    prov = read_provenance(bd)
    if prov is None:
        return None, "no provenance.json"
    if prov.get("status") != "done":
        return None, f"status {prov.get('status')}"
    if not (bd / SUMMARY).exists():
        return None, "no summary.parquet"
    if not (bd / SHOWERS).exists():
        return None, "no showers.parquet"
    return prov, None


def _in_range(values: np.ndarray, lo: int, hi: int) -> bool:
    return bool(values.size == 0 or (values.min() >= lo and values.max() < hi))


def merge_code(
    code: str, blocks: dict[int, Path], block_size: int | None = None
) -> tuple[CodeMerge, list[pa.Table], list[pa.Table]]:
    """Read the complete blocks of one code, checking seeds, shower ids and block numbers."""
    res = CodeMerge(code=code)
    summaries, showers = [], []
    seen_shower: set[int] = set()
    seen_seed: dict[int, int] = {}
    for block in sorted(blocks):
        bd = blocks[block]
        prov, reason = check_block(bd)
        if reason is not None:
            res.incomplete[block] = reason
            continue
        if prov.get("code") != code or prov.get("block") != block:
            raise MergeError(
                f"{bd}: provenance says code {prov.get('code')} block {prov.get('block')}"
            )
        seed = int(prov["seed"])
        if seed in seen_seed:
            raise MergeError(
                f"{code}: seed {seed} used by blocks {seen_seed[seed]} and {block}"
            )
        seen_seed[seed] = block
        sh = pq.read_table(bd / SHOWERS)
        ids = sh.column("shower_id").to_numpy()
        if block_size is not None and not _in_range(
            ids, block * block_size, (block + 1) * block_size
        ):
            raise MergeError(f"{bd}: shower ids outside block {block}")
        for sid in ids.tolist():
            if sid in seen_shower:
                raise MergeError(f"{code}: duplicate shower id {sid} (block {block})")
            seen_shower.add(sid)
        sm = pq.read_table(bd / SUMMARY)
        bcol = sm.column("block").to_numpy()
        if bcol.size and not bool(np.all(bcol == block)):
            raise MergeError(f"{bd}: summary rows carry other block numbers")
        summaries.append(sm)
        showers.append(sh)
        res.used.append(block)
        res.seeds[block] = seed
        res.showers += sh.num_rows
        res.cpu_s += float(prov.get("cpu_s", 0.0))
        res.wall_s += float(prov.get("wall_s", 0.0))
    return res, summaries, showers


def merge_case(
    case_id: str,
    raw_root: Path,
    revision: str,
    out: Path,
    *,
    codes: list[str] | None = None,
    block_size: int | None = None,
    expected_blocks: int | None = None,
) -> dict:
    """Merge all codes found under ``raw_root/revision/case_id``; writes files into ``out``."""
    case_dir = Path(raw_root) / revision / case_id
    if codes is None:
        codes = [c for c in KNOWN_CODES if (case_dir / c).is_dir()]
    if not codes:
        raise MergeError(f"no code directories under {case_dir}")
    report: dict = {
        "case_id": case_id,
        "revision": revision,
        "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "codes": {},
    }
    all_s, all_h = [], []
    # optional per-block tables (light-pool observables), merged when every used block has them
    extra = {name: [] for name in EXTRA_TABLES}
    extra_missing = {name: 0 for name in EXTRA_TABLES}
    for code in codes:
        blocks = {}
        cdir = case_dir / code
        if cdir.is_dir():
            for d in sorted(cdir.iterdir()):
                n = block_number(d)
                if n is not None and d.is_dir():
                    blocks[n] = d
        res, s, h = merge_code(code, blocks, block_size)
        expected = (
            list(range(expected_blocks))
            if expected_blocks is not None
            else sorted(blocks)
        )
        missing = [b for b in expected if b not in res.used]
        report["codes"][code] = {
            "blocks_used": res.used,
            "blocks_missing": missing,
            "blocks_incomplete": {str(k): v for k, v in sorted(res.incomplete.items())},
            "seeds": {str(k): v for k, v in sorted(res.seeds.items())},
            "showers": res.showers,
            "cpu_s": round(res.cpu_s, 3),
            "wall_s": round(res.wall_s, 3),
        }
        all_s += s
        all_h += h
        for b in res.used:
            for name in EXTRA_TABLES:
                f = blocks[b] / name
                if f.exists():
                    extra[name].append(pq.read_table(f))
                else:
                    extra_missing[name] += 1
    out.mkdir(parents=True, exist_ok=True)
    if all_s:
        pq.write_table(pa.concat_tables(all_s), out / SUMMARY)
    if all_h:
        pq.write_table(pa.concat_tables(all_h), out / SHOWERS)
    for name, tables in extra.items():
        if tables and extra_missing[name] == 0:
            pq.write_table(
                pa.concat_tables(tables, promote_options="default"), out / name
            )
        elif tables:
            report.setdefault("warnings", []).append(
                f"{name}: missing in {extra_missing[name]} used blocks, not merged"
            )
    report["total"] = {
        "showers": sum(v["showers"] for v in report["codes"].values()),
        "cpu_s": round(sum(v["cpu_s"] for v in report["codes"].values()), 3),
        "wall_s": round(sum(v["wall_s"] for v in report["codes"].values()), 3),
    }
    (out / "merge.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="c8val merge", description=__doc__.splitlines()[0]
    )
    ap.add_argument("--case", required=True, help="case file or case id")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--codes", nargs="+", default=None)
    args = ap.parse_args(argv)
    env = Env.from_environ()
    try:
        case = load_case(find_case(args.case, env.repo / "cases"))
        revision = resolve_revision(env, args.revision)
        bs = int(case["block_size"])
        total = n_blocks(int(case["showers"]), bs)
        report = merge_case(
            case["id"],
            env.raw,
            revision,
            args.out.resolve(),
            codes=args.codes,
            block_size=bs,
            expected_blocks=total,
        )
    except (ConfigError, MergeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    for code, v in report["codes"].items():
        print(
            f"{code}: blocks {len(v['blocks_used'])}/{n_blocks(int(case['showers']), bs)} "
            f"showers {v['showers']} missing {v['blocks_missing']}"
        )
    return 0
