"""Segment table v1 and emission table: I/O, validation and the `c8val segments` subcommands.

Contract: docs/design.md ("Segment table (stage 2), version 1" and the emission table).
Units: m, ns, GeV. Tables are CSV with a `<name>.meta.json` sidecar.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_SEGMENTS = "c8val-segments"
SCHEMA_EMISSION = "c8val-emission"
SCHEMA_VERSION = 1
GENERATOR = "corsika8-validation 0.1.0"
FRAME = "x north, y west, z up; origin core at observation level, z altitude a.s.l."
# CORSIKA7 tracking frame as written by the CERENK dump: x, y relative to the horizontal
# position of the primary's start (not the core), z altitude a.s.l.
FRAME_C7_TRACKING = (
    "x north, y west, z up; origin below the primary start point, z altitude a.s.l."
)
# CORSIKA8 segment dump: spherical geometry, so (x, y, z) is not Cartesian and the chord
# computed from it is not a lower bound of the path length (no chord check)
FRAME_C8_SPHERICAL = (
    "spherical: x, y root-frame offsets from the core (array frame), z = |p| - R_E "
    "(altitude a.s.l.)"
)
FRAMES = (FRAME, FRAME_C7_TRACKING, FRAME_C8_SPHERICAL)
UNITS = {"length": "m", "time": "ns", "energy": "GeV"}
EMISSION_UNITS = {"length": "m", "time": "ns"}
OBSERVATION_LEVEL_M = 2156.0  # CTA cards: OBSLEV 215600 (cm)

FLAG_END_DIRECTIONS_UNAVAILABLE = 1
FLAG_INDEX_UNAVAILABLE = 2
FLAG_SYNTHETIC = 4
KNOWN_FLAGS = FLAG_END_DIRECTIONS_UNAVAILABLE | FLAG_INDEX_UNAVAILABLE | FLAG_SYNTHETIC

SEGMENT_COLUMNS = (
    "event_id",
    "track_id",
    "segment",
    "pdg",
    "charge",
    "mass_gev",
    "x0",
    "y0",
    "z0",
    "x1",
    "y1",
    "z1",
    "ux",
    "uy",
    "uz",
    "e0",
    "e1",
    "t0",
    "t1",
    "path_length",
    "weight",
    "n0",
    "n1",
    "flags",
)
EMISSION_COLUMNS = (
    "event_id",
    "track_id",
    "segment",
    "substep",
    "photons",
    "x",
    "y",
    "z",
    "t",
    "cx",
    "cy",
    "cz",
    "cos_cone",
)
_INT_SEGMENT_COLUMNS = frozenset(
    {"event_id", "track_id", "segment", "pdg", "charge", "flags"}
)
_INT_EMISSION_COLUMNS = frozenset({"event_id", "track_id", "segment", "substep"})

DIRECTION_TOL = 1e-6
CHORD_TOL_M = 1e-9
ENERGY_TOL_GEV = 1e-12
TIME_TOL_NS = 1e-6

SYNTH_SUBDIR_NAME = "synthetic"


class TableError(ValueError):
    """Invalid segment or emission table, or sidecar metadata."""


@dataclass
class Segment:
    """One track segment of the v1 segment table (see design.md)."""

    event_id: int
    track_id: int
    segment: int
    pdg: int
    charge: int
    mass_gev: float
    x0: float
    y0: float
    z0: float
    x1: float
    y1: float
    z1: float
    ux: float
    uy: float
    uz: float
    e0: float
    e1: float
    t0: float
    t1: float
    path_length: float
    weight: float
    n0: float
    n1: float
    flags: int = 0

    @property
    def chord_length(self) -> float:
        """Straight distance between the end points (m); path_length is kept separately."""
        return math.dist((self.x0, self.y0, self.z0), (self.x1, self.y1, self.z1))

    @property
    def key(self) -> tuple[int, int, int]:
        return (self.event_id, self.track_id, self.segment)


@dataclass
class Bunch:
    """One photon bunch (one row of an emission table)."""

    event_id: int
    track_id: int
    segment: int
    substep: int
    photons: float
    x: float
    y: float
    z: float
    t: float
    cx: float
    cy: float
    cz: float
    cos_cone: float

    @property
    def key(self) -> tuple[int, int, int]:
        return (self.event_id, self.track_id, self.segment)


# ---------------------------------------------------------------- metadata


def make_meta(
    *,
    generator: str,
    source: dict[str, Any],
    atmosphere: dict[str, Any],
    time_zero: str,
    observation_level_m: float = OBSERVATION_LEVEL_M,
    frame: str = FRAME,
) -> dict[str, Any]:
    """Sidecar metadata of a v1 segment table."""
    if frame not in FRAMES:
        raise TableError(f"unknown frame {frame!r}")
    return {
        "schema": SCHEMA_SEGMENTS,
        "version": SCHEMA_VERSION,
        "generator": generator,
        "source": source,
        "frame": frame,
        "time_zero": time_zero,
        "atmosphere": atmosphere,
        "observation_level_m": observation_level_m,
        "units": dict(UNITS),
    }


def file_record(path: str | Path | None) -> dict[str, Any]:
    """File name and sha256 for provenance, or nulls when no file is given."""
    if path is None:
        return {"file": None, "sha256": None}
    p = Path(path)
    return {"file": str(p), "sha256": sha256_file(p)}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_meta(meta: Any) -> list[str]:
    """Problems in the metadata of a segment table (empty list if valid)."""
    if not isinstance(meta, dict):
        return ["metadata is not a JSON object"]
    issues = []
    for key in (
        "schema",
        "version",
        "generator",
        "source",
        "frame",
        "time_zero",
        "atmosphere",
        "observation_level_m",
        "units",
    ):
        if key not in meta:
            issues.append(f"metadata key {key!r} missing")
    if meta.get("schema") != SCHEMA_SEGMENTS:
        issues.append(f"schema must be {SCHEMA_SEGMENTS!r}")
    if meta.get("version") != SCHEMA_VERSION:
        issues.append(f"version must be {SCHEMA_VERSION}")
    if meta.get("frame") not in FRAMES:
        issues.append("frame is not one of the v1 frame strings")
    if meta.get("units") != UNITS:
        issues.append(f"units must be {UNITS}")
    source = meta.get("source")
    if not isinstance(source, dict) or not {"file", "sha256", "code_revision"} <= set(
        source
    ):
        issues.append("source needs keys file, sha256, code_revision")
    atmosphere = meta.get("atmosphere")
    if not isinstance(atmosphere, dict) or not {"file", "sha256"} <= set(atmosphere):
        issues.append("atmosphere needs keys file and sha256")
    level = meta.get("observation_level_m")
    if not isinstance(level, (int, float)) or not math.isfinite(level):
        issues.append("observation_level_m must be a finite number")
    if not isinstance(meta.get("generator"), str) or not meta.get("generator"):
        issues.append("generator must be a non-empty string")
    if not isinstance(meta.get("time_zero"), str) or not meta.get("time_zero"):
        issues.append("time_zero must be a non-empty string")
    return issues


def check_emission_meta(meta: Any) -> list[str]:
    if not isinstance(meta, dict):
        return ["emission metadata is not a JSON object"]
    issues = []
    if meta.get("schema") != SCHEMA_EMISSION:
        issues.append(f"emission schema must be {SCHEMA_EMISSION!r}")
    if meta.get("version") != SCHEMA_VERSION:
        issues.append(f"emission version must be {SCHEMA_VERSION}")
    if meta.get("units") != EMISSION_UNITS:
        issues.append(f"emission units must be {EMISSION_UNITS}")
    if not isinstance(meta.get("segments"), list):
        issues.append("emission metadata needs a list 'segments'")
    return issues


def sidecar_path(csv_path: str | Path) -> Path:
    """`<name>.meta.json` next to `<name>.csv`."""
    path = Path(csv_path)
    return path.with_name(path.stem + ".meta.json")


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(obj, handle, indent=2, sort_keys=True)
        handle.write("\n")


def read_json(path: str | Path) -> Any:
    with Path(path).open() as handle:
        return json.load(handle)


# ---------------------------------------------------------------- validation


def check_segments(segments: Sequence[Segment], frame: str | None = None) -> list[str]:
    """Problems in a segment table (empty list if valid).

    Checks finite values, flags, unit direction, energies (mass and monotone loss within a
    segment and between consecutive segments of a track), times, path_length >= chord,
    refractive indices (NaN only with flag 2), duplicates, sorted order and consecutive
    segment numbers per track.
    """
    issues: list[str] = []
    seen: set[tuple[int, int, int]] = set()
    prev_key: tuple[int, int, int] | None = None
    tracks: dict[tuple[int, int], list[Segment]] = {}

    for index, s in enumerate(segments):
        where = f"row {index + 1} (event {s.event_id}, track {s.track_id}, segment {s.segment})"

        def bad(message: str, where: str = where) -> None:
            issues.append(f"{where}: {message}")

        for column in SEGMENT_COLUMNS:
            if column in _INT_SEGMENT_COLUMNS or column in ("n0", "n1"):
                continue
            if not math.isfinite(getattr(s, column)):
                bad(f"{column} is not finite")
        if s.flags < 0 or s.flags & ~KNOWN_FLAGS:
            bad(f"unknown flags {s.flags}")
        if s.flags & FLAG_INDEX_UNAVAILABLE:
            if not (math.isnan(s.n0) and math.isnan(s.n1)):
                bad("flag 2 (refractive index unavailable) needs n0 and n1 = NaN")
        else:
            for name, value in (("n0", s.n0), ("n1", s.n1)):
                if not (math.isfinite(value) and value > 0):
                    bad(f"{name} must be finite and positive unless flag 2 is set")
        norm = math.sqrt(s.ux * s.ux + s.uy * s.uy + s.uz * s.uz)
        if math.isfinite(norm) and abs(norm - 1.0) > DIRECTION_TOL:
            bad(f"direction is not a unit vector (|u| = {norm!r})")
        if s.mass_gev < 0:
            bad("mass_gev is negative")
        if s.e0 < s.mass_gev - ENERGY_TOL_GEV or s.e1 < s.mass_gev - ENERGY_TOL_GEV:
            bad("total energy below rest mass")
        if s.e1 > s.e0 + ENERGY_TOL_GEV:
            bad("energy increases along the segment (e1 > e0)")
        if s.t1 < s.t0 - TIME_TOL_NS:
            bad("t1 < t0")
        if not s.path_length > 0:
            bad("path_length must be positive")
        else:
            chord = s.chord_length
            if frame != FRAME_C8_SPHERICAL and chord > s.path_length + CHORD_TOL_M:
                bad(f"chord {chord!r} m exceeds path_length {s.path_length!r} m")
        if not s.weight > 0:
            bad("weight must be positive")
        if s.key in seen:
            bad("duplicate (event, track, segment)")
        if prev_key is not None and s.key <= prev_key:
            bad("rows are not in ascending (event, track, segment) order")
        seen.add(s.key)
        prev_key = s.key
        tracks.setdefault((s.event_id, s.track_id), []).append(s)

    for (event_id, track_id), items in tracks.items():
        where = f"event {event_id}, track {track_id}"
        numbers = [s.segment for s in items]
        if numbers != list(range(len(items))):
            issues.append(
                f"{where}: segment numbers must be 0..{len(items) - 1} in order"
            )
            continue
        for prev, cur in itertools.pairwise(items):
            here = f"{where}, segment {cur.segment}"
            if (cur.pdg, cur.charge, cur.mass_gev) != (
                prev.pdg,
                prev.charge,
                prev.mass_gev,
            ):
                issues.append(f"{here}: particle identity changes within a track")
            if cur.t0 < prev.t1 - TIME_TOL_NS:
                issues.append(
                    f"{here}: t0 earlier than the end of the previous segment"
                )
            if cur.e0 > prev.e1 + ENERGY_TOL_GEV:
                issues.append(f"{here}: energy increases between segments")
    return issues


def check_bunches(bunches: Sequence[Bunch]) -> list[str]:
    issues: list[str] = []
    seen: set[tuple[int, int, int, int]] = set()
    for index, b in enumerate(bunches):
        where = f"bunch {index + 1} (event {b.event_id}, track {b.track_id}, segment {b.segment})"
        for column in ("photons", "x", "y", "z", "t", "cx", "cy", "cz", "cos_cone"):
            if not math.isfinite(getattr(b, column)):
                issues.append(f"{where}: {column} is not finite")
        if b.substep < 1:
            issues.append(f"{where}: substep must be >= 1 (1-based)")
        if b.photons < 0:
            issues.append(f"{where}: photons negative")
        if not -1.0 - 1e-12 <= b.cos_cone <= 1.0 + 1e-12:
            issues.append(f"{where}: cos_cone outside [-1, 1]")
        norm = math.sqrt(b.cx * b.cx + b.cy * b.cy + b.cz * b.cz)
        if abs(norm - 1.0) > DIRECTION_TOL:
            issues.append(f"{where}: photon direction is not a unit vector")
        key = (b.event_id, b.track_id, b.segment, b.substep)
        if key in seen:
            issues.append(f"{where}: duplicate substep {b.substep}")
        seen.add(key)
    return issues


# ---------------------------------------------------------------- CSV I/O


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, int):
        return str(value)
    return repr(float(value))


def _parse_int(text: str, column: str, line: int) -> int:
    try:
        return int(text)
    except ValueError:
        pass
    try:
        value = float(text)
    except ValueError as exc:
        raise TableError(f"line {line}: {column} is not a number: {text!r}") from exc
    if not value.is_integer():
        raise TableError(f"line {line}: {column} must be an integer: {text!r}")
    return int(value)


def _parse_float(text: str, column: str, line: int) -> float:
    try:
        return float(text)
    except ValueError as exc:
        raise TableError(f"line {line}: {column} is not a number: {text!r}") from exc


def write_segment_table(
    csv_path: str | Path, segments: Sequence[Segment], meta: dict[str, Any]
) -> None:
    """Write `<name>.csv` and `<name>.meta.json`; refuses invalid content."""
    issues = check_segments(segments, meta.get("frame")) + check_meta(meta)
    if issues:
        raise TableError("invalid segment table:\n  " + "\n  ".join(issues))
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(SEGMENT_COLUMNS)
        for s in segments:
            writer.writerow([_fmt(getattr(s, c)) for c in SEGMENT_COLUMNS])
    write_json(sidecar_path(path), meta)


def read_segment_table(
    csv_path: str | Path, *, validate: bool = True
) -> tuple[list[Segment], dict[str, Any]]:
    """Read a segment table and its sidecar; validates unless `validate` is False."""
    path = Path(csv_path)
    segments: list[Segment] = []
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None or tuple(header) != SEGMENT_COLUMNS:
            raise TableError(
                f"{path}: columns must be {list(SEGMENT_COLUMNS)}, got {header}"
            )
        for row in reader:
            if not row:
                continue
            line = reader.line_num
            if len(row) != len(SEGMENT_COLUMNS):
                raise TableError(
                    f"{path}: line {line} has {len(row)} fields, expected {len(SEGMENT_COLUMNS)}"
                )
            values: dict[str, Any] = {}
            for column, text in zip(SEGMENT_COLUMNS, row):
                if column in _INT_SEGMENT_COLUMNS:
                    values[column] = _parse_int(text, column, line)
                else:
                    values[column] = _parse_float(text, column, line)
            segments.append(Segment(**values))
    meta_file = sidecar_path(path)
    if not meta_file.exists():
        raise TableError(f"{path}: sidecar {meta_file.name} missing")
    meta = read_json(meta_file)
    if validate:
        issues = check_segments(segments, meta.get("frame")) + check_meta(meta)
        if issues:
            raise TableError(
                f"{path}: invalid segment table:\n  " + "\n  ".join(issues)
            )
    return segments, meta


def write_emission_table(
    csv_path: str | Path,
    bunches: Sequence[Bunch],
    segment_info: Sequence[dict[str, Any]],
    *,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    """Write an emission table plus sidecar with per-segment sub-step counts.

    `segment_info` has one entry per segment (also those without bunches):
    `{"event_id", "track_id", "segment", "substeps", ...}`. The sub-step count is not
    recoverable from the bunch rows, so it lives in the sidecar.
    """
    issues = check_bunches(bunches)
    if issues:
        raise TableError("invalid emission table:\n  " + "\n  ".join(issues))
    meta: dict[str, Any] = {
        "schema": SCHEMA_EMISSION,
        "version": SCHEMA_VERSION,
        "generator": GENERATOR,
        "units": dict(EMISSION_UNITS),
        "segments": [dict(entry) for entry in segment_info],
    }
    meta.update(extra_meta or {})
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(EMISSION_COLUMNS)
        for b in bunches:
            writer.writerow([_fmt(getattr(b, c)) for c in EMISSION_COLUMNS])
    write_json(sidecar_path(path), meta)


@dataclass
class EmissionTable:
    bunches: list[Bunch]
    segment_info: dict[tuple[int, int, int], dict[str, Any]]
    meta: dict[str, Any] | None


def read_emission_table(csv_path: str | Path) -> EmissionTable:
    """Read an emission table. The sidecar is optional (`meta` is None without it)."""
    path = Path(csv_path)
    bunches: list[Bunch] = []
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None or tuple(header) != EMISSION_COLUMNS:
            raise TableError(
                f"{path}: columns must be {list(EMISSION_COLUMNS)}, got {header}"
            )
        for row in reader:
            if not row:
                continue
            line = reader.line_num
            if len(row) != len(EMISSION_COLUMNS):
                raise TableError(f"{path}: line {line} has {len(row)} fields")
            values: dict[str, Any] = {}
            for column, text in zip(EMISSION_COLUMNS, row):
                if column in _INT_EMISSION_COLUMNS:
                    values[column] = _parse_int(text, column, line)
                else:
                    values[column] = _parse_float(text, column, line)
            bunches.append(Bunch(**values))
    meta_file = sidecar_path(path)
    meta = None
    info: dict[tuple[int, int, int], dict[str, Any]] = {}
    if meta_file.exists():
        meta = read_json(meta_file)
        issues = check_emission_meta(meta)
        if issues:
            raise TableError(f"{path}: " + "; ".join(issues))
        for entry in meta["segments"]:
            info[
                (int(entry["event_id"]), int(entry["track_id"]), int(entry["segment"]))
            ] = entry
    issues = check_bunches(bunches)
    if issues:
        raise TableError(f"{path}: invalid emission table:\n  " + "\n  ".join(issues))
    return EmissionTable(bunches=bunches, segment_info=info, meta=meta)


# ---------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="c8val segments", description="Stage-2 identical-track tools."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser(
        "validate", help="validate a segment table and its sidecar"
    )
    validate.add_argument("segments")

    synth = sub.add_parser("synth", help="write the synthetic segment fixtures")
    synth.add_argument("--out", required=True)

    convert = sub.add_parser(
        "convert-c7", help="convert a C7 CERENK dump to segment and emission tables"
    )
    convert.add_argument("dump")
    convert.add_argument("--out", required=True)
    convert.add_argument("--event-id", type=int, default=1)
    convert.add_argument("--c7-revision", default="911998f6")
    convert.add_argument(
        "--atmosphere", default=None, help="atmosphere file used by the C7 run"
    )
    convert.add_argument(
        "--observation-level-m", type=float, default=OBSERVATION_LEVEL_M
    )

    reference = sub.add_parser(
        "reference", help="emit the CERENK sub-step reference for a segment table"
    )
    reference.add_argument("segments")
    reference.add_argument("--out", required=True)
    reference.add_argument("--cersiz", type=float, default=5.0)
    reference.add_argument("--wl-min-nm", type=float, default=240.0)
    reference.add_argument("--wl-max-nm", type=float, default=1000.0)
    reference.add_argument("--wemis-min", type=float, default=0.0)
    reference.add_argument("--cyield-per-cm", type=float, default=None)

    compare = sub.add_parser("compare", help="compare two emission tables")
    compare.add_argument("a")
    compare.add_argument("b")
    compare.add_argument("--out", required=True)
    compare.add_argument("--near-threshold-sin2", type=float, default=0.01)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for `c8val segments ...` (argv without the leading `segments`)."""
    args = build_parser().parse_args(argv)
    try:
        if args.command == "validate":
            segments, _ = read_segment_table(args.segments)
            print(f"OK: {len(segments)} segments in {args.segments}")
            return 0
        if args.command == "synth":
            from .synthetic import write_synthetic

            paths = write_synthetic(args.out)
            for path in paths:
                print(f"wrote {path}")
            return 0
        if args.command == "convert-c7":
            from .c7dump import convert_dump_to_dir

            written, warnings = convert_dump_to_dir(
                args.dump,
                args.out,
                event_id=args.event_id,
                c7_revision=args.c7_revision,
                atmosphere=args.atmosphere,
                observation_level_m=args.observation_level_m,
            )
            for warning in warnings:
                print(f"warning: {warning}", file=sys.stderr)
            for path in written:
                print(f"wrote {path}")
            return 0
        if args.command == "reference":
            from .cerenk_ref import ReferenceConfig, write_reference

            config = ReferenceConfig(
                cersiz=args.cersiz,
                wl_min_nm=args.wl_min_nm,
                wl_max_nm=args.wl_max_nm,
                wemis_min=args.wemis_min,
                cyield_per_cm=args.cyield_per_cm,
            )
            summary = write_reference(args.segments, args.out, config)
            print(summary)
            return 0
        if args.command == "compare":
            from .replay_compare import compare_files

            metrics, summary = compare_files(
                args.a, args.b, args.out, near_threshold_sin2=args.near_threshold_sin2
            )
            print(summary)
            for entry in metrics:
                print(f"{entry['metric']}: {entry['value']}")
            return 0
    except (TableError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
