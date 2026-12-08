#!/usr/bin/env python3
"""Local correctness smoke tests for 2D CUDA heat equation (Python >= 3.6)."""
from array import array
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
FULL = os.environ.get("FULL", "0") == "1"
BINARY = os.environ.get("BINARY", "heat_cuda.out")
TIMEOUT = float(os.environ.get("TEST_TIMEOUT", "300"))

MAGIC = b"HEAT2D01"
HEADER_FMT = "<3i2d"
HEADER_SIZE = len(MAGIC) + struct.calcsize(HEADER_FMT)


def run_solver(args, cwd):
    result = subprocess.run(
        [str(ROOT / BINARY)] + list(map(str, args)),
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=TIMEOUT,
    )
    if result.returncode:
        raise RuntimeError(f"{BINARY} exited {result.returncode}\n{result.stderr}")
    return result.stdout


def parse_timing(stdout):
    pattern = r"Execution completed successfully in (\S+) milliseconds\."
    matches = [re.fullmatch(pattern, line.strip()) for line in stdout.splitlines()]
    tokens = [m.group(1) for m in matches if m]
    if len(tokens) != 1:
        raise ValueError("Expected exactly one timing line in stdout")
    value = float(tokens[0])
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid runtime value: {tokens[0]}")
    return value


def read_field_bin(path):
    raw = path.read_bytes()
    if len(raw) < HEADER_SIZE or raw[:len(MAGIC)] != MAGIC:
        raise ValueError(f"Invalid binary field header in {path}")
    nx, ny, nsteps, dx, dy = struct.unpack_from(HEADER_FMT, raw, len(MAGIC))
    payload = raw[HEADER_SIZE:]
    expected_count = (nx + 2) * (ny + 2)
    if len(payload) != expected_count * 8:
        raise ValueError(
            f"Unexpected payload size in {path}: {len(payload)} bytes (expected {expected_count * 8})"
        )
    return (nx, ny, nsteps, dx, dy), payload


def compare_fields(actual_path, expected_path):
    act_meta, act_bytes = read_field_bin(actual_path)
    exp_meta, exp_bytes = read_field_bin(expected_path)
    if act_meta != exp_meta:
        raise ValueError(f"Metadata mismatch: got {act_meta}, expected {exp_meta}")

    # Fast path: bit-for-bit identical output
    if act_bytes == exp_bytes:
        return act_meta

    act_vals = array("d")
    act_vals.frombytes(act_bytes)
    exp_vals = array("d")
    exp_vals.frombytes(exp_bytes)
    if sys.byteorder != "little":
        act_vals.byteswap()
        exp_vals.byteswap()

    nx, ny = exp_meta[0], exp_meta[1]
    stride = ny + 2
    for idx, (a, e) in enumerate(zip(act_vals, exp_vals)):
        if not (math.isfinite(a) and math.isclose(a, e, rel_tol=1e-6, abs_tol=1e-6)):
            raise ValueError(
                f"Grid mismatch at ({idx // stride}, {idx % stride}): got {a}, expected {e}"
            )
    return exp_meta


def discover_scenarios():
    scenarios_dir = ROOT / "scenarios"
    if not scenarios_dir.is_dir():
        raise RuntimeError(f"Missing scenarios directory: {scenarios_dir}")
    dirs = [d for d in scenarios_dir.iterdir() if d.is_dir() and d.name.isdigit()]
    dirs.sort(key=lambda d: int(d.name))
    if not dirs:
        raise RuntimeError(f"No numbered scenarios found in {scenarios_dir}")
    return dirs


def main():
    scenarios = discover_scenarios()
    selected = scenarios if FULL else scenarios[:1]

    with tempfile.TemporaryDirectory(prefix="mcp-smoke-") as temporary:
        work = Path(temporary)
        for scenario_dir in selected:
            in_path = scenario_dir / "input" / "field.bin"
            exp_path = scenario_dir / "output" / "field.bin"
            out_path = work / f"scenario_{scenario_dir.name}_out.bin"

            stdout = run_solver([in_path, out_path], work)
            elapsed = parse_timing(stdout)
            nx, ny, nsteps, _, _ = compare_fields(out_path, exp_path)
            print(
                f"PASS: scenario {scenario_dir.name} ({nx}x{ny}, {nsteps} steps, {elapsed:.2f} ms)"
            )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        sys.exit(1)
