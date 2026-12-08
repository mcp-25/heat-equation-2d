#!/usr/bin/env python3
"""Visualize 2D heat equation scenarios (input, output, and difference).

Examples:
    python3 visualize_scenarios.py                     # render all scenarios to PNGs in ./previews/
    python3 visualize_scenarios.py 0 4                 # render only scenarios 0 and 4
    python3 visualize_scenarios.py --show 1            # display scenario 1 interactively
    python3 visualize_scenarios.py --file out.bin      # render a single field.bin file
"""
import argparse
from pathlib import Path
import struct
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
MAGIC = b"HEAT2D01"
HEADER_FMT = "<3i2d"
HEADER_SIZE = len(MAGIC) + struct.calcsize(HEADER_FMT)


def read_field_bin(path):
    raw = Path(path).read_bytes()
    if len(raw) < HEADER_SIZE or raw[:len(MAGIC)] != MAGIC:
        raise ValueError(f"Invalid HEAT2D01 header in {path}")
    nx, ny, nsteps, dx, dy = struct.unpack_from(HEADER_FMT, raw, len(MAGIC))
    grid = np.frombuffer(raw, dtype="<f8", offset=HEADER_SIZE)
    expected = (nx + 2) * (ny + 2)
    if grid.size != expected:
        raise ValueError(f"Expected {expected} doubles in {path}, got {grid.size}")
    return (nx, ny, nsteps, dx, dy), grid.reshape((nx + 2, ny + 2))


def plot_scenario(scenario_dir, cmap, out_path=None, show=False):
    import matplotlib.pyplot as plt

    in_path = scenario_dir / "input" / "field.bin"
    out_bin = scenario_dir / "output" / "field.bin"

    (nx, ny, nsteps, _, _), u_in = read_field_bin(in_path)
    has_out = out_bin.is_file()

    if has_out:
        _, u_out = read_field_bin(out_bin)
        diff = u_out - u_in
        vmin = min(float(u_in.min()), float(u_out.min()))
        vmax = max(float(u_in.max()), float(u_out.max()))
        dmax = max(abs(float(diff.min())), abs(float(diff.max())), 1e-12)

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)

        im0 = axes[0].imshow(u_in, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
        axes[0].set_title(f"Initial (avg={u_in[1:-1, 1:-1].mean():.2f})")

        im1 = axes[1].imshow(u_out, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
        axes[1].set_title(f"Final after {nsteps} steps (avg={u_out[1:-1, 1:-1].mean():.2f})")
        fig.colorbar(im1, ax=axes[:2], fraction=0.025, pad=0.02, label="Temperature")

        im2 = axes[2].imshow(diff, cmap="coolwarm", vmin=-dmax, vmax=dmax, origin="upper")
        axes[2].set_title("Change (Final - Initial)")
        fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04, label="Delta T")

        for ax in axes:
            ax.set_xlabel("j (y)")
            ax.set_ylabel("i (x)")
    else:
        fig, ax = plt.subplots(1, 1, figsize=(6.5, 5.5), constrained_layout=True)
        im = ax.imshow(u_in, cmap=cmap, origin="upper")
        ax.set_title(f"Initial (avg={u_in[1:-1, 1:-1].mean():.2f})")
        ax.set_xlabel("j (y)")
        ax.set_ylabel("i (x)")
        fig.colorbar(im, ax=ax, label="Temperature")

    fig.suptitle(f"Scenario {scenario_dir.name} — {nx} x {ny} ({nsteps} steps)", fontsize=13)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
        print(f"Saved {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_single_file(bin_path, cmap, out_path=None, show=False):
    import matplotlib.pyplot as plt

    (nx, ny, nsteps, _, _), grid = read_field_bin(bin_path)
    fig, ax = plt.subplots(1, 1, figsize=(7, 5.8), constrained_layout=True)
    im = ax.imshow(grid, cmap=cmap, origin="upper")
    ax.set_title(
        f"{bin_path.name} — {nx} x {ny}, {nsteps} steps (avg={grid[1:-1, 1:-1].mean():.2f})"
    )
    ax.set_xlabel("j (y)")
    ax.set_ylabel("i (x)")
    fig.colorbar(im, ax=ax, label="Temperature")

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
        print(f"Saved {out_path}")
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Visualize 2D heat equation scenarios.")
    parser.add_argument(
        "scenarios",
        nargs="*",
        help="Scenario IDs to visualize (default: all under scenarios/).",
    )
    parser.add_argument(
        "--file",
        type=Path,
        help="Visualize a single HEAT2D01 .bin file instead of scenarios/.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "previews",
        help="Output directory for saved PNGs (default: ./previews).",
    )
    parser.add_argument(
        "--cmap",
        default="inferno",
        help="Matplotlib colormap for temperature fields (default: inferno).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display plots interactively instead of only saving PNGs.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save PNG files (use with --show).",
    )
    args = parser.parse_args()

    if not args.show:
        import matplotlib
        matplotlib.use("Agg")

    if args.file is not None:
        out_path = None if args.no_save else args.out_dir / f"{args.file.stem}.png"
        plot_single_file(args.file, args.cmap, out_path=out_path, show=args.show)
        return

    scenarios_dir = ROOT / "scenarios"
    if not scenarios_dir.is_dir():
        print(f"Error: {scenarios_dir} not found.", file=sys.stderr)
        sys.exit(1)

    if args.scenarios:
        dirs = [scenarios_dir / str(s) for s in args.scenarios]
    else:
        dirs = sorted(
            (d for d in scenarios_dir.iterdir() if d.is_dir() and d.name.isdigit()),
            key=lambda d: int(d.name),
        )

    for d in dirs:
        if not (d / "input" / "field.bin").is_file():
            print(f"Skipping {d}: missing input/field.bin", file=sys.stderr)
            continue
        out_path = None if args.no_save else args.out_dir / f"scenario_{d.name}.png"
        plot_scenario(d, args.cmap, out_path=out_path, show=args.show)


if __name__ == "__main__":
    main()
