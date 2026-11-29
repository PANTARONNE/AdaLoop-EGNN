"""Plot stopping depth against error-optimal depth, sized by molecule count."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import is_color_like
from matplotlib.lines import Line2D

if __package__:
    from .depthComplexity import _ensure_arial, read_table
else:
    from depthComplexity import _ensure_arial, read_table

import matplotlib.pyplot as plt  # noqa: E402

DEFAULT_COLOR = "#529F9A"
MARKER_ALPHA = 0.45
FONT_SIZE = 16


def marker_area(count):
    return 7 * np.sqrt(count)


def legend_counts(counts):
    minimum, maximum = int(counts.min()), int(counts.max())
    if minimum == maximum:
        return [minimum]
    decades = [
        10 ** exponent for exponent in range(1, len(str(maximum)))
        if minimum < 10 ** exponent < maximum
    ]
    return [minimum, *decades[-2:], maximum]


def make_figure(metadata, columns, color=DEFAULT_COLOR):
    if not is_color_like(color):
        raise ValueError(f"Invalid scatter color: {color}")
    _ensure_arial()
    maximum = int(metadata["max_depth"])
    limits = (0.5, maximum + 0.5)
    depth_pairs = np.column_stack((columns["halt_depth"], columns["oracle_depth"]))
    points, counts = np.unique(depth_pairs, axis=0, return_counts=True)
    with matplotlib.rc_context({"font.family": "Arial", "font.size": FONT_SIZE}):
        fig, ax = plt.subplots(figsize=(10, 7.5), layout="constrained")
        ax.plot(limits, limits, linestyle="--", color="gray", linewidth=1, zorder=1)
        ax.scatter(
            points[:, 0], points[:, 1], color=color, s=marker_area(counts),
            alpha=MARKER_ALPHA, linewidths=0, rasterized=False, zorder=2,
        )
        handles = [
            Line2D(
                [], [], linestyle="none", marker="o", color=color,
                markersize=np.sqrt(marker_area(count)), markeredgewidth=0,
                alpha=MARKER_ALPHA, label=str(count),
            )
            for count in legend_counts(counts)
        ]
        ax.legend(
            handles=handles, title="Molecule count", loc="center left",
            bbox_to_anchor=(1.02, 0.5), frameon=False,
        )
        ax.set(
            xlabel="Stopping depth", ylabel="Error-optimal depth", aspect="equal",
            xticks=range(1, maximum + 1), yticks=range(1, maximum + 1),
            xlim=limits, ylim=limits,
        )
    return fig, ax


def plot_table(input_path, output_dir, color=DEFAULT_COLOR):
    metadata, columns = read_table(input_path)
    fig, _ = make_figure(metadata, columns, color)
    try:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        png = output_dir / "depth_agreement.png"
        svg = output_dir / "depth_agreement.svg"
        with matplotlib.rc_context({"svg.fonttype": "none", "font.family": "Arial"}):
            fig.savefig(png, dpi=300)
            fig.savefig(svg)
        return png, svg
    finally:
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to depth_complexity.csv")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--color", default=DEFAULT_COLOR, help="Point color (default: %(default)s)")
    parser.add_argument("--arial-font", type=Path, help="Path to a locally installed Arial font")
    args = parser.parse_args(argv)
    try:
        if args.arial_font:
            font_manager.fontManager.addfont(str(args.arial_font))
        paths = plot_table(args.input, args.output_dir, args.color)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
