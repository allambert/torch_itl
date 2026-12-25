"""Shared command-line handling of the examples."""

import argparse
from pathlib import Path


def parse_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--quick", action="store_true", help="smaller problem, for CI"
    )
    parser.add_argument(
        "--no-show", action="store_true", help="save the figure only"
    )
    return parser.parse_args()


def save(fig, name: str, show: bool) -> Path:
    import matplotlib.pyplot as plt

    out = Path(__file__).parent / "figures" / f"{name}.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved {out}")
    if show:
        plt.show()
    plt.close(fig)
    return out
