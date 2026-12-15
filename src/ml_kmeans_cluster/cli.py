"""CLI for ml-kmeans-cluster."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .core import KMeans, silhouette_score


def build_parser():
    p = argparse.ArgumentParser(
        prog="ml-kmeans-cluster", description="Cluster points with K-Means++."
    )
    p.add_argument(
        "points",
        nargs="?",
        default="-",
        type=Path,
        help="JSONL {x: [...]} file or - (demo points if omitted)",
    )
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--json", action="store_true")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if str(args.points) == "-":
            points = [[0.0, 0.0], [0.2, 0.1], [10.0, 10.0], [10.2, 9.8]]
        else:
            rows = [
                json.loads(line)
                for line in args.points.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            points = [r["x"] for r in rows]
        model = KMeans(n_clusters=args.k, seed=args.seed).fit(points)
        result = {
            "centers": model.centers_,
            "labels": model.labels_,
            "inertia": model.inertia_,
            "silhouette": silhouette_score(points, model.labels_),
        }
        print(
            json.dumps(result, indent=2)
            if args.json
            else f"inertia={model.inertia_} labels={model.labels_}"
        )
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
