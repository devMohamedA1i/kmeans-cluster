# ml-kmeans-cluster

K-Means++ clustering with seeded initialization, empty-cluster recovery, elbow inertia sweeps, and silhouette scoring. Written in Python for classical ML, feature engineering, and model evaluation, it runs locally and its test suite is fully testable offline.

## Problem

Clustering quality depends on initialization and k. This implementation seeds with K-Means++ (distance-weighted), recovers empty clusters from the worst point, and reports elbow/silhouette diagnostics.

## Quickstart

1. Install:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

2. Cluster JSONL points:

```bash
ml-kmeans-cluster points.jsonl --k 3 --json
```

3. Demo points without a file:

```bash
ml-kmeans-cluster --k 2 --json
```

## Architecture

Lloyd iterations assign/update until labels stabilize or center shift falls below tolerance. Silhouette uses exact pairwise distances; `elbow` sweeps k=1..max reporting inertia and silhouette per k.

## Usage

```python
from ml_kmeans_cluster import KMeans

model = KMeans(n_clusters=3, seed=42).fit(points)
print(model.labels_, model.inertia_)
```

CLI flags: positional `points` (or `-` for demo points), `--k`, `--seed`, and `--json`.

## License

Apache-2.0. See [LICENSE](LICENSE).
