import json

from ml_kmeans_cluster import KMeans, elbow, silhouette_score
from ml_kmeans_cluster.cli import main

POINTS = [[0.0, 0.0], [0.1, 0.2], [0.2, 0.0], [10.0, 10.0], [10.1, 9.9], [9.8, 10.2]]


def test_two_well_separated_clusters():
    model = KMeans(n_clusters=2, seed=1).fit(POINTS)
    groups = {frozenset(i for i, lab in enumerate(model.labels_) if lab == c) for c in range(2)}
    assert groups == {frozenset({0, 1, 2}), frozenset({3, 4, 5})}
    assert silhouette_score(POINTS, model.labels_) > 0.8


def test_elbow_inertia_decreases():
    results = elbow(POINTS, max_k=3, seed=1)
    inertias = [r["inertia"] for r in results]
    assert inertias[0] > inertias[2]
    assert results[1]["silhouette"] > 0.5


def test_cli(tmp_path, capsys):
    data = tmp_path / "p.jsonl"
    data.write_text("\n".join(json.dumps({"x": p}) for p in POINTS))
    assert main([str(data), "--k", "2", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["inertia"] < 1.0
