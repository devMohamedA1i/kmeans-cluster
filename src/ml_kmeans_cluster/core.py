"""K-Means++ clustering with silhouette scoring and elbow analysis."""

from __future__ import annotations

import math
import random


def _dist2(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b, strict=True))


def euclidean(a, b):
    return math.sqrt(_dist2(a, b))


def kmeans_plusplus(points, k, rng):
    points = [list(map(float, p)) for p in points]
    centers = [list(points[rng.randrange(len(points))])]
    while len(centers) < k:
        weights = [min(_dist2(p, c) for c in centers) for p in points]
        total = sum(weights)
        if total == 0:
            centers.append(list(points[rng.randrange(len(points))]))
            continue
        pick = rng.uniform(0, total)
        cumulative = 0.0
        chosen = points[-1]
        for point, weight in zip(points, weights, strict=True):
            cumulative += weight
            if pick <= cumulative:
                chosen = point
                break
        centers.append(list(chosen))
    return centers


class KMeans:
    def __init__(self, n_clusters=3, max_iter=100, seed=42, tol=1e-6):
        self.n_clusters = int(n_clusters)
        self.max_iter = int(max_iter)
        self.seed = seed
        self.tol = float(tol)
        self.centers_ = []
        self.labels_ = []
        self.inertia_ = 0.0
        self.n_iter_ = 0

    def fit(self, points):
        data = [list(map(float, p)) for p in points or []]
        if not data:
            raise ValueError("points must be non-empty")
        if self.n_clusters > len(data):
            raise ValueError("n_clusters exceeds number of points")
        rng = random.Random(self.seed)
        centers = kmeans_plusplus(data, self.n_clusters, rng)
        labels = [0] * len(data)
        for iteration in range(self.max_iter):
            self.n_iter_ = iteration + 1
            new_labels = [
                min(range(self.n_clusters), key=lambda c: _dist2(p, centers[c])) for p in data
            ]
            new_centers = []
            for c in range(self.n_clusters):
                members = [p for p, lab in zip(data, new_labels, strict=True) if lab == c]
                if members:
                    new_centers.append(
                        [sum(p[d] for p in members) / len(members) for d in range(len(data[0]))]
                    )
                else:
                    worst = max(
                        range(len(data)), key=lambda i: _dist2(data[i], centers[new_labels[i]])
                    )
                    new_centers.append(list(data[worst]))
            shift = sum(euclidean(a, b) for a, b in zip(centers, new_centers, strict=True))
            centers = new_centers
            if new_labels == labels and shift < self.tol:
                labels = new_labels
                break
            labels = new_labels
        self.centers_ = centers
        self.labels_ = labels
        self.inertia_ = round(
            sum(_dist2(p, centers[lab]) for p, lab in zip(data, labels, strict=True)), 6
        )
        return self

    def predict(self, points):
        return [
            min(range(self.n_clusters), key=lambda c: _dist2(list(map(float, p)), self.centers_[c]))
            for p in points or []
        ]


def silhouette_score(points, labels):
    data = [list(map(float, p)) for p in points or []]
    by_label = {}
    for i, label in enumerate(labels or []):
        by_label.setdefault(label, []).append(i)
    if len(by_label) < 2 or len(by_label) >= len(data):
        return 0.0
    scores = []
    for i, point in enumerate(data):
        own = by_label[labels[i]]
        if len(own) == 1:
            scores.append(0.0)
            continue
        a = sum(euclidean(point, data[j]) for j in own if j != i) / (len(own) - 1)
        b = min(
            sum(euclidean(point, data[j]) for j in members) / len(members)
            for label, members in by_label.items()
            if label != labels[i]
        )
        denom = max(a, b)
        scores.append((b - a) / denom if denom else 0.0)
    return round(sum(scores) / len(scores), 6) if scores else 0.0


def elbow(points, max_k=10, seed=42):
    results = []
    for k in range(1, max_k + 1):
        model = KMeans(n_clusters=k, seed=seed).fit(points)
        results.append(
            {
                "k": k,
                "inertia": model.inertia_,
                "silhouette": silhouette_score(points, model.labels_),
            }
        )
    return results
