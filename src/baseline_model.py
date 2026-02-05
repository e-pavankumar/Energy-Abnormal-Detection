import pickle
import numpy as np

class BaselineModel:
    """
    Online statistical baseline per (season, day_part).
    """

    def __init__(self):
        self.stats = {}

    def _init_context(self, key, features):
        self.stats[key] = {
            "count": 0,
            "mean": {k: 0.0 for k in features},
            "var": {k: 0.0 for k in features}
        }

    def update(self, key, features):
        if key not in self.stats:
            self._init_context(key, features)

        ctx = self.stats[key]
        ctx["count"] += 1

        for k, v in features.items():
            delta = v - ctx["mean"][k]
            ctx["mean"][k] += delta / ctx["count"]
            ctx["var"][k] += delta * (v - ctx["mean"][k])

    def z_score(self, key, features):
        if key not in self.stats or self.stats[key]["count"] < 50:
            return 0.0

        ctx = self.stats[key]
        scores = []

        for k, v in features.items():
            std = np.sqrt(ctx["var"][k] / max(ctx["count"] - 1, 1))
            if std > 0:
                scores.append(abs((v - ctx["mean"][k]) / std))

        return max(scores)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.stats, f)

    def load(self, path):
        with open(path, "rb") as f:
            self.stats = pickle.load(f)
