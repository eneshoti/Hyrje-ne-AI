"""Teste per logjiken edukative dhe parashikimin OneR te dashboard-it."""

import unittest

import numpy as np
import pandas as pd

from utils.education import all_feature_descriptions
from utils.prediction import predict_one_r


class FakeDiscretizer:
    def transform(self, frame):
        return np.asarray([[0] if value < 5 else [1] for value in frame.iloc[:, 0]])


class DashboardHelperTests(unittest.TestCase):
    def test_all_30_feature_descriptions_are_available(self):
        bases = [
            "Radius", "Texture", "Perimeter", "Area", "Smoothness",
            "Compactness", "Concavity", "Concave_Points", "Symmetry",
            "Fractal_Dimension",
        ]
        columns = [f"{base}_{suffix}" for base in bases
                   for suffix in ("Mean", "SE", "Worst")]
        descriptions = all_feature_descriptions(columns)
        self.assertEqual(len(descriptions), 30)
        self.assertEqual(len({item["name"] for item in descriptions}), 30)

    def test_one_r_prediction_uses_learned_rules_and_default(self):
        model = {
            "discretizer": FakeDiscretizer(),
            "rules": {0: "B", 1: "M"},
            "default_class": "B",
        }
        samples = pd.DataFrame({"Radius_Mean": [2.0, 8.0]})
        result = predict_one_r(model, "Radius_Mean", samples)
        self.assertEqual(result.tolist(), ["B", "M"])


if __name__ == "__main__":
    unittest.main()
