"""Validimi i te dhenave numerike para parashikimit."""

from collections.abc import Mapping

import numpy as np
import pandas as pd


def build_feature_frame(values, feature_names):
    """Kthen nje DataFrame me nje moster dhe renditje fikse te 30 karakteristikave."""
    if not isinstance(values, Mapping):
        raise TypeError("Te dhenat duhet te jene nje harte me emer dhe vlere.")
    feature_names = list(feature_names)
    missing = [name for name in feature_names if name not in values]
    extra = [name for name in values if name not in feature_names]
    if missing or extra:
        raise ValueError(
            f"Karakteristikat nuk perputhen. Mungojne: {missing}; te teperta: {extra}."
        )

    converted = {}
    for name in feature_names:
        try:
            value = float(values[name])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Karakteristika {name} duhet te jete numerike.") from exc
        if not np.isfinite(value):
            raise ValueError(f"Karakteristika {name} duhet te jete numer i fundem.")
        if value < 0:
            raise ValueError(f"Karakteristika {name} nuk mund te jete negative.")
        converted[name] = value

    return pd.DataFrame([converted], columns=feature_names)
