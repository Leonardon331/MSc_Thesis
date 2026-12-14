"""Interquartile range

Example question:
What is the interquartile range (linear interpolation) of area for all objects?

Answer calculation:
1. Select the specified population and derive the feature if needed.
2. Calculate the 25th and 75th percentiles using linear interpolation.
3. Subtract the lower quartile from the upper quartile.
"""

import numpy as np
import pandas as pd
from scipy.stats import iqr

FEATURES = [
    "area",
    "perimeter",
    "eccentricity",
    "solidity",
    "intensity_mean",
    "intensity_median",
    "intensity_std",
    "intensity_min",
    "intensity_max",
    "circularity",
    "equivalent_diameter",
]


def generate_question(data, rng, labels):
    # Parameter sampling
    feature = rng.choice(FEATURES)

    # Calculate a derived feature only when selected, without changing the input table.
    feature_columns = [feature]
    feature_methods = []

    if feature == "circularity":
        data = data.copy()
        data[feature] = 4 * np.pi * data["area"] / data["perimeter"]**2
        feature_columns = ["area", "perimeter"]
        feature_methods = ["multiply", "power", "divide"]
    elif feature == "equivalent_diameter":
        data = data.copy()
        data[feature] = 2 * np.sqrt(data["area"] / np.pi)
        feature_columns = ["area"]
        feature_methods = ["divide", "sqrt", "multiply"]

    # Choose one class, or use all objects.
    selected_class = rng.choice(sorted(data.object_class.unique()) + [None])
    selected_objects = data

    if selected_class is not None:
        selected_objects = data[data.object_class == selected_class]

    # Question generation
    question = (
        f"What is the interquartile range (linear interpolation) of {feature} "
        f"for {(selected_class or 'all')} objects?"
    )

    if feature == "equivalent_diameter":
        question += " Use circles with the same area as each object."

    # Answer generation
    answer = iqr(pd.Series(selected_objects[feature], dtype=float), interpolation="linear")

    # Analytical metadata
    columns_used = []

    if selected_class is not None:
        columns_used.append("object_class")

    columns_used.extend(feature_columns)
    methods = []

    if selected_class is not None:
        methods.append("filter")

    methods.append("iqr")

    return {
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": feature_methods + methods,
        "parameters": {"object_class": selected_class, "feature": feature},
    }
