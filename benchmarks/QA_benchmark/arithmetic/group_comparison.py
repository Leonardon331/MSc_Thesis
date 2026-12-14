"""Comparison between class aggregates

Example question:
What is the absolute difference between the median of circle diameter for exocrine_granules and
insulin objects? Use circles with the same area as each object.

Answer calculation:
1. Calculate the requested feature aggregate for each class (derive morphology if needed).
2. Return the class with the higher aggregate or their absolute difference.
3. Compare area and count shares and list qualifying classes alphabetically.
"""

import numpy as np
import pandas as pd

STAT_OPERATIONS = {
    "total": "sum",
    "average": "mean",
    "median": "median",
    "coefficient of variation": "coefficient_of_variation",
}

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
    object_classes = sorted(data.object_class.unique())

    # Parameter sampling
    method = rng.choice([
        "total", "average", "median", "coefficient of variation", "relative representation"
    ])

    if method == "relative representation":
        question_variant = "class"
    else:
        question_variant = rng.choice(["difference", "class"])

    feature = None

    if method not in ["count", "relative representation"]:
        if method in ["total", "coefficient of variation"]:
            feature = "area"
        else:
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

    if method == "relative representation":
        count_shares = data.object_class.value_counts(normalize=True)
        area_shares = data.groupby("object_class", sort=True).area.sum() / data.area.sum()
        selected_classes = area_shares.index[area_shares > count_shares.reindex(area_shares.index)].tolist()

        # Question generation
        question = (
            "Which object classes contribute a larger share of total segmented object "
            "area than of total object count? Return class names in alphabetical order."
        )

        # Return the Q&A record
        return {
            "text": question,
            "answer": selected_classes,
            "columns": ["object_class", "area"],
            "operations": [
                "group",
                "count",
                "sum",
                "percentage",
                "percentage",
                "comparison",
                "lookup",
            ],
            "parameters": {"method": method},
        }

    class1, class2 = sorted(rng.sample(object_classes, 2))
    class_statistics = {}

    for class_name, class_values in data.loc[data.object_class.isin([class1, class2])].groupby(
        "object_class",
        sort=True,
    )[feature]:
        values = pd.Series(class_values, dtype=float)

        if method == "total":
            class_statistic = values.sum()
        elif method == "average":
            class_statistic = values.mean()
        elif method == "median":
            class_statistic = values.median()
        else:  # method == 'coefficient of variation'
            mean = values.mean()

            class_statistic = values.std(ddof=1) / mean

        class_statistics[class_name] = class_statistic

    class_statistic_values = pd.Series(class_statistics)
    methods = ["filter", "group", STAT_OPERATIONS[method]]

    if question_variant == "class":
        # Question generation
        question = (
            f"Which of {class1} and {class2} has the higher {method} of {feature}?"
        )

        question += " Break ties alphabetically."
        if feature == "equivalent_diameter":
            question += " Use circles with the same area as each object."

        # Answer generation
        answer = class_statistic_values.idxmax()

        # Return the Q&A record
        return {
            "text": question,
            "answer": answer,
            "columns": ["object_class"] + feature_columns,
            "operations": feature_methods + methods + ["argmax"],
            "parameters": {
                "object_class1": class1,
                "object_class2": class2,
                "feature": feature,
                "aggregation": method,
                "target": "class",
            },
        }

    # Question generation
    question = (
        f"What is the absolute difference between the {method} of {feature} for {class1} "
        f"and {class2} objects?"
    )

    if feature == "equivalent_diameter":
        question += " Use circles with the same area as each object."

    # Answer generation
    answer = abs(class_statistic_values.iloc[0] - class_statistic_values.iloc[1])

    # Return the Q&A record
    return {
        "text": question,
        "answer": answer,
        "columns": ["object_class"] + feature_columns,
        "operations": feature_methods + methods + ["subtract", "absolute_value"],
        "parameters": {
            "object_class1": class1,
            "object_class2": class2,
            "feature": feature,
            "aggregation": method,
            "target": "difference",
        },
    }
