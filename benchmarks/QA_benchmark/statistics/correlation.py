"""Feature correlation

Example question:
Which of area, eccentricity, intensity_max, intensity_mean, intensity_min, intensity_std,
perimeter, solidity has the strongest absolute Pearson correlation with intensity_median for
all objects? Break ties alphabetically.

Answer calculation:
1. Select the specified population and derive any requested feature.
2. Calculate the requested Pearson or Spearman correlation between features.
3. For strongest-feature questions, compare absolute defined correlations, breaking ties
   alphabetically.
"""

import numpy as np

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
    question_variant = rng.choice(["coefficient", "strongest_feature"])
    method = rng.choice(["pearson", "spearman"])

    if question_variant == "strongest_feature":
        eligible_features = []

        for candidate_feature in FEATURES:
            if candidate_feature not in ["circularity", "equivalent_diameter"]:
                eligible_features.append(candidate_feature)

        feature = rng.choice(eligible_features)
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

    # Choose one class, or use all objects.
    selected_class = rng.choice(sorted(data.object_class.unique()) + [None])
    selected_objects = data

    if selected_class is not None:
        selected_objects = data[data.object_class == selected_class]

    if question_variant == "strongest_feature":
        eligible_features = []

        for candidate_feature in FEATURES:
            if candidate_feature not in [feature, "circularity", "equivalent_diameter"]:
                eligible_features.append(candidate_feature)

        candidates = sorted(eligible_features)
        # Question generation
        question = (
            f"Which of {', '.join(candidates)} has the strongest absolute {method} correlation with {feature} for "
            f"{(selected_class or 'all')} objects?"
        )

        question += " Break ties alphabetically."

        # Answer generation
        correlations = selected_objects[candidates].corrwith(
            selected_objects[feature],
            method=method,
        ).dropna()

        if correlations.empty:
            return None  # No defined correlation.

        answer = correlations.abs().idxmax()

        # Analytical metadata
        columns_used = []

        if selected_class is not None:
            columns_used.append("object_class")

        columns_used.extend(feature_columns)
        columns_used.extend(candidates)
        methods = []

        if selected_class is not None:
            methods.append("filter")

        methods.extend([method, "absolute_value", "argmax"])

        return {
            "text": question,
            "answer": answer,
            "columns": columns_used,
            "operations": methods,
            "semantic_kind": "feature_name",
            "parameters": {
                "object_class": selected_class,
                "feature": feature,
                "candidates": candidates,
                "method": method,
                "target": "strongest_feature",
            },
        }

    eligible_features = []

    for candidate_feature in FEATURES:
        if candidate_feature not in [feature, "circularity", "equivalent_diameter"]:
            eligible_features.append(candidate_feature)

    other_feature = rng.choice(eligible_features)
    feature1, feature2 = sorted([feature, other_feature])

    # Question generation
    question = (
        f"What is the {method} correlation between {feature1} and {feature2} of "
        f"{(selected_class or 'all')} objects?"
    )

    if feature == "equivalent_diameter":
        question += " Use circles with the same area as each object."

    # Answer generation
    answer = selected_objects[feature1].corr(selected_objects[feature2], method=method)

    # Analytical metadata
    columns_used = []

    if selected_class is not None:
        columns_used.append("object_class")

    columns_used.extend(feature_columns + [other_feature])
    methods = []

    if selected_class is not None:
        methods.append("filter")

    methods.append(method)

    return {
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": feature_methods + methods,
        "parameters": {
            "object_class": selected_class,
            "feature1": feature1,
            "feature2": feature2,
            "method": method,
        },
    }
