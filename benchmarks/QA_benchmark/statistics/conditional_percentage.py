"""Conditional percentage

Example question:
Among all objects with circle diameter at least 30, what percentage have minimum intensity
above 135? Use circles with the same area as each object.

Answer calculation:
1. Select the specified population and derive any requested feature.
2. Apply the first threshold to define the denominator.
3. Test the second feature/class condition or smallest axial angle tolerance.
4. Divide the matching count by the denominator count and multiply by 100.
"""

import numpy as np

FEATURES = [
    "area",
    "perimeter",
    "eccentricity",
    "solidity",
    "orientation",
    "intensity_mean",
    "intensity_median",
    "intensity_std",
    "intensity_min",
    "intensity_max",
    "circularity",
    "equivalent_diameter",
]


ROUNDING_INCREMENTS = {
    "area": 100,
    "perimeter": 10,
    "eccentricity": 0.05,
    "solidity": 0.01,
    "orientation": 0.1,
    "intensity_mean": 5,
    "intensity_median": 5,
    "intensity_std": 1,
    "intensity_min": 5,
    "intensity_max": 5,
    "circularity": 0.05,
    "equivalent_diameter": 5,
}


def generate_question(data, rng, labels):
    # Parameter sampling
    question_variant = rng.choice(["features", "class share", "alignment"])
    feature = None

    if question_variant != "alignment":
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

    if question_variant == "class share":
        # Choose one class, or use all objects.
        selected_class = rng.choice(sorted(data.object_class.unique()))

        # Sample a threshold from the feature distribution.
        increment = ROUNDING_INCREMENTS[feature]
        threshold = float(np.quantile(data[feature], rng.uniform(0.1, 0.9)))
        threshold = round(round(threshold / increment) * increment, 2)

        selected = data[data[feature] > threshold]

        # Question generation
        question = (
            f"Among all objects with {feature} above {threshold}, what percentage belong "
            f"to {selected_class}?"
        )

        if feature == "equivalent_diameter":
            question += " Use circles with the same area as each object."

        # Answer generation
        answer = 100 * selected.object_class.eq(selected_class).mean()

        # Return the Q&A record
        return {
            "text": question,
            "answer": answer,
            "columns": ["object_class"] + feature_columns,
            "operations": feature_methods + ["filter", "comparison", "percentage"],
            "parameters": {
                "variant": question_variant,
                "object_class": selected_class,
                "feature": feature,
                "threshold": threshold,
            },
        }

    if question_variant == "alignment":
        # Choose one class, or use all objects.
        selected_class = rng.choice(sorted(data.object_class.unique()) + [None])
        selected_objects = data

        if selected_class is not None:
            selected_objects = data[data.object_class == selected_class]

        # Sample a threshold from the feature distribution.
        increment = ROUNDING_INCREMENTS["eccentricity"]
        threshold = float(np.quantile(selected_objects.eccentricity, rng.uniform(0.1, 0.9)))
        threshold = round(round(threshold / increment) * increment, 2)

        selected = selected_objects[selected_objects.eccentricity > threshold]
        axis = rng.choice(["vertical", "horizontal"])
        angle = rng.choice([10, 15, 20, 30])

        if axis == "vertical":
            reference_angle = 0
        else:
            reference_angle = np.pi / 2

        difference = abs(selected.orientation - reference_angle) % np.pi
        values = np.minimum(difference, np.pi - difference)

        # Question generation
        question = (
            f"Among {(selected_class or 'all')} objects with eccentricity above "
            f"{threshold}, what percentage have a major axis within {angle} degrees of "
            f"the {axis} image axis?"
        )

        # Answer generation
        answer = 100 * (values <= np.deg2rad(angle)).mean()

        # Analytical metadata
        columns_used = []

        if selected_class is not None:
            columns_used.append("object_class")

        columns_used.extend(["eccentricity", "orientation"])
        methods = []

        if selected_class is not None:
            methods.append("filter")

        methods.extend(["filter", "axial_angle", "comparison", "percentage"])

        return {
            "text": question,
            "answer": answer,
            "columns": columns_used,
            "operations": methods,
            "parameters": {
                "variant": question_variant,
                "object_class": selected_class,
                "axis": axis,
                "angle": angle,
                "threshold": threshold,
            },
        }

    # Choose one class, or use all objects.
    selected_class = rng.choice(sorted(data.object_class.unique()) + [None])
    selected_objects = data

    if selected_class is not None:
        selected_objects = data[data.object_class == selected_class]
    feature1 = feature
    eligible_features = []

    for candidate_feature in FEATURES:
        if candidate_feature not in [feature1, "circularity", "equivalent_diameter"]:
            eligible_features.append(candidate_feature)

    feature2 = rng.choice(eligible_features)
    thresholds = []

    for selected_feature in (feature1, feature2):
        # Sample a threshold from the feature distribution.
        increment = ROUNDING_INCREMENTS[selected_feature]
        threshold = float(np.quantile(selected_objects[selected_feature], rng.uniform(0.1, 0.9)))
        threshold = round(round(threshold / increment) * increment, 2)

        thresholds.append(threshold)

    threshold1, threshold2 = thresholds
    selected = selected_objects[selected_objects[feature1] >= threshold1]

    # Question generation
    question = (
        f"Among {(selected_class or 'all')} objects with {feature1} at least "
        f"{threshold1}, what percentage have {feature2} above {threshold2}?"
    )

    if feature1 == "equivalent_diameter":
        question += " Use circles with the same area as each object."

    # Answer generation
    answer = 100 * selected[feature2].gt(threshold2).mean()

    # Analytical metadata
    columns_used = []

    if selected_class is not None:
        columns_used.append("object_class")

    columns_used.extend(feature_columns + [feature2])
    methods = []

    if selected_class is not None:
        methods.append("filter")

    methods.extend(["filter", "comparison", "percentage"])

    return {
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": feature_methods + methods,
        "parameters": {
            "object_class": selected_class,
            "feature1": feature1,
            "feature2": feature2,
            "threshold1": threshold1,
            "threshold2": threshold2,
        },
    }
