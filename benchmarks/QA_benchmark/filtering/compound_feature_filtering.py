"""Compound feature filtering

Example question:
How many glucagon objects have median intensity above 125 and solidity at most 0.97?

Answer calculation:
1. Select the specified population and calculate any requested derived feature.
2. Apply both feature thresholds using the stated AND or OR condition.
3. Count the matching objects or return their IDs.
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
    logic = rng.choice(["and", "or"])
    answer_format = rng.choice(["count", "list"])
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

    feature1 = feature
    eligible_features = []

    for candidate_feature in FEATURES:
        if candidate_feature not in [feature1, "circularity", "equivalent_diameter"]:
            eligible_features.append(candidate_feature)

    feature2 = rng.choice(eligible_features)

    # Sample a threshold from the feature distribution.
    increment = ROUNDING_INCREMENTS[feature1]
    threshold1 = float(np.quantile(selected_objects[feature1], rng.uniform(0.1, 0.9)))
    threshold1 = round(round(threshold1 / increment) * increment, 2)

    # Sample a threshold from the feature distribution.
    increment = ROUNDING_INCREMENTS[feature2]
    threshold2 = float(np.quantile(selected_objects[feature2], rng.uniform(0.1, 0.9)))
    threshold2 = round(round(threshold2 / increment) * increment, 2)

    # Question generation
    if selected_class is not None:
        selected_class_text = selected_class + " "
    else:
        selected_class_text = ""

    condition = (
        f"{selected_class_text}objects have {feature1} above {threshold1} {logic} "
        f"{feature2} at most {threshold2}?"
    )

    if answer_format == "list":
        question = f"Which {condition} Return object IDs in ascending order."
    else:
        question = f"How many {condition}"

    if feature1 == "equivalent_diameter":
        question += " Use circles with the same area as each object."

    # Answer generation
    first_condition = selected_objects[feature1] > threshold1
    second_condition = selected_objects[feature2] <= threshold2

    if logic == "and":
        matching_mask = first_condition & second_condition
    else:
        matching_mask = first_condition | second_condition

    selected_ids = selected_objects.loc[matching_mask, "object_id"]

    # Obtain the matching object IDs.
    selected_ids = selected_ids.astype(int).tolist()
    columns_used = []

    if selected_class is not None:
        columns_used.extend(["object_class"])

    columns_used.extend(feature_columns + [feature2])
    methods = []

    if selected_class is not None:
        methods.extend(["filter"])

    methods.extend(["comparison", "comparison", logic])

    # Final answer and analytical metadata
    if answer_format == "list":
        answer = sorted(selected_ids)
        columns_used.append("object_id")
        methods.append("lookup")
    else:
        answer = len(selected_ids)
        methods.append("count")

    # Return the Q&A record
    return {
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": feature_methods + methods,
        "parameters": {
            "result": answer_format,
            "object_class": selected_class,
            "feature1": feature1,
            "feature2": feature2,
            "threshold1": threshold1,
            "threshold2": threshold2,
            "logic": logic,
        },
    }
