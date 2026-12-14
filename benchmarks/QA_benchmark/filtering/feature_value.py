"""Feature-value filtering

Example question:
How many objects belong to glucagon?

Answer calculation:
1. Select objects satisfying the class equality or numeric inequality.
2. Count the matching objects or return their IDs.
"""

import numpy as np

FEATURES = [
    "object_class",
    "centroid_x",
    "centroid_y",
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
]


ROUNDING_INCREMENTS = {
    "centroid_x": 100,
    "centroid_y": 100,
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
}


def generate_question(data, rng, labels):
    # Parameter sampling
    answer_format = rng.choice(["count", "list"])
    feature = rng.choice(FEATURES)

    if feature == "object_class":
        comparison_value = rng.choice(data[feature].unique().tolist())
        comparison = "=="
    else:
        comparison = rng.choice(["<", ">"])

        # Sample a threshold from the feature distribution.
        increment = ROUNDING_INCREMENTS[feature]
        comparison_value = float(np.quantile(data[feature], rng.uniform(0.1, 0.9)))
        comparison_value = round(round(comparison_value / increment) * increment, 2)

    # Question generation
    if comparison == "==":
        condition = f"belong to {comparison_value}"
    elif comparison == "<":
        condition = f"have {feature} below {comparison_value}"
    else:
        condition = f"have {feature} above {comparison_value}"

    # Describe the selection.
    condition = f"objects {condition}?"

    if answer_format == "list":
        question = f"Which {condition} Return object IDs in ascending order."
    else:
        question = f"How many {condition}"

    # Answer generation
    if comparison == "==":
        matching_ids = data.loc[data[feature] == comparison_value, "object_id"]
    elif comparison == "<":
        matching_ids = data.loc[data[feature] < comparison_value, "object_id"]
    else:
        matching_ids = data.loc[data[feature] > comparison_value, "object_id"]

    # Obtain the matching object IDs.
    selected_ids = matching_ids.astype(int).tolist()
    columns_used = [feature]
    methods = ["filter"]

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
        "operations": methods,
        "parameters": {
            "result": answer_format,
            "feature": feature,
            "comparison": comparison,
            "value": comparison_value,
        },
    }
