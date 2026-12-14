"""IQR outlier detection

Example question:
How many insulin objects are area outliers under the 1.5 times the IQR rule (linear quartiles)?

Answer calculation:
1. Select the specified population and derive the feature if needed.
2. Calculate Q1, Q3 and IQR using linear interpolation.
3. Identify values strictly outside Q1 - 1.5 IQR and Q3 + 1.5 IQR.
4. Count outliers or return their IDs.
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

    # Question generation
    if selected_class is not None:
        selected_class_text = selected_class + " "
    else:
        selected_class_text = ""

    condition = (
        f"{selected_class_text}objects are {feature} outliers under the 1.5 times the IQR rule "
        f"(linear quartiles)?"
    )

    if answer_format == "list":
        question = f"Which {condition} Return object IDs in ascending order."
    else:
        question = f"How many {condition}"

    if feature == "equivalent_diameter":
        question += " Use circles with the same area as each object."

    # Answer generation
    q1, q3 = selected_objects[feature].quantile([.25, .75], interpolation="linear")
    fence_offset = 1.5 * (q3 - q1)
    outlier_ids = selected_objects.loc[
        ~selected_objects[feature].between(q1 - fence_offset, q3 + fence_offset),
        "object_id",
    ]

    # Obtain the matching object IDs.
    selected_ids = []

    for object_id in outlier_ids:
        selected_ids.append(int(object_id))

    columns_used = []

    if selected_class is not None:
        columns_used.extend(["object_class"])

    columns_used.extend(feature_columns)
    methods = []

    if selected_class is not None:
        methods.extend(["filter"])

    methods.extend([
        "quantile",
        "subtract",
        "multiply",
        "subtract",
        "add",
        "comparison",
    ])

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
            "feature": feature,
        },
    }
