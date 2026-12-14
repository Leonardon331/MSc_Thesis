"""Relative difference between class means

Example question:
What is the percentage change in mean circle diameter from glucagon objects (reference) to
nucleic_acids objects? Include the sign. Use circles with the same area as each object.

Answer calculation:
1. Calculate the feature for each object if it is derived.
2. Calculate the mean for each class.
3. Subtract the reference mean, divide by that nonzero reference mean and multiply by 100.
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
    object_classes = sorted(data.object_class.unique())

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

    class1, class2 = rng.sample(object_classes, 2)

    # Question generation
    question = (
        f"What is the percentage change in mean {feature} from {class2} objects "
        f"(reference) to {class1} objects? Include the sign."
    )

    if feature == "equivalent_diameter":
        question += " Use circles with the same area as each object."

    # Answer generation
    class_mean, reference_mean = data.groupby("object_class")[feature].mean().loc[[class1, class2]]

    if reference_mean == 0:
        return None  # Zero reference mean.

    answer = 100*(class_mean-reference_mean)/reference_mean

    # Return the Q&A record
    return {
        "text": question,
        "answer": answer,
        "columns": ["object_class"] + feature_columns,
        "operations": feature_methods + [
            "group",
            "mean",
            "lookup",
            "subtract",
            "percentage",
        ],
        "parameters": {
            "object_class1": class1,
            "reference_class": class2,
            "feature": feature,
        },
    }
