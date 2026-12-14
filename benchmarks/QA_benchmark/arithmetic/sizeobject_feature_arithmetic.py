"""Arithmetic between area-ranked objects

Example question:
What is the smallest angle between the major axes of the largest object by area and the
smallest insulin object by area, in radians? Rank tied objects by ascending object ID.

Answer calculation:
1. Rank each specified population by area, breaking ties by object ID.
2. Retrieve the requested features of the two distinct ranked objects.
3. Calculate the sum, absolute difference, ratio or smallest axial angle (modulo pi).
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
    "orientation",
]


def generate_question(data, rng, labels):
    # Parameter sampling
    operation = rng.choice(["sum", "absolute difference", "quotient", "axial angle"])

    if operation == "axial angle":
        feature = "orientation"
    elif operation == "sum":
        feature = "area"
    else:
        eligible_features = []

        for candidate_feature in FEATURES:
            if candidate_feature != "orientation":
                eligible_features.append(candidate_feature)

        feature = rng.choice(eligible_features)

    # Sample two class scopes and area directions.
    class1 = rng.choice(sorted(data.object_class.unique()) + [None])
    objects1 = data

    if class1 is not None:
        objects1 = data[data.object_class == class1]

    class2 = rng.choice(sorted(data.object_class.unique()) + [None])
    objects2 = data

    if class2 is not None:
        objects2 = data[data.object_class == class2]
    direction1, direction2 = rng.choices(["smallest", "largest"], k=2)

    # Keep symmetric endpoint descriptions in a consistent order.
    if operation != "quotient" and ((class1 or "all"), direction1) > ((class2 or "all"), direction2):
        class1, class2 = class2, class1
        direction1, direction2 = direction2, direction1
        objects1, objects2 = objects2, objects1

    # Rank each population separately; the lowest ID breaks ties.
    object1 = objects1.sort_values(
        ["area", "object_id"],
        ascending=[direction1 == "smallest", True],
    ).iloc[0]
    object2 = objects2.sort_values(
        ["area", "object_id"],
        ascending=[direction2 == "smallest", True],
    ).iloc[0]
    methods = []

    if class1 is not None:
        methods.append("filter")

    methods.append("rank")

    if class2 is not None:
        methods.append("filter")

    methods.append("rank")

    if object1.object_id == object2.object_id:
        return None  # Endpoints must differ.

    # Question generation
    if class1 is not None:
        class1_text = class1 + " "
    else:
        class1_text = ""

    first_feature_text = f"the {feature} of the {direction1} {class1_text}object by area"

    if class2 is not None:
        class2_text = class2 + " "
    else:
        class2_text = ""

    second_feature_text = f"the {feature} of the {direction2} {class2_text}object by area"

    if operation == "quotient":
        question_text = f"What is the ratio of {first_feature_text} to {second_feature_text}?"
    else:
        question_text = f"What is the {operation} of {first_feature_text} and {second_feature_text}?"

    if operation == "axial angle":
        if class1 is not None:
            class1_text = class1 + " "
        else:
            class1_text = ""

        if class2 is not None:
            class2_text = class2 + " "
        else:
            class2_text = ""

        question_text = (
            f"What is the smallest angle between the major axes of the {direction1} "
            f"{class1_text}object by area and the {direction2} {class2_text}object by "
            f"area, in radians?"
        )

    question = question_text

    question += " Rank tied objects by ascending object ID."

    # Answer generation
    if operation == "axial angle":
        # Major axes are undirected: angles repeat every pi radians.
        difference = abs(object1[feature] - object2[feature]) % np.pi
        answer = np.minimum(difference, np.pi - difference)
        arithmetic_ops = ["axial_angle"]
    elif operation == "sum":
        answer = object1[feature] + object2[feature]
        arithmetic_ops = ["add"]
    elif operation == "absolute difference":
        answer = abs(object1[feature] - object2[feature])
        arithmetic_ops = ["subtract", "absolute_value"]
    else:  # op == "quotient"
        if object2[feature] == 0:
            return None  # Zero denominator.

        answer = object1[feature] / object2[feature]
        arithmetic_ops = ["divide"]

    # Analytical metadata
    columns_used = []
    columns_used.extend(["area", "object_id", feature])

    if class1 is not None:
        columns_used.append("object_class")

    if class2 is not None:
        columns_used.append("object_class")

    return {
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods + ["lookup"] + arithmetic_ops,
        "parameters": {
            "object_class1": class1,
            "object_class2": class2,
            "size1": direction1,
            "size2": direction2,
            "feature": feature,
            "operation": operation,
        },
    }
