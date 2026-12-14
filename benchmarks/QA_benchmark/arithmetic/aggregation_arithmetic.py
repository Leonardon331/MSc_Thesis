"""Ratio of class aggregates

Example question:
What is the ratio of the total area of exocrine_granules objects to that of insulin objects?

Answer calculation:
1. Select the two classes.
2. Count objects or calculate the requested total, mean or median feature value for each.
3. Divide the first aggregate by the second (nonzero) aggregate.
"""

STAT_OPERATIONS = {
    "total": "sum",
    "average": "mean",
    "median": "median",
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
]


def generate_question(data, rng, labels):
    object_classes = sorted(data.object_class.unique())

    # Parameter sampling
    method = rng.choice(["total", "average", "median", "count"])
    feature = None

    if method not in ["count", "relative representation"]:
        if method in ["total", "coefficient of variation"]:
            feature = "area"
        else:
            feature = rng.choice(FEATURES)

    if method == "count":
        class1, class2 = rng.sample(object_classes, 2)
        counts = data.object_class.value_counts()

        # Question generation
        question = (
            f"What is the ratio of the number of {class1} objects to the number of "
            f"{class2} objects?"
        )

        # Answer generation
        answer = counts[class1] / counts[class2]

        # Return the Q&A record
        return {
            "text": question,
            "answer": answer,
            "columns": ["object_class"],
            "operations": ["group", "count", "lookup", "divide"],
            "parameters": {
                "object_class1": class1,
                "object_class2": class2,
                "aggregation1": method,
                "aggregation2": method,
                "operation": "quotient",
            },
        }

    class1, class2 = rng.sample(object_classes, 2)

    # Question generation
    question = (
        f"What is the ratio of the {method} {feature} of {class1} objects to that of "
        f"{class2} objects?"
    )

    # Answer generation
    grouped_values = data.groupby("object_class")[feature]

    if method == "total":
        class_aggregates = grouped_values.sum()
    elif method == "average":
        class_aggregates = grouped_values.mean()
    else:  # method == "median"
        class_aggregates = grouped_values.median()

    aggregate1 = class_aggregates.loc[class1]
    aggregate2 = class_aggregates.loc[class2]

    if aggregate2 == 0:
        return None  # Zero denominator.

    answer = aggregate1 / aggregate2

    # Return the Q&A record
    return {
        "text": question,
        "answer": answer,
        "columns": ["object_class", feature],
        "operations": ["group", STAT_OPERATIONS[method], "lookup", "divide"],
        "parameters": {
            "object_class1": class1,
            "object_class2": class2,
            "feature1": feature,
            "feature2": feature,
            "aggregation1": method,
            "aggregation2": method,
            "operation": "quotient",
        },
    }
