"""Descriptive aggregation and composition

Example question:
How many objects are there?

Answer calculation:
1. Select the specified population or group objects by class.
2. Calculate the requested count, class count, area/count share or feature statistic.
3. For class extremes, compare the aggregates and identify the winning class.
4. Use sample variance/SD and linear quartiles; CV is sample SD divided by positive mean.
"""

import pandas as pd

STAT_OPERATIONS = {
    "total": "sum",
    "average": "mean",
    "median": "median",
    "lower quartile": "quantile",
    "upper quartile": "quantile",
    "sample variance": "variance",
    "sample standard deviation": "standard_deviation",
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
]


def generate_question(data, rng, labels):
    # Parameter sampling
    question_variant = rng.choice(["count", "distinct", "composition", "class_extreme", "numeric"])
    method = None
    feature = None

    if question_variant == "composition":
        method = rng.choice(["count share", "area share"])
    elif question_variant == "class_extreme":
        method = rng.choice(["total", "average", "median"])
    elif question_variant == "numeric":
        method = rng.choice([
            "total",
            "average",
            "median",
            "lower quartile",
            "upper quartile",
            "sample variance",
            "sample standard deviation",
            "coefficient of variation",
        ])

    if question_variant in ["numeric", "class_extreme"]:
        if method in ["total", "coefficient of variation"]:
            feature = "area"
        else:
            feature = rng.choice(FEATURES)

    if question_variant == "composition":
        # Choose one class, or use all objects.
        selected_class = rng.choice(sorted(data.object_class.unique()))
        selected_objects = data[data.object_class == selected_class]

        if method == "count share":
            # Question generation
            composition_question = f"What percentage of all objects belong to {selected_class}?"

            # Answer generation
            answer = 100 * len(selected_objects) / len(data)
            composition_columns = ["object_class"]
            composition_methods = ["filter", "count", "count", "percentage"]
        else:
            # Question generation
            composition_question = (
                f"What percentage of total segmented object area belongs to "
                f"{selected_class} objects?"
            )

            # Answer generation
            answer = 100 * selected_objects.area.sum() / data.area.sum()
            composition_columns = ["object_class", "area"]
            composition_methods = ["filter", "sum", "sum", "percentage"]

        # Return the Q&A record
        return {
            "text": composition_question,
            "answer": answer,
            "columns": composition_columns,
            "operations": composition_methods,
            "parameters": {
                "kind": question_variant,
                "method": method,
                "object_class": selected_class,
            },
        }

    if question_variant == "class_extreme":
        direction = rng.choice(["highest", "lowest"])
        # Question generation
        question = (
            f"Which object class has the {direction} {method} {feature}?"
        )

        question += " Break ties alphabetically."

        # Answer generation
        class_statistics = {}

        for category, class_values in data.groupby("object_class", sort=True)[feature]:
            values = pd.Series(class_values, dtype=float)

            if method == "total":
                class_statistic = values.sum()
            elif method == "average":
                class_statistic = values.mean()
            else:  # method == 'median'
                class_statistic = values.median()

            class_statistics[category] = class_statistic

        class_statistic_values = pd.Series(class_statistics)

        if direction == "highest":
            answer = class_statistic_values.idxmax()
        else:
            answer = class_statistic_values.idxmin()

        # Analytical metadata
        methods = []

        if direction == "highest":
            direction_operation = "argmax"
        else:
            direction_operation = "argmin"

        methods.extend(["group", STAT_OPERATIONS[method], direction_operation])

        return {
            "text": question,
            "answer": answer,
            "columns": ["object_class", feature],
            "operations": methods,
            "parameters": {
                "kind": "class_extreme",
                "feature": feature,
                "method": method,
                "direction": direction,
            },
        }

    if question_variant == "distinct":
        # Question generation
        question = "How many distinct object classes are present?"

        # Answer generation
        answer = data.object_class.nunique()

        # Return the Q&A record
        return {
            "text": question,
            "answer": answer,
            "columns": ["object_class"],
            "operations": ["count_distinct"],
            "parameters": {"kind": question_variant},
        }

    selected_class = rng.choice(sorted(data.object_class.unique()) + [None])
    selected_objects = data

    if selected_class is not None:
        selected_objects = data[data.object_class == selected_class]

    if question_variant == "count":
        # Question generation
        if selected_class is not None:
            selected_class_text = selected_class + " "
        else:
            selected_class_text = ""

        question = f"How many {selected_class_text}objects are there?"

        # Answer generation
        answer = len(selected_objects)

        # Analytical metadata
        columns_used = []

        if selected_class is not None:
            columns_used.append("object_class")

        methods = []

        if selected_class is not None:
            methods.append("filter")

        methods.append("count")

        return {
            "text": question,
            "answer": answer,
            "columns": columns_used,
            "operations": methods,
            "parameters": {"kind": question_variant, "object_class": selected_class},
        }

    # Question generation
    question = (
        f"What is the {method} of {feature} of {(selected_class or 'all')} "
        f"objects?"
    )

    if method in ["lower quartile", "upper quartile"]:
        question += " Use linear interpolation."

    # Answer generation
    values = pd.Series(selected_objects[feature], dtype=float)

    if method == "total":
        answer = values.sum()
    elif method == "average":
        answer = values.mean()
    elif method == "median":
        answer = values.median()
    elif method == "lower quartile":
        answer = values.quantile(0.25, interpolation="linear")
    elif method == "upper quartile":
        answer = values.quantile(0.75, interpolation="linear")
    elif method == "sample variance":
        answer = values.var(ddof=1)
    elif method == "sample standard deviation":
        answer = values.std(ddof=1)
    else:  # method == 'coefficient of variation'
        mean = values.mean()

        answer = values.std(ddof=1) / mean

    # Analytical metadata
    columns_used = []

    if selected_class is not None:
        columns_used.append("object_class")

    columns_used.append(feature)
    methods = []

    if selected_class is not None:
        methods.append("filter")

    methods.append(STAT_OPERATIONS[method])

    return {
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods,
        "parameters": {
            "kind": question_variant,
            "method": method,
            "feature": feature,
            "object_class": selected_class,
        },
    }
