"""Derived morphology features

Example question:
What is the average circle diameter of all objects? Use circles with the same area as each
object.

Answer calculation:
1. Calculate circularity (4 * pi * area / perimeter**2) or circle diameter (2 * sqrt(area / pi)).
2. Select the requested objects, class or highest-intensity objects.
3. Return values in object order, summaries, ascending IDs or the highest-mean class.
"""

import numpy as np
import pandas as pd

STAT_OPERATIONS = {
    "average": "mean",
    "median": "median",
}

FEATURES = ["circularity", "equivalent_diameter"]


ROUNDING_INCREMENTS = {
    "circularity": 0.05,
    "equivalent_diameter": 5,
}


def generate_question(data, rng, labels):
    # Parameter sampling
    question_variant = rng.choice([
        "scalar",
        "list",
        "average",
        "median",
        "filter",
        "class comparison",
        "ranked mean",
    ])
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

    if question_variant == "class comparison":
        # Question generation
        question = (
            f"Which object class has the highest average {feature}?"
        )

        question += " Break ties alphabetically."
        if feature == "equivalent_diameter":
            question += " Use circles with the same area as each object."

        # Answer generation
        values = data.groupby("object_class", sort=True)[feature].mean()

        answer = values.idxmax()

        # Return the Q&A record
        return {
            "text": question,
            "answer": answer,
            "columns": ["object_class"] + feature_columns,
            "operations": feature_methods + ["group", "mean", "argmax"],
            "parameters": {"feature": feature, "result": question_variant},
        }

    if question_variant in {"average", "median", "filter", "ranked mean"}:
        selected_class = rng.choice(sorted(data.object_class.unique()) + [None])
        selected_objects = data

        if selected_class is not None:
            selected_objects = data[data.object_class == selected_class]

        columns_used = []

        if selected_class is not None:
            columns_used.extend(["object_class"])

        columns_used.extend(feature_columns)

        if selected_class is not None:
            methods = ["filter"]
        else:
            methods = []

        if question_variant == "filter":
            # Sample a threshold from the feature distribution.
            increment = ROUNDING_INCREMENTS[feature]
            threshold = float(np.quantile(selected_objects[feature], rng.uniform(0.1, 0.9)))
            threshold = round(round(threshold / increment) * increment, 2)

            # Question generation
            if selected_class is not None:
                selected_class_text = selected_class + " "
            else:
                selected_class_text = ""

            question = (
                f"Which {selected_class_text}objects have {feature} below {threshold}?"
                + " Return object IDs in ascending order."
            )

            if feature == "equivalent_diameter":
                question += " Use circles with the same area as each object."

            # Answer generation
            selected_ids = selected_objects.loc[selected_objects[feature] < threshold, "object_id"]

            # Obtain the matching object IDs.
            selected_ids = selected_ids.astype(int).tolist()

            methods = methods + ["comparison"]

            answer = sorted(selected_ids)
            columns_used.append("object_id")
            methods.append("lookup")

            # Return the Q&A record
            return {
                "text": question,
                "answer": answer,
                "columns": columns_used,
                "operations": feature_methods + methods,
                "parameters": {
                    "result": "list",
                    "feature": feature,
                    "object_class": selected_class,
                    "threshold": threshold,
                },
            }

        if question_variant == "ranked mean":
            # Question generation
            if selected_class is not None:
                selected_class_text = selected_class + " "
            else:
                selected_class_text = ""

            question = (
                f"What is the average {feature} of the five {selected_class_text}objects "
                f"with highest mean intensity?"
            )

            question += " Rank tied objects by ascending object ID."
            if feature == "equivalent_diameter":
                question += " Use circles with the same area as each object."

            # Answer generation
            top_objects = selected_objects.sort_values(
                ["intensity_mean", "object_id"],
                ascending=[False, True],
            ).head(
                5,
            )

            answer = top_objects[feature].mean()

            # Return the Q&A record
            return {
                "text": question,
                "answer": answer,
                "columns": columns_used + ["intensity_mean", "object_id"],
                "operations": feature_methods + methods + ["rank", "mean"],
                "parameters": {
                    "feature": feature,
                    "object_class": selected_class,
                    "result": question_variant,
                },
            }

        # Question generation
        question = (
            f"What is the {question_variant} {feature} of {(selected_class or 'all')} "
            f"objects?"
        )

        if feature == "equivalent_diameter":
            question += " Use circles with the same area as each object."
        values = pd.Series(selected_objects[feature], dtype=float)

        if question_variant == "average":
            # Answer generation
            answer = values.mean()
        else:  # question_variant == 'median'

            # Answer generation
            answer = values.median()

        # Return the Q&A record
        return {
            "text": question,
            "answer": answer,
            "columns": columns_used,
            "operations": feature_methods + methods + [STAT_OPERATIONS[question_variant]],
            "parameters": {
                "feature": feature,
                "object_class": selected_class,
                "result": question_variant,
            },
        }

    if question_variant == "scalar":
        number_of_objects = 1
    else:
        number_of_objects = rng.randint(2, min(5, len(data)))

    row_indices = rng.sample(range(len(data)), number_of_objects)
    objects = data.iloc[row_indices].sort_values("object_id")
    object_ids = objects.object_id.astype(int).tolist()
    values = objects[feature]

    if question_variant == "scalar":
        # Question generation
        question_text = f"What is the {feature} of object {object_ids[0]}?"

        # Answer generation
        answer = float(values.iloc[0])
        parameters = {"object_id": int(object_ids[0]), "feature": feature}
    else:
        # Question generation
        question_text = (
            f"What are the {feature} values of objects {', '.join(map(str, object_ids))}? "
            "Return values in the same order as the object IDs."
        )

        # Answer generation
        answer = values.tolist()
        parameters = {"object_ids": objects.object_id.astype(int).tolist(), "feature": feature}

    if feature == "equivalent_diameter":
        question_text += " Use circles with the same area as each object."

    # Return the Q&A record

    return {
        "text": question_text,
        "answer": answer,
        "columns": ["object_id"] + feature_columns,
        "operations": feature_methods + ["select"],
        "parameters": parameters,
    }
