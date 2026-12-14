"""Object feature lookup

Example question:
What is the centroid x-coordinate of object 564?

Answer calculation:
1. Find the object or objects by ID.
2. Retrieve features or classes in the listed object order, retaining repeats.
"""

FEATURES = [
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
    "object_class",
]


def generate_question(data, rng, labels):
    # Parameter sampling
    question_variant = rng.choice(["numeric", "categorical", "numeric_list", "categorical_list"])

    if question_variant in ["categorical", "categorical_list"]:
        feature = "object_class"
    else:
        eligible_features = []

        for candidate_feature in FEATURES:
            if candidate_feature != "object_class":
                eligible_features.append(candidate_feature)

        feature = rng.choice(eligible_features)

    if question_variant in {"numeric_list", "categorical_list"}:
        number_of_objects = rng.randint(2, min(5, len(data)))
        row_indices = rng.sample(range(len(data)), number_of_objects)
        objects = data.iloc[row_indices].sort_values("object_id")
        object_ids = objects.object_id.astype(int).tolist()

        # Question generation
        question = (
            f"What are the {feature} values of objects {', '.join(map(str, object_ids))}? "
            "Return values in the same order as the object IDs."
        )

        if feature == "object_class":
            question = (
                f"Which classes do objects {', '.join(map(str, object_ids))} belong to? "
                "Return classes in the same order as the object IDs, retaining repeats."
            )

        # Answer generation
        answer = objects[feature].tolist()

        # Return the Q&A record
        return {
            "text": question,
            "answer": answer,
            "columns": ["object_id", feature],
            "operations": ["select", "lookup"],
            "parameters": {"object_ids": object_ids, "feature": feature},
        }

    selected_object = data.iloc[rng.randrange(len(data))]

    # Question generation
    question = f"What is the {feature} of object {selected_object.object_id}?"

    if feature == "object_class":
        question = (
            f"Which class does object {selected_object.object_id} belong to?"
        )

    # Answer generation
    answer = selected_object[feature]

    # Return the Q&A record
    return {
        "text": question,
        "answer": answer,
        "columns": ["object_id", feature],
        "operations": ["select", "lookup"],
        "parameters": {"object_id": int(selected_object.object_id), "feature": feature},
    }
