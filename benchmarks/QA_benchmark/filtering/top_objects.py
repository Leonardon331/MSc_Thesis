"""Top-ranked objects

Example question:
Which 5 objects have the largest eccentricity values? Return object IDs from largest
to smallest. Rank tied objects by ascending object ID.

Answer calculation:
1. Select the specified population.
2. Rank by the feature or absolute orientation for axis alignment; break ties by ID.
3. Retrieve the IDs of the requested number of highest- or lowest-ranked objects.
"""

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
]


def generate_question(data, rng, labels):
    # Parameter sampling
    direction = rng.choice(["smallest", "largest"])
    feature = rng.choice(FEATURES)

    # Choose one class, or use all objects.
    selected_class = rng.choice(sorted(data.object_class.unique()) + [None])
    selected_objects = data

    if selected_class is not None:
        selected_objects = data[data.object_class == selected_class]

    number_of_objects = rng.randint(2, min(5, len(selected_objects)))

    if feature == "orientation":
        if direction == "smallest":
            image_axis = "vertical"
        else:
            image_axis = "horizontal"

        # Question generation
        if selected_class is not None:
            selected_class_text = selected_class + " "
        else:
            selected_class_text = ""

        question_text = (
            f"Which {number_of_objects} {selected_class_text}objects have major axes most closely aligned "
            f"with the {image_axis} image axis?"
        )
    else:
        # Question generation
        if selected_class is not None:
            selected_class_text = selected_class + " "
        else:
            selected_class_text = ""

        question_text = (
            f"Which {number_of_objects} {selected_class_text}objects have the {direction} "
            f"{feature} values?"
        )

    # Question generation
    if feature == "orientation":
        question = question_text + " Return object IDs from most to least aligned."
    elif direction == "smallest":
        question = question_text + " Return object IDs from smallest to largest."
    else:
        question = question_text + " Return object IDs from largest to smallest."

    question += " Rank tied objects by ascending object ID."

    # Answer generation
    # Rank by feature, using absolute orientation for axis alignment.
    sort_feature = feature

    if feature == "orientation":
        selected_objects = selected_objects.assign(alignment=selected_objects.orientation.abs())
        sort_feature = "alignment"

    top_ranked_objects = selected_objects.sort_values(
        [sort_feature, "object_id"],
        ascending=[direction == "smallest", True],
    ).head(
        number_of_objects,
    )

    answer = top_ranked_objects.object_id.tolist()

    # Analytical metadata
    columns_used = []
    columns_used.extend(["object_id", feature])

    if selected_class is not None:
        columns_used.append("object_class")

    methods = []

    if selected_class is not None:
        methods.append("filter")

    if feature == "orientation":
        methods.append("axial_angle")

    methods.append("rank")

    return {
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods,
        "parameters": {
            "object_class": selected_class,
            "feature": feature,
            "k": number_of_objects,
            "direction": direction,
        },
    }
