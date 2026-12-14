"""Ranked feature extreme

Example question:
Which insulin object has the second-largest area? Rank tied objects by ascending object ID.
Return its object ID.

Answer calculation:
1. Select the specified population.
2. Rank by the feature or absolute orientation for axis alignment; break ties by object ID.
3. Retrieve the object ID at the requested rank.
"""

RANK_PREFIX = {1: "", 2: "second-", 3: "third-", 4: "fourth-"}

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

    rank = rng.randint(1, min(4, len(selected_objects)))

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
            f"Which {selected_class_text}object has its major axis "
            f"{RANK_PREFIX[rank]}most closely aligned with the {image_axis} image axis?"
        )
    else:
        # Question generation
        if selected_class is not None:
            selected_class_text = selected_class + " "
        else:
            selected_class_text = ""

        question_text = (
            f"Which {selected_class_text}object has the {RANK_PREFIX[rank]}{direction} "
            f"{feature}?"
        )

    # Question generation
    question = question_text + " Rank tied objects by ascending object ID. Return its object ID."

    # Answer generation
    # Rank by absolute orientation when comparing alignment to an image axis.
    sort_feature = feature

    if feature == "orientation":
        selected_objects = selected_objects.assign(alignment=selected_objects.orientation.abs())
        sort_feature = "alignment"

    ranked = selected_objects.sort_values(
        [sort_feature, "object_id"],
        ascending=[direction == "smallest", True],
    )
    answer = int(ranked.iloc[rank - 1].object_id)

    # Analytical metadata
    columns_used = []
    columns_used.extend([feature, "object_id"])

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
            "feature": feature,
            "direction": direction,
            "rank": rank,
            "object_class": selected_class,
        },
    }
