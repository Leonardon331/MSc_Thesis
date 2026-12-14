"""Linear regression

Example question:
What is the slope of the linear regression predicting minimum intensity from median intensity
for glucagon objects?

Answer calculation:
1. Select the specified population and predictor/response features.
2. Fit a least-squares line with an intercept.
3. Return the slope, squared correlation (R**2) or predicted response at the stated predictor
   value.
"""

from scipy.stats import linregress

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


ROUNDING_INCREMENTS = {
    "area": 100,
    "perimeter": 10,
    "eccentricity": 0.05,
    "solidity": 0.01,
    "intensity_mean": 5,
    "intensity_median": 5,
    "intensity_std": 1,
    "intensity_min": 5,
    "intensity_max": 5,
}


def generate_question(data, rng, labels):
    # Parameter sampling
    question_variant = rng.choice(["slope", "R-squared", "prediction"])
    feature = rng.choice(FEATURES)

    # Choose one class, or use all objects.
    selected_class = rng.choice(sorted(data.object_class.unique()) + [None])
    selected_objects = data

    if selected_class is not None:
        selected_objects = data[data.object_class == selected_class]

    x_feature = feature
    eligible_features = []

    for candidate_feature in FEATURES:
        if candidate_feature != x_feature:
            eligible_features.append(candidate_feature)

    y_feature = rng.choice(eligible_features)

    if selected_objects[x_feature].nunique() < 2:
        return None  # A regression requires distinct predictor values.

    if question_variant == "R-squared" and selected_objects[y_feature].nunique() < 2:
        return None  # R-squared is undefined for a constant response.

    # Question generation
    if question_variant == "prediction":
        increment = ROUNDING_INCREMENTS[x_feature]
        prediction_value = float(selected_objects[x_feature].median())
        prediction_value = round(round(prediction_value / increment) * increment, 2)
        question = (
            f"For {selected_class or 'all'} objects, what is the predicted {y_feature} "
            f"at {x_feature} = {prediction_value}, using linear regression?"
        )
    else:
        question = (
            f"What is the {question_variant} of the linear regression predicting "
            f"{y_feature} from {x_feature} for {selected_class or 'all'} objects?"
        )

    # Answer generation
    regression = linregress(selected_objects[x_feature], selected_objects[y_feature])

    if question_variant == "prediction":
        answer = regression.intercept + regression.slope * prediction_value
    elif question_variant == "slope":
        answer = regression.slope
    else:
        answer = regression.rvalue ** 2

    # Analytical metadata
    parameters = dict(
        object_class=selected_class,
        x_feature=x_feature,
        y_feature=y_feature,
        target=question_variant,
    )
    methods = []

    if selected_class is not None:
        methods.extend(["filter"])

    methods.extend(["regression"])

    if question_variant == "prediction":
        parameters["prediction_x"] = prediction_value
        methods.append("prediction")

    columns_used = []

    if selected_class is not None:
        columns_used.append("object_class")

    columns_used.extend([x_feature, y_feature])

    return {
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods,
        "parameters": parameters,
    }
