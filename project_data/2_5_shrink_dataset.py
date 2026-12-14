import pandas as pd

df = pd.read_csv("project_data/stitched/object_features.csv")

# Randomly select one row per object class
class_sample = df.groupby("object_class").sample(n=1, random_state=42)

# Randomly select remaining rows without replacement
remaining_rows = df.drop(class_sample.index)
n_remaining = 15 - len(class_sample)
remaining_sample = remaining_rows.sample(n=n_remaining, random_state=42)

# Combine and shuffle the selected rows
sample = pd.concat([class_sample, remaining_sample])
sample = sample.sample(frac=1, random_state=42).reset_index(drop=True)

# Save the new dataset
sample.to_csv("project_data/stitched/object_features_subset.csv", index=False)

# Verify class distribution
print(sample["object_class"].value_counts())