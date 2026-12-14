"""
Filter out mask questions from the benchmark CSV file
and save the remaining questions and answers to a new CSV file.
"""

import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BENCHMARK_CSV_PATH = os.path.join(BASE_DIR, "QA_benchmark_baseline.csv")
OUTPUT_CSV_PATH = os.path.join(BASE_DIR, "QA_benchmark_baseline_no_mask.csv")

df = pd.read_csv(BENCHMARK_CSV_PATH)

df_filtered = df[df["question_main_type"] != "mask"]

df_filtered.to_csv(OUTPUT_CSV_PATH, index=False)

print(f"Original questions: {len(df)}")
print(f"Removed mask questions: {len(df) - len(df_filtered)}")
print(f"Remaining questions: {len(df_filtered)}")