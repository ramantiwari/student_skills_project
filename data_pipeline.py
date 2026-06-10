"""
============================================================
Amity University Online — MCA Major Project
File        : data_pipeline.py
Author      : Bharti Insan
Topic       : AI-Driven Student Skill Gap Analysis System
Description : Generates realistic student performance telemetry,
              applies IQR-based outlier cleaning, engineers
              behavioral features, and exports a cleaned CSV
              ready for the Streamlit dashboard.
============================================================
"""

import os
import pandas as pd
import numpy as np


# ── Constants ────────────────────────────────────────────────────────────────

CONCEPTS = [
    "Python_Programming",
    "Statistics",
    "Machine_Learning",
    "Database_Management",
    "Data_Visualization",
]

STUDENT_NAMES = [
    "Aarav Sharma",      "Ananya Singh",    "Rohan Verma",
    "Diya Iyer",         "Kabir Malhotra",  "Meera Nair",
    "Aditya Joshi",      "Sneha Reddy",     "Vivek Mishra",
    "Pooja Trivedi",     "Devanshu Gupta",  "Kriti Saxena",
    "Arjun Kapoor",      "Isha Choudhury",  "Swapnita Paras",
    "Rahul Bhatia",      "Priya Menon",     "Nikhil Tiwari",
    "Simran Kaur",       "Yash Patel",
]

TARGET_ROLES   = ["Data_Analyst", "ML_Engineer"]
RANDOM_SEED    = 42


# ── Data Generation ───────────────────────────────────────────────────────────

def _generate_raw_telemetry(student_names: list, concepts: list) -> pd.DataFrame:
    """Simulate per-attempt response logs for every student × concept pair."""
    np.random.seed(RANDOM_SEED)
    records = []

    for idx, name in enumerate(student_names):
        roll_no = f"A992972400{10 + idx:04d}"

        for concept in concepts:
            n_attempts = np.random.randint(2, 5)

            for attempt in range(1, n_attempts + 1):
                # Accuracy improves slightly with each attempt
                base_acc = 0.50 + (attempt * 0.07) + np.random.uniform(-0.05, 0.05)
                correct  = 1 if np.random.random() < min(base_acc, 0.95) else 0

                # Incorrect answers take longer (frustration / re-reading)
                if correct == 0:
                    latency = np.random.exponential(scale=20.0)
                else:
                    latency = np.random.normal(loc=13.0, scale=3.5)

                # Rare extreme outliers (AFK, distraction)
                if np.random.random() > 0.97:
                    latency = np.random.uniform(200, 500)

                records.append({
                    "Student_Name"    : name,
                    "Roll_Number"     : roll_no,
                    "Concept_Tag"     : concept,
                    "Attempt_Number"  : attempt,
                    "Item_Correct"    : correct,
                    "Response_Latency": max(round(latency, 2), 1.0),
                })

    return pd.DataFrame(records)


# ── Outlier Cleaning ──────────────────────────────────────────────────────────

def _apply_iqr_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """Cap Response_Latency outliers using the IQR method."""
    q1  = df["Response_Latency"].quantile(0.25)
    q3  = df["Response_Latency"].quantile(0.75)
    iqr = q3 - q1
    cap = q3 + 1.5 * iqr
    df["Cleaned_Latency"] = df["Response_Latency"].clip(upper=cap)
    print(f"  IQR Cap Applied — upper limit: {cap:.2f} sec  "
          f"({(df['Response_Latency'] > cap).sum()} outliers clamped)")
    return df


# ── Feature Engineering ───────────────────────────────────────────────────────

def _build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate raw logs into one row per (student, concept)."""
    feat = (
        df.groupby(["Student_Name", "Roll_Number", "Concept_Tag"])
        .agg(
            Concept_Accuracy     = ("Item_Correct",    "mean"),
            Mean_Latency         = ("Cleaned_Latency", "mean"),
            Latency_Variance     = ("Cleaned_Latency", "var"),
            Total_Attempts       = ("Attempt_Number",  "max"),
            Correct_on_First_Try = ("Item_Correct",    "first"),
        )
        .reset_index()
    )

    # Fill NaN variance (single-attempt students)
    feat["Latency_Variance"] = feat["Latency_Variance"].fillna(0.0)

    # Path violations — advanced topics attempted with weak foundations
    advanced = ["Machine_Learning", "Data_Visualization"]
    feat["Path_Violations"] = np.where(
        feat["Concept_Tag"].isin(advanced) & (feat["Concept_Accuracy"] < 0.55),
        np.random.poisson(lam=1.2, size=len(feat)),
        0,
    )

    # Assign a target role deterministically per student
    np.random.seed(RANDOM_SEED)
    role_map = {
        name: np.random.choice(TARGET_ROLES)
        for name in feat["Student_Name"].unique()
    }
    feat["Target_Role"] = feat["Student_Name"].map(role_map)

    return feat


# ── Main Pipeline ─────────────────────────────────────────────────────────────

def run_data_pipeline() -> pd.DataFrame:
    print("=" * 65)
    print("  STUDENT SKILL GAP ANALYSIS — DATA PIPELINE")
    print("=" * 65)

    print("\n[1/4] Generating raw telemetry logs …")
    df_raw = _generate_raw_telemetry(STUDENT_NAMES, CONCEPTS)
    print(f"      Raw rows generated : {len(df_raw):,}")

    print("\n[2/4] Applying IQR outlier cleaning …")
    df_clean = _apply_iqr_cleaning(df_raw)

    print("\n[3/4] Engineering feature matrix …")
    df_features = _build_feature_matrix(df_clean)
    print(f"      Feature rows        : {len(df_features):,}")
    print(f"      Students            : {df_features['Student_Name'].nunique()}")
    print(f"      Concepts            : {df_features['Concept_Tag'].nunique()}")

    print("\n[4/4] Exporting cleaned dataset …")
    os.makedirs("data", exist_ok=True)
    out_path = "data/cleaned_skill_data.csv"
    df_features.to_csv(out_path, index=False)
    print(f"      Saved → {out_path}")

    print("\n" + "=" * 65)
    print("  Pipeline complete ✓")
    print("=" * 65)
    return df_features


if __name__ == "__main__":
    run_data_pipeline()
