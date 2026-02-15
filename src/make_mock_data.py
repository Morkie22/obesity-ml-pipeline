import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

AGES = [0, 0.5, 1, 2, 5, 8, 12, 16, 18, 22]

def generate_mock_cohort(n_patients=2500):
    rows = []

    for pid in range(n_patients):
        sex = np.random.choice(["Male", "Female"])
        family_history = np.random.choice([0, 1], p=[0.65, 0.35])
        maternal_bmi = np.clip(np.random.normal(28, 6), 18, 50)
        food_insecurity_base = np.random.choice([0, 1], p=[0.75, 0.25])

        latent_risk = (
            np.random.normal(0, 0.6)
            + 0.7 * family_history
            + 0.03 * (maternal_bmi - 28)
        )

        prev_bmi, prev_age = None, None

        for age in AGES:
            sleep_hours = np.clip(12 - age * 0.22 + np.random.normal(0, 0.6), 6, 12)
            activity_min = np.clip(90 - age * 2 + np.random.normal(0, 12), 10, 120)
            screen_time = np.clip(1 + age * 0.15 + np.random.normal(0, 0.5), 0, 10)
            diet_quality = np.clip(7 - screen_time * 0.4 + np.random.normal(0, 1), 0, 10)
            food_insecurity = np.clip(
                food_insecurity_base + np.random.choice([0, 1], p=[0.85, 0.15]), 0, 1
            )

            bmi = (
                14
                + 0.65 * age
                + latent_risk
                - 0.06 * (activity_min - 45)
                - 0.12 * (sleep_hours - 8)
                - 0.1 * (diet_quality - 5)
                + 0.35 * food_insecurity
                + np.random.normal(0, 1)
            )
            bmi = np.clip(bmi, 12, 55)

            bmi_percentile = np.clip(50 + (bmi - 18) * 4.2, 1, 99)

            if prev_bmi is None:
                bmi_slope = 0
            else:
                bmi_slope = (bmi - prev_bmi) / max(age - prev_age, 0.5)

            obesity_now = int((age < 20 and bmi_percentile >= 95) or (age >= 20 and bmi >= 30))

            rows.append({
                "patient_id": f"P{pid:05d}",
                "sex": sex,
                "maternal_bmi": maternal_bmi,
                "family_history_obesity": family_history,
                "age_years": age,
                "sleep_hours": sleep_hours,
                "activity_min_day": activity_min,
                "screen_time_hours": screen_time,
                "diet_quality_score": diet_quality,
                "food_insecurity": food_insecurity,
                "BMI": bmi,
                "BMI_percentile": bmi_percentile,
                "bmi_slope": bmi_slope,
                "obesity_now": obesity_now,
            })

            prev_bmi, prev_age = bmi, age

    df = pd.DataFrame(rows)

    df["target_obesity_2yr"] = 0
    for pid, g in df.groupby("patient_id"):
        g = g.sort_values("age_years").reset_index()
        for i, row in g.iterrows():
            future = g[g["age_years"] >= row["age_years"] + 2]
            if len(future) > 0:
                df.loc[row["index"], "target_obesity_2yr"] = int(future.iloc[0]["obesity_now"])

    return df

def main():
    Path("data").mkdir(exist_ok=True)
    df = generate_mock_cohort()
    df.to_csv("data/mock_cohort.csv", index=False)
    print("Saved data/mock_cohort.csv")

if __name__ == "__main__":
    main()
