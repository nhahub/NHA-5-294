import logging
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd
import seaborn as sns

logging.basicConfig(
    filename="app.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

age_midpoints = {
    "18-24": 21.0,
    "25-29": 27.0,
    "30-34": 32.0,
    "35-39": 37.0,
    "40-44": 42.0,
    "45-49": 47.0,
    "50-54": 52.0,
    "55-59": 57.0,
    "60-64": 62.0,
    "65-69": 67.0,
    "70-74": 72.0,
    "75-79": 77.0,
    "80+": 82.0,
}

try:
    df = pd.read_csv("CVD_cleaned.csv")
except FileNotFoundError:
    logging.error("CVD_cleaned.csv was not found")
    print("File not found")
except KeyError:
    logging.error("Missing expected column")
    print("Missing column")
else:
    logging.info("Dataset loaded successfully")

    print(df.head())
    print(df.info())
    print(df.describe())
    print(df.isnull().sum())

    poor_heart = df[
        (df["General_Health"] == "Poor") & (df["Heart_Disease"] == "Yes")
    ]
    print("Poor General_Health & Heart_Disease == Yes:", len(poor_heart))

    health_levels = ["Poor", "Fair", "Good", "Very Good", "Excellent"]
    filtered_health = df[df["General_Health"].isin(health_levels)]

    mean_bmi_by_health = filtered_health.groupby("General_Health")["BMI"].mean()
    print("Mean BMI by General_Health:")
    print(mean_bmi_by_health)

    # Approximate numeric age from Age_Category midpoints
    df["Approx_Age"] = df["Age_Category"].map(age_midpoints)

    # Requested KPIs (smoking and exercise removed)
    total_records = len(df)
    cvd_patients = len(df[df["Heart_Disease"] == "Yes"])
    non_cvd_patients = len(df[df["Heart_Disease"] == "No"])
    heart_disease_rate = (cvd_patients / total_records) * 100

    healthy_count = len(df[df["General_Health"].isin(["Good", "Very Good", "Excellent"])])
    healthy_pct = (healthy_count / total_records) * 100

    poor_health_count = len(df[df["General_Health"] == "Poor"])
    poor_health_pct = (poor_health_count / total_records) * 100

    diabetes_pct = (len(df[df["Diabetes"] == "Yes"]) / total_records) * 100
    mean_bmi_overall = df["BMI"].mean()
    avg_age_cvd = df.loc[df["Heart_Disease"] == "Yes", "Approx_Age"].mean()
    avg_age_diabetes = df.loc[df["Diabetes"] == "Yes", "Approx_Age"].mean()

    print("Heart Disease Rate (%):", round(heart_disease_rate, 2))
    print("Healthy % (Good/Very Good/Excellent):", round(healthy_pct, 2))
    print("Poor Health %:", round(poor_health_pct, 2))
    print("Diabetes %:", round(diabetes_pct, 2))
    print("Total Patients with CVD:", cvd_patients)
    print("Total Patients without CVD:", non_cvd_patients)
    print("Mean BMI:", round(mean_bmi_overall, 2))
    print("Average Age with CVD (approx.):", round(avg_age_cvd, 1))
    print("Average Age with Diabetes (approx.):", round(avg_age_diabetes, 1))

    # KPI Summary Card Image (8 KPIs in a 4x2 grid)
    kpis = [
        ("Heart Disease Rate", f"{heart_disease_rate:.2f}%"),
        ("Healthy % (Good+)", f"{healthy_pct:.2f}%"),
        ("Poor Health %", f"{poor_health_pct:.2f}%"),
        ("Diabetes %", f"{diabetes_pct:.2f}%"),
        ("Total Patients w/ CVD", f"{cvd_patients:,}"),
        ("Total Patients w/o CVD", f"{non_cvd_patients:,}"),
        ("Mean BMI", f"{mean_bmi_overall:.2f}"),
        ("Avg Age (CVD / Diab.)", f"{avg_age_cvd:.1f} / {avg_age_diabetes:.1f} yrs"),
    ]

    fig_kpi, ax = plt.subplots(figsize=(12, 5.5))
    ax.set_xlim(0, 4.16)
    ax.set_ylim(0, 2.35)
    ax.axis("off")
    fig_kpi.patch.set_facecolor("#F8FAFC")

    ax.text(
        0.1, 2.12,
        "CVD Dataset — Updated Key Performance Indicators",
        fontsize=15, fontweight="bold", color="#0F172A"
    )

    cols = 4
    box_w, box_h = 0.92, 0.75
    gap_x, gap_y = 0.08, 0.14

    for idx, (label, val) in enumerate(kpis):
        row = idx // cols
        col = idx % cols
        x = 0.1 + col * (box_w + gap_x)
        y = 1.08 - row * (box_h + gap_y)

        card = FancyBboxPatch(
            (x, y), box_w, box_h,
            boxstyle="round,pad=0.02,rounding_size=0.05",
            facecolor="#FFFFFF", edgecolor="#CBD5E1", linewidth=1.2
        )
        ax.add_patch(card)

        ax.text(
            x + box_w / 2, y + box_h * 0.65,
            val, ha="center", va="center",
            fontsize=12.5, fontweight="bold", color="#1D4ED8"
        )
        ax.text(
            x + box_w / 2, y + box_h * 0.25,
            label, ha="center", va="center",
            fontsize=9, color="#475569"
        )

    fig_kpi.savefig("kpis_card.png", dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig_kpi)

    # Chart 1: Heart Disease Rate (%) by Age Category
    age_rate = (
        df.groupby("Age_Category")["Heart_Disease"]
        .apply(lambda s: (s == "Yes").mean() * 100)
        .sort_values(ascending=False)
    )

    fig_chart, ax_chart = plt.subplots(figsize=(9, 4.5))
    sns.barplot(x=age_rate.index, y=age_rate.values, ax=ax_chart)
    ax_chart.set_title("Heart Disease Rate (%) by Age Category")
    ax_chart.set_xlabel("Age Category")
    ax_chart.set_ylabel("Heart Disease Rate (%)")
    ax_chart.tick_params(axis="x", rotation=30)
    fig_chart.tight_layout()
    fig_chart.savefig("age_heart_disease_rate.png", dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig_chart)

    # Chart 2 (Pie Chart): General Health Breakdown Insight
    health_counts = (
        df["General_Health"]
        .value_counts()
        .reindex(["Excellent", "Very Good", "Good", "Fair", "Poor"])
        .dropna()
    )

    fig_pie, ax_pie = plt.subplots(figsize=(7.5, 5.5))
    ax_pie.pie(
        health_counts.values,
        labels=health_counts.index,
        autopct="%1.1f%%",
        startangle=140,
    )
    ax_pie.set_title("General Health Distribution Across Dataset")
    fig_pie.tight_layout()
    fig_pie.savefig("general_health_pie.png", dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig_pie)
finally:
    logging.info("Script execution finished")