
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# ---------------- SETTINGS ----------------

st.set_page_config(page_title="CVD Dashboard", page_icon="❤️", layout="wide")

BG, CARD = "#101827", "#1B293B"
TEAL, BLUE, CORAL = "#20C9B0", "#5599F5", "#F07878"
PURPLE, YELLOW, PINK = "#A78BFA", "#E6B85C", "#D77AC5"
WHITE, MUTED, DARK = "#F1F5F9", "#AAB7C8", "#172033"

st.markdown(f"""
<style>
.stApp {{background:{BG}; color:{WHITE};}}
.block-container {{padding:2.5rem .8rem .35rem; max-width:100%;}}
section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div {{
    width:205px !important; min-width:205px !important;
}}
[data-testid="stMetric"] {{background:{CARD}; padding:7px 9px; border-radius:8px;}}
[data-testid="stMetricLabel"] {{color:{MUTED}; font-size:.72rem;}}
[data-testid="stMetricValue"] {{color:{TEAL}; font-size:1.12rem;}}
.stApp h1 {{color:{WHITE} !important; font-size:1.7rem !important;
    visibility:visible !important; opacity:1 !important; margin:0 0 .35rem !important;}}
h2,h3 {{color:{WHITE};}}
[data-testid="stVerticalBlock"] {{gap:.35rem;}}
hr {{margin:.35rem 0 !important;}}
</style>
""", unsafe_allow_html=True)

# ---------------- DATA ----------------

@st.cache_data
def load_data():
    df = pd.read_csv("CVD_cleaned.csv")
    df["BMI"] = pd.to_numeric(df["BMI"], errors="coerce")

    flags = {
        "Smoking_Flag": df["Smoking_History"].eq("Yes"),
        "Inactive_Flag": df["Exercise"].eq("No"),
        "Obesity_Flag": df["BMI"] >= 30,
        "Diabetes_Flag": df["Diabetes"].astype(str).str.startswith("Yes", na=False),
        "Arthritis_Flag": df["Arthritis"].eq("Yes"),
        "Depression_Flag": df["Depression"].eq("Yes")
    }

    for name, values in flags.items():
        df[name] = values

    return df

df = load_data()

# ---------------- FILTERS ----------------

st.sidebar.title("Dashboard Filters")

page = st.sidebar.radio(
    "Choose a Page",
    ["Overview", "Demographics", "Lifestyle & Risk", "Health Analysis"]
)

filters = {
    "Age_Category": "Age Category",
    "Sex": "Gender",
    "General_Health": "General Health",
    "Smoking_History": "Smoking History",
    "Diabetes": "Diabetes",
    "Exercise": "Exercise"
}

d = df.copy()

for column, label in filters.items():
    options = sorted(d[column].dropna().unique())
    selected = st.sidebar.multiselect(label, options)
    if selected:
        d = d[d[column].isin(selected)]

st.sidebar.caption("Leave a filter empty to include all options.")

if d.empty:
    st.warning("No records match the selected filters.")
    st.stop()

# ---------------- COMMON FUNCTIONS ----------------

def header(title, subtitle):
    st.title(title)
    st.caption(subtitle)

def kpis(items):
    cols = st.columns(len(items))
    for col, (name, value) in zip(cols, items):
        col.metric(name, value)

def rate(series):
    return series.mean() * 100 if len(series) else 0

def columns():
    return st.columns(2, gap="small")

def chart():
    fig, ax = plt.subplots(figsize=(5.2, 2.15))
    fig.patch.set_facecolor(CARD)
    ax.set_facecolor(CARD)
    return fig, ax

def title(ax, text):
    ax.set_title(text, color=WHITE, fontsize=9, pad=9, weight="bold")

def finish(fig, ax, outside=False):
    ax.tick_params(colors=WHITE, labelsize=7)
    ax.xaxis.label.set_color(WHITE)
    ax.yaxis.label.set_color(WHITE)
    ax.grid(alpha=.12, color=WHITE)

    for spine in ax.spines.values():
        spine.set_color("#526176")

    fig.subplots_adjust(
        top=.80, bottom=.20, left=.13,
        right=.70 if outside else .97
    )
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

def donut(ax, values, labels, colors, heading):
    values = pd.Series(values).fillna(0)
    valid = values > 0
    values = values[valid]
    labels = [str(x) for x, keep in zip(labels, valid) if keep]

    title(ax, heading)
    ax.axis("equal")

    if values.empty:
        ax.text(.5, .5, "No data", ha="center", color=WHITE)
        return

    wedges, _, _ = ax.pie(
        values, startangle=90, colors=colors[:len(values)],
        autopct="%1.0f%%", pctdistance=.72, radius=.72,
        textprops={"color": WHITE, "fontsize": 7},
        wedgeprops={"width": .30, "edgecolor": CARD}
    )

    ax.legend(
        wedges, labels, loc="center left", bbox_to_anchor=(.78, .5),
        frameon=False, labelcolor=WHITE, fontsize=7,
        handlelength=.8, handletextpad=.4
    )
    ax.set_xticks([])
    ax.set_yticks([])

def heatmap(ax, data, heading, fmt="percent", xlabel="", ylabel=""):
    title(ax, heading)

    if data.empty:
        ax.text(.5, .5, "No data available", ha="center", color=WHITE)
        return

    values = data.to_numpy(dtype=float)
    ax.imshow(values, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(data.columns)))
    ax.set_xticklabels(data.columns, fontsize=7, color=WHITE)
    ax.set_yticks(range(len(data.index)))
    ax.set_yticklabels(data.index, fontsize=7, color=WHITE)
    ax.set_xlabel(xlabel, fontsize=7)
    ax.set_ylabel(ylabel, fontsize=7)

    average = values[~pd.isna(values)].mean() if not pd.isna(values).all() else 0

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            if pd.notna(value):
                label = f"{value:.1f}%" if fmt == "percent" else f"{value:,.0f}"
                color = WHITE if value > average else DARK
                ax.text(j, i, label, ha="center", va="center",
                        color=color, fontsize=7, weight="bold")

    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

def treemap(ax, series, heading, colors):
    values = pd.Series(series).dropna().sort_values(ascending=False)
    values = values[values > 0]
    title(ax, heading)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    if values.empty:
        ax.text(50, 50, "No data", ha="center", color=WHITE)
        return

    x, y, w, h = 0, 0, 100, 100
    remaining = values.sum()

    for i, (name, value) in enumerate(values.items()):
        fraction = value / remaining if remaining else 1

        if i == len(values) - 1:
            rx, ry, rw, rh = x, y, w, h
        elif i % 2 == 0:
            rh = h * fraction
            rx, ry, rw = x, y + h - rh, w
            h -= rh
        else:
            rw = w * fraction
            rx, ry, rh = x, y, h
            x += rw
            w -= rw

        ax.add_patch(Rectangle(
            (rx, ry), rw, rh,
            facecolor=colors[i % len(colors)],
            edgecolor=CARD, linewidth=2
        ))

        # Keep labels visible in small sections
        if rw > 5 and rh > 5:
            ax.text(
                rx + rw / 2, ry + rh / 2,
                f"{name}\n{value:.1f}%",
                ha="center", va="center", color=DARK,
                fontsize=5 if rw < 15 or rh < 15 else 7,
                weight="bold", clip_on=True
            )

        remaining -= value

# ---------------- OVERVIEW ----------------

if page == "Overview":
    header("CVD Overview", "General summary of cardiovascular disease in the selected data.")

    cases = d["Heart_Disease"].eq("Yes").sum()
    no_cases = d["Heart_Disease"].eq("No").sum()

    kpis([
        ("CVD Rate", f"{rate(d['Heart_Disease'].eq('Yes')):.1f}%"),
        ("CVD Cases", f"{cases:,}"),
        ("No CVD Cases", f"{no_cases:,}")
    ])

    c1, c2 = columns()

    with c1:
        fig, ax = chart()
        disease = d["Heart_Disease"].value_counts().reindex(["Yes", "No"], fill_value=0)
        donut(ax, disease.values, ["CVD", "No CVD"], [CORAL, TEAL], "CVD vs No CVD")
        finish(fig, ax)

    with c2:
        fig, ax = chart()
        health = d["General_Health"].value_counts(normalize=True) * 100
        treemap(ax, health, "General Health Distribution", [TEAL, BLUE, PURPLE, YELLOW, CORAL])
        finish(fig, ax)

    c1, c2 = columns()

    with c1:
        fig, ax = chart()
        age = d.groupby("Age_Category")["Heart_Disease"].apply(lambda x: x.eq("Yes").mean() * 100)
        age.plot(kind="line", marker="o", color=TEAL, ax=ax)
        ax.set_ylabel("CVD Rate (%)", fontsize=7)
        ax.tick_params(axis="x", rotation=20)
        title(ax, "CVD Rate Across Age Groups")
        finish(fig, ax)

    with c2:
        fig, ax = chart()
        matrix = pd.crosstab(
            d["Age_Category"], d["Sex"],
            values=d["Heart_Disease"].eq("Yes").astype(int),
            aggfunc="mean"
        ) * 100
        heatmap(ax, matrix, "CVD Rate by Age and Gender", xlabel="Gender", ylabel="Age Group")
        finish(fig, ax)

# ---------------- DEMOGRAPHICS ----------------

elif page == "Demographics":
    header("Demographics", "Explore CVD patterns across age groups and gender.")

    age = d.groupby("Age_Category")["Heart_Disease"].apply(lambda x: x.eq("Yes").mean() * 100)
    gender = d.groupby("Sex")["Heart_Disease"].apply(lambda x: x.eq("Yes").mean() * 100).dropna()

    kpis([
        ("Age Group with Highest CVD", age.idxmax() if not age.empty else "N/A"),
        ("Gender with Highest CVD Rate", gender.idxmax() if not gender.empty else "N/A"),
        ("Highest Gender CVD Rate", f"{gender.max():.1f}%" if not gender.empty else "N/A")
    ])

    c1, c2 = columns()

    with c1:
        fig, ax = chart()
        age.sort_values().plot(kind="barh", color=BLUE, ax=ax)
        ax.set_xlabel("CVD Rate (%)", fontsize=7)
        title(ax, "CVD Rate by Age Group")
        finish(fig, ax)

    with c2:
        fig, ax = chart()
        cases = d[d["Heart_Disease"].eq("Yes")]["Sex"].value_counts()
        donut(ax, cases.values, cases.index.tolist(), [TEAL, CORAL, PURPLE], "CVD Cases by Gender")
        finish(fig, ax)

    c1, c2 = columns()

    with c1:
        fig, ax = chart()
        table = pd.crosstab(
            [d["Age_Category"], d["Sex"]],
            d["Heart_Disease"], normalize="index"
        )
        if "Yes" in table.columns:
            table = (table["Yes"] * 100).unstack()
            heatmap(ax, table, "CVD Rate by Age and Gender", xlabel="Gender", ylabel="Age Group")
        else:
            ax.text(.5, .5, "No CVD cases in selection", ha="center", color=WHITE)
            title(ax, "CVD Rate by Age and Gender")
        finish(fig, ax)

    with c2:
        fig, ax = chart()
        gender_cvd = pd.crosstab(d["Sex"], d["Heart_Disease"], normalize="index") * 100
        gender_cvd = gender_cvd.reindex(columns=["No", "Yes"], fill_value=0)
        gender_cvd.plot(kind="bar", stacked=True, color=[TEAL, CORAL], ax=ax, width=.6)
        ax.set_ylabel("Population (%)", fontsize=7)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=0)
        ax.legend(["No CVD", "CVD"], facecolor=CARD, labelcolor=WHITE, fontsize=7, title="Status")
        title(ax, "CVD Status Within Each Gender")
        finish(fig, ax)

# ---------------- LIFESTYLE & RISK ----------------

elif page == "Lifestyle & Risk":
    header("Lifestyle & Risk Factors", "Compare lifestyle and health indicators in the selected data.")

    risks = {
        "Smoking": "Smoking_Flag",
        "Inactivity": "Inactive_Flag",
        "Obesity": "Obesity_Flag",
        "Diabetes": "Diabetes_Flag",
        "Arthritis": "Arthritis_Flag",
        "Depression": "Depression_Flag"
    }

    risk_rates = pd.Series({name: rate(d[col]) for name, col in risks.items()})

    kpis([(name + " Rate", f"{value:.1f}%") for name, value in risk_rates.items()])

    c1, c2 = columns()

    with c1:
        fig, ax = chart()
        treemap(ax, risk_rates, "Risk Indicator Prevalence", [CORAL, BLUE, PURPLE, YELLOW, TEAL, PINK])
        finish(fig, ax)

    with c2:
        fig, ax = chart()
        smoking = d["Smoking_History"].value_counts()
        donut(ax, smoking.values, smoking.index.tolist(), [CORAL, TEAL, PURPLE], "Smoking History")
        finish(fig, ax)

    c1, c2 = columns()

    with c1:
        fig, ax = chart()
        comparison = d.groupby("Heart_Disease")[list(risks.values())].mean().reindex(["No", "Yes"]) * 100
        comparison.columns = list(risks.keys())
        comparison.plot(kind="bar", ax=ax, color=[TEAL, CORAL, BLUE, PURPLE, YELLOW, PINK], width=.72)
        ax.set_ylabel("Percentage (%)", fontsize=7)
        ax.set_xlabel("")
        ax.set_xticklabels(["No CVD", "CVD"], rotation=0)
        ax.legend(
            title="Risk factor", fontsize=6, title_fontsize=7,
            facecolor=CARD, labelcolor=WHITE, ncol=1,
            loc="center left", bbox_to_anchor=(1.02, .5)
        )
        title(ax, "Risk Factors by CVD Status")
        finish(fig, ax, outside=True)

    with c2:
        fig, ax = chart()
        matrix = d.groupby("Heart_Disease")[list(risks.values())].mean().reindex(["No", "Yes"]) * 100
        matrix.columns = list(risks.keys())
        heatmap(ax, matrix, "Risk Factor Heatmap", xlabel="Risk Factor", ylabel="CVD Status")
        finish(fig, ax)

    st.caption("These comparisons show associations, not causes. Arthritis and depression are included as health indicators.")

# ---------------- HEALTH ANALYSIS ----------------

elif page == "Health Analysis":
    header("Health Analysis", "Explore BMI and general health patterns in relation to CVD.")

    avg_bmi = d["BMI"].mean()
    bmi_yes = d.loc[d["Heart_Disease"].eq("Yes"), "BMI"].mean()
    bmi_no = d.loc[d["Heart_Disease"].eq("No"), "BMI"].mean()
    difference = bmi_yes - bmi_no if pd.notna(bmi_yes) and pd.notna(bmi_no) else None

    health_rates = d["General_Health"].value_counts(normalize=True) * 100

    kpis([
        ("Average BMI", f"{avg_bmi:.1f}" if pd.notna(avg_bmi) else "N/A"),
        ("BMI Difference (CVD - No CVD)", f"{difference:.1f}" if difference is not None else "N/A"),
        ("Poor Health Rate", f"{health_rates.get('Poor', 0):.1f}%"),
        ("Fair Health Rate", f"{health_rates.get('Fair', 0):.1f}%"),
        ("Excellent Health Rate", f"{health_rates.get('Excellent', 0):.1f}%")
    ])

    c1, c2 = columns()

    with c1:
        fig, ax = chart()
        averages = d.groupby("Heart_Disease")["BMI"].mean().reindex(["No", "Yes"])
        bars = ax.bar(["No CVD", "CVD"], averages.values, color=[TEAL, CORAL], width=.5)
        ax.set_ylabel("Average BMI", fontsize=7)
        title(ax, "Average BMI by CVD Status")

        for bar, value in zip(bars, averages.values):
            if pd.notna(value):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                        f"{value:.1f}", ha="center", va="bottom", color=WHITE, fontsize=8)

        finish(fig, ax)

    with c2:
        fig, ax = chart()
        health = d["General_Health"].value_counts()
        donut(ax, health.values, health.index.tolist(), [TEAL, BLUE, PURPLE, YELLOW, CORAL], "General Health Distribution")
        finish(fig, ax)

    c1, c2 = columns()

    with c1:
        fig, ax = chart()
        matrix = pd.crosstab(d["General_Health"], d["Heart_Disease"], normalize="index") * 100
        matrix = matrix.reindex(columns=["No", "Yes"], fill_value=0)
        heatmap(ax, matrix, "Health Category by CVD Status", xlabel="CVD Status", ylabel="General Health")
        finish(fig, ax)

    with c2:
        fig, ax = chart()
        health_rate = d.groupby("General_Health")["Heart_Disease"].apply(lambda x: x.eq("Yes").mean() * 100)
        health_rate.plot(kind="bar", color=PURPLE, ax=ax)
        ax.set_ylabel("CVD Rate (%)", fontsize=7)
        ax.tick_params(axis="x", rotation=20)
        title(ax, "CVD Rate by General Health")
        finish(fig, ax)

