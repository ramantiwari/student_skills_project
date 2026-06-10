# Student Skill Gap Analysis Dashboard
# MCA Major Project - Amity University Online
# Author: Bharti Insan

import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

st.set_page_config(
    page_title="Student Skill Gap Analysis",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS - works in both light and dark mode
st.markdown("""
<style>
    .main-header {
        padding: 20px 28px;
        border-radius: 10px;
        border: 1px solid rgba(128,128,128,0.25);
        margin-bottom: 20px;
        background: rgba(30, 80, 160, 0.08);
    }
    .main-header h2 {
        margin: 0 0 4px 0;
        font-size: 1.6rem;
        color: inherit;
    }
    .main-header p {
        margin: 0;
        font-size: 0.9rem;
        opacity: 0.65;
    }
    .stat-box {
        padding: 16px 18px;
        border-radius: 10px;
        border: 1px solid rgba(128,128,128,0.2);
        text-align: center;
        background: rgba(128,128,128,0.05);
    }
    .stat-num {
        font-size: 1.9rem;
        font-weight: 700;
        color: #2563eb;
        line-height: 1.1;
    }
    .stat-lbl {
        font-size: 0.75rem;
        opacity: 0.6;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-top: 5px;
    }
    .gap-item {
        padding: 12px 16px;
        border-radius: 8px;
        margin: 6px 0;
        border-left: 4px solid #dc2626;
        background: rgba(220, 38, 38, 0.07);
    }
    .gap-item b { color: inherit; }
    .ok-item {
        padding: 12px 16px;
        border-radius: 8px;
        margin: 6px 0;
        border-left: 4px solid #16a34a;
        background: rgba(22, 163, 74, 0.07);
    }
    .warn-item {
        padding: 12px 16px;
        border-radius: 8px;
        margin: 6px 0;
        border-left: 4px solid #d97706;
        background: rgba(217, 119, 6, 0.07);
    }
    .resource-box {
        padding: 14px 18px;
        border-radius: 8px;
        margin: 6px 0;
        border: 1px solid rgba(37, 99, 235, 0.3);
        background: rgba(37, 99, 235, 0.05);
        font-size: 0.9rem;
    }
    .resource-box a {
        color: #2563eb;
        text-decoration: none;
        font-weight: 500;
    }
    .resource-box a:hover { text-decoration: underline; }
    .section-head {
        font-size: 1.05rem;
        font-weight: 600;
        padding-bottom: 6px;
        border-bottom: 2px solid #2563eb;
        margin: 22px 0 14px 0;
        color: inherit;
    }
</style>
""", unsafe_allow_html=True)

# session state init
for key in ["show_recs", "show_cohort", "show_report"]:
    if key not in st.session_state:
        st.session_state[key] = False

# learning resources mapped to each concept
RESOURCES = {
    "Python_Programming": {
        "name": "Python for Everybody - University of Michigan",
        "link": "https://www.py4e.com",
        "by": "Coursera / Dr. Chuck",
        "level": "Beginner to Intermediate"
    },
    "Statistics": {
        "name": "OpenStax Statistics - Free Textbook",
        "link": "https://openstax.org/books/statistics/pages/1-introduction",
        "by": "OpenStax",
        "level": "Foundation"
    },
    "Machine_Learning": {
        "name": "Machine Learning Crash Course",
        "link": "https://developers.google.com/machine-learning/crash-course",
        "by": "Google Developers",
        "level": "Intermediate"
    },
    "Database_Management": {
        "name": "PostgreSQL Official Tutorial",
        "link": "https://www.postgresql.org/docs/current/tutorial.html",
        "by": "PostgreSQL Global Group",
        "level": "Beginner to Advanced"
    },
    "Data_Visualization": {
        "name": "Data Visualization with Python - IBM",
        "link": "https://www.coursera.org/learn/python-for-data-visualization",
        "by": "IBM / Coursera",
        "level": "Intermediate"
    }
}

FEATURES = ["Mean_Latency", "Latency_Variance", "Total_Attempts", "Path_Violations"]


@st.cache_data(show_spinner=False)
def load_data():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base_dir, "data", "cleaned_skill_data.csv")
    if not os.path.exists(path):
        from data_pipeline import run_data_pipeline
        return run_data_pipeline()
    return pd.read_csv(path)


@st.cache_resource(show_spinner=False)
def build_model(data):
    X = data[FEATURES]
    y = (data["Concept_Accuracy"] >= 0.75).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=150, max_depth=6,
        class_weight="balanced", random_state=42
    )
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    report = classification_report(y_test, preds, output_dict=True)
    cm = confusion_matrix(y_test, preds)

    return clf, report, cm


def add_sgi(df, clf):
    df = df.copy()
    probs = clf.predict_proba(df[FEATURES])[:, 1]
    df["Mastery_Prob"] = probs
    df["SGI"] = (1 - probs) * 100
    return df


def fmt(tag):
    return tag.replace("_", " ")


# load everything
with st.spinner("Loading..."):
    data = load_data()
    clf, report, cm = build_model(data)

# page title
st.markdown("""
<div class="main-header">
  <h2>🎓 Student Skill Gap Analysis System</h2>
  <p>Amity University Online &nbsp;·&nbsp; MCA Major Project &nbsp;·&nbsp;
     Random Forest Classifier &nbsp;·&nbsp; Adaptive Learning Recommendations</p>
</div>
""", unsafe_allow_html=True)

# sidebar - student selector
st.sidebar.markdown("## Select Student")
student_list = sorted(data["Student_Name"].unique())
selected = st.sidebar.selectbox("Name", student_list)

student_data = data[data["Student_Name"] == selected].copy()
roll = student_data["Roll_Number"].iloc[0]
role = student_data["Target_Role"].iloc[0]

st.sidebar.markdown(f"""
---
**Roll No:** `{roll}`

**Target Role:** `{role.replace('_', ' ')}`
""")

st.sidebar.markdown("---")
st.sidebar.markdown("## Settings")
threshold = st.sidebar.slider(
    "Gap alert level (%)", 20, 80, 40, 5,
    help="Concepts above this SGI value are flagged as gaps"
)

st.sidebar.markdown("---")
st.sidebar.markdown("## View Sections")
if st.sidebar.button("Recommendations", use_container_width=True):
    st.session_state.show_recs = not st.session_state.show_recs
if st.sidebar.button("Cohort Comparison", use_container_width=True):
    st.session_state.show_cohort = not st.session_state.show_cohort
if st.sidebar.button("Model Report", use_container_width=True):
    st.session_state.show_report = not st.session_state.show_report

# run inference for selected student
student_data = add_sgi(student_data, clf)
avg_sgi = student_data["SGI"].mean()
avg_acc = student_data["Concept_Accuracy"].mean() * 100
gap_count = (student_data["SGI"] >= threshold).sum()
mastered_pct = (student_data["Mastery_Prob"] >= 0.75).mean() * 100

# summary numbers
c1, c2, c3, c4 = st.columns(4)
for col, val, label in [
    (c1, f"{avg_acc:.1f}%", "Overall Accuracy"),
    (c2, f"{avg_sgi:.1f}",  "Mean Skill Gap Index"),
    (c3, f"{mastered_pct:.0f}%", "Concepts Mastered"),
    (c4, str(int(gap_count)), "Critical Gaps"),
]:
    col.markdown(
        f'<div class="stat-box">'
        f'<div class="stat-num">{val}</div>'
        f'<div class="stat-lbl">{label}</div>'
        f'</div>',
        unsafe_allow_html=True
    )

st.write("")

# charts - row 1
st.markdown('<div class="section-head">Concept-Level Analysis</div>', unsafe_allow_html=True)

col_a, col_b = st.columns(2)

with col_a:
    fig1 = px.bar(
        student_data,
        x="Concept_Tag", y="Mastery_Prob",
        color="Mastery_Prob",
        color_continuous_scale=["#dc2626", "#d97706", "#16a34a"],
        range_y=[0, 1],
        labels={"Concept_Tag": "Concept", "Mastery_Prob": "Mastery Probability"},
        title="AI-Predicted Mastery Probability per Concept"
    )
    fig1.update_xaxes(
        ticktext=[fmt(c) for c in student_data["Concept_Tag"]],
        tickvals=student_data["Concept_Tag"]
    )
    fig1.update_layout(coloraxis_showscale=False, margin=dict(t=45, b=10))
    st.plotly_chart(fig1, use_container_width=True)

with col_b:
    fig2 = px.line(
        student_data,
        x="Concept_Tag", y="SGI",
        markers=True,
        labels={"Concept_Tag": "Concept", "SGI": "Skill Gap Index (0-100)"},
        title="Skill Gap Index — Higher Score Means Bigger Gap"
    )
    fig2.add_hline(
        y=threshold, line_dash="dash", line_color="#d97706",
        annotation_text=f"Alert threshold ({threshold})",
        annotation_position="top left"
    )
    fig2.update_xaxes(
        ticktext=[fmt(c) for c in student_data["Concept_Tag"]],
        tickvals=student_data["Concept_Tag"]
    )
    fig2.update_layout(margin=dict(t=45, b=10))
    st.plotly_chart(fig2, use_container_width=True)

# charts - row 2
col_c, col_d = st.columns(2)

with col_c:
    readiness = max(100 - avg_sgi, 0)
    fig3 = go.Figure(data=[go.Pie(
        labels=["Competency Demonstrated", "Skill Gap Remaining"],
        values=[readiness, min(avg_sgi, 100)],
        hole=0.55,
        marker=dict(colors=["#16a34a", "#dc2626"]),
        textinfo="label+percent"
    )])
    fig3.update_layout(
        title="Overall Role Readiness",
        showlegend=False,
        margin=dict(t=45, b=10),
        annotations=[dict(text=f"{readiness:.0f}%", font_size=26, showarrow=False)]
    )
    st.plotly_chart(fig3, use_container_width=True)

with col_d:
    fig4 = px.scatter(
        data,
        x="Mean_Latency", y="Concept_Accuracy",
        color="Concept_Tag",
        size="Total_Attempts",
        hover_data=["Student_Name"],
        labels={
            "Mean_Latency": "Mean Response Time (sec)",
            "Concept_Accuracy": "Accuracy Score",
            "Concept_Tag": "Concept"
        },
        title="Response Time vs Accuracy — All Students"
    )
    fig4.update_layout(margin=dict(t=45, b=10))
    st.plotly_chart(fig4, use_container_width=True)

# charts - row 3
st.markdown('<div class="section-head">Behavioral Patterns</div>', unsafe_allow_html=True)

col_e, col_f = st.columns(2)

with col_e:
    fig5 = px.bar(
        student_data,
        x="Concept_Tag", y="Total_Attempts",
        color="Total_Attempts",
        color_continuous_scale="Blues",
        labels={"Concept_Tag": "Concept", "Total_Attempts": "Number of Attempts"},
        title="Attempts Taken per Concept"
    )
    fig5.update_xaxes(
        ticktext=[fmt(c) for c in student_data["Concept_Tag"]],
        tickvals=student_data["Concept_Tag"]
    )
    fig5.update_layout(coloraxis_showscale=False, margin=dict(t=45, b=10))
    st.plotly_chart(fig5, use_container_width=True)

with col_f:
    cohort_pv = (
        data.groupby("Concept_Tag")["Path_Violations"]
        .mean()
        .reset_index()
        .rename(columns={"Path_Violations": "Avg_Violations"})
    )
    fig6 = px.bar(
        cohort_pv,
        x="Concept_Tag", y="Avg_Violations",
        color="Avg_Violations",
        color_continuous_scale=["#16a34a", "#dc2626"],
        labels={"Concept_Tag": "Concept", "Avg_Violations": "Avg Path Violations"},
        title="Prerequisite Path Violations by Concept (Cohort Average)"
    )
    fig6.update_xaxes(
        ticktext=[fmt(c) for c in cohort_pv["Concept_Tag"]],
        tickvals=cohort_pv["Concept_Tag"]
    )
    fig6.update_layout(coloraxis_showscale=False, margin=dict(t=45, b=10))
    st.plotly_chart(fig6, use_container_width=True)


# PANEL 1 - RECOMMENDATIONS
if st.session_state.show_recs:
    st.write("---")
    st.markdown('<div class="section-head">Personalised Learning Recommendations</div>',
                unsafe_allow_html=True)

    gaps = student_data[student_data["SGI"] >= threshold].sort_values("SGI", ascending=False)
    strong = student_data[student_data["SGI"] < threshold]

    if gaps.empty:
        st.markdown(
            '<div class="ok-item">No critical skill gaps found. '
            'This student meets all competency thresholds for the target role.</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="warn-item">'
            f'{len(gaps)} critical gap(s) found (SGI above {threshold}). '
            f'Recommended resources are listed below.</div>',
            unsafe_allow_html=True
        )

        for _, row in gaps.iterrows():
            res = RESOURCES.get(row["Concept_Tag"], {})
            mastery_val = 100 - row["SGI"]
            st.markdown(
                f'<div class="gap-item">'
                f'<b>{fmt(row["Concept_Tag"])}</b> — '
                f'SGI: <b>{row["SGI"]:.1f}</b> &nbsp;|&nbsp; '
                f'Estimated mastery: <b>{mastery_val:.1f}%</b> &nbsp;|&nbsp; '
                f'Attempts: {int(row["Total_Attempts"])}'
                f'</div>',
                unsafe_allow_html=True
            )
            if res:
                st.markdown(
                    f'<div class="resource-box">'
                    f'Recommended resource: '
                    f'<a href="{res["link"]}" target="_blank">{res["name"]}</a><br>'
                    f'<span style="opacity:0.65; font-size:0.85rem;">'
                    f'Provider: {res["by"]} &nbsp;|&nbsp; Level: {res["level"]}'
                    f'</span></div>',
                    unsafe_allow_html=True
                )

    if not strong.empty:
        st.markdown("#### Concepts Already Mastered")
        mcols = st.columns(len(strong))
        for col, (_, row) in zip(mcols, strong.iterrows()):
            col.metric(
                fmt(row["Concept_Tag"]),
                f"{row['Mastery_Prob']*100:.0f}% mastery",
                f"SGI {row['SGI']:.1f}"
            )


# PANEL 2 - COHORT COMPARISON
if st.session_state.show_cohort:
    st.write("---")
    st.markdown('<div class="section-head">Cohort Comparison</div>', unsafe_allow_html=True)

    all_scored = add_sgi(data.copy(), clf)

    ranking = (
        all_scored.groupby("Student_Name")["SGI"]
        .mean()
        .reset_index()
        .rename(columns={"SGI": "Mean_SGI"})
        .sort_values("Mean_SGI", ascending=False)
    )
    ranking["Color"] = ranking["Student_Name"].apply(
        lambda n: "#2563eb" if n == selected else "#aaaaaa"
    )

    fig7 = px.bar(
        ranking, x="Mean_SGI", y="Student_Name",
        orientation="h",
        color="Color",
        color_discrete_map="identity",
        labels={"Mean_SGI": "Mean Skill Gap Index (lower = better)", "Student_Name": ""},
        title="Student Ranking by Skill Gap Index"
    )
    fig7.update_layout(showlegend=False, margin=dict(t=45, b=10), height=520)
    st.plotly_chart(fig7, use_container_width=True)

    st.markdown("#### Concept Accuracy Heatmap — Full Class")
    pivot = data.pivot_table(
        index="Student_Name", columns="Concept_Tag",
        values="Concept_Accuracy", aggfunc="mean"
    ).fillna(0)
    fig8 = px.imshow(
        pivot,
        color_continuous_scale="RdYlGn",
        text_auto=".2f",
        labels={"color": "Accuracy"},
        title="Accuracy per Concept — All Students"
    )
    fig8.update_layout(margin=dict(t=45, b=10), height=520)
    st.plotly_chart(fig8, use_container_width=True)

    st.markdown("#### Role Readiness by Target Role")
    role_data = (
        all_scored.groupby(["Target_Role", "Concept_Tag"])["Mastery_Prob"]
        .mean()
        .reset_index()
    )
    fig9 = px.bar(
        role_data, x="Concept_Tag", y="Mastery_Prob",
        color="Target_Role", barmode="group",
        color_discrete_sequence=["#2563eb", "#7c3aed"],
        labels={
            "Concept_Tag": "Concept",
            "Mastery_Prob": "Average Mastery Probability",
            "Target_Role": "Target Role"
        },
        title="Average Mastery by Role"
    )
    fig9.update_layout(margin=dict(t=45, b=10))
    st.plotly_chart(fig9, use_container_width=True)


# PANEL 3 - MODEL REPORT
if st.session_state.show_report:
    st.write("---")
    st.markdown('<div class="section-head">Model Performance Report — Random Forest Classifier</div>',
                unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    accuracy_val = f"{report['accuracy']*100:.1f}%"
    precision_val = f"{report['1']['precision']*100:.1f}%"
    recall_val = f"{report['1']['recall']*100:.1f}%"
    f1_val = f"{report['1']['f1-score']*100:.1f}%"

    for col, val, label in [
        (m1, precision_val, "Precision (Mastered)"),
        (m2, recall_val, "Recall (Mastered)"),
        (m3, f1_val, "F1 Score (Mastered)"),
        (m4, accuracy_val, "Overall Accuracy")
    ]:
        col.markdown(
            f'<div class="stat-box">'
            f'<div class="stat-num">{val}</div>'
            f'<div class="stat-lbl">{label}</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    st.write("")
    r1, r2 = st.columns(2)

    with r1:
        fig_cm = px.imshow(
            cm,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=["Not Mastered", "Mastered"],
            y=["Not Mastered", "Mastered"],
            color_continuous_scale="Blues",
            text_auto=True,
            title="Confusion Matrix"
        )
        fig_cm.update_layout(margin=dict(t=45, b=10))
        st.plotly_chart(fig_cm, use_container_width=True)

    with r2:
        imp_df = pd.DataFrame({
            "Feature": FEATURES,
            "Importance": clf.feature_importances_
        }).sort_values("Importance", ascending=True)

        fig_imp = px.bar(
            imp_df, x="Importance", y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale="Blues",
            title="Feature Importance"
        )
        fig_imp.update_layout(coloraxis_showscale=False, margin=dict(t=45, b=10))
        st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown("#### Classification Report")
    report_df = pd.DataFrame(report).transpose().round(3)
    st.dataframe(report_df, use_container_width=True)

    st.caption(
        "Model trained on 80% data, tested on remaining 20% using stratified split. "
        "Class weights balanced to handle unequal distribution of mastered vs non-mastered labels."
    )


st.write("---")
st.caption(
    "Amity University Online — MCA Major Project  |  "
    "Bharti Insan  |  Student Skill Gap Analysis  |  "
    "Built with Streamlit and Scikit-Learn"
)
