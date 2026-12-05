"""Diabetes Risk Prediction and Patient Segmentation - Streamlit app.

Run:  streamlit run app.py
Needs models/diabetes_bundle.joblib (created by diabetes_risk_segmentation.ipynb).
"""
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BUNDLE_PATH = Path(__file__).parent / "models" / "diabetes_bundle.joblib"

AGE = {1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44", 6: "45-49", 7: "50-54",
       8: "55-59", 9: "60-64", 10: "65-69", 11: "70-74", 12: "75-79", 13: "80+"}
EDU = {1: "Never attended school", 2: "Elementary (grades 1-8)", 3: "Some high school",
       4: "High school graduate", 5: "Some college", 6: "College graduate"}
INC = {1: "< $10k", 2: "$10k-15k", 3: "$15k-20k", 4: "$20k-25k", 5: "$25k-35k",
       6: "$35k-50k", 7: "$50k-75k", 8: "$75k+"}
GEN = {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}
SEG_COLORS = {1: "#2a9d8f", 2: "#e9c46a", 3: "#f4a261", 4: "#e76f51"}

YES_NO = ["HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "HeartDiseaseorAttack", "PhysActivity",
          "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk"]

DEFAULTS = dict(Sex="Female", Age=6, Education=5, Income=6, height=170, weight=75,
                HighBP=False, HighChol=False, CholCheck=True, Stroke=False, HeartDiseaseorAttack=False,
                Smoker=False, PhysActivity=True, Fruits=True, Veggies=True, HvyAlcoholConsump=False,
                GenHlth=2, MentHlth=0, PhysHlth=0, DiffWalk=False, AnyHealthcare=True, NoDocbcCost=False)
EXAMPLES = {
    "Low-risk example": dict(DEFAULTS, Sex="Female", Age=3, height=165, weight=58, GenHlth=1),
    "High-risk example": dict(DEFAULTS, Sex="Male", Age=10, Income=3, Education=4, height=172, weight=105,
                              HighBP=True, HighChol=True, HeartDiseaseorAttack=True, Smoker=True,
                              PhysActivity=False, Fruits=False, GenHlth=4, PhysHlth=15, MentHlth=5, DiffWalk=True),
}

# Changes a person can act on, used for the "what-if" section
WHAT_IF = [
    ("PhysActivity", 1, "Be physically active (any exercise in the past 30 days)"),
    ("HighBP", 0, "Get blood pressure under control"),
    ("HighChol", 0, "Get cholesterol under control"),
    ("Smoker", 0, "Not a smoker"),
    ("Fruits", 1, "Eat fruit daily"),
    ("Veggies", 1, "Eat vegetables daily"),
    ("HvyAlcoholConsump", 0, "Avoid heavy drinking"),
]


@st.cache_resource
def load_bundle():
    return joblib.load(BUNDLE_PATH)


def init_state():
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)


def load_example(name):
    for k, v in EXAMPLES[name].items():
        st.session_state[k] = v


def build_row(s):
    bmi = s["weight"] / (s["height"] / 100) ** 2
    row = {k: int(s[k]) for k in YES_NO}
    row.update(BMI=round(bmi), GenHlth=s["GenHlth"], MentHlth=s["MentHlth"], PhysHlth=s["PhysHlth"],
               Sex=1 if s["Sex"] == "Male" else 0, Age=s["Age"], Education=s["Education"], Income=s["Income"])
    return row, bmi


def risk_band(p, thr):
    if p < thr:
        return "Low", "#2a9d8f"
    if p < 0.40:
        return "Elevated", "#f4a261"
    return "High", "#e63946"


def main():
    st.set_page_config(page_title="Diabetes Risk & Segmentation", page_icon="🩺", layout="wide")
    if not BUNDLE_PATH.exists():
        st.error("Model file not found. Run diabetes_risk_segmentation.ipynb first to create models/diabetes_bundle.joblib.")
        st.stop()
    b = load_bundle()
    init_state()

    with st.sidebar:
        st.header("About the model")
        m = b["test_metrics"]
        st.markdown(f"""
**Data:** CDC BRFSS 2015 survey, ~229k people after removing duplicates.

**Risk model:** Histogram Gradient Boosting on 21 survey answers. No lab tests needed.

**Held-out test set**
- ROC-AUC: **{m['ROC-AUC']:.3f}**
- Recall: **{m['Recall']:.0%}** (share of diabetic people flagged)
- Precision: **{m['Precision']:.0%}**

**Segmentation:** K-Means, 4 health profiles.
""")
        st.caption("Educational project. This tool estimates risk from survey answers and is **not a medical diagnosis**. "
                   "Ask a doctor for an HbA1c or fasting glucose test.")

    st.title("🩺 Diabetes Risk Prediction & Patient Segmentation")
    st.write("Fill in the form, then press **Predict** to get an estimated diabetes risk and the health profile "
             "(segment) that matches you best.")

    c1, c2, _ = st.columns([1, 1, 3])
    c1.button("Load low-risk example", on_click=load_example, args=("Low-risk example",), width="stretch")
    c2.button("Load high-risk example", on_click=load_example, args=("High-risk example",), width="stretch")

    with st.form("patient"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.subheader("Personal")
            st.radio("Sex", ["Female", "Male"], key="Sex", horizontal=True)
            st.selectbox("Age group", list(AGE), format_func=AGE.get, key="Age")
            st.selectbox("Education", list(EDU), format_func=EDU.get, key="Education")
            st.selectbox("Yearly household income", list(INC), format_func=INC.get, key="Income")
            h1, h2 = st.columns(2)
            h1.number_input("Height (cm)", 120, 220, key="height")
            h2.number_input("Weight (kg)", 30, 250, key="weight")
        with col2:
            st.subheader("Medical history")
            st.checkbox("High blood pressure", key="HighBP")
            st.checkbox("High cholesterol", key="HighChol")
            st.checkbox("Cholesterol checked (last 5 years)", key="CholCheck")
            st.checkbox("Ever had a stroke", key="Stroke")
            st.checkbox("Coronary heart disease or heart attack", key="HeartDiseaseorAttack")
            st.checkbox("Has health insurance / coverage", key="AnyHealthcare")
            st.checkbox("Skipped a doctor visit due to cost", key="NoDocbcCost")
        with col3:
            st.subheader("Lifestyle & health")
            st.checkbox("Smoker", key="Smoker", help="Smoked at least 100 cigarettes in your life")
            st.checkbox("Exercised in the past 30 days", key="PhysActivity")
            st.checkbox("Eats fruit at least once a day", key="Fruits")
            st.checkbox("Eats vegetables at least once a day", key="Veggies")
            st.checkbox("Heavy drinker", key="HvyAlcoholConsump", help="Men: more than 14 drinks/week, women: more than 7")
            st.checkbox("Serious difficulty walking or climbing stairs", key="DiffWalk")
            st.select_slider("General health", options=list(GEN), format_func=GEN.get, key="GenHlth")
            st.slider("Days of poor physical health (last 30)", 0, 30, key="PhysHlth")
            st.slider("Days of poor mental health (last 30)", 0, 30, key="MentHlth")
        submitted = st.form_submit_button("Predict", type="primary", width="stretch")

    if not submitted and "last_row" not in st.session_state:
        return
    if submitted:
        st.session_state["last_row"], st.session_state["last_bmi"] = build_row(st.session_state)
    row, bmi = st.session_state["last_row"], st.session_state["last_bmi"]
    X = pd.DataFrame([row])[b["features"]]

    # ---------- Prediction ----------
    model, thr, base = b["risk_model"], b["threshold"], b["base_rate"]
    p = float(model.predict_proba(X)[0, 1])
    band, color = risk_band(p, thr)

    # ---------- Segmentation ----------
    z = b["seg_scaler"].transform(X[b["seg_features"]])
    seg = b["cluster_map"][int(b["kmeans"].predict(z)[0])]
    seg_info, prof = b["segments"][seg], b["segment_profile"]

    st.divider()
    left, right = st.columns(2, gap="large")

    with left:
        st.subheader("Estimated diabetes risk")
        st.markdown(
            f"<div style='font-size:3rem;font-weight:700;color:{color};line-height:1'>{p:.0%}</div>"
            f"<div style='font-size:1.2rem;font-weight:600;color:{color}'>{band} risk</div>",
            unsafe_allow_html=True)
        st.progress(min(p, 1.0))
        st.write(f"BMI: **{bmi:.1f}** · Average risk in the population: **{base:.0%}** · "
                 f"Your estimate is **{p / base:.2g}×** the average.")
        if p >= thr:
            st.warning("The model flags this profile for **diabetes screening**. A blood test (HbA1c or fasting glucose) "
                       "is the way to confirm.")
        else:
            st.success("Below the screening threshold. Keep up healthy habits and regular check-ups.")

        gains = []
        for feat, good, label in WHAT_IF:
            if row[feat] != good:
                X2 = X.copy(); X2[feat] = good
                gains.append((label, p - float(model.predict_proba(X2)[0, 1])))
        if row["BMI"] > 25:
            X2 = X.copy(); X2["BMI"] = 25
            gains.append(("Reach a BMI of 25", p - float(model.predict_proba(X2)[0, 1])))
        gains = sorted([g for g in gains if g[1] > 0.005], key=lambda g: -g[1])
        if gains:
            st.markdown("**What-if: changes that lower the model's estimate**")
            st.dataframe(pd.DataFrame({"Change": [g[0] for g in gains],
                                       "Risk after change": [f"{p - g[1]:.0%}" for g in gains],
                                       "Change in risk": [f"−{g[1] * 100:.1f} pts" for g in gains]}),
                         hide_index=True, width="stretch")
            st.caption("Each row changes one answer and re-runs the model. These are model estimates, not proven causes.")

    with right:
        st.subheader("Patient segment")
        st.markdown(
            f"<div style='border-left:6px solid {SEG_COLORS[seg]};padding:0.4rem 0.9rem;background:rgba(127,127,127,0.08);border-radius:4px'>"
            f"<div style='font-size:1.4rem;font-weight:700'>Segment {seg}: {seg_info['name']}</div>"
            f"<div>{seg_info['description']}</div></div>", unsafe_allow_html=True)
        st.write("")
        a, bb = st.columns(2)
        a.metric("Diabetes rate in this segment", f"{prof.loc[seg, 'Diabetes rate']:.0%}")
        bb.metric("Share of population", f"{prof.loc[seg, 'Share of people']:.0%}")

        pop = b["population_mean"]
        show = [("BMI", "BMI", "num"), ("Age", "Age group", "age"), ("GenHlth", "General health (1-5)", "num"),
                ("PhysHlth", "Poor physical health days", "num"), ("HighBP", "High blood pressure", "pct"),
                ("HighChol", "High cholesterol", "pct"), ("PhysActivity", "Physically active", "pct"),
                ("Veggies", "Eats vegetables daily", "pct"), ("DiffWalk", "Difficulty walking", "pct")]

        def fmt(v, kind, is_user=False):
            if kind == "pct":
                return ("Yes" if v else "No") if is_user else f"{v:.0%} yes"
            if kind == "age":
                return AGE[int(v)] if is_user else AGE[int(round(v))]
            return f"{v:.1f}" if not is_user else f"{v:g}"

        st.dataframe(pd.DataFrame({
            "Feature": [s[1] for s in show],
            "You": [fmt(row[s[0]], s[2], True) for s in show],
            f"Segment {seg} avg": [fmt(prof.loc[seg, s[0]], s[2]) for s in show],
            "Everyone avg": [fmt(pop[s[0]], s[2]) for s in show],
        }), hide_index=True, width="stretch")

    # ---------- Segment map ----------
    st.subheader("Where you sit among the segments")
    pc = b["pca"].transform(z)[0]
    pts = b["segment_map"]
    scale = alt.Scale(domain=[f"{k}. {v['name']}" for k, v in b["segments"].items()], range=list(SEG_COLORS.values()))
    base_chart = alt.Chart(pts).mark_circle(size=18, opacity=0.45).encode(
        x=alt.X("PC1:Q", title="Principal component 1"), y=alt.Y("PC2:Q", title="Principal component 2"),
        color=alt.Color("segment_name:N", scale=scale, title="Segment", legend=alt.Legend(orient="bottom", labelLimit=0, columns=2)))
    you = alt.Chart(pd.DataFrame({"PC1": [pc[0]], "PC2": [pc[1]], "label": ["You"]}))
    you_chart = you.mark_point(shape="diamond", size=320, filled=True, color="black", stroke="white", strokeWidth=1.5).encode(
        x="PC1:Q", y="PC2:Q", tooltip="label:N") + you.mark_text(dx=14, dy=-12, fontWeight="bold", fontSize=14).encode(
        x="PC1:Q", y="PC2:Q", text="label:N")
    st.altair_chart((base_chart + you_chart).properties(height=420), width="stretch")
    st.caption("Each dot is a person from the training data, projected onto 2 dimensions with PCA.")


if __name__ == "__main__":
    main()
