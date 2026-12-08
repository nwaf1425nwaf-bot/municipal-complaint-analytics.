"""Riyadh 940 municipal complaint analysis — academic prototype only."""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Municipal Analytics | Riyadh 940", layout="wide")
ROOT = Path(__file__).resolve().parent

@st.cache_data
def load_data():
    return pd.read_csv(ROOT / "Riyadh_940_Model_Ready.csv")

@st.cache_resource
def load_model():
    saved = joblib.load(ROOT / "riyadh_model.joblib")
    return saved["model"]

st.title("Municipal Complaint Processing Analytics")
st.caption("Research demonstration | Published Riyadh 940 complaint data")
st.info(
    "This project predicts **long closure**, not official delay or SLA violations. "
    "The long-closure target uses an experimental cutoff from historical data. "
    "The closure-time unit and official service deadlines have not been verified."
)

needed = ["Riyadh_940_Model_Ready.csv", "riyadh_model.joblib"]
missing = [name for name in needed if not (ROOT / name).is_file()]
if missing:
    st.error("Required deployment files have not been uploaded: " + ", ".join(missing))
    st.write("Upload these files from the original project package to the GitHub repository root.")
    st.stop()

try:
    data = load_data()
    model = load_model()
except Exception as exc:
    st.error("Could not load the saved model or dataset. Verify the installed package versions.")
    st.code(str(exc))
    st.stop()

st.header("Riyadh 940 | Overview")
total = len(data)
long_count = int(data["Long_Closure_Label"].sum())
c1, c2, c3 = st.columns(3)
c1.metric("Completed complaints in analysis", f"{total:,}")
c2.metric("Long-closure cases (experimental)", f"{long_count:,}")
c3.metric("Long-closure share", f"{(long_count/total):.2%}")

prediction_tab, history_tab, method_tab = st.tabs([
    "Individual Complaint Prediction",
    "Historical Patterns & Recommendations",
    "About & Limitations",
])

with prediction_tab:
    st.subheader("Predict a complaint's chance of long closure")
    types = sorted(data["Complaint_Type"].fillna("Unknown").unique().tolist(), key=str)
    locations = sorted(data["Location"].fillna("Unknown").unique().tolist(), key=str)
    with st.form("predict"):
        complaint_type = st.selectbox("Complaint Type", types)
        location = st.selectbox(
            "Complaint Location", locations,
            format_func=lambda x: "0 (source value; unverified meaning)" if str(x) == "0" else str(x),
        )
        repeated_text = st.radio("Repeated Complaint", ["No", "Yes"], horizontal=True)
        submitted = st.form_submit_button("Predict Long Closure", type="primary")
    if submitted:
        repeated = int(repeated_text == "Yes")
        sample = pd.DataFrame({
            "Complaint_Type": [complaint_type],
            "Location": [location],
            "Repeated": [repeated],
        })
        try:
            pos = list(model.classes_).index(1)
            probability = float(model.predict_proba(sample)[0, pos])
        except Exception as exc:
            st.error("Prediction failed. Please verify the saved model's feature schema.")
            st.code(str(exc))
            st.stop()

        st.metric("Estimated probability of long closure", f"{probability:.2%}")
        if probability >= 0.5:
            st.warning("Long closure predicted at the experimental 50% decision threshold.")
        else:
            st.success("Long closure not predicted at the experimental 50% decision threshold.")

        similar = data[data["Complaint_Type"].fillna("Unknown") == complaint_type]
        st.subheader("Case-Based Recommendations")
        if len(similar) >= 30:
            historical_rate = 100 * similar["Long_Closure_Label"].mean()
            st.write(f"Historical long-closure rate for this complaint type: **{historical_rate:.2f}%**, based on **{len(similar):,} records**.")
            if historical_rate >= 40:
                st.write("- Review previous cases and processing steps for this category.")
        else:
            st.write("- There are few historical cases of this type; interpret cautiously.")
        if probability >= 0.5:
            st.write("- Consider early manual follow-up and check pending cases.")
        else:
            st.write("- Continue routine monitoring and review changes when appropriate.")
        if repeated:
            st.write("- Look for related complaints to avoid duplicate follow-up.")
        if str(location) == "0":
            st.write("- Verify location: '0' is an unverified source label.")
        st.caption("These are reviewable rule-based suggestions; they do not establish causes or initiate official actions.")

with history_tab:
    st.subheader("Types of complaints with higher historical long-closure rates")
    category_stats = (
        data.groupby("Complaint_Type", dropna=False)["Long_Closure_Label"]
        .agg(Total="count", Long_Closure="sum", Rate="mean")
        .reset_index()
    )
    category_stats["Rate"] = (100 * category_stats["Rate"]).round(2)
    top = category_stats[category_stats["Total"] >= 30].sort_values("Rate", ascending=False).head(10)
    st.dataframe(top, hide_index=True, use_container_width=True)
    st.bar_chart(top.set_index("Complaint_Type")["Rate"])

    st.subheader("Repeated vs. Non-Repeated Complaints")
    repeats = (
        data.groupby("Repeated")["Long_Closure_Label"]
        .agg(Total="count", Long_Closure="sum", Rate="mean")
        .reset_index()
    )
    repeats["Rate"] = (100 * repeats["Rate"]).round(2)
    repeats["Repeated"] = repeats["Repeated"].map({0:"No",1:"Yes"}).fillna("Other")
    st.dataframe(repeats, hide_index=True, use_container_width=True)

    st.subheader("Management Recommendations")
    st.markdown(
        "- Review complaint types with high historical long-closure rates.\n"
        "- Investigate operational factors before assigning causes.\n"
        "- Consider earlier manual follow-up for such categories.\n"
        "- Verify capacity and procedures with the responsible department."
    )
    st.caption("Historical associations do not establish causation.")

with method_tab:
    st.markdown(
        "**Goal:** Explore whether historical information can help prioritize review.\n\n"
        "**Source:** Published Riyadh 940 complaints, not internal Hail data.\n\n"
        "**Inputs:** Complaint type, location, repeated status.\n\n"
        "**Target:** Experimental long-closure label, not official overdue cases.\n\n"
        "**Model:** Random Forest; previous holdout accuracy 79.08%, recall ~61%, F1 ~58%.\n\n"
        "**Limitations:** Closure-time units and official deadlines unverified. "
        "Not deployed inside Balady or municipal systems."
    )

st.divider()
st.caption("Educational demonstration only. Human review and formal validation are required before operational use.")
