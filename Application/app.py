import os
import pandas as pd
import streamlit as st
import plotly.express as px

from Inference import make_predictions

st.set_page_config(
    page_title="FLAI",
    layout="wide"
)

st.title("Flare Anomaly Index (FLAI)")

# ------------------------------------------------
# Colours
# ------------------------------------------------

CLASS_COLOURS = {
    "normal": "green",
    "weak anomalies": "yellow",
    "moderate anomalies": "orange",
    "strong anomalies": "red",
    "extreme anomalies": "purple",
}

CLASS_LABELS = {
    "normal": "🟢 normal",
    "weak anomalies": "🟡 weak anomalies",
    "moderate anomalies": "🟠 moderate anomalies",
    "strong anomalies": "🔴 strong anomalies",
    "extreme anomalies": "🟣 extreme anomalies",
}

# ------------------------------------------------
# Session state initialisation
# ------------------------------------------------

if "preds" not in st.session_state:
    st.session_state.preds = None

# ------------------------------------------------
# Input
# ------------------------------------------------

path = st.text_input(
    "Path to folder containing flare CSV files",
    placeholder="Example: /home/user/flares"
)

# ------------------------------------------------
# Detection button
# ------------------------------------------------

if st.button("Detect"):

    if not path:
        st.error("Please provide a folder path.")
        st.stop()

    if not os.path.exists(path):
        st.error("Path does not exist.")
        st.stop()

    with st.spinner("Running anomaly detection..."):
        preds = make_predictions(path)

    if preds.empty:
        st.error("No flares found.")
        st.stop()

    preds["crit"] = preds["crit"].round(3)
    preds["class_label"] = preds["class"].map(CLASS_LABELS)

    st.session_state.preds = preds


# ------------------------------------------------
# If predictions exist, show UI
# ------------------------------------------------

if st.session_state.preds is not None:

    preds = st.session_state.preds

    st.success(f"Loaded {len(preds)} flare files.")

    # ----------------------------
    # Filtering
    # ----------------------------

    st.subheader("Filter results")

    classes = st.multiselect(
        "Filter by anomaly class",
        options=list(CLASS_COLOURS.keys()),
        default=list(CLASS_COLOURS.keys())
    )

    filtered = preds[preds["class"].isin(classes)]

    if filtered.empty:
        st.warning("No flares match the selected filter.")
        st.stop()

    # ----------------------------
    # Table
    # ----------------------------

    st.subheader("Detection results")

    display_df = filtered[["Files", "crit", "class_label", "Figs"]]
    
    st.dataframe(
        display_df,
        column_config={
            "Files": "File",
            "crit": st.column_config.NumberColumn("FLAI"),
            "class_label": "Class",
            "Figs": st.column_config.LineChartColumn(
                "Flare profile",
                width="large"
            )
        },
        hide_index=True,
        use_container_width=True
    )

    # ----------------------------
    # CSV download
    # ----------------------------

    csv = preds.drop(columns=["Figs"]).to_csv(index=False)

    st.download_button(
        label="Download results as CSV",
        data=csv,
        file_name="predictions.csv",
        mime="text/csv"
    )

    # ----------------------------
    # Flare viewer
    # ----------------------------

    st.subheader("Inspect flare")

    selected = st.selectbox(
        "Select flare",
        filtered["Files"].tolist(),
        index=0
    )

    row = filtered.loc[filtered["Files"] == selected].iloc[0]

    flare = row["Figs"]

    fig = px.line(
        y=flare,
        labels={"x": "Time index", "y": "Flux"},
        title=f"{row['Files']} — {row['class']}"
    )

    fig.update_traces(
        line_color=CLASS_COLOURS[row["class"]],
        line_width=2
    )

    fig.update_layout(
        template="plotly_white",
        height=500
    )

    st.plotly_chart(fig, use_container_width=True)

    # ----------------------------
    # Score distribution
    # ----------------------------

    st.subheader("FLAI score distribution")

    hist = px.histogram(
        preds,
        x="crit",
        nbins=40,
        title="Distribution of anomaly scores"
    )

    hist.update_layout(template="plotly_white")

    st.plotly_chart(hist, use_container_width=True)


