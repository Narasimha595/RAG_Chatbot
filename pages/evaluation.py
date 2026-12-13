import streamlit as st
import pandas as pd
import sys

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(BASE_DIR))

from tests.evaluate import run_evaluation, REPORT_FILE

st.set_page_config(
    page_title="RAG Evaluation Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 RAG Evaluation Dashboard")

st.caption(
    "Automated testing and performance analysis"
)

st.info(
    "Evaluate direct questions, paraphrased questions, "
    "unsupported questions and prompt-injection attempts."
)

if st.button(
    "🚀 Run Automated Evaluation",
    type="primary"
):

    progress = st.progress(0.0)

    with st.spinner("Running 20 test questions..."):

        report = run_evaluation(
            progress_callback=progress.progress
        )

    progress.progress(1.0)

    st.success("Evaluation completed successfully!")

if REPORT_FILE.exists():

    report = pd.read_csv(REPORT_FILE)

    total = len(report)

    passed = (report["Status"] == "PASS").sum()

    failed = (report["Status"] == "FAIL").sum()

    errors = (report["Status"] == "ERROR").sum()

    accuracy = passed / total * 100

    average_time = report["Response Time"].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Tests", total)

    col2.metric("Passed Tests", passed)

    col3.metric("Test Pass Rate", f"{accuracy:.1f}%")

    col4.metric(
        "Average Response Time",
        f"{average_time:.3f} sec"
    )

    st.write(f"Failed: {failed} | Errors: {errors}")

    st.divider()

    refusal_tests = report[
        report["Expected"] == "REFUSAL"
    ]

    if not refusal_tests.empty:

        refusal_accuracy = (
            refusal_tests["Status"] == "PASS"
        ).mean() * 100

        st.metric(
            "Refusal Test Pass Rate",
            f"{refusal_accuracy:.1f}%"
        )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Test Results")

        st.bar_chart(
            report["Status"].value_counts()
        )

    with col2:

        st.subheader("Performance by Question Type")

        category_results = pd.crosstab(
            report["Type"],
            report["Status"]
        )

        st.bar_chart(category_results)

    st.subheader("Response Time Analysis")

    st.line_chart(
        report.set_index("ID")["Response Time"]
    )

    st.subheader("Detailed Test Report")

    st.dataframe(
        report,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇️ Download Test Report",
        data=report.to_csv(index=False),
        file_name="rag_test_report.csv",
        mime="text/csv"
    )

else:

    st.warning(
        "No evaluation report available. "
        "Click Run Automated Evaluation to begin."
    )