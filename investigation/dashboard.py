import csv
import io
import json

import streamlit as st

from .analysis import pool
from .director import Archive, report, run


def show():
    st.header("Evidence investigation")
    st.caption(
        "Search terms go to academic indexes. Passages and questions go to your configured models. Runs are stored on this server."
    )
    question = st.text_area("Question", max_chars=1000)
    rounds = st.slider("Additional rounds", 1, 8, 2)
    width = st.slider("Papers per round", 1, 10, 3)
    seeds = (st.session_state.get("results") or {}).get("papers", [])
    use_review = bool(seeds) and st.checkbox(
        f"Include {len(seeds)} papers from the last review in first-round screening"
    )
    web = st.checkbox("Include Brave web leads")
    key = st.text_input("Saved run ID (optional)")
    redirect = st.text_input("Override next search (optional)", max_chars=500)
    status = st.empty()
    if st.button("Load saved investigation"):
        try:
            st.session_state.investigation = Archive().load(key)
        except KeyError:
            st.error("Unknown run")
    if st.button("Investigate or continue"):
        try:
            if key and not question:
                question = Archive().load(key)["question"]
            st.session_state.investigation = run(
                question,
                rounds,
                width,
                resume=key or None,
                redirect=redirect,
                seeds=seeds if use_review else (),
                web=web,
                progress=status.text,
            )
            status.empty()
        except (ValueError, KeyError) as exc:
            st.error(str(exc))
    s = st.session_state.get("investigation")
    if s:
        st.code(s["id"])
        st.text(report(s))
        st.dataframe(
            [{"origin": a, "relation": b, "target": c} for a, b, c in s["edges"]]
        )
        with st.expander("Review decisions and search history"):
            st.json(s["rounds"])
        st.download_button(
            "Evidence archive", json.dumps(s, indent=2), "investigation.json"
        )
        st.download_button("Report", report(s), "report.txt")
    st.subheader("Random-effects analysis")
    st.caption(
        "Provide independent estimates of the same outcome on one scale. Use standard errors, not standard deviations. Small samples can give unreliable intervals."
    )
    file = st.file_uploader("CSV with study,effect,se columns", type=["csv"])
    if file:
        try:
            result = pool(
                list(csv.DictReader(io.StringIO(file.getvalue().decode("utf-8-sig"))))
            )
            st.json(result)
            st.download_button(
                "Analysis with inputs", json.dumps(result), "analysis.json"
            )
        except (KeyError, ValueError, TypeError, AttributeError, csv.Error) as exc:
            st.error(str(exc))
