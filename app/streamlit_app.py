"""SafeStay demo: pick a flagged message, see what the investigator sees.

    uv run streamlit run app/streamlit_app.py

Runs from saved files only (memo cache + reports): no LLM calls, no cost.
The detector runs live on the selected message (local model, milliseconds).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so "detect" and "app" import from the repo root

from app.data import (conversation, load_cases, load_rules, read_json, read_text,  # noqa: E402
                      rule_id, test_rows)

st.set_page_config(page_title="SafeStay: scam case review", page_icon="🛡️", layout="wide")


@st.cache_resource
def detector():
    from detect.detector import Detector
    return Detector.load()


@st.cache_resource
def retriever():
    from copilot.retrieve import RuleRetriever
    return RuleRetriever()


SHORT = {"contact_sharing": "contact", "off_platform_payment": "payment", "phishing_link": "phishing", "legit": "legit"}


@st.cache_data
def data():
    return load_cases(), load_rules(), test_rows()


cases, rules, tests = data()
page = st.sidebar.radio("Page", ["Case review", "Headline numbers", "Known limits"])
st.sidebar.caption("Synthetic data only. The copilot recommends; a human decides.")


# --------------------------------------------------------------------------- case review
def case_review() -> None:
    st.title("🛡️ SafeStay: case review")
    if not cases:
        st.error("No memos found. Run: uv run python -m eval.run_all")
        return

    def label(mid: str) -> str:
        m = cases[mid]
        return f"{mid}  ·  {m.get('language', '')}  ·  memo: {m.get('memo_action', '?')}"

    mid = st.selectbox("Flagged message", sorted(cases), format_func=label)
    show_truth = st.sidebar.toggle("Show answer key", value=False)
    m = cases[mid]
    row = tests.get(mid, {})
    memo = m.get("memo") or {}

    left, right = st.columns([5, 7], gap="large")

    # ---- left: conversation + detector
    with left:
        st.subheader("Conversation (up to the flagged message)")
        msgs = conversation(m)
        for i, x in enumerate(msgs):
            flagged = i == len(msgs) - 1
            who = "🏠 host" if x.get("sender_role") == "host" else "🧳 guest"
            with st.chat_message("assistant" if x.get("sender_role") == "host" else "user"):
                st.markdown(f"**{who}** · _{x.get('booking_status', '')}_" + ("  🚩 **flagged**" if flagged else ""))
                st.write(x.get("text", ""))

        st.subheader("Detector")
        if row:
            d = detector().predict(row["text"], row["sender_role"], row["booking_status"])
            c1, c2, c3 = st.columns(3)
            c1.metric("Scam score", f"{d['scam_score']:.2f}")
            c2.metric("Label", SHORT.get(d["label"], d["label"]))
            c3.metric("Action", d["action"])
            st.caption(f"Review if score ≥ {detector().allow_below}. Never auto-blocks: a human decides.")
            ev = {k: v for k, v in (d.get("evidence") or {}).items() if v}
            if ev:
                st.markdown("**Evidence found:** " + "; ".join(f"{k}: `{', '.join(map(str, v))}`" for k, v in ev.items()))
            else:
                st.markdown("**Evidence found:** none: flagged on wording only (weaker)")
        if show_truth:
            st.info(f"Answer key: **{m.get('true_label', '?')}**")

    # ---- right: rules + memo + checks
    with right:
        st.subheader("Policy rules shown to the copilot")
        cited = {rule_id(r) for r in m.get("memo_rules", [])}
        via = {}
        if row:   # same retriever as the pipeline, so we can show WHY each rule was shown
            d0 = detector().predict(row["text"], row["sender_role"], row["booking_status"])
            via = {h["rule_id"]: h.get("via", "") for h in retriever().search(row["text"], d0["label"], d0.get("evidence"))}
        rows = []
        for r in m.get("retrieved_rules", []):
            rid = rule_id(r)
            rows.append({"rule": rid,
                         "found via": (r.get("via") if isinstance(r, dict) and r.get("via") else via.get(rid, "")),
                         "cited in memo": "yes" if rid in cited else "",
                         "rule says": rules.get(rid, {}).get("check") or rules.get(rid, {}).get("text", "")[:120]})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("'text' = matched the message words; 'label' = added because the detector's label points to that rule family.")

        st.subheader("Investigation memo")
        a, b = st.columns(2)
        a.metric("Recommended action", str(memo.get("recommended_action", m.get("memo_action", "?"))))
        b.metric("Risk", str(memo.get("risk_level", "?")))
        if memo.get("confidence_basis"):
            st.caption(f"Confidence basis: {memo['confidence_basis']}")

        st.markdown("**Sentences, each fact-checked**")
        for c in m.get("verdicts", []):
            icon, note = c["display"]
            src = c.get("source", "")
            text = c.get("text", "")
            if note == "not verified":
                st.markdown(f"{icon} <span style='color:grey'>{text}</span>  "
                            f"<span style='color:grey;font-size:0.8em'>({src}, not verified)</span>",
                            unsafe_allow_html=True)
            else:
                st.markdown(f"{icon} {text}  <span style='color:grey;font-size:0.8em'>({src})</span>",
                            unsafe_allow_html=True)
            if show_truth and c.get("human_label") is not None:
                st.caption(f"   human label: {'true' if c['human_label'] else 'FALSE'}")
        st.caption("✅ supported · ❓ unsupported · ❌ contradicted · ⚪ summary sentence the checker could not confirm")

        if memo.get("open_questions"):
            st.markdown("**Open questions for the investigator**")
            for q in memo["open_questions"]:
                st.markdown(f"- {q}")
        if m.get("problems") or (m.get("attempts") or 1) > 1:
            st.warning(f"Memo needed {m.get('attempts')} attempt(s); remaining problems: {m.get('problems') or 'none'}")

        with st.expander("Raw memo JSON"):
            st.json(memo)


# --------------------------------------------------------------------------- headline numbers
def headline() -> None:
    st.title("📊 Headline numbers")
    man = read_json("reports/run_manifest.json")
    if man:
        st.caption(f"Reproduce: `uv run python -m eval.run_all` · commit {man.get('git_commit')}"
                   f"{' (dirty)' if man.get('git_dirty') else ''} · run {man.get('started_utc')}")

    costs = read_json("reports/ch4_costs.json")
    if costs:
        st.subheader("Per 10,000 messages at a 1% fraud rate")
        r = costs["by_review_miss_rate"].get("0.0") or next(iter(costs["by_review_miss_rate"].values()))
        a, b, c, d = st.columns(4)
        a.metric("Review queue", f"{r['detector_plus_copilot']['queue']:,.0f}")
        b.metric("Reviewer hours", f"{r['detector_plus_copilot']['review_hours']:,.0f}",
                 delta=f"-{r['copilot_saves_hours']:,.0f} with memo", delta_color="inverse")
        c.metric("Copilot saves", f"₹{r['copilot_saves_rs']:,.0f}")
        d.metric("Queue precision", f"{r['detector_plus_copilot']['queue_precision']:.1%}")
        table = []
        for miss, v in costs["by_review_miss_rate"].items():
            for name, key in [("no system", "no_system"), ("detector + human", "detector_only"),
                              ("detector + copilot", "detector_plus_copilot")]:
                s = v[key]
                table.append({"reviewer miss rate": f"{float(miss):.0%}", "setup": name, "queue": round(s["queue"]),
                              "hours": round(s["review_hours"]), "scams missed": round(s["missed_scams"], 1),
                              "total ₹": f"{s['total']:,.0f}"})
        st.dataframe(pd.DataFrame(table), hide_index=True)
        with st.expander("Assumptions (edit in eval/costs.py)"):
            st.json(costs.get("assumptions", {}))

    slices = read_text("reports/ch4_slices.md")
    if slices:
        st.subheader("Where it fails: slices")
        st.markdown(slices)


# --------------------------------------------------------------------------- limits
LIMITS = """
- **Synthetic data only.** Identifiers are realistic but fictional; no real platform data.
- **Small samples:** 100-row test sets, 14 memos, 47 checked sentences. Read counts, not percentages.
- **Queue precision is ~2.5%** at a 1% fraud rate: most reviews are still normal messages. Hard negatives
  (legit messages that look risky) are the biggest source of false alarms.
- **Hinglish is the weak spot:** more memo errors, and a fine-tuned multilingual encoder lost to char TF-IDF on
  Romanized Hinglish.
- **The checker has many false alarms** on summary sentences, so those are shown grey as "not verified".
- **Test set 2 comes from the same generator** as the new training data, so its score is optimistic;
  the honest headline is test 1 with synthetic clues removed.
- Some fixes (retrieval label net, hedge guard) were designed after looking at test errors.
- Claim labels were drafted by an AI assistant and checked by a human; a few are marked UNSURE.
"""


def limits() -> None:
    st.title("⚠️ Known limits")
    st.markdown(LIMITS)


{"Case review": case_review, "Headline numbers": headline, "Known limits": limits}[page]()
