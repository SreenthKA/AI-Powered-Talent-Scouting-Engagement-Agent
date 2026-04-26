from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.pipeline import run_pipeline

st.set_page_config(
    page_title="TalentScout — AI-Powered Talent Scouting",
    page_icon="🎯",
    layout="wide",
)

SAMPLE_JD = Path("samples/sample_jd.txt")


def _score_badge(label: str, value: float, color: str) -> str:
    return (
        f"<div style='padding:6px 12px;border-radius:8px;background:{color};"
        f"color:white;display:inline-block;margin-right:6px;font-weight:600;'>"
        f"{label}: {value:.1f}</div>"
    )


def render_jd_panel(parsed):
    with st.expander("📋 Parsed Job Description", expanded=True):
        c1, c2, c3 = st.columns(3)
        c1.metric("Role", parsed.role_family or "—")
        c1.metric("Seniority", parsed.seniority or "—")
        c2.metric("Experience",
                  f"{parsed.min_years or '?'}-{parsed.max_years or '?'} yrs")
        c2.metric("Work mode", parsed.work_mode or "—")
        c3.metric("Location", parsed.location or "—")
        if parsed.salary_min_usd:
            c3.metric("Band (USD)",
                      f"${parsed.salary_min_usd:,} – ${parsed.salary_max_usd:,}")
        st.markdown("**Required skills:** "
                    + ", ".join(f"`{s}`" for s in parsed.required_skills))
        if parsed.nice_to_have_skills:
            st.markdown("**Nice to have:** "
                        + ", ".join(f"`{s}`" for s in parsed.nice_to_have_skills))


def render_shortlist_table(shortlist):
    rows = []
    for e in shortlist:
        rows.append({
            "Rank": e.rank,
            "Candidate": e.candidate["name"],
            "Title": e.candidate["title"],
            "YoE": e.candidate["years_experience"],
            "Location": e.candidate["location"],
            "Match": round(e.match_score, 1),
            "Interest": round(e.interest_score, 1),
            "Final": round(e.final_score, 1),
            "Persona": e.candidate["persona"].replace("_", " "),
        })
    df = pd.DataFrame(rows)
    st.dataframe(
        df,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Match": st.column_config.ProgressColumn(
                "Match", min_value=0, max_value=100, format="%.1f"),
            "Interest": st.column_config.ProgressColumn(
                "Interest", min_value=0, max_value=100, format="%.1f"),
            "Final": st.column_config.ProgressColumn(
                "Final", min_value=0, max_value=100, format="%.1f"),
        },
    )


def render_candidate_card(entry):
    cand = entry.candidate
    with st.expander(
        f"#{entry.rank} · {cand['name']} — {cand['title']}  "
        f"(Final {entry.final_score:.1f})",
        expanded=(entry.rank == 1),
    ):
        c1, c2, c3 = st.columns(3)
        c1.markdown(f"**Company:** {cand['current_company']}")
        c1.markdown(f"**Location:** {cand['location']}")
        c2.markdown(f"**Experience:** {cand['years_experience']} years "
                    f"({cand['seniority']})")
        c2.markdown(f"**Availability:** {cand['availability_weeks']} weeks")
        c3.markdown(f"**Expected comp:** ${cand['expected_salary_usd']:,}")
        c3.markdown(
            _score_badge("Match", entry.match_score, "#2563eb")
            + _score_badge("Interest", entry.interest_score, "#9333ea")
            + _score_badge("Final", entry.final_score, "#059669"),
            unsafe_allow_html=True,
        )

        tabs = st.tabs(["🧠 Why matched", "💬 Conversation", "📊 Interest signals"])

        with tabs[0]:
            st.markdown(
                f"**Matched required skills:** "
                + ", ".join(f"✅ `{s}`" for s in entry.match.matched_required)
            )
            if entry.match.missing_required:
                st.markdown(
                    "**Missing required:** "
                    + ", ".join(f"⚠️ `{s}`" for s in entry.match.missing_required)
                )
            breakdown_rows = [
                {
                    "Component": b.component,
                    "Points": round(b.weighted_points, 2),
                    "Score (0-1)": round(b.score_0_1, 2),
                    "Reasoning": b.reasoning,
                }
                for b in entry.match.breakdown
            ]
            st.dataframe(pd.DataFrame(breakdown_rows), hide_index=True,
                         use_container_width=True)

        with tabs[1]:
            for t in entry.conversation.turns:
                who = "🧑‍💼 Recruiter" if t.speaker == "recruiter" \
                    else f"🧑‍💻 {cand['name'].split()[0]}"
                st.markdown(f"**{who}:** {t.message}")

        with tabs[2]:
            st.markdown(f"**Interest score:** {entry.interest_score:.1f}/100")
            st.markdown(f"**Reasoning:** {entry.interest.reasoning}")
            if entry.interest.self_rating is not None:
                st.markdown(
                    f"**Self-reported rating:** {entry.interest.self_rating}/10"
                )
            c1, c2, c3 = st.columns(3)
            c1.metric("Positive signals", len(entry.interest.positive_hits))
            c2.metric("Negative signals", len(entry.interest.negative_hits))
            c3.metric("Hedge signals", len(entry.interest.hedge_hits))
            if entry.interest.positive_hits:
                st.caption("✅ " + ", ".join(entry.interest.positive_hits))
            if entry.interest.negative_hits:
                st.caption("❌ " + ", ".join(entry.interest.negative_hits))
            if entry.interest.hedge_hits:
                st.caption("🤔 " + ", ".join(entry.interest.hedge_hits))


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------

st.title("🎯 TalentScout")
st.caption(
    "AI-powered talent scouting & engagement. Paste a Job Description, and "
    "get a ranked, explainable shortlist with simulated candidate outreach."
)

with st.sidebar:
    st.header("⚙️ Pipeline settings")
    engage_top_k = st.slider("Candidates to engage", 5, 25, 10)
    final_top_k = st.slider("Shortlist size", 3, 15, 5)
    st.divider()
    st.markdown(
        "**How it works**\n\n"
        "1. JD parsed into structured fields\n"
        "2. 200 synthetic candidates scored on fit\n"
        "3. Top-N engaged via simulated conversation\n"
        "4. Interest assessed from responses\n"
        "5. Blended final score ranks the shortlist"
    )

col_a, col_b = st.columns([1, 1])
with col_a:
    st.subheader("📄 Job Description")
    default_jd = SAMPLE_JD.read_text(encoding="utf-8") if SAMPLE_JD.exists() else ""
    jd_text = st.text_area("Paste JD below:", value=default_jd, height=340)
    run_btn = st.button("🚀 Run TalentScout", type="primary",
                        use_container_width=True)

with col_b:
    st.subheader("🎬 Output")
    if run_btn and jd_text.strip():
        with st.spinner("Scouting candidates…"):
            result = run_pipeline(
                jd_text,
                engage_top_k=engage_top_k,
                final_top_k=final_top_k,
            )
        st.success(
            f"Scored {result.pool_size} candidates, "
            f"engaged with {result.engaged_count}, "
            f"shortlisted {len(result.shortlist)}."
        )
        render_jd_panel(result.parsed_jd)
        st.subheader("🏆 Ranked shortlist")
        render_shortlist_table(result.shortlist)
        st.download_button(
            "⬇️ Download full JSON",
            data=json.dumps(result.to_dict(), indent=2, default=str),
            file_name="shortlist.json",
            mime="application/json",
            use_container_width=True,
        )
        st.divider()
        st.subheader("🔍 Detailed candidate cards")
        for e in result.shortlist:
            render_candidate_card(e)
    else:
        st.info("Paste a JD on the left and click **Run TalentScout**.")
