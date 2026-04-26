from __future__ import annotations

import unittest
from typing import Dict, List

from webapp import chat_engine as ce


# ---- Fixtures -------------------------------------------------------------

SAMPLE_JD_TEXT = """Senior ML Engineer
Location: Bangalore (Hybrid)
Required: Python, PyTorch, MLOps
Nice to have: LangChain
Compensation: $120,000 - $160,000
"""

JD_RECORD = {
    "jd_id": "JD-TEST-1",
    "title": "Senior ML Engineer",
    "raw_text": SAMPLE_JD_TEXT,
    "parsed": {
        "title": "Senior ML Engineer",
        "seniority": "Senior",
        "location": "Bangalore",
        "work_mode": "hybrid",
        "min_years": 5,
        "max_years": 8,
        "required_skills": ["Python", "PyTorch", "MLOps"],
        "nice_to_have_skills": ["LangChain"],
        "salary_min_usd": 120_000,
        "salary_max_usd": 160_000,
    },
}

CANDIDATE = {
    "candidate_id": "C-ML-1",
    "id": "C-ML-1",
    "name": "Aisha Khan",
    "title": "ML Engineer",
    "role_family": "ML Engineer",
    "seniority": "Senior",
    "years_experience": 6,
    "current_company": "Acme AI",
    "location": "Bangalore, India",
    "skills": ["Python", "PyTorch", "MLOps", "LangChain"],
    "persona": "open_to_opportunities",
    "summary": "Senior MLE",
    "expected_salary_usd": 140_000,
    "availability_weeks": 4,
    "email": "aisha@example.com",
}


# A scripted sequence of LLM responses, one per recruiter turn.
# Each entry is the JSON dict that the LLM would return from analyse_turn.
SCRIPTED_TURNS: List[Dict] = [
    # Turn 1 — opening. Candidate said "hi, happy to chat".
    {
        "extracted": {},
        "current_phase_answered": True,
        "is_explicit_decline": False,
        "candidate_signalled_no_more_questions": False,
        "next_phase": "motivation",
        "reply": "Hey Aisha — thanks for jumping on. Curious, what'd make a move feel exciting right now?",
    },
    # Turn 2 — motivation captured.
    {
        "extracted": {"motivation": "scope and modern ML stack"},
        "current_phase_answered": True,
        "is_explicit_decline": False,
        "candidate_signalled_no_more_questions": False,
        "next_phase": "tech_fit",
        "reply": "Love that. Quick technical one — of Python and PyTorch, where are you strongest? What's the trickiest thing you've shipped?",
    },
    # Turn 3 — tech_fit summary recorded.
    {
        "extracted": {
            "tech_fit_summary": "Shipped a low-latency PyTorch ranker; deep on training infra.",
        },
        "current_phase_answered": True,
        "is_explicit_decline": False,
        "candidate_signalled_no_more_questions": False,
        "next_phase": "logistics",
        "reply": "Solid. Quick logistics now — what's your current notice period, and rough comp expectations?",
    },
    # Turn 4 — only TWO of three logistics slots returned. The state machine
    # MUST refuse to advance to self_rating because relocation is still null.
    {
        "extracted": {
            "notice_period": "2 months",
            "compensation": "$150k base",
        },
        "current_phase_answered": True,   # LLM thinks it's done…
        "is_explicit_decline": False,
        "candidate_signalled_no_more_questions": False,
        "next_phase": "self_rating",       # …and wants to advance — gate must block.
        "reply": "Got it — 2 months and around $150k. And on location: this one's hybrid in Bangalore, would you be up for that?",
    },
    # Turn 5 — relocation answered. Now logistics is complete.
    {
        "extracted": {"relocation": "willing"},
        "current_phase_answered": True,
        "is_explicit_decline": False,
        "candidate_signalled_no_more_questions": False,
        "next_phase": "self_rating",
        "reply": "Great. Last quick gut check — overall fit 1-10? And on Python, PyTorch, MLOps how would you self-rate each?",
    },
    # Turn 6 — overall AND skill ratings captured.
    {
        "extracted": {
            "interest_rating": 8,
            "new_skill_ratings": [
                {"skill": "Python", "rating": "9/10", "note": "daily driver"},
                {"skill": "PyTorch", "rating": "8/10", "note": "trained 100M-param models"},
                {"skill": "MLOps", "rating": "7/10", "note": "Kubeflow + MLflow"},
            ],
            "new_positive_signals": ["strong overall self-rating"],
        },
        "current_phase_answered": True,
        "is_explicit_decline": False,
        "candidate_signalled_no_more_questions": False,
        "next_phase": "candidate_qa",
        "reply": "Awesome. Any questions about the role, team, or anything else before we wrap?",
    },
    # Turn 7 — candidate asks a question. NOT closed yet.
    {
        "extracted": {
            "new_candidate_questions": ["What's the team size and reporting line?"],
        },
        "current_phase_answered": True,
        "is_explicit_decline": False,
        "candidate_signalled_no_more_questions": False,
        "next_phase": "candidate_qa",
        "reply": "Team's around 8 engineers; you'd report into the ML lead. Anything else?",
    },
    # Turn 8 — candidate signals done. NOW we can close.
    {
        "extracted": {},
        "current_phase_answered": True,
        "is_explicit_decline": False,
        "candidate_signalled_no_more_questions": True,
        "next_phase": "closed",
        "reply": "Perfect — really enjoyed the chat ✨. I'll loop the hiring team in.",
    },
]

# Candidate utterances paired with the recruiter turn that follows.
CANDIDATE_UTTERANCES = [
    "Hi! Yeah, happy to chat — got 10 mins.",
    "Honestly, I want bigger scope and a modern ML stack — that's the dream.",
    "Strongest in PyTorch. Shipped a low-latency ranker for prod traffic last quarter.",
    "Notice is 2 months. Looking around $150k base.",
    "Yep, Bangalore hybrid is fine — I'm already there.",
    "Overall I'd say 8. Python 9, PyTorch 8, MLOps 7.",
    "Yeah — what's the team size? And who would I report into?",
    "No, that's all I had — thanks!",
]


class StubAnalyseTurn:
    """Replays SCRIPTED_TURNS in order each time analyse_turn is called."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def __call__(self, jd_record, candidate, messages, state):
        if self.calls >= len(self.script):
            # Past the script — return None (forces deterministic fallback).
            return None
        out = self.script[self.calls]
        self.calls += 1
        return out


# ---- Test ----------------------------------------------------------------

class TestMandatoryScreening(unittest.TestCase):
    def setUp(self):
        # Patch analyse_turn with our scripted stub.
        self._orig = ce.analyse_turn
        self.stub = StubAnalyseTurn(SCRIPTED_TURNS)
        ce.analyse_turn = self.stub

    def tearDown(self):
        ce.analyse_turn = self._orig

    def _classify_pending(self, *args, **kwargs):
        """Stand-in for classify_interest that always returns PENDING — we
        only care about the agent's CLOSE decision, not interest score."""
        return ce.InterestResult(
            status="PENDING", score=50.0, reason="stub",
            self_rating=None, positive_hits=[], negative_hits=[], source="rule-based",
        )

    def test_full_screening_coverage_and_closure_gate(self):
        messages: List[Dict] = []
        state = ce.blank_state()
        close_decisions = []

        for i, cand_text in enumerate(CANDIDATE_UTTERANCES):
            # Candidate sends a message
            messages.append({"sender": "candidate", "content": cand_text})
            # Recruiter agent produces a reply + new state
            reply, state = ce.next_recruiter_message(
                JD_RECORD, CANDIDATE, messages, state,
            )
            self.assertTrue(reply, f"empty reply at turn {i+1}")
            messages.append({"sender": "recruiter", "content": reply})

            # Test the close gate after every turn.
            closed = ce.should_agent_close(state, self._classify_pending())
            close_decisions.append((i + 1, state.get("phase"), closed))

            # ---- Critical assertions about the gate ----
            extracted = state["extracted"]
            missing = ce._missing_mandatory_slots(state)
            if missing:
                self.assertFalse(
                    closed,
                    f"Agent tried to close at turn {i+1} with missing slots: {missing}",
                )

        # ---- After all 8 turns the chat MUST be closeable ----
        final_closed = ce.should_agent_close(state, self._classify_pending())
        self.assertTrue(final_closed,
                        f"Chat should close at end. State: {state}")

        # ---- Every mandatory slot is captured ----
        e = state["extracted"]
        self.assertEqual(e["notice_period"], "2 months")
        self.assertIn("$150k", e["compensation"])
        self.assertEqual(e["relocation"], "willing")
        self.assertEqual(e["interest_rating"], 8)
        self.assertGreaterEqual(len(e["skill_ratings"]), 1)
        # Skill names from JD-required list
        rated_skills = {r["skill"].lower() for r in e["skill_ratings"]}
        self.assertIn("python", rated_skills)
        self.assertIn("pytorch", rated_skills)
        self.assertIn("mlops", rated_skills)

        # ---- Phase history shows the full ordered flow ----
        # (history records the phases we LEFT, in order.)
        history = state["phase_history"]
        # We expect to have walked through opening → motivation → tech_fit
        # → logistics → self_rating → candidate_qa.
        self.assertEqual(
            history[:5],
            ["opening", "motivation", "tech_fit", "logistics", "self_rating"],
        )

        # ---- Specifically: at turn 4 (only 2/3 logistics filled) the gate
        # MUST have refused to advance to self_rating. The state at the end
        # of turn 4 should still be 'logistics'.
        turn_4_phase = close_decisions[3][1]
        self.assertEqual(
            turn_4_phase, "logistics",
            f"State machine advanced past logistics with relocation missing. "
            f"close_decisions={close_decisions}",
        )
        self.assertFalse(close_decisions[3][2])  # still NOT closed

    # ---------------------------------------------------------------
    # New: JD-question handling, one-question rule, closing-prose safety
    # ---------------------------------------------------------------

    def test_jd_question_pauses_screening_and_does_not_advance_phase(self):
        """Case 1: candidate asks a JD question mid-screening.
        Agent must answer (not advance phase) AND not increment clarify_count
        (because the candidate isn't avoiding screening — they're engaging).
        """
        # Patch analyse_turn to simulate the LLM correctly handling a
        # JD question: replies with an answer + soft re-ask; flags it.
        original = ce.analyse_turn
        try:
            ce.analyse_turn = lambda jd, c, msgs, st: {
                "extracted": {},
                "is_candidate_asking_jd_question": True,
                "screening_question_asked": None,
                "current_phase_answered": False,
                "is_explicit_decline": False,
                "candidate_signalled_no_more_questions": False,
                "next_phase": "logistics",
                "reply": "Good question — the team's about 8 engineers. "
                         "Now back to it: what's your current notice period?",
            }
            state = ce.blank_state()
            state["phase"] = "logistics"
            state["clarify_count"]["logistics"] = 0
            messages = [
                {"sender": "recruiter",
                 "content": "Quick logistics one — what's your notice period?"},
                {"sender": "candidate",
                 "content": "Before that, how big is the team?"},
            ]
            reply, new_state = ce.next_recruiter_message(
                JD_RECORD, CANDIDATE, messages, state,
            )
            # Phase did NOT advance.
            self.assertEqual(new_state["phase"], "logistics")
            # clarify_count did NOT increment (candidate engaged, didn't dodge).
            self.assertEqual(new_state["clarify_count"]["logistics"], 0)
            # JD question counter incremented.
            self.assertEqual(new_state["jd_questions_answered"], 1)
            # The reply contains an answer.
            self.assertIn("8 engineers", reply.lower().replace("-", " ").replace("eight", "8"))
        finally:
            ce.analyse_turn = original

    def test_one_question_at_a_time_in_logistics_fallback(self):
        """Case 2: deterministic fallback asks exactly one question per turn
        across the three logistics slots."""
        # Force LLM unavailable by stubbing analyse_turn to return None.
        original = ce.analyse_turn
        try:
            ce.analyse_turn = lambda *a, **k: None
            state = ce.blank_state()
            messages: List[Dict] = []
            replies: List[str] = []
            for _ in range(6):
                messages.append({"sender": "candidate", "content": "ok"})
                reply, state = ce.next_recruiter_message(
                    JD_RECORD, CANDIDATE, messages, state,
                )
                messages.append({"sender": "recruiter", "content": reply})
                replies.append(reply)

            # Identify the logistics turns: indices 3, 4, 5 (notice/comp/relocation).
            logistics_replies = replies[3:6]
            for r in logistics_replies:
                # Each reply must contain exactly ONE '?'.
                self.assertEqual(
                    r.count("?"), 1,
                    f"Logistics reply must have exactly one question: {r!r}",
                )
            # And they must cover the three slots in order.
            self.assertIn("notice", logistics_replies[0].lower())
            self.assertIn("comp",   logistics_replies[1].lower())
            # third one is location/hybrid
            self.assertTrue(
                any(k in logistics_replies[2].lower()
                    for k in ("hybrid", "relocat", "bangalore", "remote", "onsite")),
                f"Expected relocation question, got: {logistics_replies[2]!r}",
            )
        finally:
            ce.analyse_turn = original

    def test_closing_prose_with_missing_slots_is_redirected(self):
        """Case 5: LLM produces a goodbye-flavoured reply while mandatory
        slots are still missing. The safety net replaces it with a question
        targeting the next missing slot — no infinite goodbye loop."""
        original = ce.analyse_turn
        try:
            # LLM hallucinates a wrap-up while only motivation is captured.
            ce.analyse_turn = lambda jd, c, msgs, st: {
                "extracted": {},
                "is_candidate_asking_jd_question": False,
                "screening_question_asked": None,
                "current_phase_answered": False,
                "is_explicit_decline": False,
                "candidate_signalled_no_more_questions": False,
                "next_phase": "closed",
                "reply": "Thanks for the great chat — I'll loop in our hiring "
                         "team and circle back with concrete next steps. Talk soon!",
            }
            state = ce.blank_state()
            state["phase"] = "logistics"
            state["extracted"]["motivation"] = "wants bigger scope"
            messages = [
                {"sender": "candidate", "content": "Thanks for chatting!"},
            ]
            reply, new_state = ce.next_recruiter_message(
                JD_RECORD, CANDIDATE, messages, state,
            )
            # The visible reply must NOT be the goodbye text.
            self.assertNotIn("loop in", reply.lower())
            self.assertNotIn("circle back", reply.lower())
            # It must redirect to the next missing slot — notice_period.
            self.assertIn("notice", reply.lower())
            # State must NOT be closeable.
            self.assertFalse(ce.should_agent_close(
                new_state,
                ce.InterestResult(status="PENDING", score=0, reason="",
                                  self_rating=None, positive_hits=[],
                                  negative_hits=[], source="rule-based"),
            ))
        finally:
            ce.analyse_turn = original

    def test_force_close_when_llm_says_closed_and_slots_filled(self):
        """Case: candidate signal is implicit ('no, that's all') AND mandatory
        slots are filled AND LLM emits next_phase=closed. qa_done flips
        automatically — no infinite tail."""
        state = ce.blank_state()
        state["phase"] = "candidate_qa"
        state["extracted"].update({
            "notice_period": "1 month",
            "compensation": "$140k",
            "relocation": "willing",
            "interest_rating": 8,
            "skill_ratings": [{"skill": "Python", "rating": "9/10"}],
        })
        # Candidate said "no, that's all" — no question mark.
        messages = [
            {"sender": "recruiter", "content": "Anything else?"},
            {"sender": "candidate", "content": "no, that's all thanks"},
        ]
        # LLM forgets to set candidate_signalled_no_more_questions=true but
        # does set next_phase=closed.
        parsed = {
            "extracted": {},
            "is_candidate_asking_jd_question": False,
            "screening_question_asked": None,
            "current_phase_answered": True,
            "is_explicit_decline": False,
            "candidate_signalled_no_more_questions": False,  # missed!
            "next_phase": "closed",
            "reply": "Perfect — really enjoyed the chat ✨.",
        }
        new_state = ce._apply_turn(state, parsed, messages)
        self.assertTrue(new_state["qa_done"],
                        "qa_done should auto-flip when LLM says closed + "
                        "slots filled + no candidate question")

    def test_questions_asked_tracker_populates(self):
        """The state machine records each screening question the recruiter
        actually posed, so the admin can see what's been asked."""
        state = ce.blank_state()
        state["phase"] = "logistics"
        parsed = {
            "extracted": {"notice_period": "2 weeks"},
            "is_candidate_asking_jd_question": False,
            "screening_question_asked": "what's your current notice period?",
            "current_phase_answered": False,
            "is_explicit_decline": False,
            "candidate_signalled_no_more_questions": False,
            "next_phase": "logistics",
            "reply": "what's your current notice period?",
        }
        messages = [{"sender": "candidate", "content": "ok"}]
        new_state = ce._apply_turn(state, parsed, messages)
        self.assertEqual(
            new_state["questions_asked"],
            ["what's your current notice period?"],
        )

    def test_recruiter_notes_persist_in_extracted(self):
        """recruiter_notes is a scalar that gets overwritten each turn."""
        state = ce.blank_state()
        state["phase"] = "motivation"
        parsed = {
            "extracted": {
                "motivation": "scope and scale",
                "recruiter_notes": "Strong MLE looking for bigger scope; "
                                   "pragmatic communicator.",
            },
            "is_candidate_asking_jd_question": False,
            "current_phase_answered": True,
            "is_explicit_decline": False,
            "candidate_signalled_no_more_questions": False,
            "next_phase": "tech_fit",
            "reply": "ok",
        }
        new_state = ce._apply_turn(state, parsed, [
            {"sender": "candidate", "content": "I want bigger scope"},
        ])
        self.assertIn("Strong MLE", new_state["extracted"]["recruiter_notes"])
        self.assertEqual(new_state["extracted"]["motivation"], "scope and scale")

    def test_mandatory_slot_helpers(self):
        s = ce.blank_state()
        self.assertEqual(
            sorted(ce._missing_mandatory_slots(s)),
            sorted(["notice_period", "compensation", "relocation",
                    "self_rating_overall", "skill_ratings"]),
        )
        s["extracted"]["notice_period"] = "2 weeks"
        s["extracted"]["compensation"] = "$130k"
        s["extracted"]["relocation"] = "willing"
        self.assertFalse(ce._all_mandatory_filled(s))
        s["extracted"]["interest_rating"] = 7
        self.assertFalse(ce._all_mandatory_filled(s))
        s["extracted"]["skill_ratings"] = [{"skill": "Python", "rating": "8"}]
        self.assertTrue(ce._all_mandatory_filled(s))


if __name__ == "__main__":
    unittest.main()
