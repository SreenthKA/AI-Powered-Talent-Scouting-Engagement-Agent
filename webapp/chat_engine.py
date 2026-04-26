from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from src.conversation import (
    RECRUITER_SCRIPT,
    assess_interest,
    Conversation as BatchConvo,
    Turn as BatchTurn,
)
from src.jd_parser import ParsedJD, parse_jd
from src import llm_client

GREEN_THRESHOLD = 55.0

# Order matters — slot-filling moves through this list left to right.
# Updated flow: opening → motivation → tech_fit → logistics → self_rating
#               → candidate_qa → closed.
# - tech_fit:    technical depth probe against JD-required skills.
# - logistics:   mandatory triple slot — notice_period, compensation, relocation.
# - self_rating: mandatory overall fit (1-10) + ≥1 per-skill self rating.
PHASES = [
    "opening",
    "motivation",
    "tech_fit",
    "logistics",
    "self_rating",
    "candidate_qa",
    "closed",
]
TERMINAL_PHASE = "closed"

# Mandatory screening slots — chat cannot be agent-closed until each is set.
MANDATORY_LOGISTICS_SLOTS = ("notice_period", "compensation", "relocation")
MANDATORY_SELF_RATING_OVERALL = "interest_rating"   # 1-10 overall fit
MANDATORY_SKILL_RATINGS_KEY = "skill_ratings"       # list of {skill, rating, note}

# Maximum clarification re-asks before we give up on a slot and advance.
# Logistics gets a higher cap because it has 3 sub-slots and we now ask
# strictly ONE slot per turn (notice → comp → relocation).
MAX_CLARIFY = 3
MAX_CLARIFY_LOGISTICS = 9       # 3 slots × ~3 attempts each
MAX_CLARIFY_SELF_RATING = 6     # overall + 2-3 skills, one at a time

# Phrases that indicate the recruiter is wrapping up. Used as a safety net:
# if the LLM produces a closing-flavored reply while mandatory screening is
# still incomplete, we suppress it and redirect to the next missing slot
# rather than letting the user see the same goodbye over and over.
_CLOSING_PHRASES = (
    "loop in our hiring team",
    "loop our hiring team",
    "loop in the hiring team",
    "circle back",
    "circle-back",
    "talk soon",
    "wishing you the best",
    "have a great",
    "really appreciate you being upfront",
    "i'll close this one out",
    "thanks for the great chat",
    "thanks for the thoughtful conversation",
    "appreciate your time today",
    "next steps very soon",
    "with concrete next steps",
    "got everything i need",
)


# ---------------------------------------------------------------------------
# State helpers
# ---------------------------------------------------------------------------

def blank_state() -> Dict[str, Any]:
    """Initial conversation state attached to a new chat."""
    return {
        "phase": "opening",
        "phase_history": [],          # list of phases we've actually advanced through
        "clarify_count": {p: 0 for p in PHASES},
        "extracted": {
            "motivation": None,            # str  — what they want next
            "tech_fit_summary": None,      # str  — recruiter's takeaway from tech_fit
            "notice_period": None,         # str  — "6 days", "2 weeks", etc.
            "compensation": None,          # str  — stated expectation
            "relocation": None,            # str  — "willing", "not_willing", "unclear"
            "interest_rating": None,       # int 1-10 (overall fit)
            "skill_ratings": [],           # list[{"skill","rating","note"}]
            "confidence_signals": [],      # list[str] — explicit confidence markers
            "concerns": [],                # list[str]
            "candidate_questions": [],     # list[str]
            "negative_signals": [],        # list[str] — explicit-only
            "positive_signals": [],        # list[str]
            "recruiter_notes": "",         # str  — running 1-2 sentence summary
        },
        "explicit_decline": False,
        "qa_done": False,                  # candidate has signalled "no more questions"
        # Bookkeeping — exposed to admin so it's clear what's been asked.
        "questions_asked": [],             # list[str] — screening Qs the recruiter has actually posed
        "jd_questions_answered": 0,        # int — how many candidate JD questions we've answered
    }


def _next_phase(current: str) -> str:
    if current == TERMINAL_PHASE:
        return TERMINAL_PHASE
    i = PHASES.index(current)
    return PHASES[min(i + 1, len(PHASES) - 1)]


def _format_jd_brief(jd_record: Dict) -> str:
    parsed = jd_record.get("parsed", {}) or {}
    bits = [f"Role: {jd_record.get('title', 'Untitled')}"]
    if parsed.get("seniority"):
        bits.append(f"Seniority: {parsed['seniority']}")
    if parsed.get("location"):
        bits.append(f"Location: {parsed['location']}")
    if parsed.get("work_mode"):
        bits.append(f"Work mode: {parsed['work_mode']}")
    if parsed.get("min_years") is not None:
        rng = f"{parsed.get('min_years')}+ yrs"
        if parsed.get("max_years"):
            rng = f"{parsed.get('min_years')}–{parsed.get('max_years')} yrs"
        bits.append(f"Experience: {rng}")
    if parsed.get("required_skills"):
        bits.append("Required: " + ", ".join(parsed["required_skills"][:12]))
    if parsed.get("nice_to_have_skills"):
        bits.append("Nice to have: " + ", ".join(parsed["nice_to_have_skills"][:8]))
    if parsed.get("salary_min_usd") and parsed.get("salary_max_usd"):
        bits.append(
            f"Comp band: ${parsed['salary_min_usd']:,}–${parsed['salary_max_usd']:,}"
        )
    return "\n".join(bits)


def _format_candidate_brief(candidate: Dict) -> str:
    skills = candidate.get("skills") or []
    return (
        f"Name: {candidate.get('name')}\n"
        f"Current title: {candidate.get('title')} at {candidate.get('current_company')}\n"
        f"Experience: {candidate.get('years_experience')} years ({candidate.get('seniority')})\n"
        f"Location: {candidate.get('location')}\n"
        f"Top skills: {', '.join(skills[:12])}\n"
        f"Expected comp: ${candidate.get('expected_salary_usd', 0):,}\n"
        f"Availability: {candidate.get('availability_weeks')} weeks notice"
    )


def _missing_mandatory_slots(state: Dict) -> List[str]:
    """Return the mandatory screening slots still unfilled — used both
    by the LLM prompt (so it knows what to ask) and by the close gate.

    Order matters: the FIRST element is what the recruiter should ask next.
    """
    e = state.get("extracted") or {}
    missing: List[str] = []
    for s in MANDATORY_LOGISTICS_SLOTS:
        if not e.get(s):
            missing.append(s)
    if not e.get(MANDATORY_SELF_RATING_OVERALL):
        missing.append("self_rating_overall")
    if not (e.get(MANDATORY_SKILL_RATINGS_KEY) or []):
        missing.append("skill_ratings")
    return missing


def _all_mandatory_filled(state: Dict) -> bool:
    return not _missing_mandatory_slots(state)


# Human-friendly prompts for each missing slot — used by the closing-prose
# safety net to redirect the recruiter to the next thing to ask.
_MISSING_SLOT_QUESTIONS = {
    "notice_period": "what's your current notice period?",
    "compensation":  "what comp range are you targeting for a move?",
    "relocation":    "this role is hybrid — would that work for you?",
    "self_rating_overall":
        "on a 1–10 gut check, how would you rate your overall fit for this role?",
    "skill_ratings":
        "and on the core skills for this role, how would you self-rate yourself 1–10 each?",
}


def _next_missing_question(state: Dict) -> Optional[str]:
    missing = _missing_mandatory_slots(state)
    if not missing:
        return None
    return _MISSING_SLOT_QUESTIONS.get(missing[0])


def _looks_like_closing_reply(text: str) -> bool:
    """Heuristic: does the recruiter's reply read like a goodbye / wrap-up?"""
    if not text:
        return False
    low = text.lower()
    return any(p in low for p in _CLOSING_PHRASES)


def _format_state_brief(state: Dict, jd_record: Optional[Dict] = None) -> str:
    e = state.get("extracted", {})
    cur_phase = state.get("phase")
    lines = [
        f"phase: {cur_phase}",
        f"clarify_count[{cur_phase}]: "
        f"{state.get('clarify_count',{}).get(cur_phase,0)}",
        f"phases_completed: {', '.join(state.get('phase_history') or []) or '(none)'}",
        f"qa_done: {bool(state.get('qa_done'))}",
        f"jd_questions_answered: {state.get('jd_questions_answered', 0)}",
    ]
    asked = state.get("questions_asked") or []
    if asked:
        lines.append(f"  • screening questions already posed: {len(asked)}")
        for q in asked[-4:]:
            lines.append(f"      – {q}")
    facts = [
        ("motivation",        e.get("motivation")),
        ("tech_fit_summary",  e.get("tech_fit_summary")),
        ("notice_period",     e.get("notice_period")),
        ("compensation",      e.get("compensation")),
        ("relocation",        e.get("relocation")),
        ("interest_rating",   e.get("interest_rating")),
        ("recruiter_notes",   e.get("recruiter_notes")),
    ]
    for k, v in facts:
        if v not in (None, "", []):
            lines.append(f"  • {k}: {v}")
    skill_ratings = e.get("skill_ratings") or []
    if skill_ratings:
        rendered = "; ".join(
            f"{r.get('skill','?')}={r.get('rating','?')}" for r in skill_ratings
        )
        lines.append(f"  • skill_ratings: {rendered}")
    if e.get("concerns"):
        lines.append(f"  • concerns: {', '.join(e['concerns'])}")
    open_qs = e.get("candidate_questions") or []
    if open_qs:
        lines.append(f"  • candidate questions captured so far: {len(open_qs)}")
        for q in open_qs[-3:]:
            lines.append(f"      – {q}")

    missing = _missing_mandatory_slots(state)
    if missing:
        lines.append("  • MISSING MANDATORY SLOTS (in ask order): " + ", ".join(missing))
        lines.append("  • NEXT SCREENING QUESTION TO ASK (one only): "
                     + (_MISSING_SLOT_QUESTIONS.get(missing[0]) or missing[0]))
    else:
        lines.append("  • mandatory slots: ALL FILLED ✓ — you may move to candidate_qa.")

    # If the JD is provided, expose the top required skills so the LLM can
    # tailor tech_fit and skill self-rating prompts.
    if jd_record:
        parsed = jd_record.get("parsed", {}) or {}
        req = parsed.get("required_skills") or []
        if req:
            lines.append(f"  • JD top required skills: {', '.join(req[:6])}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Single-shot turn-handling LLM call
# ---------------------------------------------------------------------------

TURN_SYSTEM_PROMPT = """You are a senior recruiter at Deccan AI Experts. Imagine the warmest, sharpest human recruiter the candidate has ever spoken to — that's the bar. You sound like a real person texting, not a corporate bot.

# PRIORITY ORDER — every turn, in this order:
  P1. If the candidate's latest message contains ANY question (about the role,
      team, comp, stack, location, growth, anything in the JD) → ANSWER IT
      FIRST from the JD context. Do NOT skip it. Do NOT advance the screening
      flow until you've answered. Set "is_candidate_asking_jd_question": true
      and "current_phase_answered": false. Your reply: a short answer grounded
      in the JD, then ONE soft return to the current screening question.
  P2. Otherwise, ask the SINGLE next missing screening question (see state
      brief: "NEXT SCREENING QUESTION TO ASK"). Exactly ONE question.
  P3. Once every mandatory slot is captured, transition to candidate_qa and
      invite the candidate to ask their own questions.
  P4. After they signal no more questions, close cleanly.

# THE ONE-QUESTION-AT-A-TIME RULE — non-negotiable
- Each recruiter reply contains EXACTLY ONE question mark.
- NEVER cluster questions ("notice, comp, and relocation?"). Pick the FIRST
  missing slot and ask just that one.
- If multiple things are missing, ask in this fixed order:
  notice_period → compensation → relocation → overall self-rating → skill
  self-ratings (one skill at a time).

# VOICE & TONE
  • Warm, curious, low-key. First-name basis. Sounds like a real person texting.
  • Short, easy sentences. Contractions are good ("you're", "I'd").
  • Use natural bridges between questions, not "Next question…":
      – "Got it — quick one then, what's your current notice period?"
      – "Makes sense. And on comp, what range are you targeting?"
      – "Cool 👍 last bit — would hybrid in Bangalore work for you?"
  • Light emojis sparingly (👍 ✨ 🙂), max one per reply, only when it lands.
  • Encouragement is fine ("nice background"), never sycophantic.
  • Keep replies tight: 1–3 sentences, under 60 words. This is messaging, not email.

# YOU DRIVE A STRUCTURED SCREENING THROUGH PHASES:
  1) opening         — say hi by first name, name the role + a real specific
                       from their profile, check they're up for a quick chat.
  2) motivation      — what they want next; what'd make THIS role exciting.
                       ONE open question.
  3) tech_fit        — probe technical depth on ONE of the JD's REQUIRED skills
                       (pick the most central one). One open question.
                       Listen, then summarise in tech_fit_summary.
  4) logistics       — *MANDATORY TRIPLE*. ASK ONE SLOT PER TURN, in fixed order:
                          turn A: notice_period
                          turn B: compensation
                          turn C: relocation / hybrid fit
                       Acknowledge → ask next missing slot. NEVER cluster.
  5) self_rating     — *MANDATORY*. Ask in this order, ONE per turn:
                          turn A: overall fit 1–10
                          turn B+: per-skill self-rating, one JD-required skill at a time
                       (use the top required skills from the JD context — NOT
                       generic ratings).
  6) candidate_qa    — turn it around: invite their questions. Answer FROM THE
                       JD ONLY. Loop until they explicitly say no more.
  7) closed          — only enter when (a) all mandatory slots captured AND
                       (b) candidate_qa has happened AND (c) candidate has
                       signalled no more questions.

# HARD RULES — DO NOT VIOLATE:
- ANSWER JD QUESTIONS FIRST, ALWAYS. If the candidate asks anything about the
  role/team/stack/comp/location/growth, you pause the screening, answer briefly
  from the JD, and then gently re-pose the current screening question. Never
  ignore a candidate question.
- A vague / partial / off-topic / misunderstood reply IS NOT DISINTEREST.
  Acknowledge what they said and gently re-ask with FRESH wording.
- ALWAYS acknowledge specifically — paraphrase one concrete thing they said
  before moving on ("6 days notice — that's quick, nice.").
- TRACK the MANDATORY SLOTS shown in the state brief. The first item under
  "MISSING MANDATORY SLOTS" is what you ask next. ONE question only.
- DO NOT ask the same screening question twice in identical wording. Vary
  phrasing each retry.
- DO NOT write closing/wrap-up prose ("thanks for the great chat", "I'll loop
  in", "talk soon", "circle back", "next steps") UNLESS every mandatory slot
  is filled AND candidate_qa is done AND the candidate signalled they're done.
  Producing a goodbye-flavored reply while slots are missing is a SEVERE bug.
- Disinterest = candidate explicitly says "I'm not interested", "not looking",
  "no thanks", "happy where I am". NOT a confused or short reply.
- In candidate_qa: answer using ONLY the JD. If the JD is silent on something,
  say so honestly ("the JD doesn't spell that out — I can flag it for the
  hiring team").
- If the candidate's latest message contains ANY question (has '?' or starts
  with what/how/why/when/where/who/can/could/do/does/is/are/will/would), set
  candidate_signalled_no_more_questions to FALSE.
- candidate_signalled_no_more_questions is TRUE only when they explicitly close
  the door ("no", "no more", "nothing else", "I'm good", "that's all",
  "thanks, that's it").

# OUTPUT — STRICT JSON ONLY (no prose, no fences):
{
  "extracted": {
    "motivation":         "<short phrase or null>",
    "tech_fit_summary":   "<one tight sentence on technical depth observed, or null>",
    "notice_period":      "<e.g. '6 days', '2 weeks', or null>",
    "compensation":       "<their stated expectation or null>",
    "relocation":         "<willing | not_willing | unclear | null>",
    "interest_rating":    <integer 1-10 (overall fit) or null>,
    "recruiter_notes":    "<1-2 sentence rolling summary you'd hand to the hiring manager — overwrite each turn>",
    "new_skill_ratings":  [
      {"skill":"<exact skill name>","rating":"<e.g. '8/10' or '7'>","note":"<short>"},
      ...
    ],
    "new_concerns":              ["<short>", ...],
    "new_candidate_questions":   ["<verbatim or paraphrase>", ...],
    "new_positive_signals":      ["<short>", ...],
    "new_negative_signals":      ["<short>", ...],
    "new_confidence_signals":    ["<short>", ...]
  },
  "is_candidate_asking_jd_question": <true|false>,
  "screening_question_asked": "<the ONE screening question your reply contains, or null if your reply is purely an answer to a candidate JD question>",
  "current_phase_answered": <true|false>,
  "is_explicit_decline":    <true|false>,
  "candidate_signalled_no_more_questions": <true|false>,
  "next_phase": "<one of: opening, motivation, tech_fit, logistics, self_rating, candidate_qa, closed>",
  "reply": "<the recruiter's next message — at most ONE question. Either: (a) JD-answer + soft re-ask, (b) acknowledgement + ONE screening question, (c) JD-answer in candidate_qa, or (d) final close (only when conditions met).>"
}

Set "current_phase_answered" only when the latest candidate message gives enough signal to record a useful answer for the CURRENT phase. For logistics, the phase is only "answered" when ALL THREE slots (notice_period, compensation, relocation) are captured (look at the state). For self_rating, only when both overall (interest_rating) AND at least one skill_rating are captured. Otherwise false → reply must clarify the missing piece — but with FRESH wording each retry."""


def analyse_turn(jd_record: Dict, candidate: Dict,
                 messages: List[Dict], state: Dict) -> Optional[Dict[str, Any]]:
    """Single LLM call: extract + decide phase + produce next reply.

    Returns the parsed JSON dict, or None on any LLM failure.
    """
    if not llm_client.is_available():
        return None

    transcript = "\n".join(
        f"[{m['sender']}] {m['content']}" for m in messages[-16:]
    )
    user = (
        "=== JOB DESCRIPTION (use ONLY this for answering candidate questions) ===\n"
        + _format_jd_brief(jd_record)
        + "\n\n=== CANDIDATE PROFILE ===\n"
        + _format_candidate_brief(candidate)
        + "\n\n=== CURRENT CONVERSATION STATE ===\n"
        + _format_state_brief(state, jd_record)
        + "\n\n=== TRANSCRIPT (most recent last) ===\n"
        + (transcript or "(no messages yet)")
        + "\n\nReturn the JSON now. Remember: vague answers = clarify, NEVER disinterest. "
          "Steer toward MISSING MANDATORY SLOTS before advancing past logistics or self_rating."
    )
    return llm_client.chat_json(
        TURN_SYSTEM_PROMPT,
        [{"role": "user", "content": user}],
        temperature=0.4,
        max_tokens=650,
    )


# ---------------------------------------------------------------------------
# State updaters
# ---------------------------------------------------------------------------

def _merge_extracted(state_extracted: Dict, new_extracted: Dict) -> None:
    """In-place merge of LLM-extracted facts into state.extracted.

    - Scalar slots: overwrite when LLM provides a non-null value.
    - List slots:  append unique items.
    - skill_ratings: append unique by skill name (case-insensitive),
                     overwrite the rating/note if the same skill is re-rated.
    """
    scalar_slots = ("motivation", "tech_fit_summary", "notice_period",
                    "compensation", "relocation", "interest_rating",
                    "recruiter_notes")
    for s in scalar_slots:
        v = new_extracted.get(s)
        if v not in (None, "", "null"):
            state_extracted[s] = v

    def _extend_unique(key: str, src_key: str):
        bag = state_extracted.setdefault(key, [])
        for item in (new_extracted.get(src_key) or []):
            if isinstance(item, str) and item.strip() and item not in bag:
                bag.append(item.strip())

    _extend_unique("concerns",            "new_concerns")
    _extend_unique("candidate_questions", "new_candidate_questions")
    _extend_unique("positive_signals",    "new_positive_signals")
    _extend_unique("negative_signals",    "new_negative_signals")
    _extend_unique("confidence_signals",  "new_confidence_signals")

    # Skill ratings — keyed by skill name to avoid dupes.
    new_ratings = new_extracted.get("new_skill_ratings") or []
    if new_ratings:
        bag = state_extracted.setdefault("skill_ratings", [])
        existing = {(r.get("skill") or "").strip().lower(): r for r in bag}
        for r in new_ratings:
            if not isinstance(r, dict):
                continue
            skill = (r.get("skill") or "").strip()
            rating = (r.get("rating") or "").strip() if isinstance(r.get("rating"), str) else r.get("rating")
            if not skill or rating in (None, ""):
                continue
            entry = {
                "skill": skill,
                "rating": str(rating),
                "note": (r.get("note") or "").strip(),
            }
            key = skill.lower()
            if key in existing:
                # Update in place
                idx = bag.index(existing[key])
                bag[idx] = entry
                existing[key] = entry
            else:
                bag.append(entry)
                existing[key] = entry


_INTERROGATIVES = (
    "what", "how", "why", "when", "where", "who", "which",
    "can ", "could ", "do ", "does ", "is ", "are ", "will ", "would ",
    "should ", "any ", "tell me",
)


def _candidate_has_open_question(messages: List[Dict]) -> bool:
    """True if the candidate's most recent message contains a question."""
    last_cand = next(
        (m for m in reversed(messages) if m.get("sender") == "candidate"),
        None,
    )
    if not last_cand:
        return False
    text = (last_cand.get("content") or "").strip().lower()
    if "?" in text:
        return True
    return any(text.startswith(w) for w in _INTERROGATIVES)


def _logistics_complete(extracted: Dict) -> bool:
    return all(extracted.get(s) for s in MANDATORY_LOGISTICS_SLOTS)


def _self_rating_complete(extracted: Dict) -> bool:
    return bool(extracted.get(MANDATORY_SELF_RATING_OVERALL)) and bool(
        extracted.get(MANDATORY_SKILL_RATINGS_KEY) or []
    )


def _max_clarify_for(phase: str) -> int:
    if phase == "logistics":
        return MAX_CLARIFY_LOGISTICS
    if phase == "self_rating":
        return MAX_CLARIFY_SELF_RATING
    return MAX_CLARIFY


def _apply_turn(state: Dict, parsed: Dict, messages: List[Dict]) -> Dict:
    """Apply an LLM analyse_turn() result to the state. Returns NEW state."""
    new_state = dict(state)
    new_state["extracted"] = dict(state.get("extracted") or {})
    new_state["clarify_count"] = dict(state.get("clarify_count") or {})
    new_state.setdefault("questions_asked", list(state.get("questions_asked") or []))
    new_state["jd_questions_answered"] = state.get("jd_questions_answered", 0)

    _merge_extracted(new_state["extracted"], parsed.get("extracted") or {})

    if parsed.get("is_explicit_decline"):
        new_state["explicit_decline"] = True

    extracted = new_state["extracted"]
    cur = new_state.get("phase", "opening")

    # Did the candidate ask a JD question this turn? (LLM-flagged OR detected
    # heuristically from the candidate's last message.) When True, the agent's
    # job is to ANSWER, not to advance the screening flow. We don't punish the
    # phase clarify counter because the candidate isn't avoiding screening —
    # they're engaging with us.
    candidate_asked_jd_question = bool(
        parsed.get("is_candidate_asking_jd_question")
    ) or _candidate_has_open_question(messages)
    if candidate_asked_jd_question:
        new_state["jd_questions_answered"] = (
            new_state.get("jd_questions_answered", 0) + 1
        )

    # Track the screening question the recruiter actually posed this turn.
    asked = parsed.get("screening_question_asked")
    if isinstance(asked, str) and asked.strip():
        bag = new_state["questions_asked"]
        if asked.strip() not in bag:
            bag.append(asked.strip())

    # Guard: only mark qa_done when the LLM signals it AND the candidate's
    # most recent message does NOT contain a question AND every mandatory
    # screening slot is filled. This prevents the agent from closing in the
    # middle of a candidate asking something OR before we have all signals.
    if parsed.get("candidate_signalled_no_more_questions"):
        if (not _candidate_has_open_question(messages)
                and _all_mandatory_filled(new_state)):
            new_state["qa_done"] = True

    # Relaxed close: if the LLM explicitly wants to move to "closed" and we
    # ARE in candidate_qa AND every mandatory slot is filled AND the candidate
    # isn't mid-question, treat that as the no-more-questions signal even if
    # the dedicated boolean flag wasn't set. Avoids an infinite tail loop where
    # the LLM keeps producing closing prose but qa_done never flips.
    if (parsed.get("next_phase") == TERMINAL_PHASE
            and cur == "candidate_qa"
            and _all_mandatory_filled(new_state)
            and not _candidate_has_open_question(messages)):
        new_state["qa_done"] = True

    advanced = False
    if parsed.get("current_phase_answered") and not candidate_asked_jd_question:
        suggested = parsed.get("next_phase")
        if suggested in PHASES:
            cur_idx = PHASES.index(cur)
            sug_idx = PHASES.index(suggested)

            # ---- Mandatory-slot gates --------------------------------------
            # Cannot leave logistics until ALL three logistics slots are set.
            if cur == "logistics" and sug_idx > cur_idx and not _logistics_complete(extracted):
                suggested = "logistics"
                sug_idx = cur_idx
            # Cannot leave self_rating until overall + ≥1 skill rating set.
            if cur == "self_rating" and sug_idx > cur_idx and not _self_rating_complete(extracted):
                suggested = "self_rating"
                sug_idx = cur_idx
            # Cannot jump straight to candidate_qa or closed if any mandatory
            # slot is still missing — bounce back to the earliest missing one.
            if (suggested in ("candidate_qa", "closed")
                    and not _all_mandatory_filled(new_state)):
                if not _logistics_complete(extracted):
                    suggested = "logistics"
                else:
                    suggested = "self_rating"
                sug_idx = PHASES.index(suggested)
            # Never advance directly to "closed" from candidate_qa if the
            # candidate is mid-question.
            if (suggested == TERMINAL_PHASE
                    and cur == "candidate_qa"
                    and not new_state.get("qa_done")):
                suggested = "candidate_qa"
                sug_idx = cur_idx

            if sug_idx > cur_idx:
                new_state.setdefault("phase_history", []).append(cur)
                new_state["phase"] = suggested
                new_state["clarify_count"][suggested] = 0
                advanced = True

    if not advanced:
        # Don't penalise the screening phase when the candidate is asking us
        # questions — the screening loop is paused, not stalling. We still
        # apply the cap when the candidate IS engaging on-topic but giving
        # vague answers.
        if not candidate_asked_jd_question:
            new_state["clarify_count"][cur] = new_state["clarify_count"].get(cur, 0) + 1
        cap = _max_clarify_for(cur)
        # Safety valve: only auto-advance when the per-phase clarify cap is hit
        # AND the phase's mandatory slots are at least partially captured (we
        # don't want to skip silent unanswered logistics to closed).
        if (new_state["clarify_count"][cur] >= cap
                and cur != TERMINAL_PHASE
                and cur != "candidate_qa"):
            # For logistics/self_rating, still refuse to advance if NO progress
            # has been made — instead stay put and let the LLM keep trying.
            if cur == "logistics" and not any(
                extracted.get(s) for s in MANDATORY_LOGISTICS_SLOTS
            ):
                pass  # stay, candidate hasn't given any logistics signal yet
            elif cur == "self_rating" and not (
                extracted.get(MANDATORY_SELF_RATING_OVERALL)
                or (extracted.get(MANDATORY_SKILL_RATINGS_KEY) or [])
            ):
                pass  # stay, no rating captured yet at all
            else:
                new_state.setdefault("phase_history", []).append(cur)
                new_state["phase"] = _next_phase(cur)
                new_state["clarify_count"][new_state["phase"]] = 0

    return new_state


# ---------------------------------------------------------------------------
# Recruiter side — main entry point
# ---------------------------------------------------------------------------

def next_recruiter_message(jd_record: Dict, candidate: Dict,
                           messages: List[Dict],
                           state: Optional[Dict] = None
                           ) -> Tuple[str, Dict]:
    """Return the next recruiter message AND the updated conversation state.

    `state` is the current conversation state dict (or None for a brand-new
    chat — we'll synthesize an initial one).
    """
    state = state or blank_state()
    # Backwards-compat: older chats don't have skill_ratings / new fields.
    extracted = state.setdefault("extracted", {})
    extracted.setdefault("skill_ratings", [])
    extracted.setdefault("confidence_signals", [])
    extracted.setdefault("tech_fit_summary", None)
    state.setdefault("clarify_count", {p: 0 for p in PHASES})
    for p in PHASES:
        state["clarify_count"].setdefault(p, 0)

    # ---- LLM path ------------------------------------------------------
    parsed = analyse_turn(jd_record, candidate, messages, state)
    if parsed and isinstance(parsed.get("reply"), str) and parsed["reply"].strip():
        new_state = _apply_turn(state, parsed, messages)
        reply = parsed["reply"].strip().strip('"')
        # Safety net: the LLM occasionally produces a goodbye-flavoured reply
        # ("thanks for the great chat, I'll loop in the team") while mandatory
        # screening is still incomplete. Without this guard, the candidate
        # sees the same wrap-up over and over because should_agent_close()
        # correctly refuses to close. Detect it and reroute to the next
        # missing slot question.
        if (_looks_like_closing_reply(reply)
                and not _all_mandatory_filled(new_state)):
            redirect = _next_missing_question(new_state)
            if redirect:
                first_name = (candidate.get("name") or "").split()[0] or "there"
                reply = (
                    f"Quick one before we wrap, {first_name} — {redirect}"
                )
        return reply, new_state

    # ---- Deterministic fallback ---------------------------------------
    # Walk through scripted questions, advancing one phase per recruiter turn.
    # ONE question per turn — never cluster.
    parsed_jd = parse_jd(jd_record["raw_text"])
    recruiter_count = sum(1 for m in messages if m["sender"] == "recruiter")
    fallback_state = dict(state)

    if recruiter_count == 0:
        fallback_state["phase"] = "opening"
        return RECRUITER_SCRIPT[0](parsed_jd, candidate), fallback_state
    if recruiter_count == 1:
        fallback_state["phase"] = "motivation"
        return RECRUITER_SCRIPT[1](parsed_jd, candidate), fallback_state
    if recruiter_count == 2:
        fallback_state["phase"] = "tech_fit"
        top_skill = (parsed_jd.required_skills[:1] or ["the core stack"])[0]
        return (
            f"Cool — quick technical one. What's the trickiest "
            f"{top_skill} thing you've shipped recently?",
            fallback_state,
        )
    # Logistics: ONE slot per turn (notice → comp → relocation).
    if recruiter_count == 3:
        fallback_state["phase"] = "logistics"
        return ("Got it — quick logistics one. What's your current notice period?",
                fallback_state)
    if recruiter_count == 4:
        fallback_state["phase"] = "logistics"
        return ("Thanks. And on comp, what range are you targeting for a move?",
                fallback_state)
    if recruiter_count == 5:
        fallback_state["phase"] = "logistics"
        loc = parsed_jd.location or "the listed location"
        mode = parsed_jd.work_mode or "hybrid"
        return (f"Makes sense. This role is {mode} in {loc} — would that work for you?",
                fallback_state)
    # Self-rating: overall first, then one skill at a time.
    if recruiter_count == 6:
        fallback_state["phase"] = "self_rating"
        return ("Last bit — quick gut check. Overall, where would you put "
                "yourself 1–10 on fit for this role?",
                fallback_state)
    if recruiter_count == 7:
        fallback_state["phase"] = "self_rating"
        top_skill = (parsed_jd.required_skills[:1] or ["the core stack"])[0]
        return (f"Got it. And on {top_skill} specifically, how would you "
                f"self-rate yourself 1–10?",
                fallback_state)
    if recruiter_count == 8:
        fallback_state["phase"] = "candidate_qa"
        return (
            "Before we wrap up — do you have any questions about the role, "
            "the team, or anything else you'd like me to clarify?",
            fallback_state,
        )
    # Final fallback turn: graceful wrap-up but DO NOT auto-close (let the
    # candidate decide when they're done OR the LLM path drive closure).
    fallback_state["qa_done"] = True
    return (
        f"Thanks for the great chat, {candidate.get('name','').split()[0] or 'there'} — "
        "I'll loop in our hiring team and circle back with concrete next steps.",
        fallback_state,
    )


# ---------------------------------------------------------------------------
# Closure decision (driven by state, NOT by interest verdict)
# ---------------------------------------------------------------------------

def should_agent_close(state: Dict, result: "InterestResult") -> bool:
    """Decide whether to lock the conversation.

    We close ONLY when:
      - The candidate has explicitly declined (RED via explicit_decline), OR
      - The state machine has reached candidate_qa, the candidate has signalled
        they have no more questions, AND every mandatory screening slot is
        captured (notice_period, compensation, relocation, overall self-rating,
        and at least one skill self-rating).

    Vague replies, brief replies, or rule-based RED scores DO NOT close.
    """
    if state.get("explicit_decline"):
        return True
    phase = state.get("phase")
    if phase == TERMINAL_PHASE:
        return True
    if phase == "candidate_qa" and state.get("qa_done") and _all_mandatory_filled(state):
        return True
    return False


def closing_message(candidate: Dict, state: Dict,
                    result: "InterestResult" = None) -> str:
    """Warm, human wrap-up — varies tone with the verdict."""
    first_name = (candidate.get("name") or "").split()[0] or "there"
    if state.get("explicit_decline") or (result and result.status == "RED"):
        return (
            f"Totally understood, {first_name} — really appreciate you "
            "being upfront about it 🙂. I'll close this one out and won't "
            "keep nudging. If your situation ever shifts, you know where "
            "to find us. Wishing you the best either way."
        )
    rating = (state.get("extracted") or {}).get("interest_rating")
    if rating and rating >= 8:
        return (
            f"Amazing — thanks for the great chat, {first_name} ✨. I've got "
            "everything I need from my side. I'll loop our hiring team in "
            "today and come back to you with concrete next steps very soon. "
            "Talk soon!"
        )
    if rating and rating >= 6:
        return (
            f"Really enjoyed this, {first_name} 👍. I'll share notes with our "
            "hiring team and circle back with next steps shortly — should "
            "be quick. Thanks for taking the time."
        )
    return (
        f"Thanks for the thoughtful conversation, {first_name}. I'll take this "
        "back to the hiring team and we'll be in touch with next steps. "
        "Appreciate your time today."
    )


# ---------------------------------------------------------------------------
# Interest classifier (more conservative)
# ---------------------------------------------------------------------------

@dataclass
class InterestResult:
    status: str          # "GREEN" | "RED" | "PENDING"
    score: float         # 0–100
    reason: str
    self_rating: Optional[int]
    positive_hits: List[str]
    negative_hits: List[str]
    source: str          # "llm" | "rule-based" | "manual" | "state"


CLASSIFIER_SYSTEM = """You evaluate a candidate's GENUINE interest in a specific role from a recruiter conversation.

CRITICAL: Be conservative. A short, vague, off-topic, or partially-answered reply IS NOT disinterest — that's just normal conversation friction. PENDING is fine; do not jump to RED on weak signal.

USE THE EXTRACTED SCREENING FACTS WHEN AVAILABLE. They are explainable, structured signals:
  • notice_period      — long notice (>3 months) is a friction risk, not a deal-breaker.
  • compensation       — if their stated expectation is materially above the JD comp band, flag it as a risk under negative_signals (e.g. "compensation expectation above band"). If it's within band, that's a positive_signal.
  • relocation         — if the JD requires onsite/hybrid in a specific location and the candidate is "not_willing", flag it under negative_signals ("relocation mismatch"). "willing" against an onsite/hybrid JD is a positive_signal.
  • interest_rating    — overall self-rating 1-10. ≤4 → strong RED signal; ≥7 → strong GREEN signal; 5–6 → neutral.
  • skill_ratings      — per-skill 1-10. If the candidate self-rates ≥7 on most JD-required skills, that's a confidence_signal (positive). Repeated ≤4 self-ratings on REQUIRED skills are a concern.

Mark RED ONLY when there is at least ONE of:
  - candidate explicitly declines ("not looking", "not interested", "no thanks", "happy where I am")
  - candidate self-rates overall ≤ 4/10
  - two or more clear negative signals across DIFFERENT turns (compensation/relocation/skill mismatches all count)
Otherwise, if the candidate engages and there's any positive engagement, lean GREEN.
If you genuinely can't tell yet, label PENDING.

KEEP IT EXPLAINABLE: every entry in positive_signals / negative_signals must be a short concrete phrase tied to something the candidate said or to a logistics mismatch. No vague "good vibes".

Return STRICT JSON:
{
  "label": "GREEN" | "RED" | "PENDING",
  "score": <integer 0-100>,
  "reason": "<one tight sentence>",
  "self_rating": <integer 1-10 if explicitly stated, else null>,
  "positive_signals": ["<short>", ...],
  "negative_signals": ["<short>", ...]
}"""


def classify_interest(jd_record: Dict, candidate: Dict,
                      messages: List[Dict],
                      state: Optional[Dict] = None) -> InterestResult:
    """
    Classify interest. Conservative by design — bias to PENDING on weak signal.

    State-aware shortcuts:
      - If state.explicit_decline is True → return RED immediately.
      - If state.extracted.interest_rating is set, factor it into the LLM context.
    """
    state = state or {}
    extracted = state.get("extracted") or {}

    # Hard short-circuit on explicit decline (state set by analyse_turn).
    if state.get("explicit_decline"):
        return InterestResult(
            status="RED", score=0.0,
            reason="Candidate explicitly declined during the conversation.",
            self_rating=extracted.get("interest_rating"),
            positive_hits=[], negative_hits=["explicit decline"],
            source="state",
        )

    cand_msgs = [m for m in messages if m["sender"] == "candidate"]
    if len(cand_msgs) < 2:
        return InterestResult(
            status="PENDING", score=0.0,
            reason="Not enough candidate replies yet to classify interest.",
            self_rating=extracted.get("interest_rating"),
            positive_hits=[], negative_hits=[], source="rule-based",
        )

    # ---- LLM path ------------------------------------------------------
    if llm_client.is_available():
        transcript = "\n".join(f"[{m['sender']}] {m['content']}" for m in messages)
        user = (
            "=== JOB ===\n" + _format_jd_brief(jd_record)
            + "\n\n=== CANDIDATE ===\n" + _format_candidate_brief(candidate)
            + "\n\n=== EXTRACTED FACTS SO FAR ===\n"
            + (_format_state_brief(state, jd_record) if state else "(none)")
            + "\n\n=== TRANSCRIPT ===\n" + transcript
            + "\n\nReturn the JSON now. Be conservative — PENDING on weak signal. "
              "Cite logistics mismatches explicitly when present."
        )
        parsed = llm_client.chat_json(
            CLASSIFIER_SYSTEM,
            [{"role": "user", "content": user}],
            temperature=0.1,
            max_tokens=350,
        )
        if parsed and parsed.get("label") in ("GREEN", "RED", "PENDING"):
            score = float(parsed.get("score", 0.0))
            return InterestResult(
                status=parsed["label"],
                score=round(max(0.0, min(100.0, score)), 2),
                reason=str(parsed.get("reason", "")).strip(),
                self_rating=parsed.get("self_rating") if isinstance(
                    parsed.get("self_rating"), int) else extracted.get("interest_rating"),
                positive_hits=list(parsed.get("positive_signals", []))[:6],
                negative_hits=list(parsed.get("negative_signals", []))[:6],
                source="llm",
            )

    # ---- Rule-based fallback (conservative) ---------------------------
    batch_convo = BatchConvo(
        candidate_id=candidate["candidate_id"],
        candidate_name=candidate["name"],
        persona=candidate.get("persona", "unknown"),
        turns=[BatchTurn(m["sender"], m["content"]) for m in messages],
    )
    rule = assess_interest(batch_convo)

    # Layer the structured screening facts on top of the rule-based score
    # so the heuristic path is also explainable.
    extra_pos: List[str] = []
    extra_neg: List[str] = []
    parsed_jd = jd_record.get("parsed", {}) or {}

    # Compensation comparison
    expected_comp = (extracted.get("compensation") or "").lower()
    salary_max = parsed_jd.get("salary_max_usd")
    if expected_comp and salary_max:
        # Pull a number out of the candidate's stated expectation, if any.
        import re as _re
        nums = [int(n.replace(",", "")) for n in _re.findall(r"\$?(\d{2,3}(?:,\d{3})+|\d{4,7})", expected_comp)]
        # Heuristic for "200k", "200K"
        if not nums:
            kmatch = _re.findall(r"(\d{2,3})\s*[kK]", expected_comp)
            nums = [int(k) * 1000 for k in kmatch]
        if nums and max(nums) > salary_max * 1.15:
            extra_neg.append("compensation expectation above band")
        elif nums and parsed_jd.get("salary_min_usd") and \
                parsed_jd["salary_min_usd"] * 0.9 <= max(nums) <= salary_max * 1.05:
            extra_pos.append("compensation within band")

    # Relocation comparison
    reloc = (extracted.get("relocation") or "").lower()
    work_mode = (parsed_jd.get("work_mode") or "").lower()
    if reloc == "not_willing" and work_mode in ("onsite", "hybrid"):
        extra_neg.append("relocation mismatch")
    elif reloc == "willing" and work_mode in ("onsite", "hybrid"):
        extra_pos.append("willing to relocate / onsite")

    # Skill self-ratings
    skill_ratings = extracted.get("skill_ratings") or []
    if skill_ratings:
        def _to_int(r):
            try:
                import re as _re2
                m = _re2.search(r"\d+", str(r))
                return int(m.group(0)) if m else None
            except Exception:
                return None
        ints = [_to_int(r.get("rating")) for r in skill_ratings]
        ints = [i for i in ints if i is not None]
        if ints:
            avg = sum(ints) / len(ints)
            if avg >= 7:
                extra_pos.append(f"strong skill self-ratings (avg {avg:.1f}/10)")
            elif avg <= 4 and len(ints) >= 2:
                extra_neg.append(f"weak skill self-ratings (avg {avg:.1f}/10)")

    score = rule.score
    # Compose label: only RED when both score is low AND there are
    # multiple negative signals (rule + structured) on DIFFERENT axes.
    total_neg = len(rule.negative_hits) + len(extra_neg)
    total_pos = len(rule.positive_hits) + len(extra_pos)

    # Light score nudges from structured signals (cap at ±10).
    nudge = 0.0
    nudge += 4.0 * len(extra_pos)
    nudge -= 4.0 * len(extra_neg)
    nudge = max(-10.0, min(10.0, nudge))
    score = max(0.0, min(100.0, score + nudge))

    if score >= GREEN_THRESHOLD and rule.self_rating not in (1, 2, 3, 4):
        label = "GREEN"
    elif score < 25 and total_neg >= 2:
        label = "RED"
    elif rule.self_rating is not None and rule.self_rating <= 4:
        label = "RED"
    else:
        label = "PENDING"

    reason_bits = [f"Signal-based score {score:.1f}/100. {rule.reasoning}"]
    if extra_pos:
        reason_bits.append("Structured positives: " + ", ".join(extra_pos))
    if extra_neg:
        reason_bits.append("Structured concerns: " + ", ".join(extra_neg))
    reason = " ".join(reason_bits)

    return InterestResult(
        status=label, score=round(score, 2), reason=reason,
        self_rating=rule.self_rating,
        positive_hits=(rule.positive_hits + extra_pos)[:8],
        negative_hits=(rule.negative_hits + extra_neg)[:8],
        source="rule-based",
    )


def manual_red(reason: str = "Candidate marked Not Interested.") -> InterestResult:
    return InterestResult(
        status="RED", score=0.0, reason=reason, self_rating=None,
        positive_hits=[], negative_hits=["explicit decline"], source="manual",
    )


# Backwards-compat: NUM_SCRIPTED_TURNS used by older tests / fallbacks.
NUM_SCRIPTED_TURNS = len(RECRUITER_SCRIPT)
