from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .jd_parser import ParsedJD

LLMCallable = Callable[[str, str], str]  # (system_prompt, user_prompt) -> reply


@dataclass
class Turn:
    speaker: str  # "recruiter" or "candidate"
    message: str


@dataclass
class Conversation:
    candidate_id: str
    candidate_name: str
    persona: str
    turns: List[Turn] = field(default_factory=list)

    def as_dict(self) -> Dict:
        return {
            "candidate_id": self.candidate_id,
            "candidate_name": self.candidate_name,
            "persona": self.persona,
            "transcript": [{"speaker": t.speaker, "message": t.message}
                           for t in self.turns],
        }

    def pretty(self) -> str:
        out = [f"Conversation with {self.candidate_name} ({self.persona})", "-" * 60]
        for t in self.turns:
            label = "Recruiter" if t.speaker == "recruiter" else self.candidate_name
            out.append(f"{label}: {t.message}")
        return "\n".join(out)


# ---------------------------------------------------------------------------
# Recruiter side: scripted outreach based on JD
# ---------------------------------------------------------------------------

def _recruiter_opener(jd: ParsedJD, candidate: Dict) -> str:
    company_hint = ""
    if candidate.get("current_company"):
        company_hint = f" Saw your work at {candidate['current_company']} — impressive."
    return (
        f"Hi {candidate['name'].split()[0]}, I'm reaching out about a "
        f"{jd.title} role we're hiring for"
        + (f" in {jd.location}" if jd.location else "")
        + f".{company_hint} Would you be open to a quick chat about it?"
    )


def _recruiter_role_pitch(jd: ParsedJD, candidate: Dict) -> str:
    skills = ", ".join(jd.required_skills[:4]) if jd.required_skills else "your areas"
    mode = f" ({jd.work_mode})" if jd.work_mode else ""
    return (
        f"The role focuses on {skills}. It's a "
        f"{jd.seniority or 'senior'} position{mode}. "
        "What excites you about a move right now — or what would need to be true "
        "for you to consider it?"
    )


def _recruiter_timeline_comp(jd: ParsedJD, candidate: Dict) -> str:
    if jd.salary_min_usd and jd.salary_max_usd:
        comp = f"The band is approximately ${jd.salary_min_usd:,}-${jd.salary_max_usd:,}."
    else:
        comp = "Compensation is competitive and tailored to the level."
    return (
        f"{comp} If this moved forward, how soon could you realistically "
        "start interviewing, and what's your current notice period?"
    )


def _recruiter_closer(jd: ParsedJD, candidate: Dict) -> str:
    return (
        "Great — last question: on a scale of 1-10, how interested are you in "
        "exploring this further, and is there anything specific you'd want to "
        "learn more about before a first call?"
    )


RECRUITER_SCRIPT = [
    _recruiter_opener,
    _recruiter_role_pitch,
    _recruiter_timeline_comp,
    _recruiter_closer,
]


# ---------------------------------------------------------------------------
# Candidate side: persona-driven response templates
# ---------------------------------------------------------------------------

# Each persona maps turn-index -> list of candidate templates.
# Templates support placeholders: {role}, {skills}, {location}.
PERSONA_RESPONSES: Dict[str, List[List[str]]] = {
    "actively_looking": [
        [
            "Hi! Yes, I'd love to hear more — I've actually been exploring new "
            "opportunities in {role} recently.",
            "Hey, thanks for reaching out. Happy to chat, the timing is good.",
        ],
        [
            "I'm most excited by scale, ownership, and modern tooling. The "
            "{skills} stack is right in my wheelhouse. I'd move for the right "
            "challenge and team.",
            "Honestly, impact and growth. If the team ships fast and the "
            "problems are hard, I'm in. {skills} is exactly what I want to "
            "work on.",
        ],
        [
            "I can start interviewing this week. Notice period is 30 days but "
            "I might be able to negotiate that down.",
            "Pretty much immediately on interviews. I'm on a 2-month notice "
            "but open to buyout conversations.",
        ],
        [
            "I'd say a 9/10. I'd love to learn more about the team, the "
            "tech choices, and the growth trajectory.",
            "Strong 8 — send me the JD and any info on the team, and let's "
            "set up that first call.",
        ],
    ],
    "open_to_opportunities": [
        [
            "Hi — thanks for reaching out. I'm not actively looking, but I'm "
            "open to hearing about interesting roles.",
            "Hey, I'm generally happy where I am but always curious. "
            "Tell me more.",
        ],
        [
            "I'd consider a move for a meaningful step up — larger scope, "
            "better tech stack, or a stronger team. {skills} is relevant to "
            "what I do today.",
            "It would need to be a clear improvement on growth or scope. "
            "I'd want to know more about how {role} fits into the roadmap.",
        ],
        [
            "I could interview in a couple of weeks — happy to do an intro "
            "call sooner. Notice is 2 months.",
            "Let's do an intro chat first — I can free up time next week. "
            "Notice period is 60 days.",
        ],
        [
            "Maybe a 6 or 7 right now. I'd want to learn more about the "
            "team, compensation, and the actual day-to-day work before "
            "moving forward.",
            "Around a 6. Share the JD details and I'll take a serious look.",
        ],
    ],
    "passive": [
        [
            "Hi. Appreciate the note — I'm not really looking at the moment "
            "but happy to hear a quick summary.",
            "Thanks for reaching out. I'm pretty settled but will hear you out.",
        ],
        [
            "Honestly, I'd need a very compelling reason to move. Team, "
            "mission, and comp would all need to be significantly better.",
            "I'm comfortable where I am. It would take a strong pull — "
            "something genuinely unique — for me to consider switching.",
        ],
        [
            "If I did explore, it wouldn't be for a couple of months at "
            "least. Notice is 3 months.",
            "Realistically, not soon. I'd need time to think before any "
            "interviews.",
        ],
        [
            "I'd say a 3 or 4 right now. Happy to stay in touch if things "
            "change on either side.",
            "Maybe a 4. Let's keep the conversation open but I'm not "
            "actively pursuing this.",
        ],
    ],
    "not_looking": [
        [
            "Hi — thanks, but I'm not currently looking. Appreciate you "
            "thinking of me though.",
            "Hey, I'm happy in my current role and not exploring.",
        ],
        [
            "Nothing specific would pull me out right now — I'm committed "
            "to what I'm building here.",
            "I'd really need to see something extraordinary. It's not on "
            "my radar.",
        ],
        [
            "I wouldn't interview in the foreseeable future. Notice is 3 "
            "months if that ever changed.",
            "Realistically not in the next 6+ months.",
        ],
        [
            "Probably a 2. But thanks for reaching out — feel free to "
            "ping again in a year or so.",
            "Honestly a 1 or 2 right now.",
        ],
    ],
    "price_sensitive": [
        [
            "Hey — open to chat, but comp and location are my main "
            "priorities right now.",
            "Hi, I'll consider it but let's be upfront about the numbers.",
        ],
        [
            "What would move me is a significant comp jump. The {role} "
            "work is fine but I'm optimizing for total comp and remote "
            "flexibility.",
            "Honestly — money and flexibility. If the comp is right and "
            "the work is reasonable, I'm interested.",
        ],
        [
            "I can interview immediately if the band works. Otherwise it's "
            "not worth the time. My expectations are on the higher end.",
            "Let me know the band first — if it's competitive, I'll "
            "prioritize this.",
        ],
        [
            "A 7 if the comp is right, a 3 if not. Can you share the band?",
            "Depends entirely on comp. If the numbers work, I'm a solid 8.",
        ],
    ],
}


# Interest score signals (weights sum to ~1.0 when applied)
POSITIVE_SIGNALS = [
    "love", "interested", "excited", "yes", "happy to chat", "sounds great",
    "sign me up", "let's do", "let me know", "tell me more",
    "i'd move", "i'm in", "send me",
]
NEGATIVE_SIGNALS = [
    "not looking", "not really looking", "happy where i am", "not interested",
    "not on my radar", "not currently", "no thanks", "pass", "decline",
    "not in the foreseeable",
]
HEDGE_SIGNALS = [
    "maybe", "depends", "perhaps", "possibly", "i'd need", "would need",
    "if the comp", "compelling reason",
]

# Scale rating extractor: catches "9/10", "8 out of 10", "a solid 7"
import re
_SCALE_RE = re.compile(r"\b(10|[0-9])\s*(?:/10|out of 10)\b", re.IGNORECASE)
# Loose scale: rating-ish phrasing followed by a digit that is NOT a duration
# (e.g. "a 2-month notice" must NOT match). We exclude followups like months,
# weeks, years, days, hours, minutes, %, or a hyphen (compound time words).
_LOOSE_SCALE_RE = re.compile(
    r"\b(?:a|solid|strong|around|about|maybe|say)\s+(?:an?\s+)?"
    r"(10|[0-9])(?![\-\d]|\s*(?:month|week|year|day|hour|minute|%|k\b))",
    re.IGNORECASE,
)


def _render(template: str, jd: ParsedJD, candidate: Dict) -> str:
    role = jd.role_family or jd.title.split(" — ")[0]
    skills = ", ".join(jd.required_skills[:3]) if jd.required_skills else "the stack"
    location = jd.location or candidate.get("location", "our location")
    return template.format(role=role, skills=skills, location=location)


def simulate_conversation(
    jd: ParsedJD,
    candidate: Dict,
    seed: int = 0,
    llm_callable: Optional[LLMCallable] = None,
) -> Conversation:
    """
    Simulate a 4-turn exchange between recruiter and candidate.

    If llm_callable is provided, candidate replies come from the LLM. Otherwise
    persona templates are used (deterministic, given seed).
    """
    rng = random.Random(hash((candidate["id"], seed)) & 0xFFFFFFFF)
    persona = candidate.get("persona", "open_to_opportunities")
    templates = PERSONA_RESPONSES.get(persona, PERSONA_RESPONSES["open_to_opportunities"])

    convo = Conversation(
        candidate_id=candidate["id"],
        candidate_name=candidate["name"],
        persona=persona,
    )

    for turn_idx, recruiter_fn in enumerate(RECRUITER_SCRIPT):
        r_msg = recruiter_fn(jd, candidate)
        convo.turns.append(Turn("recruiter", r_msg))

        if llm_callable is not None:
            system = (
                f"You are {candidate['name']}, a {candidate['title']} with "
                f"{candidate['years_experience']}y experience. Your engagement "
                f"persona is '{persona}'. Reply briefly and in character."
            )
            reply = llm_callable(system, r_msg)
        else:
            template = rng.choice(templates[turn_idx])
            reply = _render(template, jd, candidate)
        convo.turns.append(Turn("candidate", reply))

    return convo


# ---------------------------------------------------------------------------
# Interest scoring
# ---------------------------------------------------------------------------

@dataclass
class InterestAssessment:
    score: float  # 0-100
    self_rating: Optional[int]  # scale they mentioned, if any
    positive_hits: List[str]
    negative_hits: List[str]
    hedge_hits: List[str]
    reasoning: str


def assess_interest(convo: Conversation) -> InterestAssessment:
    """Analyze candidate turns to produce an interest score on 0-100."""
    candidate_text = " ".join(
        t.message.lower() for t in convo.turns if t.speaker == "candidate"
    )

    pos = [k for k in POSITIVE_SIGNALS if k in candidate_text]
    neg = [k for k in NEGATIVE_SIGNALS if k in candidate_text]
    hedge = [k for k in HEDGE_SIGNALS if k in candidate_text]

    # Self-reported rating (most reliable signal when present)
    self_rating = None
    m = _SCALE_RE.search(candidate_text)
    if m:
        self_rating = int(m.group(1))
    else:
        m = _LOOSE_SCALE_RE.search(candidate_text)
        if m:
            val = int(m.group(1))
            if 1 <= val <= 10:
                self_rating = val

    # Base score from signal counts (normalized)
    sig_total = len(pos) + len(neg) + len(hedge) + 1
    raw = (len(pos) - 1.3 * len(neg) - 0.3 * len(hedge)) / sig_total
    # Map from ~[-1, 1] to [0, 100]
    sig_score = max(0.0, min(100.0, 50 + raw * 50))

    # Blend with self-rating if available (self-rating is 60% weight)
    if self_rating is not None:
        final = 0.4 * sig_score + 0.6 * (self_rating * 10)
    else:
        final = sig_score

    reasoning_parts = []
    if self_rating is not None:
        reasoning_parts.append(f"self-rating {self_rating}/10")
    reasoning_parts.append(f"{len(pos)} positive, {len(neg)} negative, "
                           f"{len(hedge)} hedge signals")
    reasoning = "; ".join(reasoning_parts)

    return InterestAssessment(
        score=round(final, 2),
        self_rating=self_rating,
        positive_hits=pos,
        negative_hits=neg,
        hedge_hits=hedge,
        reasoning=reasoning,
    )
