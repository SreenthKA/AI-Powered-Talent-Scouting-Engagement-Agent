from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .jd_parser import ParsedJD

# Minimal English stopword set — enough to denoise TF-IDF on short docs.
_STOPWORDS = {
    "a", "an", "and", "or", "but", "the", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "of", "in",
    "on", "at", "to", "from", "by", "with", "for", "about", "as", "into",
    "through", "during", "after", "before", "above", "below", "between",
    "out", "off", "over", "under", "again", "further", "then", "once", "here",
    "there", "when", "where", "why", "how", "all", "any", "both", "each",
    "few", "more", "most", "other", "some", "such", "no", "nor", "not",
    "only", "own", "same", "so", "than", "too", "very", "can", "will", "just",
    "should", "now", "i", "you", "we", "they", "he", "she", "it", "this",
    "that", "these", "those", "our", "your", "their", "his", "her", "its",
    "also", "may", "would", "could", "who", "what", "which", "while",
}

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\+\#\.\-]*")


def _tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)
            if t.lower() not in _STOPWORDS and len(t) > 1]


def _tfidf_cosine(doc_a: str, doc_b: str) -> float:
    """Compute TF-IDF cosine similarity between two documents (no sklearn)."""
    tokens_a, tokens_b = _tokenize(doc_a), _tokenize(doc_b)
    if not tokens_a or not tokens_b:
        return 0.0
    tf_a, tf_b = Counter(tokens_a), Counter(tokens_b)
    vocab = set(tf_a) | set(tf_b)
    # IDF with just two docs is degenerate, so use smoothed IDF over the two:
    # terms in both docs get weight log(2/2+1)=low, terms in one get higher.
    # This still penalizes stop-like tokens that survived filtering.
    def idf(term):
        df = (1 if term in tf_a else 0) + (1 if term in tf_b else 0)
        return math.log((2 + 1) / (df + 1)) + 1

    def vec(tf):
        return {t: (tf[t] / max(1, sum(tf.values()))) * idf(t) for t in vocab}

    va, vb = vec(tf_a), vec(tf_b)
    num = sum(va[t] * vb[t] for t in vocab)
    den = (math.sqrt(sum(v * v for v in va.values()))
           * math.sqrt(sum(v * v for v in vb.values())))
    if den == 0:
        return 0.0
    return num / den

WEIGHTS = {
    "required_skills": 40,
    "nice_to_have": 10,
    "semantic_role": 15,
    "experience": 15,
    "seniority": 10,
    "location": 10,
}

SENIORITY_ORDER = ["Junior", "Mid", "Senior", "Staff", "Principal"]


@dataclass
class MatchBreakdown:
    component: str
    score_0_1: float
    weighted_points: float
    reasoning: str


@dataclass
class Match:
    candidate: Dict
    total_score: float  # 0-100
    breakdown: List[MatchBreakdown] = field(default_factory=list)
    matched_required: List[str] = field(default_factory=list)
    missing_required: List[str] = field(default_factory=list)
    matched_nice: List[str] = field(default_factory=list)

    def explain(self) -> str:
        lines = [
            f"Match for {self.candidate['name']} ({self.candidate['title']})",
            f"  Total: {self.total_score:.1f}/100",
        ]
        for b in self.breakdown:
            lines.append(
                f"  - {b.component}: {b.weighted_points:.1f} pts — {b.reasoning}"
            )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Component scorers
# ---------------------------------------------------------------------------

def _skill_coverage(required: List[str], candidate_skills: List[str]
                    ) -> tuple[float, List[str], List[str]]:
    if not required:
        return 1.0, [], []
    cand_set = {s.lower() for s in candidate_skills}
    matched = [s for s in required if s.lower() in cand_set]
    missing = [s for s in required if s.lower() not in cand_set]
    return len(matched) / len(required), matched, missing


def _semantic_role_similarity(jd_text: str, candidate: Dict) -> float:
    """TF-IDF cosine similarity between JD and candidate profile (pure Python)."""
    cand_doc = " ".join([
        candidate.get("title", ""),
        candidate.get("role_family", ""),
        candidate.get("summary", ""),
        " ".join(candidate.get("skills", [])),
    ])
    sim = _tfidf_cosine(jd_text, cand_doc)
    # TF-IDF cosine across a JD vs a short candidate blurb typically lives
    # in [0, 0.5]. Rescale so strong fits approach 1.0.
    return float(min(1.0, sim / 0.5))


def _experience_match(jd: ParsedJD, candidate: Dict) -> tuple[float, str]:
    years = candidate.get("years_experience", 0)
    lo = jd.min_years
    hi = jd.max_years
    if lo is None and hi is None:
        return 1.0, "No experience requirement specified"
    if lo is not None and hi is not None:
        if lo <= years <= hi:
            return 1.0, f"{years}y experience within target {lo}-{hi}y"
        gap = min(abs(years - lo), abs(years - hi))
        score = max(0.0, 1 - gap / 5)
        return score, f"{years}y experience (target {lo}-{hi}y, gap {gap}y)"
    if lo is not None:
        if years >= lo:
            # Slight bonus for being well above minimum, capped
            return 1.0, f"{years}y experience meets {lo}y+ minimum"
        gap = lo - years
        score = max(0.0, 1 - gap / 3)
        return score, f"{years}y experience — {gap}y short of {lo}y minimum"
    # Only hi given (rare)
    if years <= hi:
        return 1.0, f"{years}y within max of {hi}y"
    gap = years - hi
    return max(0.0, 1 - gap / 5), f"{years}y exceeds max of {hi}y by {gap}y"


def _seniority_match(jd: ParsedJD, candidate: Dict) -> tuple[float, str]:
    jd_level = jd.seniority
    cand_level = candidate.get("seniority")
    if jd_level is None or cand_level is None:
        return 0.7, "Seniority not explicitly specified — neutral match"
    if jd_level == cand_level:
        return 1.0, f"Both are {jd_level}"
    try:
        j = SENIORITY_ORDER.index(jd_level)
        c = SENIORITY_ORDER.index(cand_level)
    except ValueError:
        return 0.5, "Unknown seniority label"
    diff = abs(j - c)
    score = max(0.0, 1 - diff * 0.4)
    return score, f"Candidate is {cand_level}, JD asks {jd_level} (diff={diff})"


def _location_match(jd: ParsedJD, candidate: Dict) -> tuple[float, str]:
    cand_loc = (candidate.get("location") or "").lower()
    cand_mode = candidate.get("work_mode_preference")
    jd_loc = (jd.location or "").lower()
    jd_mode = jd.work_mode

    # Perfect: remote role + any remote-friendly candidate
    if jd_mode == "remote":
        if cand_mode == "remote":
            return 1.0, "Both remote"
        return 0.85, f"JD remote, candidate prefers {cand_mode}"

    # Onsite / hybrid: prefer same city
    if jd_loc and jd_loc in cand_loc:
        if jd_mode and cand_mode and jd_mode == cand_mode:
            return 1.0, f"Same location and work-mode ({jd_mode})"
        return 0.9, f"Same location ({jd.location})"

    # Remote-preferring candidate applying to hybrid role → partial
    if cand_mode == "remote":
        return 0.6, f"Candidate in {candidate.get('location')} prefers remote"

    return 0.4, f"Different locations: JD={jd.location}, candidate={candidate.get('location')}"


# ---------------------------------------------------------------------------
# Top-level matcher
# ---------------------------------------------------------------------------

def score_candidate(jd: ParsedJD, candidate: Dict) -> Match:
    breakdown: List[MatchBreakdown] = []

    # Required skills
    req_cov, req_matched, req_missing = _skill_coverage(
        jd.required_skills, candidate["skills"]
    )
    breakdown.append(MatchBreakdown(
        component="Required skills",
        score_0_1=req_cov,
        weighted_points=req_cov * WEIGHTS["required_skills"],
        reasoning=(
            f"{len(req_matched)}/{len(jd.required_skills)} matched "
            f"[{', '.join(req_matched) or '—'}]"
            + (f"; missing [{', '.join(req_missing)}]" if req_missing else "")
        ),
    ))

    # Nice-to-have skills
    nice_cov, nice_matched, _ = _skill_coverage(
        jd.nice_to_have_skills, candidate["skills"]
    )
    if jd.nice_to_have_skills:
        breakdown.append(MatchBreakdown(
            component="Nice-to-have skills",
            score_0_1=nice_cov,
            weighted_points=nice_cov * WEIGHTS["nice_to_have"],
            reasoning=f"{len(nice_matched)}/{len(jd.nice_to_have_skills)} matched",
        ))
    else:
        breakdown.append(MatchBreakdown(
            component="Nice-to-have skills",
            score_0_1=1.0,
            weighted_points=WEIGHTS["nice_to_have"],
            reasoning="No nice-to-have skills specified",
        ))

    # Semantic role similarity
    sem = _semantic_role_similarity(jd.raw_text, candidate)
    breakdown.append(MatchBreakdown(
        component="Role/title semantic fit",
        score_0_1=sem,
        weighted_points=sem * WEIGHTS["semantic_role"],
        reasoning=f"TF-IDF cosine={sem:.2f} between JD and candidate profile",
    ))

    # Experience
    exp, exp_reason = _experience_match(jd, candidate)
    breakdown.append(MatchBreakdown(
        component="Experience",
        score_0_1=exp,
        weighted_points=exp * WEIGHTS["experience"],
        reasoning=exp_reason,
    ))

    # Seniority
    sen, sen_reason = _seniority_match(jd, candidate)
    breakdown.append(MatchBreakdown(
        component="Seniority",
        score_0_1=sen,
        weighted_points=sen * WEIGHTS["seniority"],
        reasoning=sen_reason,
    ))

    # Location / work mode
    loc, loc_reason = _location_match(jd, candidate)
    breakdown.append(MatchBreakdown(
        component="Location / work-mode",
        score_0_1=loc,
        weighted_points=loc * WEIGHTS["location"],
        reasoning=loc_reason,
    ))

    total = sum(b.weighted_points for b in breakdown)
    return Match(
        candidate=candidate,
        total_score=round(total, 2),
        breakdown=breakdown,
        matched_required=req_matched,
        missing_required=req_missing,
        matched_nice=nice_matched,
    )


def rank_candidates(jd: ParsedJD, pool: List[Dict], top_k: int = 25
                    ) -> List[Match]:
    scored = [score_candidate(jd, c) for c in pool]
    scored.sort(key=lambda m: m.total_score, reverse=True)
    return scored[:top_k]
