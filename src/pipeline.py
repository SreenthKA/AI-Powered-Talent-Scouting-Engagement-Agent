from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .candidate_generator import load_pool
from .conversation import (
    Conversation,
    InterestAssessment,
    assess_interest,
    simulate_conversation,
)
from .jd_parser import ParsedJD, parse_jd
from .matcher import Match, rank_candidates

DEFAULT_POOL = Path(__file__).parent / "data" / "candidates.json"

FINAL_WEIGHTS = {"match": 0.6, "interest": 0.4}


@dataclass
class ShortlistEntry:
    rank: int
    candidate: Dict
    match_score: float
    interest_score: float
    final_score: float
    match: Match
    conversation: Conversation
    interest: InterestAssessment

    def to_dict(self) -> Dict:
        return {
            "rank": self.rank,
            "final_score": round(self.final_score, 2),
            "match_score": round(self.match_score, 2),
            "interest_score": round(self.interest_score, 2),
            "candidate": {
                "id": self.candidate["id"],
                "name": self.candidate["name"],
                "title": self.candidate["title"],
                "current_company": self.candidate["current_company"],
                "location": self.candidate["location"],
                "years_experience": self.candidate["years_experience"],
                "seniority": self.candidate["seniority"],
                "skills": self.candidate["skills"],
                "expected_salary_usd": self.candidate["expected_salary_usd"],
                "availability_weeks": self.candidate["availability_weeks"],
            },
            "why_matched": {
                "matched_required": self.match.matched_required,
                "missing_required": self.match.missing_required,
                "matched_nice_to_have": self.match.matched_nice,
                "breakdown": [
                    {
                        "component": b.component,
                        "points": round(b.weighted_points, 2),
                        "reasoning": b.reasoning,
                    }
                    for b in self.match.breakdown
                ],
            },
            "interest_assessment": {
                "score": self.interest_score,
                "self_rating_out_of_10": self.interest.self_rating,
                "positive_signals": self.interest.positive_hits,
                "negative_signals": self.interest.negative_hits,
                "hedge_signals": self.interest.hedge_hits,
                "reasoning": self.interest.reasoning,
            },
            "conversation": self.conversation.as_dict(),
            "ranking_explanation": (
                f"Final = {FINAL_WEIGHTS['match']}×{round(self.match_score,1)} "
                f"(match) + {FINAL_WEIGHTS['interest']}×"
                f"{round(self.interest_score,1)} (interest) = "
                f"{round(self.final_score,2)}"
            ),
        }


@dataclass
class PipelineResult:
    parsed_jd: ParsedJD
    shortlist: List[ShortlistEntry]
    pool_size: int
    engaged_count: int

    def to_dict(self) -> Dict:
        return {
            "parsed_jd": {k: v for k, v in self.parsed_jd.to_dict().items()
                          if k != "raw_text"},
            "pool_size": self.pool_size,
            "engaged_count": self.engaged_count,
            "shortlist": [e.to_dict() for e in self.shortlist],
        }


def run_pipeline(
    jd_text: str,
    pool_path: Optional[Path] = None,
    match_top_k: int = 25,
    engage_top_k: int = 10,
    final_top_k: int = 5,
    llm_callable: Optional[Callable] = None,
) -> PipelineResult:
    """
    Run the full talent-scouting pipeline.

    Stages:
      1. Parse JD.
      2. Match and rank all candidates in the pool by match score; keep top match_top_k.
      3. Simulate conversations with the top engage_top_k of those.
      4. Assess interest from each conversation.
      5. Compute final blended score and return top final_top_k.

    The two-tier cutoff (match_top_k → engage_top_k) mirrors real outreach:
    you don't message 200 people; you message the top few dozen based on fit.
    """
    parsed = parse_jd(jd_text)
    pool = load_pool(pool_path or DEFAULT_POOL)
    matched = rank_candidates(parsed, pool, top_k=match_top_k)

    entries: List[ShortlistEntry] = []
    to_engage = matched[:engage_top_k]
    for m in to_engage:
        convo = simulate_conversation(parsed, m.candidate, seed=0,
                                      llm_callable=llm_callable)
        interest = assess_interest(convo)
        final = (FINAL_WEIGHTS["match"] * m.total_score
                 + FINAL_WEIGHTS["interest"] * interest.score)
        entries.append(ShortlistEntry(
            rank=0,  # assigned after sort
            candidate=m.candidate,
            match_score=m.total_score,
            interest_score=interest.score,
            final_score=final,
            match=m,
            conversation=convo,
            interest=interest,
        ))

    entries.sort(key=lambda e: e.final_score, reverse=True)
    for i, e in enumerate(entries, start=1):
        e.rank = i
    shortlist = entries[:final_top_k]

    return PipelineResult(
        parsed_jd=parsed,
        shortlist=shortlist,
        pool_size=len(pool),
        engaged_count=len(entries),
    )


def save_result(result: PipelineResult, path: str | Path) -> None:
    Path(path).write_text(json.dumps(result.to_dict(), indent=2, default=str))
