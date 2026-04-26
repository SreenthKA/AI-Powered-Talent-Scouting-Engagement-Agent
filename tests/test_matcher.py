"""Unit tests for candidate matcher."""
import unittest

from src.jd_parser import parse_jd
from src.matcher import rank_candidates, score_candidate


SAMPLE_JD = """Senior Backend Engineer
Location: Bangalore (Hybrid)
Required:
- 5+ years of experience
- Python, FastAPI, PostgreSQL, Redis, Kafka, AWS, Docker
Nice to have:
- Kubernetes, Terraform
"""


def _cand(**overrides):
    base = {
        "id": "C0001",
        "name": "Test Cand",
        "title": "Senior Backend Engineer",
        "role_family": "Backend Engineer",
        "seniority": "Senior",
        "years_experience": 6,
        "current_company": "Acme",
        "previous_companies": [],
        "location": "Bangalore, India",
        "work_mode_preference": "hybrid",
        "skills": ["Python", "FastAPI", "PostgreSQL", "Redis", "Kafka",
                   "AWS", "Docker", "Kubernetes"],
        "education": "B.Tech",
        "expected_salary_usd": 140000,
        "availability_weeks": 4,
        "persona": "actively_looking",
        "summary": "Backend engineer",
    }
    base.update(overrides)
    return base


class TestMatcher(unittest.TestCase):
    def test_perfect_match_high_score(self):
        jd = parse_jd(SAMPLE_JD)
        m = score_candidate(jd, _cand())
        self.assertGreater(m.total_score, 85)
        self.assertEqual(m.missing_required, [])

    def test_partial_skill_coverage(self):
        jd = parse_jd(SAMPLE_JD)
        m = score_candidate(jd, _cand(skills=["Python", "PostgreSQL"]))
        self.assertLess(m.total_score, 75)
        self.assertTrue(len(m.missing_required) > 0)

    def test_experience_gap_penalized(self):
        jd = parse_jd(SAMPLE_JD)
        senior = score_candidate(jd, _cand(years_experience=6))
        junior = score_candidate(jd, _cand(years_experience=1,
                                           seniority="Junior"))
        self.assertGreater(senior.total_score, junior.total_score)

    def test_ranking_orders_descending(self):
        jd = parse_jd(SAMPLE_JD)
        pool = [
            _cand(id="A", skills=["Python"]),                       # weak
            _cand(id="B"),                                          # strong
            _cand(id="C", skills=["Python", "FastAPI", "PostgreSQL"]),  # mid
        ]
        ranked = rank_candidates(jd, pool, top_k=3)
        scores = [m.total_score for m in ranked]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(ranked[0].candidate["id"], "B")

    def test_breakdown_is_explainable(self):
        jd = parse_jd(SAMPLE_JD)
        m = score_candidate(jd, _cand())
        components = {b.component for b in m.breakdown}
        self.assertIn("Required skills", components)
        self.assertIn("Experience", components)
        self.assertIn("Seniority", components)
        self.assertIn("Location / work-mode", components)
        # Every item has non-empty reasoning
        for b in m.breakdown:
            self.assertTrue(b.reasoning)

    def test_location_remote_flexibility(self):
        jd_remote = parse_jd("Backend Engineer\nRemote-first, Python, PostgreSQL")
        m = score_candidate(jd_remote,
                            _cand(location="Remote (India)",
                                  work_mode_preference="remote"))
        loc_pt = next(b for b in m.breakdown
                      if b.component == "Location / work-mode")
        self.assertGreaterEqual(loc_pt.score_0_1, 0.9)


if __name__ == "__main__":
    unittest.main()
