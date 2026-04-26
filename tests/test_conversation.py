"""Unit tests for conversation simulator and interest scoring."""
import unittest

from src.conversation import (
    assess_interest,
    simulate_conversation,
)
from src.jd_parser import parse_jd


SAMPLE_JD = """Senior Backend Engineer
Location: Bangalore (Hybrid)
Required:
- Python, FastAPI, PostgreSQL
"""


def _cand(persona):
    return {
        "id": "C-" + persona,
        "name": "Jane Doe",
        "title": "Senior Backend Engineer",
        "role_family": "Backend Engineer",
        "seniority": "Senior",
        "years_experience": 6,
        "current_company": "Acme",
        "location": "Bangalore, India",
        "work_mode_preference": "hybrid",
        "skills": ["Python", "FastAPI", "PostgreSQL"],
        "persona": persona,
        "summary": "Backend engineer",
    }


class TestConversationSimulator(unittest.TestCase):
    def test_conversation_has_4_exchanges(self):
        jd = parse_jd(SAMPLE_JD)
        c = simulate_conversation(jd, _cand("actively_looking"))
        # 4 recruiter + 4 candidate = 8 turns
        self.assertEqual(len(c.turns), 8)
        self.assertEqual(c.turns[0].speaker, "recruiter")
        self.assertEqual(c.turns[1].speaker, "candidate")

    def test_is_deterministic_with_same_seed(self):
        jd = parse_jd(SAMPLE_JD)
        a = simulate_conversation(jd, _cand("actively_looking"), seed=1)
        b = simulate_conversation(jd, _cand("actively_looking"), seed=1)
        self.assertEqual([t.message for t in a.turns],
                         [t.message for t in b.turns])

    def test_persona_names_in_conversation(self):
        jd = parse_jd(SAMPLE_JD)
        c = simulate_conversation(jd, _cand("actively_looking"))
        self.assertEqual(c.persona, "actively_looking")


class TestInterestAssessment(unittest.TestCase):
    def test_actively_looking_high_interest(self):
        jd = parse_jd(SAMPLE_JD)
        c = simulate_conversation(jd, _cand("actively_looking"))
        a = assess_interest(c)
        self.assertGreater(a.score, 75, f"Expected high, got {a.score}")

    def test_not_looking_low_interest(self):
        jd = parse_jd(SAMPLE_JD)
        c = simulate_conversation(jd, _cand("not_looking"))
        a = assess_interest(c)
        self.assertLess(a.score, 40, f"Expected low, got {a.score}")

    def test_passive_mid_low(self):
        jd = parse_jd(SAMPLE_JD)
        c = simulate_conversation(jd, _cand("passive"))
        a = assess_interest(c)
        self.assertLess(a.score, 55)

    def test_open_to_opportunities_mid(self):
        jd = parse_jd(SAMPLE_JD)
        c = simulate_conversation(jd, _cand("open_to_opportunities"))
        a = assess_interest(c)
        self.assertGreaterEqual(a.score, 35)
        self.assertLessEqual(a.score, 80)

    def test_self_rating_extracted_when_present(self):
        jd = parse_jd(SAMPLE_JD)
        c = simulate_conversation(jd, _cand("actively_looking"))
        a = assess_interest(c)
        # Actively-looking template always includes a numeric self-rating.
        self.assertIsNotNone(a.self_rating)
        self.assertGreaterEqual(a.self_rating, 7)


class TestInterestOrderingAcrossPersonas(unittest.TestCase):
    def test_active_higher_than_not_looking(self):
        jd = parse_jd(SAMPLE_JD)
        active = assess_interest(
            simulate_conversation(jd, _cand("actively_looking"))).score
        notlook = assess_interest(
            simulate_conversation(jd, _cand("not_looking"))).score
        self.assertGreater(active, notlook + 20)


if __name__ == "__main__":
    unittest.main()
