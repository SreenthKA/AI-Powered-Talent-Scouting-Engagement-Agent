"""End-to-end pipeline integration tests."""
import unittest
from pathlib import Path

from src.pipeline import run_pipeline

SAMPLE_JD = Path(__file__).parent.parent / "samples" / "sample_jd.txt"


class TestPipeline(unittest.TestCase):
    def test_end_to_end_produces_ranked_shortlist(self):
        jd_text = SAMPLE_JD.read_text(encoding="utf-8")
        result = run_pipeline(jd_text, final_top_k=5, engage_top_k=10)
        self.assertEqual(len(result.shortlist), 5)
        # Ranks assigned 1..N
        self.assertEqual([e.rank for e in result.shortlist], [1, 2, 3, 4, 5])
        # Final scores are strictly non-increasing
        finals = [e.final_score for e in result.shortlist]
        self.assertEqual(finals, sorted(finals, reverse=True))

    def test_shortlist_entries_carry_explainability(self):
        jd_text = SAMPLE_JD.read_text(encoding="utf-8")
        result = run_pipeline(jd_text, final_top_k=3, engage_top_k=5)
        for e in result.shortlist:
            d = e.to_dict()
            self.assertIn("why_matched", d)
            self.assertIn("breakdown", d["why_matched"])
            self.assertGreater(len(d["why_matched"]["breakdown"]), 0)
            self.assertIn("interest_assessment", d)
            self.assertIn("conversation", d)
            self.assertIn("ranking_explanation", d)

    def test_deterministic_run(self):
        jd_text = SAMPLE_JD.read_text(encoding="utf-8")
        r1 = run_pipeline(jd_text, final_top_k=5, engage_top_k=10)
        r2 = run_pipeline(jd_text, final_top_k=5, engage_top_k=10)
        ids1 = [e.candidate["id"] for e in r1.shortlist]
        ids2 = [e.candidate["id"] for e in r2.shortlist]
        self.assertEqual(ids1, ids2)
        self.assertEqual(
            [round(e.final_score, 2) for e in r1.shortlist],
            [round(e.final_score, 2) for e in r2.shortlist],
        )

    def test_top_candidate_is_backend_engineer_for_backend_jd(self):
        jd_text = SAMPLE_JD.read_text(encoding="utf-8")
        result = run_pipeline(jd_text, final_top_k=5, engage_top_k=10)
        top = result.shortlist[0].candidate
        # Topmost should be a backend-family candidate for a backend JD
        self.assertEqual(top["role_family"], "Backend Engineer")


if __name__ == "__main__":
    unittest.main()
