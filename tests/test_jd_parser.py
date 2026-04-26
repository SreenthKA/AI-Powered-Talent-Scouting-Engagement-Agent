"""Unit tests for JD parser."""
import unittest

from src.jd_parser import parse_jd


class TestJDParser(unittest.TestCase):
    def test_parses_title_and_role(self):
        jd = "Senior Backend Engineer\n\n5+ years of Python, FastAPI, PostgreSQL"
        p = parse_jd(jd)
        self.assertEqual(p.title, "Senior Backend Engineer")
        self.assertEqual(p.role_family, "Backend Engineer")
        self.assertEqual(p.seniority, "Senior")

    def test_years_range(self):
        p = parse_jd("X\n3-5 years of experience with Python")
        self.assertEqual(p.min_years, 3)
        self.assertEqual(p.max_years, 5)

    def test_years_plus(self):
        p = parse_jd("X\n7+ years in backend with Python")
        self.assertEqual(p.min_years, 7)
        self.assertIsNone(p.max_years)

    def test_required_vs_nice(self):
        text = """Role Title
        Required:
        - Python, PostgreSQL
        Nice to have:
        - Kubernetes, Terraform
        """
        p = parse_jd(text)
        self.assertIn("Python", p.required_skills)
        self.assertIn("PostgreSQL", p.required_skills)
        self.assertIn("Kubernetes", p.nice_to_have_skills)
        self.assertIn("Terraform", p.nice_to_have_skills)
        self.assertNotIn("Kubernetes", p.required_skills)

    def test_work_mode_remote(self):
        p = parse_jd("Remote Data Engineer\nRemote-friendly, Python and Spark")
        self.assertEqual(p.work_mode, "remote")

    def test_salary_usd(self):
        p = parse_jd("ML Engineer\n5+ years Python\nComp: $150k-$200k")
        self.assertEqual(p.salary_min_usd, 150000)
        self.assertEqual(p.salary_max_usd, 200000)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            parse_jd("")

    def test_no_skills_detected(self):
        p = parse_jd("Generic Role\nLooking for a team player")
        self.assertEqual(p.required_skills, [])

    def test_location_extraction(self):
        p = parse_jd("X\nLocation: Bangalore (Hybrid)\nPython")
        self.assertIn("Bangalore", p.location)


if __name__ == "__main__":
    unittest.main()
