from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List

FIRST_NAMES = [
    "Aarav", "Priya", "Rohan", "Anika", "Vikram", "Meera", "Arjun", "Sara",
    "Kabir", "Isha", "Rahul", "Neha", "Dev", "Riya", "Aditya", "Tara",
    "Liam", "Emma", "Noah", "Olivia", "Ethan", "Ava", "Mason", "Sophia",
    "Lucas", "Isabella", "Logan", "Mia", "James", "Charlotte", "Benjamin",
    "Amelia", "Elijah", "Harper", "Oliver", "Evelyn", "Wei", "Mei", "Hiro",
    "Yuki", "Carlos", "Lucia", "Santiago", "Valentina", "Aisha", "Omar",
    "Fatima", "Hassan", "Chen", "Jin",
]

LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Iyer", "Reddy", "Khan", "Singh", "Rao",
    "Gupta", "Mehta", "Nair", "Pillai", "Smith", "Johnson", "Williams",
    "Brown", "Jones", "Garcia", "Martinez", "Davis", "Rodriguez", "Wilson",
    "Anderson", "Taylor", "Thomas", "Lee", "Kim", "Park", "Chen", "Wang",
    "Zhang", "Liu", "Ahmed", "Hussain", "Ali", "Ibrahim", "Silva", "Santos",
    "Lopez", "Gonzalez",
]

LOCATIONS = [
    ("Bangalore, India", "hybrid"),
    ("Hyderabad, India", "hybrid"),
    ("Mumbai, India", "onsite"),
    ("Pune, India", "hybrid"),
    ("Delhi NCR, India", "hybrid"),
    ("Chennai, India", "onsite"),
    ("Remote (India)", "remote"),
    ("San Francisco, USA", "hybrid"),
    ("New York, USA", "hybrid"),
    ("Seattle, USA", "onsite"),
    ("Austin, USA", "hybrid"),
    ("Remote (US)", "remote"),
    ("London, UK", "hybrid"),
    ("Berlin, Germany", "remote"),
    ("Singapore", "onsite"),
    ("Toronto, Canada", "hybrid"),
    ("Remote (Global)", "remote"),
    ("Dubai, UAE", "onsite"),
    ("Amsterdam, Netherlands", "hybrid"),
    ("Sydney, Australia", "hybrid"),
]

# Role archetypes with realistic skill bundles
ROLE_TEMPLATES = {
    "Backend Engineer": {
        "core": ["Python", "REST APIs", "PostgreSQL", "Docker", "Git"],
        "optional": ["Django", "FastAPI", "Redis", "Kafka", "AWS", "Kubernetes",
                     "Go", "Microservices", "GraphQL", "RabbitMQ", "gRPC"],
        "titles": ["Backend Engineer", "Software Engineer", "Senior Backend Engineer",
                   "Staff Backend Engineer", "Backend Developer"],
    },
    "Frontend Engineer": {
        "core": ["JavaScript", "TypeScript", "React", "HTML", "CSS", "Git"],
        "optional": ["Redux", "Next.js", "Vue.js", "TailwindCSS", "Webpack",
                     "Jest", "GraphQL", "Figma", "Storybook", "Angular"],
        "titles": ["Frontend Engineer", "UI Engineer", "Senior Frontend Engineer",
                   "Web Developer", "Frontend Developer"],
    },
    "Full Stack Engineer": {
        "core": ["JavaScript", "TypeScript", "React", "Node.js", "PostgreSQL", "Git"],
        "optional": ["Next.js", "Python", "AWS", "MongoDB", "Docker", "GraphQL",
                     "Redis", "Express", "Prisma"],
        "titles": ["Full Stack Engineer", "Full Stack Developer",
                   "Senior Full Stack Engineer", "Software Engineer"],
    },
    "ML Engineer": {
        "core": ["Python", "Machine Learning", "PyTorch", "SQL", "Git"],
        "optional": ["TensorFlow", "Hugging Face", "LLMs", "MLOps", "Kubeflow",
                     "AWS SageMaker", "Airflow", "Spark", "Docker", "FastAPI",
                     "Vector Databases", "LangChain", "RAG"],
        "titles": ["ML Engineer", "Machine Learning Engineer", "AI Engineer",
                   "Senior ML Engineer", "Applied Scientist"],
    },
    "Data Scientist": {
        "core": ["Python", "SQL", "Statistics", "Pandas", "Machine Learning"],
        "optional": ["R", "Tableau", "PowerBI", "Scikit-learn", "XGBoost",
                     "A/B Testing", "Causal Inference", "Deep Learning",
                     "Jupyter", "Airflow"],
        "titles": ["Data Scientist", "Senior Data Scientist", "Lead Data Scientist",
                   "Research Scientist", "Analytics Scientist"],
    },
    "DevOps Engineer": {
        "core": ["AWS", "Docker", "Kubernetes", "Linux", "CI/CD", "Terraform"],
        "optional": ["Ansible", "Jenkins", "GitLab CI", "Prometheus", "Grafana",
                     "ELK", "GCP", "Azure", "Python", "Bash", "Helm"],
        "titles": ["DevOps Engineer", "SRE", "Platform Engineer",
                   "Cloud Engineer", "Infrastructure Engineer"],
    },
    "Data Engineer": {
        "core": ["Python", "SQL", "Apache Spark", "Airflow", "AWS"],
        "optional": ["Snowflake", "dbt", "Kafka", "Databricks", "Redshift",
                     "BigQuery", "Scala", "Hadoop", "Kinesis", "Data Modeling"],
        "titles": ["Data Engineer", "Senior Data Engineer", "Analytics Engineer",
                   "Staff Data Engineer"],
    },
    "Product Manager": {
        "core": ["Product Strategy", "Roadmapping", "User Research", "Agile",
                 "Stakeholder Management"],
        "optional": ["SQL", "A/B Testing", "Figma", "Jira", "Analytics",
                     "Growth", "B2B SaaS", "Mobile", "Pricing", "OKRs"],
        "titles": ["Product Manager", "Senior PM", "Group Product Manager",
                   "Principal PM", "Associate PM"],
    },
    "Mobile Engineer": {
        "core": ["iOS", "Swift", "Mobile Development", "Git"],
        "optional": ["Android", "Kotlin", "React Native", "Flutter", "SwiftUI",
                     "Objective-C", "Jetpack Compose", "Firebase"],
        "titles": ["iOS Engineer", "Android Engineer", "Mobile Engineer",
                   "Senior Mobile Developer"],
    },
    "Security Engineer": {
        "core": ["Application Security", "Python", "Linux", "Networking"],
        "optional": ["Penetration Testing", "SIEM", "AWS Security", "IAM",
                     "Cryptography", "OWASP", "Threat Modeling", "SOC2"],
        "titles": ["Security Engineer", "AppSec Engineer", "Security Analyst",
                   "Senior Security Engineer"],
    },
}

COMPANIES = [
    "Google", "Microsoft", "Amazon", "Meta", "Apple", "Netflix", "Stripe",
    "Airbnb", "Uber", "Lyft", "Twilio", "Shopify", "Atlassian", "Zoom",
    "Snowflake", "Databricks", "MongoDB", "Confluent", "Elastic", "HashiCorp",
    "Flipkart", "Swiggy", "Zomato", "Razorpay", "CRED", "PhonePe", "Ola",
    "Freshworks", "Zoho", "Postman", "BrowserStack", "Urban Company",
    "Unacademy", "Byju's", "Paytm", "MakeMyTrip", "Dunzo", "Meesho",
    "Infosys", "TCS", "Wipro", "Accenture", "Goldman Sachs", "JPMorgan",
]

INTEREST_PERSONAS = [
    # (label, probability_weight)
    ("actively_looking", 20),   # enthusiastic, asks questions
    ("open_to_opportunities", 35),  # polite, curious
    ("passive", 25),            # hesitant but not dismissive
    ("not_looking", 15),        # politely declines
    ("price_sensitive", 5),     # cares mostly about comp
]

EDUCATION = [
    "B.Tech Computer Science, IIT Bombay",
    "B.Tech Computer Science, IIT Delhi",
    "B.Tech CSE, IIIT Hyderabad",
    "B.E. Computer Science, BITS Pilani",
    "B.Tech IT, NIT Trichy",
    "MS Computer Science, Stanford University",
    "MS CS, Carnegie Mellon University",
    "BS Computer Science, UC Berkeley",
    "MS Data Science, Columbia University",
    "B.Sc. Computer Science, Delhi University",
    "MBA, IIM Bangalore",
    "MBA, Wharton",
    "B.Tech ECE, VIT Vellore",
    "M.Tech AI, IISc Bangalore",
]


def _weighted_choice(rng: random.Random, options):
    labels, weights = zip(*options)
    return rng.choices(labels, weights=weights, k=1)[0]


def _pick_skills(rng: random.Random, template: Dict, min_optional=2, max_optional=6):
    core = list(template["core"])
    optional_pool = list(template["optional"])
    k = rng.randint(min_optional, min(max_optional, len(optional_pool)))
    optional = rng.sample(optional_pool, k=k)
    return core + optional


def _seniority_band(years: int) -> str:
    if years <= 2:
        return "Junior"
    if years <= 5:
        return "Mid"
    if years <= 9:
        return "Senior"
    if years <= 13:
        return "Staff"
    return "Principal"


def _expected_salary(years: int, role: str, location: str) -> int:
    """Return ballpark annual salary in USD equivalent."""
    base = 30000 + years * 12000
    if "USA" in location or "UK" in location or "Canada" in location:
        base *= 2.2
    if role in ("ML Engineer", "Data Scientist"):
        base *= 1.2
    if role == "Product Manager":
        base *= 1.15
    # Small noise
    return int(base)


def generate_pool(n: int = 200, seed: int = 42) -> List[Dict]:
    rng = random.Random(seed)
    pool = []
    role_names = list(ROLE_TEMPLATES.keys())

    for i in range(n):
        role = rng.choice(role_names)
        template = ROLE_TEMPLATES[role]
        years = rng.choices(
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16],
            weights=[5, 8, 12, 13, 14, 12, 10, 8, 6, 5, 4, 2, 1],
            k=1,
        )[0]
        title = rng.choice(template["titles"])
        # Harmonize title with seniority for realism
        seniority = _seniority_band(years)
        if seniority in ("Staff", "Principal") and "Senior" in title:
            title = title.replace("Senior ", f"{seniority} ")
        elif seniority == "Junior" and "Senior" in title:
            title = title.replace("Senior ", "")

        location, work_mode = rng.choice(LOCATIONS)
        skills = _pick_skills(rng, template)
        num_past = rng.randint(1, 3)
        past_companies = rng.sample(COMPANIES, k=num_past + 1)
        current_company = past_companies[0]
        previous = past_companies[1:]

        persona = _weighted_choice(rng, INTEREST_PERSONAS)
        salary = _expected_salary(years, role, location)

        first = rng.choice(FIRST_NAMES)
        last = rng.choice(LAST_NAMES)
        name = f"{first} {last}"

        candidate = {
            "id": f"C{1000 + i}",
            "name": name,
            "title": title,
            "role_family": role,
            "seniority": seniority,
            "years_experience": years,
            "current_company": current_company,
            "previous_companies": previous,
            "location": location,
            "work_mode_preference": work_mode,
            "skills": skills,
            "education": rng.choice(EDUCATION),
            "expected_salary_usd": salary,
            "availability_weeks": rng.choice([2, 4, 6, 8, 12]),
            "persona": persona,  # drives conversation simulation
            "summary": (
                f"{title} with {years} years of experience, currently at "
                f"{current_company}. Strong in {', '.join(skills[:4])}."
            ),
        }
        pool.append(candidate)
    return pool


def save_pool(path: str | Path, pool: List[Dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(pool, indent=2))


def load_pool(path: str | Path) -> List[Dict]:
    return json.loads(Path(path).read_text())


if __name__ == "__main__":
    pool = generate_pool(n=200, seed=42)
    save_pool(Path(__file__).parent / "data" / "candidates.json", pool)
    print(f"Generated {len(pool)} candidates.")
