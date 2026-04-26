from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.candidate_generator import generate_pool  # noqa: E402

DATA_DIR = ROOT / "data"
SHARED_PASSWORD = "candidate123"
ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "admin123"
ADMIN_ID = "ADMIN-001"


def _email_for(candidate: dict) -> str:
    parts = candidate["name"].lower().split()
    handle = ".".join(parts) if len(parts) > 1 else parts[0]
    return f"{handle}.{candidate['id'].lower()}@talentmail.dev"


def _ensure_dirs() -> None:
    for sub in ["", "jds", "shortlists", "chats"]:
        (DATA_DIR / sub).mkdir(parents=True, exist_ok=True)


def seed(pool_size: int = 200, seed_val: int = 42) -> None:
    _ensure_dirs()
    pool = generate_pool(n=pool_size, seed=seed_val)

    csv_path = DATA_DIR / "candidates.csv"
    xlsx_path = DATA_DIR / "candidates.xlsx"

    fieldnames = [
        "candidate_id", "name", "email", "password",
        "title", "role_family", "seniority", "years_experience",
        "current_company", "previous_companies", "location",
        "work_mode_preference", "skills", "education",
        "expected_salary_usd", "availability_weeks", "persona", "summary",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for c in pool:
            writer.writerow({
                "candidate_id": c["id"],
                "name": c["name"],
                "email": _email_for(c),
                "password": SHARED_PASSWORD,
                "title": c["title"],
                "role_family": c["role_family"],
                "seniority": c["seniority"],
                "years_experience": c["years_experience"],
                "current_company": c["current_company"],
                "previous_companies": "; ".join(c["previous_companies"]),
                "location": c["location"],
                "work_mode_preference": c["work_mode_preference"],
                "skills": "; ".join(c["skills"]),
                "education": c["education"],
                "expected_salary_usd": c["expected_salary_usd"],
                "availability_weeks": c["availability_weeks"],
                "persona": c["persona"],
                "summary": c["summary"],
            })

    # Excel copy using openpyxl (no pandas hard dep needed)
    try:
        from openpyxl import Workbook
        wb = Workbook()
        ws = wb.active
        ws.title = "candidates"
        ws.append(fieldnames)
        with csv_path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ws.append([row[k] for k in fieldnames])
        wb.save(xlsx_path)
    except ImportError:
        print("openpyxl not installed — skipping xlsx export")

    # Admin
    admin = {
        "admin_id": ADMIN_ID,
        "username": ADMIN_USERNAME,
        "password": ADMIN_PASSWORD,
        "display_name": "Hiring Admin",
    }
    (DATA_DIR / "admin.json").write_text(json.dumps(admin, indent=2))

    # Index files
    (DATA_DIR / "candidate_jobs.json").write_text(json.dumps({}, indent=2))
    (DATA_DIR / "chat_index.json").write_text(json.dumps({}, indent=2))
    (DATA_DIR / "interest_status.json").write_text(json.dumps({}, indent=2))
    (DATA_DIR / "jd_registry.json").write_text(json.dumps([], indent=2))

    print(f"[OK] Seeded {len(pool)} candidates -> {csv_path}")
    print(f"  Excel copy -> {xlsx_path}")
    print(f"  Admin account -> {DATA_DIR / 'admin.json'}")
    print(f"  Shared candidate password: {SHARED_PASSWORD}")
    print(f"  Admin credentials: {ADMIN_USERNAME} / {ADMIN_PASSWORD}")


if __name__ == "__main__":
    seed()
