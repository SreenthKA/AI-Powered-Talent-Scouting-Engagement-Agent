# AI-Powered Talent Scouting & Engagement Agent

> Hackathon submission - Catalyst
> End-to-end agent that turns a Job Description into a ranked, explainable
> shortlist of candidates - with simulated conversational outreach included.

---

## What it does

Deccan AI Experts automates the top-of-funnel work a recruiter does today:

1. **Parses** a raw Job Description into structured fields (role, skills,
   experience, seniority, location, work-mode, comp band).
2. **Discovers & matches** candidates from a realistic synthetic pool of 200
   profiles - producing a fully-explained match score.
3. **Engages** the top-matched candidates through a simulated multi-turn
   recruiter ↔ candidate conversation.
4. **Assesses interest** from each conversation using persona-aware
   signal analysis and self-reported ratings.
5. **Ranks** the final shortlist with a blended `Match × Interest` score and
   exposes the full reasoning for every candidate.

Output is recruiter-ready: a clean ranked table plus per-candidate cards that
show *why matched*, *simulated conversation*, and *interest signals*.

---

## Quick Start

### 1. Install + Seed Data
```bash
pip install -r requirements.txt
python scripts/seed_data.py     # writes data/candidates.csv, data/candidates.xlsx,
                                # data/admin.json and initializes JD/chat stores
```

---

### 2. Configure the LLM

For real recruiter-agent conversations using **Groq Llama**, first set up your API key.

Instructions to:
- get a free API key  
- add it to `.env`  
- verify the LLM is working  

detailed information is provided in: [`docs/FREE_TIER_APIS.md`](docs/FREE_TIER_APIS.md)


After configuring the key, restart the app.

**Important:**  
If no API key is configured or the LLM is unavailable, the system automatically falls back to the built-in **deterministic rule-based recruiter agent**.

---

### 3. Launch the Web App
```bash
python -m webapp.app
```

Runs Flask at:

```text
http://127.0.0.1:5000
```

Log in as:

**Admin**  
```text
username: admin
password: admin123
```

- Paste a JD  
- View ranked shortlist  
- Inspect candidate chats and interest signals

**Candidate**  
```text
email: any *.talentmail.dev account shown on sign-in page
password: candidate123
```

- View shortlisted roles  
- Click **I'm Interested**  
- Chat with recruiter AI (LLM or rule-based fallback)

---

### 4. End-to-End Verification
```bash
# With the web app already running on :5000
python scripts/verify_flow.py
```

Runs a full verification flow:
- admin posts JD  
- candidates are shortlisted  
- conversations are simulated  
- INTERESTED / NOT INTERESTED outcomes are validated
---

## Web app - flows & credentials

### Authentication

| Role       | Username / Email                             | Password       |
|------------|----------------------------------------------|----------------|
| Admin      | `admin`                                      | `admin123`     |
| Candidate  | any email in `data/candidates.csv` (200 rows) | `candidate123` |

Credentials are stored in plaintext (demo only). All candidates are given same password for demo purpose.

### Admin flow

1. Paste a Job Description → **Find Candidates**.
2. JD is parsed, a unique `JD-XXXXXXXX` is minted, and the top-N
   shortlist is scored and persisted under `data/shortlists/`.
3. The shortlist page shows match scores, a live INTERESTED/NOT-INTERESTED/PENDING
   badge per candidate, and a **View Chat** button once a conversation
   exists.
4. Clicking a candidate opens a detail page with the full 6-component
   score breakdown, matched vs. missing skills, interest classification
   reason, a link to the transcript and summary of the conversation.

### Candidate flow

1. Candidate sees every JD they've been shortlisted for as a card with
   its match score.
2. Clicking **I'm Interested** creates a persistent conversation and
   seeds the recruiter AI's opener.
3. The chat UI is live (AJAX). After every send, the server classifies
   interest and updates the inline INTERESTED/NOT-INTERESTED badge.
4. Candidate can **Exit chat** at any time; re-entering reloads the
   full history from `data/chats/<conversation_id>.json`.




## Scoring (explainable by design)

### Match Score (0–100)

Six components, each reported with weight + human-readable reasoning:

| Component                        | Weight | Signal                                   |
|----------------------------------|-------:|------------------------------------------|
| Required skill coverage          | 40     | Jaccard-style coverage of `required` set |
| Nice-to-have skill coverage      | 10     | Same, for `nice-to-have` set             |
| Role/title semantic fit          | 15     | Pure-Python TF-IDF cosine                |
| Experience match                 | 15     | JD min/max vs candidate years            |
| Seniority alignment              | 10     | Ordinal distance on Junior…Principal     |
| Location / work-mode fit         | 10     | Remote-compat + city match               |

### Interest Score (0–100)

Candidates in the pool are tagged with a hidden **engagement persona**
(`actively_looking`, `open_to_opportunities`, `passive`, `not_looking`,
`price_sensitive`). Each persona drives a realistic response pattern to the
recruiter's 4-turn script. Interest is then assessed from:

- Self-reported rating ("8/10", "a solid 7", etc.) - 60% weight when present
- Positive / negative / hedge signal density - 40% weight

### Final Score

```
final = 0.6 × match + 0.4 × interest
```

Rationale: fit is the dominant concern, but a perfectly-matched candidate
who explicitly isn't interested should not outrank a slightly weaker
candidate who is enthusiastic.

---

## Why it's production-thoughtful

- **Deterministic** - fixed seeds everywhere, so the same JD always
  produces the same shortlist. Critical for testing and demos.
- **Explainable** - every score ships with a breakdown and reasoning
  string. No black-box ranking.

- **Swap-ready for LLMs** - conversation module accepts an `llm_callable`
  hook so Claude/GPT can replace the template responses with no other
  code changes.
- **Testable end-to-end** - 28 unit + integration tests covering parser,
  matcher, conversation, interest scoring, and full pipeline determinism.

---


## Testing

- **JD parser:** title, role family, seniority, experience range, required
  vs nice-to-have, work mode, salary, location, empty-input handling.
- **Matcher:** perfect match, partial coverage, experience penalties,
  ranking order, breakdown explainability, remote-work flexibility.
- **Conversation:** turn count, determinism with fixed seed, persona
  propagation.
- **Interest scoring:** persona-aware score bands, self-rating extraction,
  ordering invariants.
- **Pipeline:** end-to-end structure, explainability payload,
  determinism, and top-candidate sanity check.
- **Webapp:** auth, JD posting, matching, chat persistence,
  re-entry, INTERESTED + NOT-INTERESTED classification, admin visibility.

---

## See Also

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — system architecture, components and data flow  
- [`docs/FREE_TIER_APIS.md`](docs/FREE_TIER_APIS.md) — Groq API key setup and LLM verification   
- [`scripts/verify_flow.py`](scripts/verify_flow.py) — end-to-end system verification script  
- [`samples/sample_jd.txt`](samples/sample_jd.txt) — sample job description input  
- [`samples/sample_jd_ml.txt`](samples/sample_jd_ml.txt) — sample ML-focused JD  
- [`samples/sample_jd_ds.txt`](samples/sample_jd_ds.txt) — sample data science JD 
- [`samples/sample_output.json`](samples/sample_output.json) — example ranked recruiter-ready output  
