# Architecture

## One-line summary

A pipeline that turns raw JD text into a ranked, explainable candidate
shortlist with simulated conversational outreach, fully deterministic,
fully self-contained, zero external model dependencies.

---

## High-level layers

![alt text](image.png)

---

## Component diagram (ASCII)

![alt text](ARCH_DIAGRAM.png)

---

## Data flow

1. **Input.** A recruiter pastes a free-text JD into the CLI or Streamlit UI.
2. **JD parsing.** `jd_parser.parse_jd()` runs rule-based extraction
   against a curated skill dictionary and emits a `ParsedJD` dataclass.
3. **Candidate scan.** `matcher.rank_candidates()` scores every profile in
   the pool against the ParsedJD. Each score is a weighted sum over six
   explainable components, with a reasoning string per component.
4. **Outreach.** `pipeline.run_pipeline()` takes the top `engage_top_k`
   matched candidates and calls `conversation.simulate_conversation()`,
   which drives a 4-turn recruiter ↔ candidate exchange. The candidate
   side is persona-driven; the candidate's engagement persona was
   assigned at pool-generation time and is hidden until the conversation.
5. **Interest assessment.** `conversation.assess_interest()` analyzes the
   candidate's replies for self-reported ratings and signal density
   (positive / negative / hedge), producing an interest score 0–100.
6. **Final rank.** The pipeline blends match and interest using
   `final = 0.6 × match + 0.4 × interest`, re-sorts, and returns the
   final shortlist with rank positions.
7. **Output.** CLI renders a Rich table + per-candidate tree. Streamlit
   renders a progress-bar table + tabbed cards for each candidate
   (Why matched, Conversation, Interest signals) and a JSON export
   button.

---

## Components (responsibilities)

| Module                          | Responsibility                                 |
|---------------------------------|-------------------------------------------------|
| `src/jd_parser.py`              | Deterministic JD → structured ParsedJD          |
| `src/candidate_generator.py`    | Seeded synthetic candidate pool (no dataset)    |
| `src/matcher.py`                | Explainable 6-component match scoring + TF-IDF  |
| `src/conversation.py`           | Recruiter script + persona-driven replies + interest scoring |
| `src/pipeline.py`               | Orchestration + final ranking                   |
| `run_demo.py`                   | CLI demo (Rich)                                 |
| `app.py`                        | Streamlit UI demo                               |
| `tests/`                        | 28 unit + integration tests                     |

---

## Key design choices

**Rule-based over LLM - as the default path.**
Every stage - JD parsing, matching, conversation, interest scoring - runs
deterministically with no LLM calls. This makes the system demonstrable
offline, reproducible under test, and free of hidden failure modes. An
`llm_callable` hook exists in `conversation.py` so teams can drop Claude
or GPT into the candidate-reply path without touching the rest of the
pipeline.

**Pure-Python TF-IDF.**
`matcher.py` implements TF-IDF cosine similarity in ~30 lines of Python
(no sklearn/numpy/pandas in the scoring hot path). This avoids heavy
native dependencies and makes the tool runnable in locked-down environments.

**Synthetic candidate pool with engagement personas.**
Since no dataset is provided, we synthesize 200 realistic profiles and
tag each with a hidden engagement persona (`actively_looking`,
`open_to_opportunities`, `passive`, `not_looking`, `price_sensitive`).
The persona governs conversation responses - which is why the same
candidate's *match* can be high while *interest* is low, exactly as in
the real world.

**Two-tier cutoff.**
The pipeline matches against all 200 candidates but only "engages" the
top `engage_top_k` (default 10). This mirrors how recruiters actually
work - you don't cold-message 200 people; you message the strongest
fits first - and keeps the demo fast.

**Explainability as a first-class output.**
Every candidate in the final shortlist ships with:
- Per-component score + weight + reasoning string
- Matched / missing required skills
- Full conversation transcript
- Interest signals (positive / negative / hedge + optional self-rating)
- Ranking explanation (`Final = 0.6×M + 0.4×I = …`)

This is exposed both in the CLI tree view and the Streamlit tabbed card.

**Determinism guarantees.**
- Candidate pool uses a fixed seed (`seed=42`).
- Conversation simulator uses `hash((candidate_id, seed))` as its RNG seed.
- The pipeline integration test asserts that two consecutive runs on the
  same JD produce the same shortlist with the same scores.

---

## Web app: auth, storage & unique IDs

| Entity         | ID format              | Backing store                              |
|----------------|------------------------|---------------------------------------------|
| Candidate      | `C1000`..`C1199`       | `data/candidates.csv` (+ `.xlsx` mirror)    |
| Admin          | `ADMIN-001`            | `data/admin.json`                           |
| Job Description| `JD-XXXXXXXX` (uuid-8) | `data/jds/<jd_id>.json` + `jd_registry.json`|
| Shortlist      | keyed by JD            | `data/shortlists/<jd_id>.json`              |
| Conversation   | `CV-XXXXXXXXXX` (uuid-10) | `data/chats/<conversation_id>.json`      |
| Message        | `MSG-XXXXXXXX` (uuid-8)| embedded in conversation file               |

Two reverse indices keep lookups O(1):
- `candidate_jobs.json` - `candidate_id → [jd_id, ...]` powers the
  candidate's "jobs I've been shortlisted for" page.
- `chat_index.json` - `"<candidate_id>::<jd_id>" → conversation_id`
  makes it trivial to resume an in-flight conversation.

Interest status is maintained both on the conversation JSON (authoritative)
and mirrored into `interest_status.json` (fast lookup for the admin view).

Concurrency: the demo uses a single coarse `threading.Lock` around
JSON I/O in `storage.py`. Fine for a hackathon demo; swap for a proper
DB + optimistic concurrency in production.

---

## Chat engine & interest classifier

`webapp/chat_engine.py` has two responsibilities:

1. **Produce the next recruiter reply.** Uses the 4 scripted recruiter
   questions from `src/conversation.RECRUITER_SCRIPT`, picked by the
   count of recruiter turns already sent. After the script is
   exhausted, it sends a graceful wrap-up. If `GROQ_API_KEY` is
   set, the scripted question gets rephrased by Llama while
   preserving intent.

2. **Classify INTERESTED / NOT-INTERESTED / PENDING.** Re-uses `src.conversation.assess_interest`
   for signal-based scoring, flips at threshold 55, and requires ≥ 2
   candidate replies before leaving PENDING. An optional LLM
   second-opinion call (`GROQ_API_KEY` set) can override the
   rule-based label and surface its rationale to the admin.

This design keeps the classifier deterministic by default while leaving a
single one-line seam (`_llm_complete`) for LLM upgrades.
