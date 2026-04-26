from __future__ import annotations

import csv
import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

_LOCK = threading.Lock()  # JSON files are tiny; a coarse lock is fine for demo
_CAND_CACHE: Optional[List[Dict]] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def _pair_key(candidate_id: str, jd_id: str) -> str:
    return f"{candidate_id}::{jd_id}"


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------

def load_candidates(force_reload: bool = False) -> List[Dict]:
    """Load all candidates from CSV, normalizing list fields."""
    global _CAND_CACHE
    if _CAND_CACHE is not None and not force_reload:
        return _CAND_CACHE
    csv_path = DATA / "candidates.csv"
    candidates: List[Dict] = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["skills"] = [s.strip() for s in row["skills"].split(";") if s.strip()]
            row["previous_companies"] = [
                s.strip() for s in row["previous_companies"].split(";") if s.strip()
            ]
            row["years_experience"] = int(row["years_experience"])
            row["expected_salary_usd"] = int(row["expected_salary_usd"])
            row["availability_weeks"] = int(row["availability_weeks"])
            # Provide 'id' alias so the existing matcher/pipeline works unchanged.
            row["id"] = row["candidate_id"]
            candidates.append(row)
    _CAND_CACHE = candidates
    return candidates


def find_candidate_by_email(email: str) -> Optional[Dict]:
    email = email.strip().lower()
    for c in load_candidates():
        if c["email"].lower() == email:
            return c
    return None


def find_candidate_by_id(candidate_id: str) -> Optional[Dict]:
    for c in load_candidates():
        if c["candidate_id"] == candidate_id:
            return c
    return None


# ---------------------------------------------------------------------------
# Admin
# ---------------------------------------------------------------------------

def load_admin() -> Dict:
    return _read_json(DATA / "admin.json", {})


def verify_admin(username: str, password: str) -> Optional[Dict]:
    admin = load_admin()
    if admin and admin.get("username") == username and admin.get("password") == password:
        return admin
    return None


def verify_candidate(email: str, password: str) -> Optional[Dict]:
    c = find_candidate_by_email(email)
    if c and c["password"] == password:
        return c
    return None


# ---------------------------------------------------------------------------
# Job Descriptions
# ---------------------------------------------------------------------------

def new_jd_id() -> str:
    return "JD-" + uuid.uuid4().hex[:8].upper()


def save_jd(jd_text: str, parsed: Dict, created_by: str) -> str:
    """Persist a JD and register it. Returns unique jd_id."""
    jd_id = new_jd_id()
    record = {
        "jd_id": jd_id,
        "title": parsed.get("title", "Untitled Role"),
        "role_family": parsed.get("role_family"),
        "location": parsed.get("location"),
        "created_by": created_by,
        "created_at": now_iso(),
        "raw_text": jd_text,
        "parsed": {k: v for k, v in parsed.items() if k != "raw_text"},
    }
    _write_json(DATA / "jds" / f"{jd_id}.json", record)
    with _LOCK:
        registry = _read_json(DATA / "jd_registry.json", [])
        registry.append({
            "jd_id": jd_id,
            "title": record["title"],
            "role_family": record["role_family"],
            "created_at": record["created_at"],
        })
        _write_json(DATA / "jd_registry.json", registry)
    return jd_id


def load_jd(jd_id: str) -> Optional[Dict]:
    return _read_json(DATA / "jds" / f"{jd_id}.json", None)


def list_jds() -> List[Dict]:
    items = _read_json(DATA / "jd_registry.json", [])
    # newest first
    return sorted(items, key=lambda r: r.get("created_at", ""), reverse=True)


# ---------------------------------------------------------------------------
# Shortlists
# ---------------------------------------------------------------------------

def save_shortlist(jd_id: str, shortlist_entries: List[Dict]) -> None:
    _write_json(DATA / "shortlists" / f"{jd_id}.json", shortlist_entries)
    # Reverse-index: mark each candidate as shortlisted for this jd
    with _LOCK:
        idx = _read_json(DATA / "candidate_jobs.json", {})
        for entry in shortlist_entries:
            cid = entry["candidate"]["candidate_id"]
            jobs = idx.setdefault(cid, [])
            if jd_id not in jobs:
                jobs.append(jd_id)
        _write_json(DATA / "candidate_jobs.json", idx)


def load_shortlist(jd_id: str) -> List[Dict]:
    return _read_json(DATA / "shortlists" / f"{jd_id}.json", [])


def list_jobs_for_candidate(candidate_id: str) -> List[Dict]:
    idx = _read_json(DATA / "candidate_jobs.json", {})
    jd_ids = idx.get(candidate_id, [])
    out = []
    for jd_id in jd_ids:
        jd = load_jd(jd_id)
        if jd:
            out.append(jd)
    return out


def shortlist_entry_for(jd_id: str, candidate_id: str) -> Optional[Dict]:
    for e in load_shortlist(jd_id):
        if e["candidate"]["candidate_id"] == candidate_id:
            return e
    return None


# ---------------------------------------------------------------------------
# Chats
# ---------------------------------------------------------------------------

def new_conversation_id() -> str:
    return "CV-" + uuid.uuid4().hex[:10].upper()


def _chat_path(conversation_id: str) -> Path:
    return DATA / "chats" / f"{conversation_id}.json"


def get_or_create_chat(candidate_id: str, jd_id: str) -> Dict:
    """Return an existing chat for (candidate, jd) or create a new one."""
    key = _pair_key(candidate_id, jd_id)
    with _LOCK:
        index = _read_json(DATA / "chat_index.json", {})
        cvid = index.get(key)
        if cvid and _chat_path(cvid).exists():
            return _read_json(_chat_path(cvid), {})
        cvid = new_conversation_id()
        # Lazy import to avoid a circular dep with chat_engine.
        from webapp.chat_engine import blank_state
        convo = {
            "conversation_id": cvid,
            "candidate_id": candidate_id,
            "jd_id": jd_id,
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "messages": [],
            "interest_status": "PENDING",
            "classification_reason": None,
            # Lifecycle
            "chat_status": "open",
            "closed_by": None,
            "closure_reason": None,
            "closed_at": None,
            # Slot-filling conversation state (phase + extracted facts)
            "state": blank_state(),
        }
        _write_json(_chat_path(cvid), convo)
        index[key] = cvid
        _write_json(DATA / "chat_index.json", index)
        return convo


def close_chat(conversation_id: str, *, closed_by: str, reason: str) -> Dict:
    """Mark a conversation closed. Idempotent — second close is a no-op."""
    with _LOCK:
        convo = _read_json(_chat_path(conversation_id), None)
        if convo is None:
            raise ValueError(f"No such conversation {conversation_id}")
        if convo.get("chat_status") == "closed":
            return convo
        convo["chat_status"] = "closed"
        convo["closed_by"] = closed_by
        convo["closure_reason"] = reason
        convo["closed_at"] = now_iso()
        convo["updated_at"] = convo["closed_at"]
        _write_json(_chat_path(conversation_id), convo)
        return convo


def is_closed(conversation_id: str) -> bool:
    convo = _read_json(_chat_path(conversation_id), None)
    return bool(convo and convo.get("chat_status") == "closed")


def load_chat(conversation_id: str) -> Optional[Dict]:
    return _read_json(_chat_path(conversation_id), None)


def load_chat_for_pair(candidate_id: str, jd_id: str) -> Optional[Dict]:
    key = _pair_key(candidate_id, jd_id)
    index = _read_json(DATA / "chat_index.json", {})
    cvid = index.get(key)
    if not cvid:
        return None
    return load_chat(cvid)


def update_state(conversation_id: str, state: Dict) -> None:
    """Persist the slot-filling state of a conversation."""
    with _LOCK:
        convo = _read_json(_chat_path(conversation_id), None)
        if convo is None:
            return
        convo["state"] = state
        convo["updated_at"] = now_iso()
        _write_json(_chat_path(conversation_id), convo)


def append_message(conversation_id: str, sender: str, content: str) -> Dict:
    """Append a message. Returns the message record."""
    with _LOCK:
        convo = _read_json(_chat_path(conversation_id), None)
        if convo is None:
            raise ValueError(f"No such conversation {conversation_id}")
        msg = {
            "message_id": "MSG-" + uuid.uuid4().hex[:8].upper(),
            "sender": sender,  # "candidate" | "recruiter" (LLM-simulated)
            "content": content,
            "timestamp": now_iso(),
        }
        convo["messages"].append(msg)
        convo["updated_at"] = msg["timestamp"]
        _write_json(_chat_path(conversation_id), convo)
        return msg


def set_interest_status(
    conversation_id: str,
    status: str,
    reason: str,
    *,
    score: Optional[float] = None,
    source: Optional[str] = None,
) -> None:
    """Persist GREEN/RED/PENDING on the conversation AND the global index."""
    with _LOCK:
        convo = _read_json(_chat_path(conversation_id), None)
        if convo is None:
            return
        convo["interest_status"] = status
        convo["classification_reason"] = reason
        if score is not None:
            convo["interest_score"] = score
        if source is not None:
            convo["interest_source"] = source
        convo["updated_at"] = now_iso()
        _write_json(_chat_path(conversation_id), convo)

        key = _pair_key(convo["candidate_id"], convo["jd_id"])
        idx = _read_json(DATA / "interest_status.json", {})
        idx[key] = {
            "status": status,
            "reason": reason,
            "score": score if score is not None else idx.get(key, {}).get("score", 0.0),
            "source": source if source is not None else idx.get(key, {}).get("source", "rule-based"),
            "updated_at": convo["updated_at"],
        }
        _write_json(DATA / "interest_status.json", idx)


def get_interest_status(candidate_id: str, jd_id: str) -> Dict:
    key = _pair_key(candidate_id, jd_id)
    idx = _read_json(DATA / "interest_status.json", {})
    return idx.get(key, {
        "status": "PENDING", "reason": None,
        "score": 0.0, "source": "rule-based",
    })
