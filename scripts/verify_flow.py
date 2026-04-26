from __future__ import annotations

import json
import sys
import urllib.error
from pathlib import Path
from urllib.request import Request, urlopen

import http.cookiejar
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
BASE = "http://127.0.0.1:5000"
DATA = ROOT / "data"

ENTHUSIASTIC = [
    "Hi! Yes I'd love to hear more — sounds great, tell me more about the team.",
    "I'm excited by the scale. Python and FastAPI is exactly my stack. I'd move for the right team.",
    "I can start interviewing immediately. Notice period is short, I can negotiate.",
    "I'd say a solid 9/10. Please send me the JD and let me know next steps — let's do this.",
]
DISMISSIVE = [
    "Hi, thanks but I'm not really looking at the moment.",
    "I'm happy where I am. Nothing specific would pull me out right now.",
    "I wouldn't interview in the foreseeable future.",
    "Honestly, a 2. Not interested.",
]


def _session():
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    opener.addheaders = [("User-Agent", "verify_flow/1.0")]
    return opener


def _post(opener, url, data, json_body=False):
    if json_body:
        body = json.dumps(data).encode("utf-8")
        req = Request(url, data=body, headers={"Content-Type": "application/json"})
    else:
        body = urllib.parse.urlencode(data).encode("utf-8")
        req = Request(url, data=body)
    return opener.open(req)


def _get(opener, url):
    return opener.open(url)


def run():
    print("=" * 70)
    print("TalentScout — end-to-end verification")
    print("=" * 70)

    # 1. Admin login
    admin = _session()
    r = _post(admin, f"{BASE}/login/admin",
              {"username": "admin", "password": "admin123"})
    assert "/admin" in r.geturl(), f"Admin login failed, landed at {r.geturl()}"
    print("[1] Admin login OK")

    # 2. Admin submits a JD
    jd_text = (Path(ROOT, "samples", "sample_jd.txt")).read_text(encoding="utf-8")
    r = _post(admin, f"{BASE}/admin/jd", {"jd_text": jd_text, "top_k": 5})
    jd_url = r.geturl()
    jd_id = jd_url.rstrip("/").split("/")[-1]
    print(f"[2] JD submitted, jd_id={jd_id}, shortlist page={jd_url}")

    # Extract shortlist candidate IDs from the shortlist JSON
    shortlist = json.loads((DATA / "shortlists" / f"{jd_id}.json").read_text())
    assert len(shortlist) == 5, f"expected 5, got {len(shortlist)}"
    print(f"    Shortlist has {len(shortlist)} candidates:")
    for e in shortlist:
        print(f"      #{e['rank']} {e['candidate']['name']} "
              f"({e['candidate']['candidate_id']}) — match "
              f"{e['match_score']:.1f}")

    # 3. Pick 2 candidates to simulate
    green_cand = shortlist[0]["candidate"]
    red_cand = shortlist[1]["candidate"]

    def _run_candidate(cand, scripted_replies, expected_status):
        sess = _session()
        r = _post(sess, f"{BASE}/login/candidate",
                  {"email": cand["email"], "password": "candidate123"})
        assert "/candidate" in r.geturl(), "candidate login failed"
        # Click 'Interested'
        _post(sess, f"{BASE}/candidate/job/{jd_id}/interested", {})
        # Send each scripted reply. Tolerate agent-driven closure: once
        # the recruiter agent decides it's seen enough signal it closes
        # the chat, and further /send calls return HTTP 409 by design.
        for msg in scripted_replies:
            try:
                r = _post(sess, f"{BASE}/candidate/chat/{jd_id}/send",
                          {"content": msg}, json_body=True)
                payload = json.loads(r.read().decode("utf-8"))
                if payload.get("chat_status") == "closed":
                    break  # agent closed mid-flow — stop sending
            except urllib.error.HTTPError as e:
                if e.code == 409:
                    break  # already closed
                raise
        # Exit chat — idempotent if already closed
        try:
            _post(sess, f"{BASE}/candidate/chat/{jd_id}/exit", {})
        except urllib.error.HTTPError:
            pass
        # Load chat JSON directly from disk to confirm persistence
        idx = json.loads((DATA / "chat_index.json").read_text())
        cvid = idx[f"{cand['candidate_id']}::{jd_id}"]
        chat = json.loads((DATA / "chats" / f"{cvid}.json").read_text())
        status = chat["interest_status"]
        print(f"    {cand['name']} ({cand['candidate_id']}) -> "
              f"status={status}, msgs={len(chat['messages'])}, "
              f"conversation_id={cvid}")
        assert status == expected_status, (
            f"expected {expected_status} for {cand['name']}, got {status}"
        )
        return cvid, chat

    print("[3] Simulating enthusiastic candidate (should classify GREEN)...")
    green_cvid, green_chat = _run_candidate(green_cand, ENTHUSIASTIC, "GREEN")
    print("[4] Simulating dismissive candidate (should classify RED)...")
    red_cvid, red_chat = _run_candidate(red_cand, DISMISSIVE, "RED")

    # 5. Admin re-loads and confirms labels visible
    r = _get(admin, f"{BASE}/admin/jd/{jd_id}")
    html = r.read().decode("utf-8", errors="ignore")
    assert "GREEN" in html and "RED" in html, \
        "admin page missing GREEN/RED labels"
    print("[5] Admin dashboard shows GREEN and RED labels OK")

    # 6. Admin can view each chat
    r = _get(admin, f"{BASE}/admin/chat/{green_cvid}")
    assert r.status == 200, "admin cannot view green chat"
    r = _get(admin, f"{BASE}/admin/chat/{red_cvid}")
    assert r.status == 200, "admin cannot view red chat"
    print("[6] Admin can view both chats")

    # 7. Re-entering chat loads history
    sess = _session()
    _post(sess, f"{BASE}/login/candidate",
          {"email": green_cand["email"], "password": "candidate123"})
    r = _get(sess, f"{BASE}/candidate/chat/{jd_id}")
    html = r.read().decode("utf-8", errors="ignore")
    # The first enthusiastic reply should still be present. Use a fragment
    # that has no characters Jinja2 auto-escapes.
    assert "love to hear more" in html, "chat history did not reload"
    print("[7] Candidate re-enters chat, history persists")

    print()
    print("=" * 70)
    print("ALL CHECKS PASSED")
    print("=" * 70)
    print()
    print("Summary:")
    print(f"  - JD persisted:       data/jds/{jd_id}.json")
    print(f"  - Shortlist:          data/shortlists/{jd_id}.json "
          f"({len(shortlist)} candidates)")
    print(f"  - GREEN chat:         data/chats/{green_cvid}.json "
          f"({len(green_chat['messages'])} msgs) — {green_cand['name']}")
    print(f"  - RED chat:           data/chats/{red_cvid}.json "
          f"({len(red_chat['messages'])} msgs) — {red_cand['name']}")
    print(f"  - Interest index:     data/interest_status.json")


if __name__ == "__main__":
    try:
        run()
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.reason}")
        print(e.read().decode("utf-8", errors="ignore")[:500])
        sys.exit(1)
    except AssertionError as e:
        print(f"VERIFICATION FAILED: {e}")
        sys.exit(2)
