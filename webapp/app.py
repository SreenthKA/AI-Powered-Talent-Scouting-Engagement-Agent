from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# .env loader (kept tiny — no extra dependency)
# ---------------------------------------------------------------------------
def _load_dotenv() -> None:
    """Load KEY=VALUE pairs from .env at the project root, if present.

    Existing environment variables ALWAYS win, so a shell export overrides
    a value in .env (which is the standard convention).
    """
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv()


from flask import (  # noqa: E402  — must be after _load_dotenv
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from src.jd_parser import parse_jd                          # noqa: E402
from src.matcher import rank_candidates                     # noqa: E402
from src import llm_client                                  # noqa: E402
from webapp import storage                                  # noqa: E402
from webapp.chat_engine import (                            # noqa: E402
    GREEN_THRESHOLD,
    blank_state,
    classify_interest,
    closing_message,
    next_recruiter_message,
    manual_red,
    should_agent_close,
)


# Final-rank weighting (matches src.pipeline.FINAL_WEIGHTS).
MATCH_WEIGHT = 0.6
INTEREST_WEIGHT = 0.4


def _rank_explanation(match: float, interest: float, status: str,
                      final: float) -> str:
    """One-line natural-language ranking explanation, status-aware."""
    base = (f"Final = 0.6×{match:.1f} (Match) + 0.4×{interest:.1f} (Interest) "
            f"= {final:.1f}")
    if status == "GREEN":
        return base + " — strong fit AND verified interested."
    if status == "RED":
        return base + " — declined or not interested; pushed below all open candidates."
    return base + " — interest pending; ranked on match alone for now."


def _decorate_entries(jd_id: str, entries):
    """Add interest status, conversation refs, final score + ranking
    explanation to each shortlist entry. Returns a list re-sorted with
    recruiter-grade priority: GREEN > PENDING > RED, then within each
    bucket by Final = 0.6·Match + 0.4·Interest."""
    decorated = []
    for e in entries:
        cid = e["candidate"]["candidate_id"]
        status = storage.get_interest_status(cid, jd_id)
        chat = storage.load_chat_for_pair(cid, jd_id)
        interest_score = float(status.get("score") or 0.0)

        e_out = dict(e)
        e_out["interest_status"] = status["status"]
        e_out["interest_reason"] = status.get("reason")
        e_out["interest_score"] = round(interest_score, 2)
        e_out["interest_source"] = status.get("source", "rule-based")
        e_out["conversation_id"] = chat["conversation_id"] if chat else None
        e_out["message_count"] = len(chat["messages"]) if chat else 0
        e_out["chat_status"] = (chat or {}).get("chat_status", "open")
        e_out["closed_by"] = (chat or {}).get("closed_by")
        e_out["closure_reason"] = (chat or {}).get("closure_reason")

        match = float(e["match_score"])
        # Effective interest used inside the formula. PENDING is treated as
        # neutral (50) so high-match unknowns don't get scored at zero.
        # RED candidates are capped low.
        if status["status"] == "GREEN":
            effective_interest = max(interest_score, 60.0)
        elif status["status"] == "RED":
            effective_interest = min(interest_score, 5.0)
        else:  # PENDING
            effective_interest = 50.0 if interest_score == 0 else interest_score

        final = MATCH_WEIGHT * match + INTEREST_WEIGHT * effective_interest
        e_out["final_score"] = round(final, 2)
        e_out["rank_explanation"] = _rank_explanation(
            match, effective_interest, status["status"], final,
        )
        decorated.append(e_out)

    # Recruiter-grade ordering: GREEN first, then PENDING, then RED.
    # Within each bucket, sort by final score desc.
    bucket_order = {"GREEN": 0, "PENDING": 1, "RED": 2}
    decorated.sort(
        key=lambda x: (bucket_order.get(x["interest_status"], 1),
                       -x["final_score"])
    )
    for i, e in enumerate(decorated, start=1):
        e["rank"] = i
    return decorated


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(Path(__file__).parent / "templates"),
        static_folder=str(Path(__file__).parent / "static"),
    )
    app.secret_key = os.environ.get(
        "FLASK_SECRET_KEY", "talentscout-demo-secret-key-change-in-prod",
    )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _require_admin():
        if session.get("role") != "admin":
            return redirect(url_for("index"))
        return None

    def _require_candidate():
        if session.get("role") != "candidate":
            return redirect(url_for("index"))
        return None

    @app.context_processor
    def inject_globals():
        return {
            "current_user": session.get("display_name"),
            "current_role": session.get("role"),
            "llm_info": llm_client.provider_info(),
        }

    # ------------------------------------------------------------------
    # Entry + auth
    # ------------------------------------------------------------------

    @app.route("/")
    def index():
        sample_emails = [c["email"] for c in storage.load_candidates()[:3]]
        return render_template("index.html", sample_emails=sample_emails)

    @app.route("/login/admin", methods=["GET"])
    def login_admin_form():
        # Tabbed login lives on the index page now.
        return redirect(url_for("index"))

    @app.route("/login/admin", methods=["POST"])
    def login_admin_submit():
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        admin = storage.verify_admin(username, password)
        if not admin:
            flash("Invalid admin credentials.", "error")
            return redirect(url_for("index"))
        session.clear()
        session["role"] = "admin"
        session["user_id"] = admin["admin_id"]
        session["display_name"] = admin["display_name"]
        return redirect(url_for("admin_dashboard"))

    @app.route("/login/candidate", methods=["GET"])
    def login_candidate_form():
        # Tabbed login lives on the index page now.
        return redirect(url_for("index"))

    @app.route("/login/candidate", methods=["POST"])
    def login_candidate_submit():
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        cand = storage.verify_candidate(email, password)
        if not cand:
            flash("Invalid candidate credentials.", "error")
            return redirect(url_for("index"))
        session.clear()
        session["role"] = "candidate"
        session["user_id"] = cand["candidate_id"]
        session["display_name"] = cand["name"]
        return redirect(url_for("candidate_dashboard"))

    @app.route("/logout", methods=["POST", "GET"])
    def logout():
        session.clear()
        return redirect(url_for("index"))

    # ------------------------------------------------------------------
    # Admin
    # ------------------------------------------------------------------

    @app.route("/admin")
    def admin_dashboard():
        r = _require_admin()
        if r:
            return r
        jds = storage.list_jds()
        return render_template("admin_dashboard.html", jds=jds)

    @app.route("/admin/jd", methods=["POST"])
    def admin_jd_submit():
        r = _require_admin()
        if r:
            return r
        jd_text = request.form.get("jd_text", "").strip()
        top_k = int(request.form.get("top_k", 5))
        if not jd_text:
            flash("Please paste a Job Description.", "error")
            return redirect(url_for("admin_dashboard"))

        parsed = parse_jd(jd_text)
        pool = storage.load_candidates()
        matches = rank_candidates(parsed, pool, top_k=top_k)

        jd_id = storage.save_jd(jd_text, parsed.to_dict(),
                                created_by=session["user_id"])
        entries = []
        for rank_idx, m in enumerate(matches, start=1):
            entries.append({
                "rank": rank_idx,
                "match_score": round(m.total_score, 2),
                "candidate": {
                    "candidate_id": m.candidate["candidate_id"],
                    "name": m.candidate["name"],
                    "title": m.candidate["title"],
                    "email": m.candidate["email"],
                    "years_experience": m.candidate["years_experience"],
                    "seniority": m.candidate["seniority"],
                    "current_company": m.candidate["current_company"],
                    "location": m.candidate["location"],
                    "skills": m.candidate["skills"],
                    "summary": m.candidate["summary"],
                    "expected_salary_usd": m.candidate["expected_salary_usd"],
                    "availability_weeks": m.candidate["availability_weeks"],
                },
                "matched_required": m.matched_required,
                "missing_required": m.missing_required,
                "matched_nice_to_have": m.matched_nice,
                "breakdown": [
                    {
                        "component": b.component,
                        "points": round(b.weighted_points, 2),
                        "score_0_1": round(b.score_0_1, 3),
                        "reasoning": b.reasoning,
                    }
                    for b in m.breakdown
                ],
            })
        storage.save_shortlist(jd_id, entries)
        return redirect(url_for("admin_jd_view", jd_id=jd_id))

    @app.route("/admin/jd/<jd_id>")
    def admin_jd_view(jd_id):
        r = _require_admin()
        if r:
            return r
        jd = storage.load_jd(jd_id)
        if not jd:
            abort(404)
        entries = _decorate_entries(jd_id, storage.load_shortlist(jd_id))
        return render_template("admin_jd_view.html", jd=jd, entries=entries)

    @app.route("/admin/jd/<jd_id>/candidate/<cid>")
    def admin_candidate_detail(jd_id, cid):
        r = _require_admin()
        if r:
            return r
        jd = storage.load_jd(jd_id)
        entry = storage.shortlist_entry_for(jd_id, cid)
        if not jd or not entry:
            abort(404)
        status = storage.get_interest_status(cid, jd_id)
        chat = storage.load_chat_for_pair(cid, jd_id)
        # Synthesise final score for the detail page too.
        match = float(entry["match_score"])
        interest = float(status.get("score") or 0.0)
        if status["status"] == "RED":
            interest = min(interest, 5.0)
        elif status["status"] == "GREEN":
            interest = max(interest, 60.0)
        elif interest == 0:  # PENDING with no score
            interest = 50.0
        final = MATCH_WEIGHT * match + INTEREST_WEIGHT * interest
        rank_explanation = _rank_explanation(
            match, interest, status["status"], final,
        )
        # Recruiter briefing comes from the chat's slot-filling state.
        chat_state = (chat or {}).get("state") or {}
        briefing = chat_state.get("extracted") or {}
        return render_template(
            "admin_candidate_detail.html",
            jd=jd, entry=entry, status=status, chat=chat,
            final_score=round(final, 2),
            interest_score=round(interest, 2),
            rank_explanation=rank_explanation,
            briefing=briefing,
            phase=chat_state.get("phase"),
            phase_history=chat_state.get("phase_history") or [],
            questions_asked=chat_state.get("questions_asked") or [],
            jd_questions_answered=chat_state.get("jd_questions_answered", 0),
        )

    @app.route("/admin/chat/<conversation_id>")
    def admin_view_chat(conversation_id):
        r = _require_admin()
        if r:
            return r
        chat = storage.load_chat(conversation_id)
        if not chat:
            abort(404)
        jd = storage.load_jd(chat["jd_id"])
        candidate = storage.find_candidate_by_id(chat["candidate_id"])
        return render_template(
            "admin_view_chat.html", chat=chat, jd=jd, candidate=candidate,
        )

    # ------------------------------------------------------------------
    # Candidate
    # ------------------------------------------------------------------

    @app.route("/candidate")
    def candidate_dashboard():
        r = _require_candidate()
        if r:
            return r
        cid = session["user_id"]
        cand = storage.find_candidate_by_id(cid)
        jobs = storage.list_jobs_for_candidate(cid)
        job_cards = []
        for jd in jobs:
            chat = storage.load_chat_for_pair(cid, jd["jd_id"])
            status = storage.get_interest_status(cid, jd["jd_id"])
            entry = storage.shortlist_entry_for(jd["jd_id"], cid)
            job_cards.append({
                "jd": jd,
                "match_score": entry["match_score"] if entry else None,
                "has_chat": chat is not None,
                "message_count": len(chat["messages"]) if chat else 0,
                "interest_status": status["status"],
                "chat_status": (chat or {}).get("chat_status", "open"),
                "closed_by": (chat or {}).get("closed_by"),
            })
        return render_template(
            "candidate_dashboard.html", candidate=cand, jobs=job_cards,
        )

    @app.route("/candidate/job/<jd_id>")
    def candidate_job_view(jd_id):
        """Read-only, well-presented JD detail page for the candidate."""
        r = _require_candidate()
        if r:
            return r
        cid = session["user_id"]
        if not storage.shortlist_entry_for(jd_id, cid):
            abort(403)
        jd = storage.load_jd(jd_id)
        if not jd:
            abort(404)
        entry = storage.shortlist_entry_for(jd_id, cid)
        chat = storage.load_chat_for_pair(cid, jd_id)
        status = storage.get_interest_status(cid, jd_id)
        return render_template(
            "candidate_job_view.html",
            jd=jd, entry=entry, chat=chat, status=status,
        )

    @app.route("/candidate/job/<jd_id>/interested", methods=["POST"])
    def candidate_express_interest(jd_id):
        r = _require_candidate()
        if r:
            return r
        cid = session["user_id"]
        if not storage.shortlist_entry_for(jd_id, cid):
            abort(403)
        convo = storage.get_or_create_chat(cid, jd_id)
        if not convo["messages"]:
            jd = storage.load_jd(jd_id)
            cand = storage.find_candidate_by_id(cid)
            state = convo.get("state") or blank_state()
            opener, new_state = next_recruiter_message(jd, cand, [], state)
            storage.append_message(convo["conversation_id"], "recruiter", opener)
            storage.update_state(convo["conversation_id"], new_state)
        return redirect(url_for("candidate_chat_view", jd_id=jd_id))

    @app.route("/candidate/job/<jd_id>/not-interested", methods=["POST"])
    def candidate_not_interested(jd_id):
        """Hard decline — mark the candidate RED immediately and skip chat."""
        r = _require_candidate()
        if r:
            return r
        cid = session["user_id"]
        if not storage.shortlist_entry_for(jd_id, cid):
            abort(403)
        # Make sure a conversation record exists so the admin can see the
        # decline timestamped against this JD.
        convo = storage.get_or_create_chat(cid, jd_id)
        # Stamp a system-style note in the chat for visibility.
        if not any(m for m in convo["messages"] if "[declined]" in m["content"].lower()):
            storage.append_message(
                convo["conversation_id"],
                "candidate",
                "[Declined: marked Not Interested from dashboard]",
            )
        result = manual_red(
            "Candidate explicitly clicked 'Not Interested' on the dashboard."
        )
        storage.set_interest_status(
            convo["conversation_id"], result.status, result.reason,
            score=result.score, source=result.source,
        )
        # Hard decline locks the conversation forever.
        storage.close_chat(
            convo["conversation_id"], closed_by="candidate",
            reason="Candidate declined from the dashboard.",
        )
        flash("Got it — we've passed on this role for you.", "info")
        return redirect(url_for("candidate_dashboard"))

    @app.route("/candidate/chat/<jd_id>")
    def candidate_chat_view(jd_id):
        r = _require_candidate()
        if r:
            return r
        cid = session["user_id"]
        if not storage.shortlist_entry_for(jd_id, cid):
            abort(403)
        convo = storage.get_or_create_chat(cid, jd_id)
        jd = storage.load_jd(jd_id)
        cand = storage.find_candidate_by_id(cid)
        return render_template(
            "candidate_chat.html", chat=convo, jd=jd, candidate=cand,
        )

    @app.route("/candidate/chat/<jd_id>/send", methods=["POST"])
    def candidate_chat_send(jd_id):
        r = _require_candidate()
        if r:
            return r
        cid = session["user_id"]
        if not storage.shortlist_entry_for(jd_id, cid):
            abort(403)
        content = (request.json or {}).get("content", "").strip()
        if not content:
            return jsonify({"error": "empty message"}), 400

        convo = storage.get_or_create_chat(cid, jd_id)
        cvid = convo["conversation_id"]

        # Block sends to a closed conversation
        if convo.get("chat_status") == "closed":
            return jsonify({
                "error": "conversation_closed",
                "closed_by": convo.get("closed_by"),
                "closure_reason": convo.get("closure_reason"),
            }), 409

        cand_msg = storage.append_message(cvid, "candidate", content)

        jd = storage.load_jd(jd_id)
        cand = storage.find_candidate_by_id(cid)
        convo = storage.load_chat(cvid)
        prior_state = convo.get("state") or blank_state()

        # The agent now produces (reply, new_state) — extraction + phase
        # advance happen inside next_recruiter_message().
        reply_text, new_state = next_recruiter_message(
            jd, cand, convo["messages"], prior_state,
        )
        rec_msg = storage.append_message(cvid, "recruiter", reply_text)
        storage.update_state(cvid, new_state)

        # Re-classify interest given the new transcript + state. The
        # classifier is conservative: vague / brief replies stay PENDING
        # rather than flipping to RED.
        convo = storage.load_chat(cvid)
        result = classify_interest(jd, cand, convo["messages"], new_state)
        storage.set_interest_status(
            cvid, result.status, result.reason,
            score=result.score, source=result.source,
        )

        # Closure is driven by the STATE machine (must complete the full
        # screening + Q&A) — NOT by interest score alone.
        closed = False
        closing_msg = None
        if should_agent_close(new_state, result):
            closing_text = closing_message(cand, new_state, result)
            closing_msg = storage.append_message(cvid, "recruiter", closing_text)
            storage.close_chat(
                cvid,
                closed_by="agent",
                reason=(
                    f"Agent closed: phase={new_state.get('phase')}, "
                    f"qa_done={new_state.get('qa_done')}, "
                    f"interest={result.status}. {result.reason}"
                ),
            )
            closed = True

        return jsonify({
            "candidate_message": cand_msg,
            "recruiter_message": rec_msg,
            "closing_message": closing_msg,
            "interest_status": result.status,
            "interest_score": result.score,
            "interest_reason": result.reason,
            "interest_source": result.source,
            "chat_status": "closed" if closed else "open",
            "closed_by": "agent" if closed else None,
            "phase": new_state.get("phase"),
        })

    @app.route("/candidate/chat/<jd_id>/exit", methods=["POST"])
    def candidate_chat_exit(jd_id):
        r = _require_candidate()
        if r:
            return r
        cid = session["user_id"]
        if not storage.shortlist_entry_for(jd_id, cid):
            abort(403)
        convo = storage.load_chat_for_pair(cid, jd_id)
        if convo:
            jd = storage.load_jd(jd_id)
            cand = storage.find_candidate_by_id(cid)
            result = classify_interest(
                jd, cand, convo["messages"], convo.get("state"),
            )
            storage.set_interest_status(
                convo["conversation_id"], result.status, result.reason,
                score=result.score, source=result.source,
            )
        return redirect(url_for("candidate_dashboard"))

    @app.route("/candidate/chat/<jd_id>/decline", methods=["POST"])
    def candidate_chat_decline(jd_id):
        """Hard decline from inside the chat — marks NOT INTERESTED + closes."""
        r = _require_candidate()
        if r:
            return r
        cid = session["user_id"]
        if not storage.shortlist_entry_for(jd_id, cid):
            abort(403)
        convo = storage.get_or_create_chat(cid, jd_id)
        cvid = convo["conversation_id"]
        result = manual_red(
            "Candidate clicked 'Not Interested' inside the chat."
        )
        storage.set_interest_status(
            cvid, result.status, result.reason,
            score=result.score, source=result.source,
        )
        # Hard decline closes the chat for good.
        storage.close_chat(
            cvid, closed_by="candidate",
            reason="Candidate declined the role from inside the chat.",
        )
        return jsonify({
            "interest_status": result.status,
            "interest_score": result.score,
            "interest_reason": result.reason,
            "interest_source": result.source,
            "chat_status": "closed",
            "closed_by": "candidate",
        })

    @app.route("/candidate/chat/<jd_id>/end", methods=["POST"])
    def candidate_chat_end(jd_id):
        """Manual 'End Chat' button — locks the chat permanently.

        Runs a final classification pass first so the admin sees a
        meaningful interest verdict for this conversation.
        """
        r = _require_candidate()
        if r:
            return r
        cid = session["user_id"]
        if not storage.shortlist_entry_for(jd_id, cid):
            abort(403)
        convo = storage.load_chat_for_pair(cid, jd_id)
        if not convo:
            abort(404)
        cvid = convo["conversation_id"]
        if convo.get("chat_status") == "closed":
            return jsonify({
                "chat_status": "closed",
                "closed_by": convo.get("closed_by"),
                "interest_status": convo.get("interest_status"),
            })
        jd = storage.load_jd(jd_id)
        cand = storage.find_candidate_by_id(cid)
        result = classify_interest(
            jd, cand, convo["messages"], convo.get("state"),
        )
        storage.set_interest_status(
            cvid, result.status, result.reason,
            score=result.score, source=result.source,
        )
        storage.close_chat(
            cvid, closed_by="candidate",
            reason="Candidate clicked 'End Chat'.",
        )
        return jsonify({
            "interest_status": result.status,
            "interest_score": result.score,
            "interest_reason": result.reason,
            "chat_status": "closed",
            "closed_by": "candidate",
        })

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    @app.route("/healthz")
    def healthz():
        return {
            "status": "ok",
            "candidates": len(storage.load_candidates()),
            "llm": llm_client.provider_info(),
        }

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
