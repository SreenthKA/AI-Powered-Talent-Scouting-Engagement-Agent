from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.tree import Tree

from src.pipeline import run_pipeline, save_result

console = Console()


def _render_jd_summary(parsed):
    table = Table(title="Parsed Job Description", show_header=True,
                  header_style="bold cyan")
    table.add_column("Field", style="bold")
    table.add_column("Value")
    fields = [
        ("Title", parsed.title),
        ("Role family", parsed.role_family or "—"),
        ("Seniority", parsed.seniority or "—"),
        ("Experience", f"{parsed.min_years or '?'}–{parsed.max_years or '?'} years"),
        ("Location", parsed.location or "—"),
        ("Work mode", parsed.work_mode or "—"),
        ("Required skills", ", ".join(parsed.required_skills) or "—"),
        ("Nice to have", ", ".join(parsed.nice_to_have_skills) or "—"),
        ("Salary (USD)",
         f"${parsed.salary_min_usd:,} – ${parsed.salary_max_usd:,}"
         if parsed.salary_min_usd else "—"),
    ]
    for k, v in fields:
        table.add_row(k, str(v))
    console.print(table)


def _render_shortlist(result):
    table = Table(title=f"Shortlist — Top {len(result.shortlist)} candidates",
                  show_header=True, header_style="bold green")
    table.add_column("#", style="bold")
    table.add_column("Candidate")
    table.add_column("Title")
    table.add_column("Match", justify="right")
    table.add_column("Interest", justify="right")
    table.add_column("Final", justify="right", style="bold")
    table.add_column("Persona")
    for e in result.shortlist:
        table.add_row(
            str(e.rank),
            e.candidate["name"],
            e.candidate["title"],
            f"{e.match_score:.1f}",
            f"{e.interest_score:.1f}",
            f"{e.final_score:.1f}",
            e.candidate["persona"].replace("_", " "),
        )
    console.print(table)


def _render_candidate_detail(entry):
    cand = entry.candidate
    header = (
        f"[bold]#{entry.rank} — {cand['name']}[/bold]  "
        f"({cand['title']}, {cand['years_experience']}y, {cand['location']})\n"
        f"Final [bold]{entry.final_score:.1f}[/bold]   "
        f"Match {entry.match_score:.1f}   "
        f"Interest {entry.interest_score:.1f}"
    )
    tree = Tree(header)

    match_node = tree.add("[cyan]Why matched[/cyan]")
    for b in entry.match.breakdown:
        match_node.add(
            f"{b.component}: [yellow]{b.weighted_points:.1f} pts[/yellow] — {b.reasoning}"
        )

    interest_node = tree.add("[magenta]Interest assessment[/magenta]")
    interest_node.add(entry.interest.reasoning)
    if entry.interest.self_rating is not None:
        interest_node.add(f"Self-rating: {entry.interest.self_rating}/10")
    if entry.interest.positive_hits:
        interest_node.add(f"Positive: {', '.join(entry.interest.positive_hits)}")
    if entry.interest.negative_hits:
        interest_node.add(f"Negative: {', '.join(entry.interest.negative_hits)}")

    convo_node = tree.add("[blue]Simulated conversation[/blue]")
    for t in entry.conversation.turns:
        who = "Recruiter" if t.speaker == "recruiter" else cand["name"].split()[0]
        convo_node.add(f"[bold]{who}:[/bold] {t.message}")

    console.print(Panel(tree, expand=False))


def main():
    ap = argparse.ArgumentParser(description="TalentScout CLI demo")
    ap.add_argument("jd_path", nargs="?",
                    default="samples/sample_jd.txt",
                    help="Path to JD text file, or '-' for stdin")
    ap.add_argument("--json", dest="json_out",
                    help="Also write full JSON result to this path")
    ap.add_argument("--top", type=int, default=5,
                    help="Number of shortlisted candidates to display")
    ap.add_argument("--engage", type=int, default=10,
                    help="Number of candidates to engage via conversation")
    args = ap.parse_args()

    if args.jd_path == "-":
        jd_text = sys.stdin.read()
    else:
        jd_text = Path(args.jd_path).read_text(encoding="utf-8")

    console.rule("[bold]TalentScout — AI-Powered Talent Scouting & Engagement")
    console.print(f"[dim]JD source: {args.jd_path}[/dim]\n")

    result = run_pipeline(
        jd_text,
        engage_top_k=args.engage,
        final_top_k=args.top,
    )

    _render_jd_summary(result.parsed_jd)
    console.print(
        f"\n[dim]Scanned pool of {result.pool_size} candidates; "
        f"engaged with {result.engaged_count}.[/dim]\n"
    )
    _render_shortlist(result)

    console.rule("[bold]Detailed shortlist with explainability")
    for entry in result.shortlist:
        _render_candidate_detail(entry)

    if args.json_out:
        save_result(result, args.json_out)
        console.print(f"\n[green]✔[/green] Full JSON written to {args.json_out}")


if __name__ == "__main__":
    main()
