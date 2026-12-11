"""Render an InterviewReport to terminal, HTML, markdown, and PDF.

Each render_* function takes an InterviewReport and produces the output.
The terminal renderer prints directly; the others return a string or write
a file.
"""
from __future__ import annotations

import html as html_mod
from pathlib import Path
from typing import TextIO
import sys

from report.generator import InterviewReport, QuestionReport


# ---------------------------------------------------------------------------
# Colour codes for the terminal
# ---------------------------------------------------------------------------

class _Colours:
    """ANSI colour codes for terminal output."""

    BOLD = "\033[1m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    CYAN = "\033[96m"
    DIM = "\033[2m"
    RESET = "\033[0m"


def _verdict_colour(verdict: str) -> str:
    """Return the ANSI colour code for a verdict."""
    if verdict == "strong":
        return _Colours.GREEN
    if verdict == "adequate":
        return _Colours.YELLOW
    return _Colours.RED


def _verdict_emoji(verdict: str) -> str:
    """Return a text marker for a verdict (no actual emoji — terminal safe)."""
    if verdict == "strong":
        return "[STRONG]"
    if verdict == "adequate":
        return "[OK]"
    return "[NEEDS WORK]"


# ---------------------------------------------------------------------------
# Terminal renderer
# ---------------------------------------------------------------------------

def render_terminal(report: InterviewReport, out: TextIO | None = None) -> None:
    """Print a rich terminal report.

    Parameters
    ----------
    report : InterviewReport
        The structured report to render.
    out : TextIO | None
        Output stream; defaults to sys.stdout.
    """
    out = out or sys.stdout
    C = _Colours

    def p(text: str = "") -> None:
        print(text, file=out)

    p(f"\n{C.BOLD}{'=' * 60}{C.RESET}")
    p(f"{C.BOLD}  INTERVIEW REPORT{C.RESET}")
    p(f"{C.BOLD}{'=' * 60}{C.RESET}")

    # Per-question feedback
    p(f"\n{C.BOLD}--- Per-Question Feedback ---{C.RESET}")
    for i, q in enumerate(report.per_question, 1):
        vc = _verdict_colour(q.verdict)
        p(f"\n{C.BOLD}Q{i}. [{q.topic}]{C.RESET}  {vc}{_verdict_emoji(q.verdict)}{C.RESET}")
        p(f"  {C.DIM}Question:{C.RESET} {q.question[:120]}")
        if q.candidate_answer_excerpt:
            p(f"  {C.DIM}Candidate said:{C.RESET} \"{q.candidate_answer_excerpt[:150]}\"")
        if q.scores:
            breakdown = ", ".join(f"{k}={v}" for k, v in q.scores.items())
            p(f"  {C.DIM}Scores:{C.RESET} {q.average_score:.1f}/5 ({breakdown})")
        if q.feedback:
            p(f"  {C.DIM}Feedback:{C.RESET} {q.feedback[:200]}")
        if q.model_answer_excerpt:
            p(f"  {C.CYAN}Model answer:{C.RESET} {q.model_answer_excerpt[:200]}")

    # Overall summary
    p(f"\n{C.BOLD}--- Overall Summary ---{C.RESET}")
    s = report.summary
    p(f"  Overall average: {C.BOLD}{s.overall_average:.1f}/5{C.RESET}")

    if s.strengths:
        p(f"\n  {C.GREEN}Strengths:{C.RESET}")
        for strength in s.strengths:
            p(f"    + {strength}")

    if s.gaps:
        p(f"\n  {C.YELLOW}Next things to learn:{C.RESET}")
        for gap in s.gaps:
            p(f"    - {gap}")

    if s.top_3_topics_to_practice:
        p(f"\n  {C.BOLD}Top 3 topics to practice:{C.RESET}")
        for j, topic in enumerate(s.top_3_topics_to_practice, 1):
            p(f"    {j}. {topic.topic} — {topic.reason}")

    # Progress
    if report.progress:
        pr = report.progress
        p(f"\n{C.BOLD}--- Progress vs Previous Session ---{C.RESET}")
        p(f"  Sessions completed: {pr.session_count}")
        p(f"  Trend: {C.BOLD}{pr.overall_trend}{C.RESET} — {pr.trend_explanation}")
        if pr.improved_areas:
            p(f"  {C.GREEN}Improved:{C.RESET} {', '.join(pr.improved_areas)}")
        if pr.declined_areas:
            p(f"  {C.RED}Declined:{C.RESET} {', '.join(pr.declined_areas)}")

    p(f"\n{'=' * 60}")


# ---------------------------------------------------------------------------
# Markdown renderer
# ---------------------------------------------------------------------------

def render_markdown(report: InterviewReport) -> str:
    """Render the report as a markdown string."""
    lines: list[str] = []

    lines.append("# Interview Report\n")

    # Per-question
    lines.append("## Per-Question Feedback\n")
    for i, q in enumerate(report.per_question, 1):
        verdict_label = {"strong": "Strong", "adequate": "Adequate", "needs_work": "Needs Work"}.get(
            q.verdict, q.verdict
        )
        lines.append(f"### Q{i}. {q.topic} — {verdict_label}\n")
        lines.append(f"**Question:** {q.question}\n")
        if q.candidate_answer_excerpt:
            lines.append(f"> \"{q.candidate_answer_excerpt}\"\n")
        if q.scores:
            breakdown = " | ".join(f"{k}: {v}" for k, v in q.scores.items())
            lines.append(f"**Scores:** {q.average_score:.1f}/5 ({breakdown})\n")
        if q.feedback:
            lines.append(f"**Feedback:** {q.feedback}\n")
        if q.model_answer_excerpt:
            lines.append(f"**Model answer:** {q.model_answer_excerpt}\n")

    # Summary
    lines.append("## Overall Summary\n")
    s = report.summary
    lines.append(f"**Overall average: {s.overall_average:.1f}/5**\n")

    if s.strengths:
        lines.append("### Strengths\n")
        for strength in s.strengths:
            lines.append(f"- {strength}")
        lines.append("")

    if s.gaps:
        lines.append("### Next Things to Learn\n")
        for gap in s.gaps:
            lines.append(f"- {gap}")
        lines.append("")

    if s.top_3_topics_to_practice:
        lines.append("### Top 3 Topics to Practice\n")
        for j, topic in enumerate(s.top_3_topics_to_practice, 1):
            lines.append(f"{j}. **{topic.topic}** — {topic.reason}")
        lines.append("")

    # Progress
    if report.progress:
        pr = report.progress
        lines.append("## Progress vs Previous Session\n")
        lines.append(f"- **Sessions completed:** {pr.session_count}")
        lines.append(f"- **Trend:** {pr.overall_trend} — {pr.trend_explanation}")
        if pr.improved_areas:
            lines.append(f"- **Improved:** {', '.join(pr.improved_areas)}")
        if pr.declined_areas:
            lines.append(f"- **Declined:** {', '.join(pr.declined_areas)}")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# HTML renderer
# ---------------------------------------------------------------------------

_HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CrackRound Interview Report</title>
<style>
  :root {{
    --bg: #ffffff;
    --text: #1a1a1a;
    --accent: #2563eb;
    --green: #16a34a;
    --yellow: #ca8a04;
    --red: #dc2626;
    --border: #e5e7eb;
    --card-bg: #f9fafb;
  }}
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.6;
    max-width: 800px;
    margin: 0 auto;
    padding: 2rem 1.5rem;
  }}
  h1 {{
    font-size: 1.75rem;
    border-bottom: 3px solid var(--accent);
    padding-bottom: 0.5rem;
    margin-bottom: 2rem;
  }}
  h2 {{
    font-size: 1.25rem;
    color: var(--accent);
    margin: 2rem 0 1rem;
  }}
  .question-card {{
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1.25rem;
    margin-bottom: 1rem;
  }}
  .question-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.75rem;
  }}
  .question-header h3 {{
    font-size: 1rem;
    margin: 0;
  }}
  .verdict {{
    font-size: 0.75rem;
    font-weight: 600;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }}
  .verdict-strong {{ background: #dcfce7; color: var(--green); }}
  .verdict-adequate {{ background: #fef9c3; color: var(--yellow); }}
  .verdict-needs_work {{ background: #fee2e2; color: var(--red); }}
  .quote {{
    border-left: 3px solid var(--accent);
    padding-left: 1rem;
    margin: 0.75rem 0;
    font-style: italic;
    color: #4b5563;
  }}
  .scores {{
    display: flex;
    gap: 0.5rem;
    flex-wrap: wrap;
    margin: 0.75rem 0;
  }}
  .score-pill {{
    font-size: 0.8rem;
    padding: 0.2rem 0.6rem;
    border-radius: 4px;
    background: #e5e7eb;
  }}
  .model-answer {{
    background: #eff6ff;
    border-radius: 6px;
    padding: 0.75rem 1rem;
    margin-top: 0.75rem;
    font-size: 0.9rem;
  }}
  .model-answer-label {{
    font-weight: 600;
    color: var(--accent);
    font-size: 0.8rem;
    margin-bottom: 0.25rem;
  }}
  .summary-card {{
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1.25rem;
    margin-bottom: 1rem;
  }}
  .overall-score {{
    font-size: 2rem;
    font-weight: 700;
    text-align: center;
    color: var(--accent);
    margin: 1rem 0;
  }}
  .strength {{ color: var(--green); }}
  .gap {{ color: var(--yellow); }}
  .topic-list {{ list-style: decimal; padding-left: 1.5rem; }}
  .topic-list li {{ margin-bottom: 0.5rem; }}
  .topic-name {{ font-weight: 600; }}
  .progress-card {{
    background: #f0f9ff;
    border: 1px solid #bae6fd;
    border-radius: 8px;
    padding: 1.25rem;
    margin-bottom: 1rem;
  }}
  .label {{ font-size: 0.8rem; color: #6b7280; text-transform: uppercase; letter-spacing: 0.05em; }}
  p {{ margin-bottom: 0.5rem; }}
  ul {{ padding-left: 1.5rem; margin-bottom: 0.75rem; }}
  li {{ margin-bottom: 0.25rem; }}
  footer {{
    text-align: center;
    color: #9ca3af;
    font-size: 0.8rem;
    margin-top: 3rem;
    padding-top: 1rem;
    border-top: 1px solid var(--border);
  }}
</style>
</head>
<body>
<h1>CrackRound Interview Report</h1>
{content}
<footer>Generated by CrackRound — AI Mock Interview Coach</footer>
</body>
</html>
"""


def _esc(text: str) -> str:
    """HTML-escape user content."""
    return html_mod.escape(text, quote=True)


def render_html(report: InterviewReport) -> str:
    """Render the report as a standalone HTML page."""
    parts: list[str] = []

    # Per-question section
    parts.append("<h2>Per-Question Feedback</h2>")
    for i, q in enumerate(report.per_question, 1):
        verdict_class = f"verdict-{q.verdict}"
        verdict_label = {"strong": "Strong", "adequate": "Adequate", "needs_work": "Needs Work"}.get(
            q.verdict, q.verdict
        )
        parts.append(f'<div class="question-card">')
        parts.append(f'  <div class="question-header">')
        parts.append(f"    <h3>Q{i}. {_esc(q.topic)}</h3>")
        parts.append(f'    <span class="verdict {verdict_class}">{verdict_label}</span>')
        parts.append(f"  </div>")
        parts.append(f"  <p><strong>Question:</strong> {_esc(q.question)}</p>")
        if q.candidate_answer_excerpt:
            parts.append(f'  <div class="quote">&ldquo;{_esc(q.candidate_answer_excerpt)}&rdquo;</div>')
        if q.scores:
            parts.append('  <div class="scores">')
            for criterion, score in q.scores.items():
                parts.append(f'    <span class="score-pill">{_esc(criterion)}: {score}/5</span>')
            parts.append("  </div>")
        if q.feedback:
            parts.append(f"  <p>{_esc(q.feedback)}</p>")
        if q.model_answer_excerpt:
            parts.append('  <div class="model-answer">')
            parts.append('    <div class="model-answer-label">Model Answer</div>')
            parts.append(f"    <p>{_esc(q.model_answer_excerpt)}</p>")
            parts.append("  </div>")
        parts.append("</div>")

    # Summary section
    parts.append("<h2>Overall Summary</h2>")
    s = report.summary
    parts.append('<div class="summary-card">')
    parts.append(f'  <div class="overall-score">{s.overall_average:.1f} / 5</div>')

    if s.strengths:
        parts.append('  <p class="label">Strengths</p>')
        parts.append("  <ul>")
        for strength in s.strengths:
            parts.append(f'    <li class="strength">{_esc(strength)}</li>')
        parts.append("  </ul>")

    if s.gaps:
        parts.append('  <p class="label">Next Things to Learn</p>')
        parts.append("  <ul>")
        for gap in s.gaps:
            parts.append(f'    <li class="gap">{_esc(gap)}</li>')
        parts.append("  </ul>")

    if s.top_3_topics_to_practice:
        parts.append('  <p class="label">Top 3 Topics to Practice</p>')
        parts.append('  <ol class="topic-list">')
        for topic in s.top_3_topics_to_practice:
            parts.append(
                f'    <li><span class="topic-name">{_esc(topic.topic)}</span>'
                f" &mdash; {_esc(topic.reason)}</li>"
            )
        parts.append("  </ol>")
    parts.append("</div>")

    # Progress section
    if report.progress:
        pr = report.progress
        parts.append("<h2>Progress vs Previous Session</h2>")
        parts.append('<div class="progress-card">')
        parts.append(f"  <p><strong>Sessions completed:</strong> {pr.session_count}</p>")
        parts.append(f"  <p><strong>Trend:</strong> {_esc(pr.overall_trend)} &mdash; {_esc(pr.trend_explanation)}</p>")
        if pr.improved_areas:
            parts.append(f'  <p class="strength"><strong>Improved:</strong> {_esc(", ".join(pr.improved_areas))}</p>')
        if pr.declined_areas:
            parts.append(f'  <p class="gap"><strong>Declined:</strong> {_esc(", ".join(pr.declined_areas))}</p>')
        parts.append("</div>")

    content = "\n".join(parts)
    return _HTML_TEMPLATE.format(content=content)


# ---------------------------------------------------------------------------
# File writers
# ---------------------------------------------------------------------------

def save_markdown(report: InterviewReport, path: str | Path) -> Path:
    """Write the report as a markdown file and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown(report), encoding="utf-8")
    return path


def save_html(report: InterviewReport, path: str | Path) -> Path:
    """Write the report as an HTML file and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_html(report), encoding="utf-8")
    return path


def save_pdf(report: InterviewReport, path: str | Path) -> Path:
    """Write the report as a PDF file and return the path.

    Uses the markdown renderer with a simple text-to-PDF conversion.
    Falls back to writing markdown if PDF libraries are unavailable.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    md_text = render_markdown(report)

    # Try weasyprint first (best HTML-to-PDF).
    try:
        from weasyprint import HTML as WeasyHTML  # type: ignore[import-untyped]
        html_content = render_html(report)
        WeasyHTML(string=html_content).write_pdf(str(path))
        return path
    except ImportError:
        pass

    # Fallback: fpdf2 (pure-Python, no external deps).
    try:
        from fpdf import FPDF  # type: ignore[import-untyped]
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        pdf.set_font("Helvetica", size=10)
        for line in md_text.split("\n"):
            # Bold for headings.
            if line.startswith("# "):
                pdf.set_font("Helvetica", "B", 16)
                pdf.cell(0, 10, line.lstrip("# "), new_x="LMARGIN", new_y="NEXT")
                pdf.set_font("Helvetica", size=10)
            elif line.startswith("## "):
                pdf.set_font("Helvetica", "B", 13)
                pdf.cell(0, 8, line.lstrip("# "), new_x="LMARGIN", new_y="NEXT")
                pdf.set_font("Helvetica", size=10)
            elif line.startswith("### "):
                pdf.set_font("Helvetica", "B", 11)
                pdf.cell(0, 7, line.lstrip("# "), new_x="LMARGIN", new_y="NEXT")
                pdf.set_font("Helvetica", size=10)
            elif line.strip():
                # Strip markdown bold markers for PDF.
                clean = line.replace("**", "")
                pdf.multi_cell(0, 5, clean)
            else:
                pdf.ln(3)
        pdf.output(str(path))
        return path
    except ImportError:
        pass

    # Last resort: save as markdown with .pdf extension note.
    md_path = path.with_suffix(".md")
    md_path.write_text(md_text, encoding="utf-8")
    return md_path
