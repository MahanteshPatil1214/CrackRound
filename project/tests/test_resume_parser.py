"""Tests for the resume PDF parser."""
from __future__ import annotations

from pathlib import Path

import pytest

from resume.parser import (
    extract_text_from_pdf,
    _clean_text,
    _count_pages,
    _extract_with_pdfminer,
    _extract_with_pdfplumber,
)

RESUMES_DIR = Path(__file__).resolve().parents[1] / "evals" / "resumes"


# --- _clean_text unit tests ---


def test_clean_text_collapses_newlines():
    """Runs of 3+ newlines are collapsed to 2."""
    dirty = "Section 1\n\n\n\n\nSection 2"
    clean = _clean_text(dirty)
    assert "\n\n\n" not in clean
    assert "Section 1\n\nSection 2" == clean


def test_clean_text_collapses_spaces():
    """Multiple spaces/tabs are collapsed to single space."""
    dirty = "Hello   World\tFoo"
    clean = _clean_text(dirty)
    assert "Hello World Foo" == clean


def test_clean_text_strips_page_numbers():
    """Single-digit lines (page numbers) are removed."""
    dirty = "Real content\n1\nMore content\n2"
    clean = _clean_text(dirty)
    assert "1\n" not in clean
    assert "2" not in clean.splitlines()[-1] or len(clean.splitlines()[-1]) > 3


def test_clean_text_preserves_content():
    """Meaningful content is not lost."""
    text = "Python, Django, PostgreSQL\nFlask, Redis"
    assert _clean_text(text) == text


# --- Parser integration tests on synthetic resumes ---


@pytest.fixture(scope="module")
def resume_files() -> list[Path]:
    """All synthetic test resume PDFs."""
    files = sorted(RESUMES_DIR.glob("*.pdf"))
    assert len(files) >= 5, f"Expected 5+ resumes, found {len(files)}"
    return files


class TestParserOnSyntheticResumes:
    """Run the parser on all 5 synthetic resumes."""

    def test_all_resumes_extract_nonempty(self, resume_files):
        """Every resume extracts at least 200 chars of text."""
        for pdf in resume_files:
            text = extract_text_from_pdf(pdf)
            assert len(text) >= 200, (
                f"{pdf.name} extracted only {len(text)} chars"
            )

    def test_all_resumes_have_name_on_first_line(self, resume_files):
        """The candidate's name should be on the first line."""
        expected_names = {
            "fresher_01.pdf": "Rahul Sharma",
            "fresher_02.pdf": "Priya Nair",
            "junior_01.pdf": "Aditya Kulkarni",
            "junior_02.pdf": "Sneha Reddy",
            "mid_01.pdf": "Vikram Patel",
        }
        for pdf in resume_files:
            text = extract_text_from_pdf(pdf)
            first_line = text.splitlines()[0].strip()
            if pdf.name in expected_names:
                assert expected_names[pdf.name] in first_line, (
                    f"{pdf.name}: expected '{expected_names[pdf.name]}' "
                    f"in first line, got '{first_line}'"
                )

    def test_skills_are_extractable(self, resume_files):
        """Key technical terms should appear in extracted text."""
        expected_skills = {
            "fresher_01.pdf": ["Python", "Django", "PostgreSQL"],
            "fresher_02.pdf": ["Node.js", "MySQL", "Redis"],
            "junior_01.pdf": ["Python", "Kafka", "FastAPI"],
            "junior_02.pdf": ["Django", "React", "Celery"],
            "mid_01.pdf": ["Python", "Go", "Kafka", "Kubernetes"],
        }
        for pdf in resume_files:
            text = extract_text_from_pdf(pdf)
            if pdf.name in expected_skills:
                for skill in expected_skills[pdf.name]:
                    assert skill.lower() in text.lower(), (
                        f"{pdf.name}: skill '{skill}' not found in extracted text"
                    )

    def test_projects_are_extractable(self, resume_files):
        """Project names should appear in extracted text."""
        expected_projects = {
            "fresher_01.pdf": ["BookSwap", "WeatherBot"],
            "junior_01.pdf": ["URL Shortener", "Log Aggregator"],
            "mid_01.pdf": ["Pricing Engine", "Seller Onboarding"],
        }
        for pdf in resume_files:
            text = extract_text_from_pdf(pdf)
            if pdf.name in expected_projects:
                for project in expected_projects[pdf.name]:
                    assert project.lower() in text.lower(), (
                        f"{pdf.name}: project '{project}' not found"
                    )


class TestParserFallback:
    """Test pdfminer fallback path."""

    def test_pdfminer_extracts_all_resumes(self, resume_files):
        """pdfminer fallback also returns usable text from all resumes."""
        for pdf in resume_files:
            text = _extract_with_pdfminer(pdf)
            assert len(text.strip()) > 100, (
                f"pdfminer extracted only {len(text)} chars from {pdf.name}"
            )

    def test_pdfplumber_extracts_all_resumes(self, resume_files):
        """pdfplumber primary path works on all resumes."""
        for pdf in resume_files:
            text = _extract_with_pdfplumber(pdf)
            assert len(text.strip()) > 100, (
                f"pdfplumber extracted only {len(text)} chars from {pdf.name}"
            )


class TestParserEdgeCases:
    """Edge cases and error handling."""

    def test_missing_file_raises(self):
        """FileNotFoundError for nonexistent PDF."""
        with pytest.raises(FileNotFoundError):
            extract_text_from_pdf("/nonexistent/resume.pdf")

    def test_count_pages(self, resume_files):
        """All synthetic resumes are 1 page."""
        for pdf in resume_files:
            assert _count_pages(pdf) == 1
