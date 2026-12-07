"""ResumeAnalysis contract shared with Dev B's Resume Analyzer (Day 3).

Dev B owns the real analyzer; this module only defines the shape both sides
code against. If Dev B merges their own contract module, re-point imports
here at theirs - the fields must stay identical:

    skills: list[str]
    projects: list of {name, description, tech_stack}
    experience_level: fresher | junior | mid
    probe_topics: list[str]
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ResumeProject(BaseModel):
    """One project listed on the candidate's resume."""

    name: str = Field(min_length=1, description="Project name as written on the resume")
    description: str = Field(min_length=1, description="What the project does")
    tech_stack: list[str] = Field(default_factory=list, description="Technologies used")


class ResumeAnalysis(BaseModel):
    """Structured resume facts; every reference in a question must come from here."""

    skills: list[str] = Field(default_factory=list)
    projects: list[ResumeProject] = Field(default_factory=list)
    experience_level: Literal["fresher", "junior", "mid"] = "fresher"
    probe_topics: list[str] = Field(
        default_factory=list, description="Depth topics the resume suggests probing"
    )
