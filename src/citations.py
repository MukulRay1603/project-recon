"""Citation grounding check for synthesized answers.

The synthesizer is told to cite only the papers it was given, as
`[Author et al., Year]`. Nothing enforced that. This module finds every
citation in the answer and checks it against the evidence the LLM actually
saw: an author-year citation is grounded when a given paper has an author
with that surname and that year; an index citation `[3]` or `[W2]` is
grounded when that numbered source exists. The result is reported to the
user and recorded in the evaluation, so the share of made-up citations can
be measured.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

_BRACKET_RE = re.compile(r"\[([^\[\]\n]{1,200})\](?!\()")  # skip Markdown links [text](url)
_AUTHOR_YEAR_RE = re.compile(r"^(?P<who>.+?)[,\s]+(?P<year>(?:19|20)\d{2})[a-z]?$")
_INDEX_RE = re.compile(r"^(?P<web>W)?(?P<n>\d{1,2})$", re.IGNORECASE)
_STOP = {"et", "al", "al.", "and", "&", "the"}


@dataclass
class CitationReport:
    total: int = 0
    grounded: int = 0
    ungrounded: list[str] = field(default_factory=list)

    @property
    def grounded_rate(self) -> float | None:
        return self.grounded / self.total if self.total else None

    def as_dict(self) -> dict:
        return {"total": self.total, "grounded": self.grounded,
                "ungrounded": list(self.ungrounded), "grounded_rate": self.grounded_rate}


def _fold(text: str) -> str:
    """Lowercase and strip accents, so 'Müller' matches 'Muller'."""
    norm = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in norm if not unicodedata.combining(ch)).lower()


def _surname(name: str) -> str:
    parts = [p for p in re.split(r"[\s,]+", name.strip()) if p]
    return _fold(parts[-1]) if parts else ""


def _cited_surname(who: str) -> str:
    tokens = [t for t in re.split(r"[\s,]+", _fold(who)) if t and t not in _STOP]
    return tokens[0].strip(".") if tokens else ""


def check_citations(text: str, papers: list, web_results: list | None = None,
                    paper_window: int = 8, web_window: int = 3) -> CitationReport:
    """Check every citation in `text` against the evidence shown to the LLM.

    `papers` and `web_results` should be in the order the prompt listed them;
    only the first `paper_window` / `web_window` were shown, so only those
    count as grounding.
    """
    shown = list(papers or [])[:paper_window]
    shown_web = list(web_results or [])[:web_window]
    known = set()
    for p in shown:
        for author in (p.authors or []):
            known.add((_surname(author), int(p.year or 0)))

    report = CitationReport()
    for match in _BRACKET_RE.finditer(text or ""):
        for part in match.group(1).split(";"):
            part = part.strip()
            idx = _INDEX_RE.match(part)
            if idx:
                n = int(idx.group("n"))
                limit = len(shown_web) if idx.group("web") else len(shown)
                ok = 1 <= n <= limit
            else:
                ay = _AUTHOR_YEAR_RE.match(part)
                if not ay:
                    continue  # not a citation, e.g. "[optional]"
                ok = (_cited_surname(ay.group("who")), int(ay.group("year"))) in known
            report.total += 1
            if ok:
                report.grounded += 1
            else:
                report.ungrounded.append(part)
    return report


def citation_note(report: CitationReport) -> str:
    """Markdown note appended to the answer when some citations are not grounded."""
    if not report.ungrounded:
        return ""
    listed = ", ".join(f"[{c}]" for c in dict.fromkeys(report.ungrounded))
    return ("\n\n---\n## Citation check\n"
            f"{len(report.ungrounded)} of {report.total} citations do not match any paper RECON "
            f"retrieved and may be wrong: {listed}\n")
