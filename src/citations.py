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
_AUTHOR_YEAR_RE = re.compile(r"^(?P<who>.+?)[,\s]+\(?(?P<year>(?:19|20)\d{2})[a-z]?\)?$")
_INDEX_RE = re.compile(r"^(?P<web>W)?(?P<n>\d{1,2})$", re.IGNORECASE)
_INDEX_LIST_RE = re.compile(r"^\d{1,2}(?:\s*[,\u2013-]\s*\d{1,2})+$")
_PREFIX_RE = re.compile(r"^(?:e\.g\.|i\.e\.|see also|see|cf\.|for example)[,:\s]+", re.IGNORECASE)
_YEAR_SPLIT_RE = re.compile(r"(?<=\d{4}),\s*|(?<=\d{4}[a-z]),\s*|(?<=\d{4}\)),\s*")
_NAME_END = {"et", "al", "al.", "and", "&"}
# Lowercase words allowed inside a surname ("van der Berg", "de la Cruz").
_PARTICLES = {"van", "von", "der", "den", "de", "del", "della", "la", "le", "di", "da", "du", "dos", "bin", "al-"}


@dataclass
class CitationReport:
    total: int = 0
    grounded: int = 0
    ungrounded: list[str] = field(default_factory=list)
    # Grounded citation text -> the source it points to: "P3" is the third
    # paper shown to the model, "W1" the first web result. Used by the web
    # page to open the cited paper.
    links: dict[str, str] = field(default_factory=dict)

    @property
    def grounded_rate(self) -> float | None:
        return self.grounded / self.total if self.total else None

    def as_dict(self) -> dict:
        return {"total": self.total, "grounded": self.grounded,
                "ungrounded": list(self.ungrounded), "grounded_rate": self.grounded_rate,
                "links": dict(self.links)}


def _fold(text: str) -> str:
    """Lowercase and strip accents, so 'Müller' matches 'Muller'."""
    norm = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in norm if not unicodedata.combining(ch)).lower()


def _surname(name: str) -> str:
    parts = [p for p in re.split(r"[\s,]+", name.strip()) if p]
    return _fold(parts[-1]) if parts else ""


def _name_tokens(who: str) -> list[str] | None:
    """Tokens of the first cited author's name, or None if `who` does not
    look like an author ("ICLR", "Released in")."""
    name = []
    for tok in re.split(r"[\s,]+", who.strip()):
        if not tok:
            continue
        if tok.lower() in _NAME_END:
            break
        name.append(tok)
    if not name or len(name) > 4:
        return None
    for tok in name:
        if tok.lower() in _PARTICLES:
            continue
        if not tok[0].isupper() or (len(tok) > 1 and tok.isupper()):
            return None  # lowercase word, or an acronym such as a venue
    return name


def _cited_surname(who: str) -> str | None:
    name = _name_tokens(who)
    return _fold(name[-1]).strip(".") if name else None


_INVISIBLE = dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\u2060\ufeff"))
_INVISIBLE.update({ord(c): " " for c in "\u00a0\u2007\u2009\u202f"})
_INVISIBLE.update({ord(c): "-" for c in "\u2010\u2011"})


_LENTICULAR_RE = re.compile(r"\u3010(\d{1,2})[^\u3011\n]{0,40}\u3011")


def clean_text(text: str) -> str:
    """Remove soft hyphens and zero-width characters and turn special spaces
    and hyphens into plain ones. The model sometimes writes "Los\u00adhchilov
    et\u202fal." which looks right on screen but matched no paper. gpt-oss
    models also fall back to their own citation marks (\u30105\u3011), which
    become [5] so they are checked like any numbered citation."""
    return _LENTICULAR_RE.sub(r"[\1]", (text or "").translate(_INVISIBLE))


def check_citations(text: str, papers: list, web_results: list | None = None,
                    paper_window: int = 8, web_window: int = 3) -> CitationReport:
    """Check every citation in `text` against the evidence shown to the LLM.

    `papers` and `web_results` should be in the order the prompt listed them;
    only the first `paper_window` / `web_window` were shown, so only those
    count as grounding.
    """
    shown = list(papers or [])[:paper_window]
    shown_web = list(web_results or [])[:web_window]
    known: dict[tuple[str, int], int] = {}
    for i, p in enumerate(shown, 1):
        for author in (p.authors or []):
            known.setdefault((_surname(author), int(p.year or 0)), i)

    report = CitationReport()
    for match in _BRACKET_RE.finditer(text or ""):
        inner = match.group(1).strip()
        if _INDEX_LIST_RE.match(inner):  # [1, 2] or [1-3]
            nums = [int(n) for n in re.findall(r"\d{1,2}", inner)]
            if re.search(r"\d\s*[\u2013-]\s*\d", inner) and len(nums) == 2:
                nums = list(range(nums[0], nums[1] + 1))
            for n in nums:
                report.total += 1
                if 1 <= n <= len(shown):
                    report.grounded += 1
                    report.links[str(n)] = f"P{n}"
                else:
                    report.ungrounded.append(str(n))
            continue
        parts = [x for chunk in inner.split(";") for x in _YEAR_SPLIT_RE.split(chunk)]
        for part in parts:
            part = _PREFIX_RE.sub("", part.strip()).strip()
            idx = _INDEX_RE.match(part)
            if idx:
                n = int(idx.group("n"))
                limit = len(shown_web) if idx.group("web") else len(shown)
                ok = 1 <= n <= limit
                target = f"{'W' if idx.group('web') else 'P'}{n}"
            else:
                ay = _AUTHOR_YEAR_RE.match(part)
                surname = _cited_surname(ay.group("who")) if ay else None
                if not surname:
                    continue  # not a citation, e.g. "[optional]" or "[ICLR 2021]"
                hit = known.get((surname, int(ay.group("year"))))
                ok, target = hit is not None, f"P{hit}"
            report.total += 1
            if ok:
                report.grounded += 1
                report.links[part] = target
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
