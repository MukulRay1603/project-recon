"""Checks that run after the answer is written.

1. Support check. For each answer sentence that cites a paper, find the passage
   in that paper that is closest to the sentence: in the open-access full text
   when OpenAlex or Semantic Scholar lists a PDF, otherwise in the abstract.
   One batched LLM call then judges whether the passage supports the sentence.
   The citation check in src/citations.py only confirms that a cited paper was
   retrieved; this checks that it says what the sentence claims.

2. Citation stance. For each cited paper, read the sentences in which later
   papers cite it (Semantic Scholar's citation contexts) and sort them into
   supporting, contrasting and mentioning, so a reader can see whether later
   work disputes a result. Phrases such as "failed to replicate" or "consistent
   with" pick candidates; the LLM confirms them when it is available.

Every network step is best effort: a failure leaves that check out of the
result and the run carries on. Turn the step off with RECON_VERIFY=0, or only
the PDF download with RECON_FULLTEXT=0.
"""
from __future__ import annotations

import io
import ipaddress
import logging
import os
import re
import socket
import threading
import time
from src.tracing import Pool as ThreadPoolExecutor
from typing import Optional
from urllib.parse import urljoin, urlparse

from pydantic import BaseModel, Field, field_validator

from src.prompt_safety import DATA_RULE, data

logger = logging.getLogger(__name__)

MAX_PDF_BYTES = int(os.environ.get("RECON_MAX_PDF_MB", "15")) * 1024 * 1024
MAX_PDF_PAGES = 30
PDF_TIMEOUT = 15
MAX_SENTENCES = 12        # support checks per answer (one LLM call)
MAX_STANCE_PAPERS = 6     # papers whose citing sentences are read
MAX_CONTEXTS = 100        # citing sentences read per paper
STANCE_LLM_ITEMS = 30     # candidate sentences sent to the LLM per run

SUPPORTED, PARTIAL, NOT_SUPPORTED = "SUPPORTED", "PARTIAL", "NOT_SUPPORTED"


def enabled(name: str = "RECON_VERIFY") -> bool:
    return os.environ.get(name, "1").strip().lower() not in ("0", "false", "no", "off")


# ---------------------------------------------------------------------------
# Answer sentences and the papers they cite
# ---------------------------------------------------------------------------

_BRACKET = re.compile(r"\[([^\[\]]{1,120})\]")
_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[])")


def _targets(inner: str, links: dict) -> list[str]:
    """Paper targets ("P3") for the text inside one pair of brackets."""
    found = []
    if re.fullmatch(r"\s*\d{1,2}(\s*[,–-]\s*\d{1,2})*\s*", inner):
        nums = [int(n) for n in re.findall(r"\d{1,2}", inner)]
        if re.search(r"\d\s*[–-]\s*\d", inner) and len(nums) == 2:
            nums = list(range(nums[0], nums[1] + 1))
        found = [links.get(str(n)) for n in nums]
    else:
        for key, target in links.items():
            if not key.isdigit() and key in inner:
                found.append(target)
    return [t for t in dict.fromkeys(found) if t and t.startswith("P")]


# Words that need something after them: a citation there is part of the
# sentence ("Papers such as [Li et al., 2024] report ...").
_NEEDS_NAME = re.compile(r"(?:^|[,(]|\b(?:as|like|by|and|or|of|in|from|with|to|than|while|whereas|both|work|papers?|studies|study))\s*$", re.I)


def _short_name(paper) -> str:
    last = [str(a).split()[-1] for a in getattr(paper, "authors", None) or [] if str(a).strip()]
    if not last:
        return getattr(paper, "title", "") or ""
    return f"{last[0]} et al." if len(last) > 2 else " and ".join(last)


def named_sentence(sent: str, links: dict, papers: list) -> str:
    """The sentence without its citations, except where one stands in for the
    paper's name: there the name is kept, so the claim still reads as a sentence."""
    out, at = "", 0
    for m in _BRACKET.finditer(sent):
        out += sent[at:m.start()]
        at = m.end()
        idx = [int(t[1:]) - 1 for t in dict.fromkeys(_targets(m.group(1), links))]
        names = [n for n in (_short_name(papers[i]) for i in idx if 0 <= i < len(papers)) if n]
        rest = sent[at:].strip(" .,;:!?")
        if names and rest and _NEEDS_NAME.search(re.sub(r"^[-*•\d.\s]+", "", out)):
            out += " and ".join(names)
    return _tidy(out + sent[at:])


def _tidy(sent: str) -> str:
    sent = re.sub(r"^[-*•\d.\s]+", "", sent)
    sent = re.sub(r"\s+", " ", re.sub(r"\*\*|__", "", sent))
    return re.sub(r"\s+([.,;:])", r"\1", sent).strip()


def cited_sentences(answer: str, links: dict, papers: list | None = None) -> list[tuple]:
    """(sentence without citations, [paper indexes, 0-based]) for each sentence
    of the answer body that cites at least one retrieved paper. With papers, each
    entry also has the sentence as named_sentence writes it."""
    body = (answer or "").split("\n---\n")[0]  # the trust summary and notes follow a rule
    out = []
    for line in body.split("\n"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        for sent in _SPLIT.split(line):
            targets = [t for m in _BRACKET.finditer(sent) for t in _targets(m.group(1), links)]
            if not targets:
                continue
            clean = _tidy(_BRACKET.sub("", sent))
            if len(clean) >= 12:
                entry = (clean, [int(t[1:]) - 1 for t in dict.fromkeys(targets)])
                out.append(entry if papers is None else (*entry, named_sentence(sent, links, papers)))
    return out[:MAX_SENTENCES]


# ---------------------------------------------------------------------------
# Open-access full text
# ---------------------------------------------------------------------------

def _public_host(host: str) -> bool:
    """False for hosts that resolve to private, loopback or link-local
    addresses, so a crafted PDF link cannot reach the server's own network."""
    try:
        infos = socket.getaddrinfo(host, None)
    except (socket.gaierror, UnicodeError):
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global:
            return False
    return bool(infos)


# PDFs are large next to a 512 MB server, so at most two are held in memory
# at once in the whole process, including ones left over from a finished run.
_PDF_SLOTS = threading.BoundedSemaphore(2)
# Parsing is CPU work. One at a time finishes more papers before the deadline
# than several sharing a slow CPU.
_PARSE_LOCK = threading.Lock()
PDF_TOTAL_TIMEOUT = 25  # seconds for a whole download; PDF_TIMEOUT is per read


class OutOfTime(Exception):
    """The time budget for reading PDFs is used up."""


def _check_time(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() > deadline:
        raise OutOfTime


def _download_pdf(url: str, session=None) -> Optional[bytes]:
    import requests

    http = session or requests
    deadline = time.monotonic() + PDF_TOTAL_TIMEOUT
    for _ in range(4):  # the URL itself plus up to three redirects, each checked
        u = urlparse(url)
        if u.scheme not in ("http", "https") or not u.hostname or not _public_host(u.hostname):
            logger.info(f"Skipping PDF link that is not a public web address: {url[:80]}")
            return None
        try:
            resp = http.get(url, timeout=PDF_TIMEOUT, stream=True, allow_redirects=False,
                            headers={"User-Agent": "RECON research assistant (open-access PDF reader)"})
        except requests.exceptions.RequestException as e:
            logger.warning(f"PDF download failed from {u.hostname}: {type(e).__name__}")
            return None
        if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("Location"):
            url = urljoin(url, resp.headers["Location"])
            resp.close()
            continue
        if resp.status_code != 200:
            logger.warning(f"PDF host {u.hostname} answered {resp.status_code}")
            resp.close()
            return None
        size = str(resp.headers.get("Content-Length") or "0")
        if size.isdigit() and int(size) > MAX_PDF_BYTES:
            resp.close()
            return None
        buf = io.BytesIO()
        try:
            for chunk in resp.iter_content(65536):
                buf.write(chunk)
                if buf.tell() > MAX_PDF_BYTES or time.monotonic() > deadline:
                    return None
        except requests.exceptions.RequestException:
            return None
        finally:
            resp.close()
        body = buf.getvalue()
        if not body.startswith(b"%PDF"):
            logger.warning(f"PDF link on {u.hostname} did not return a PDF")
            return None
        return body
    return None


def _pdf_text(blob: bytes, deadline: float | None = None) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(blob))
    pages = []
    for page in reader.pages[:MAX_PDF_PAGES]:
        _check_time(deadline)
        try:
            pages.append(page.extract_text() or "")
        except Exception as e:  # noqa: BLE001 - one bad page should not lose the rest
            logger.debug(f"PDF page skipped: {e}")
    text = "\n".join(pages)
    # Stop at the reference list, which matches everything and supports nothing.
    m = re.search(r"\n\s*(References|REFERENCES|Bibliography)\s*\n", text)
    return text[: m.start()] if m and m.start() > len(text) * 0.3 else text


def fulltext(pdf_url: str, session=None, deadline: float | None = None) -> Optional[str]:
    """Text of an open-access PDF, cached on disk; None when unavailable or
    not finished by `deadline` (time.monotonic)."""
    if not pdf_url or not enabled("RECON_FULLTEXT"):
        return None
    from src.retriever_utils import _cache_get, _cache_key, _cache_set

    key = _cache_key(f"pdf1_{pdf_url}")
    cached = _cache_get(key)
    if cached is not None:
        return cached[0] or None
    text = ""
    with _PDF_SLOTS:
        if deadline is not None and time.monotonic() > deadline:
            return None
        blob = _download_pdf(pdf_url, session=session)
        if not blob:
            return None  # not cached: the host may answer next time
        try:
            with _PARSE_LOCK:
                text = _pdf_text(blob, deadline)
        except OutOfTime:
            return None  # not cached: only part of it was read
        except ImportError:
            logger.error("pypdf is not installed, so no PDF can be read")
            return None
        except Exception as e:  # noqa: BLE001 - malformed PDFs are common
            logger.warning(f"PDF could not be read: {type(e).__name__}")
    text = re.sub(r"-\n(?=[a-z])", "", text)        # rejoin hyphenated words
    text = re.sub(r"\s+", " ", text).strip()[:400_000]
    _cache_set(key, [text])  # an unreadable PDF is cached as "", so it costs one try
    return text or None


def passages(text: str, words: int = 70, step: int = 45) -> list[str]:
    """Overlapping windows of about `words` words."""
    toks = (text or "").split()
    if len(toks) <= words:
        return [" ".join(toks)] if toks else []
    return [" ".join(toks[i:i + words]) for i in range(0, len(toks) - words // 2, step)]


# ---------------------------------------------------------------------------
# Support check
# ---------------------------------------------------------------------------

class SupportItem(BaseModel):
    claim_index: int = Field(ge=1)
    verdict: str
    reason: str = ""

    @field_validator("verdict")
    @classmethod
    def _norm(cls, v: str) -> str:
        v = v.strip().upper().replace(" ", "_")
        return v if v in (SUPPORTED, PARTIAL, NOT_SUPPORTED) else NOT_SUPPORTED


SUPPORT_SYSTEM = """You check whether a passage from a research paper supports a claim that cites it.

For each numbered item you get a claim and evidence from the cited paper: its abstract and the
excerpts of its text closest to the claim.
Answer with:
  SUPPORTED: the evidence states or directly implies the claim.
  PARTIAL: the evidence supports part of the claim, or a weaker version of it.
  NOT_SUPPORTED: the evidence does not back the claim, or says something different.
Judge only from the evidence. Be strict about numbers, comparisons and scope.

Output ONLY a JSON array: [{"claim_index": 1, "verdict": "SUPPORTED", "reason": "one short sentence"}]
""" + DATA_RULE


_WORD = re.compile(r"[a-z0-9]{3,}")
_STOP = set("the and for that with this from are was were has have had not but its their which these those "
            "than then into such can may also more most other only been being each over under between both "
            "our they them using used use show shows shown paper work".split())
SHORTLIST = 12  # passages per sentence that go on to the embedding model


def _shortlist(sentence: str, cands: list[str], k: int = SHORTLIST) -> list[str]:
    """The k passages sharing the most content words with the sentence. Keeps the
    embedding work small: a full paper has a few hundred passages."""
    if len(cands) <= k:
        return cands
    want = {w for w in _WORD.findall(sentence.lower()) if w not in _STOP}
    scored = sorted(range(len(cands)), key=lambda i: -len(want & set(_WORD.findall(cands[i].lower()))))
    return [cands[i] for i in sorted(scored[:k])]


EVIDENCE_PASSAGES = 2  # excerpts per claim sent to the judge, besides the abstract


def _best_passages(items: list[tuple[str, list[str]]], k: int = 1) -> list[tuple[str, float, list[str]]]:
    """For each (sentence, candidate passages): the closest passage, its
    cosine, and the next k-1 closest passages."""
    from src.embeddings import get_embedder

    short = [(s, _shortlist(s, ps)) for s, ps in items]
    unique = list(dict.fromkeys(p for _, ps in short for p in ps))
    if not unique:
        return [("", 0.0, []) for _ in items]
    emb = get_embedder()
    sv = emb.encode([s for s, _ in short])
    pv = dict(zip(unique, emb.encode(unique)))
    out = []
    for i, (_, ps) in enumerate(short):
        if not ps:
            out.append(("", 0.0, []))
            continue
        sims = [float(pv[p] @ sv[i]) for p in ps]
        order = sorted(range(len(ps)), key=sims.__getitem__, reverse=True)
        out.append((ps[order[0]], sims[order[0]], [ps[j] for j in order[1:k]]))
    return out


def judge_support(pairs: list[tuple[str, str]], invoke=None) -> list[Optional[dict]]:
    """LLM verdict for each (claim, passage); None for each when no LLM reply."""
    if not pairs:
        return []
    from src.llm_parsing import invoke_parsed, parse_array

    if invoke is None:
        from src import llm_config
        if not llm_config.llm_configured():
            return [None] * len(pairs)
        model = llm_config.get_chat_model(temperature=0.0)

        def invoke(msgs):
            return model.invoke(msgs).content.strip()

    from langchain_core.messages import HumanMessage, SystemMessage

    body = "\n\n".join(f"Item {i}\nClaim: {data(c, 400)}\nEvidence: {data(p, 2400)}"
                       for i, (c, p) in enumerate(pairs, 1))
    try:
        items = invoke_parsed(invoke, [SystemMessage(content=SUPPORT_SYSTEM), HumanMessage(content=body)],
                              lambda raw: parse_array(raw, SupportItem), "SupportItem")
    except Exception as e:  # noqa: BLE001 - the check is optional
        logger.warning(f"Support check LLM call failed: {e}")
        return [None] * len(pairs)
    by_index = {it.claim_index: {"verdict": it.verdict, "reason": it.reason[:300]} for it in items or []}
    return [by_index.get(i) for i in range(1, len(pairs) + 1)]


def _fulltext_budget() -> float:
    try:
        return float(os.environ.get("RECON_FULLTEXT_BUDGET_S", "45"))
    except ValueError:
        return 45.0


def _texts_within_budget(wanted: list[int], read) -> dict[int, Optional[str]]:
    """Full texts read within RECON_FULLTEXT_BUDGET_S seconds (default 45).
    A small free server parses PDFs slowly; papers that are not ready in time
    are checked against their abstract instead of holding up the checks."""
    from concurrent.futures import wait

    budget = _fulltext_budget()
    pool = ThreadPoolExecutor(max_workers=4)
    jobs = {pool.submit(read, i): i for i in wanted}
    done, late = wait(jobs, timeout=budget)
    pool.shutdown(wait=False, cancel_futures=True)
    if late:
        logger.warning(f"Full text: {len(late)} of {len(jobs)} papers not ready after {budget:.0f} s")
    out = {}
    for job in done:
        try:
            out[jobs[job]] = job.result()
        except Exception as e:  # noqa: BLE001 - one bad paper must not stop the check
            logger.warning(f"Full text failed: {type(e).__name__}")
    return out


def support_check(answer: str, links: dict, papers: list, invoke=None, text_for=None) -> list[dict]:
    """One entry per (cited sentence, cited paper): the closest passage and,
    when the LLM answered, whether it supports the sentence."""
    shown = list(papers or [])[:8]
    sents = cited_sentences(answer, links, shown)
    wanted = sorted({i for _, idx, _ in sents for i in idx if 0 <= i < len(shown)})
    deadline = time.monotonic() + _fulltext_budget()
    text_for = text_for or (lambda p: fulltext(getattr(p, "pdf_url", ""), deadline=deadline))
    texts = _texts_within_budget(wanted, lambda i: text_for(shown[i]))

    rows, items = [], []
    for match, idx, sent in sents:
        for i in idx:
            if not 0 <= i < len(shown):
                continue
            p, full = shown[i], texts.get(i)
            source = "full text" if full else "abstract"
            cands = passages(full) if full else passages(p.abstract or "", words=90, step=60)
            rows.append({"sentence": sent, "match": match, "paper": i, "source": source})
            items.append((sent, cands))
    if not rows:
        return []
    best = _best_passages(items, k=EVIDENCE_PASSAGES)

    def evidence(r, passage, extra):
        # One excerpt alone often missed the result the claim cites (for
        # example the definition of a method instead of its benchmark), so
        # the judge also sees the abstract and the next closest excerpt.
        paper = shown[r["paper"]]
        abstract = (paper.abstract or "").strip()
        parts = [f"Title: {paper.title}"] if paper.title else []
        if r["source"] == "abstract":
            return "\n".join(parts + [f"Abstract: {abstract or passage}"])
        parts += ([f"Abstract: {abstract[:1200]}"] if abstract else []) + [f"Excerpt: {passage}"]
        parts += [f"Excerpt: {e}" for e in extra]
        return "\n".join(parts)

    verdicts = judge_support([(r["sentence"], evidence(r, b[0], b[2])) for r, b in zip(rows, best) if b[0]],
                             invoke=invoke)
    it = iter(verdicts)
    for r, (passage, sim, _) in zip(rows, best):
        r["passage"] = passage[:900]
        r["similarity"] = round(sim, 3)
        v = next(it) if passage else None
        r["verdict"] = v["verdict"] if v else ("NO_TEXT" if not passage else "UNCHECKED")
        r["reason"] = v["reason"] if v else ""
    return rows


# ---------------------------------------------------------------------------
# Citation stance
# ---------------------------------------------------------------------------

_CONTRAST = re.compile(
    r"\b(contradict\w*|refut\w*|disput\w*|challeng\w* (?:the|their|this|these)|inconsistent with|"
    r"contrary to|in contrast to (?:the|their|this|these|its) (?:finding|result|claim|conclusion)\w*|"
    r"(?:fail|failed|fails|unable) to (?:replicate|reproduce|confirm|generali[sz]e|hold)|"
    r"(?:could|can|did) not (?:replicate|reproduce|confirm)|not reproducible|does not hold|do not hold|"
    r"overestimat\w*|overstat\w*|flaw\w*|questionabl\w*|call\w* into question|"
    r"not (?:as )?(?:effective|robust|necessary|needed) as (?:claimed|reported|suggested))", re.I)
_SUPPORT = re.compile(
    r"\b(consistent with|in line with|in (?:good |close )?agreement with (?:the|their|this|these|prior|previous|earlier)|"
    r"(?:we|results?|findings?|this|which) agrees? with|confirm\w*|corroborat\w*|"
    r"(?:we|they|also) (?:replicate|reproduce)d?|support\w* (?:the|their|this|these) "
    r"(?:finding|result|claim|hypothesis|conclusion|observation)\w*|"
    r"similar (?:to|with) (?:the )?(?:finding|result|observation)\w*|as (?:shown|reported|observed|found) (?:by|in))", re.I)


def cue_stance(text: str) -> str:
    if _CONTRAST.search(text or ""):
        return "contrasting"
    if _SUPPORT.search(text or ""):
        return "supporting"
    return "mentioning"


def _s2_ref(p) -> Optional[str]:
    doi = (getattr(p, "doi", "") or "").strip()
    m = re.match(r"(?i)10\.48550/arxiv\.(.+)$", doi)
    if m:
        return f"ARXIV:{m.group(1)}"
    if doi:
        return f"DOI:{doi}"
    pid = getattr(p, "paper_id", "") or ""
    return pid if re.fullmatch(r"[0-9a-f]{40}", pid) else None


def citing_contexts(p, get=None) -> list[dict]:
    """Sentences in which later papers cite `p`, newest first, cached."""
    ref = _s2_ref(p)
    if not ref:
        return []
    from src import retriever_utils as ru

    key = ru._cache_key(f"ctx1_{ref}")
    cached = ru._cache_get(key)
    if cached is not None:
        return cached
    get = get or (lambda url, params: ru._get_with_retry(url, headers=_s2_headers(), params=params, max_retries=1))
    raw = get(f"https://api.semanticscholar.org/graph/v1/paper/{ref}/citations",
              {"fields": "contexts,intents,year,title", "limit": MAX_CONTEXTS})
    if raw is None:
        return []  # not cached: try again next run
    out = []
    for row in (raw or {}).get("data") or []:
        cp = row.get("citingPaper") or {}
        for ctx in (row.get("contexts") or [])[:2]:
            if isinstance(ctx, str) and 20 <= len(ctx) <= 1200:
                out.append({"text": ctx, "year": cp.get("year"), "title": cp.get("title") or "",
                            "paper_id": cp.get("paperId") or ""})
    out.sort(key=lambda c: -(c["year"] or 0))
    ru._cache_set(key, out)
    return out


def _s2_headers() -> dict:
    key = os.getenv("S2_API_KEY")
    return {"x-api-key": key} if key else {}


class StanceItem(BaseModel):
    item: int = Field(ge=1)
    stance: str

    @field_validator("stance")
    @classmethod
    def _norm(cls, v: str) -> str:
        v = v.strip().lower()
        return v if v in ("supporting", "contrasting", "mentioning") else "mentioning"


STANCE_SYSTEM = """You classify how a citing sentence treats the paper it cites.

Each item gives the cited paper's title and one sentence from a later paper that cites it.
  supporting: the sentence confirms, replicates or agrees with the cited paper's findings.
  contrasting: the sentence disputes, fails to replicate, or reports results that contradict the cited paper's findings.
  mentioning: anything else, including using its method or data, or listing it as related work.
Improving on a method is not contrasting unless the sentence says the cited paper's finding is wrong.

Output ONLY a JSON array: [{"item": 1, "stance": "mentioning"}]
""" + DATA_RULE


def classify_stances(cands: list[tuple[str, str]], invoke=None) -> Optional[list[str]]:
    """LLM stance for each (cited title, citing sentence); None without an LLM."""
    if not cands:
        return []
    from src.llm_parsing import invoke_parsed, parse_array

    if invoke is None:
        from src import llm_config
        if not llm_config.llm_configured():
            return None
        model = llm_config.get_chat_model(temperature=0.0)

        def invoke(msgs):
            return model.invoke(msgs).content.strip()

    from langchain_core.messages import HumanMessage, SystemMessage

    body = "\n\n".join(f"Item {i}\nCited paper: {data(t, 200)}\nCiting sentence: {data(s, 600)}"
                       for i, (t, s) in enumerate(cands, 1))
    try:
        items = invoke_parsed(invoke, [SystemMessage(content=STANCE_SYSTEM), HumanMessage(content=body)],
                              lambda raw: parse_array(raw, StanceItem), "StanceItem")
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Stance LLM call failed: {e}")
        return None
    if not items:
        return None
    got = {it.item: it.stance for it in items}
    return [got.get(i, "mentioning") for i in range(1, len(cands) + 1)]


def citation_stance(papers: list, indexes: list[int], invoke=None, contexts_for=None) -> dict:
    """{paper index: {supporting, contrasting, mentioning, total, method, examples}}."""
    contexts_for = contexts_for or citing_contexts
    picked = [i for i in indexes if 0 <= i < len(papers)][:MAX_STANCE_PAPERS]
    with ThreadPoolExecutor(max_workers=2) as pool:  # S2 allows about one request a second without a key
        ctxs = dict(zip(picked, pool.map(lambda i: contexts_for(papers[i]), picked)))

    rows = []  # (paper index, context, cue stance)
    for i in picked:
        for c in ctxs.get(i) or []:
            rows.append((i, c, cue_stance(c["text"])))
    # The LLM confirms the sentences the phrase list flagged, newest first.
    flagged = [k for k, r in enumerate(rows) if r[2] != "mentioning"][:STANCE_LLM_ITEMS]
    llm = classify_stances([(papers[rows[k][0]].title, rows[k][1]["text"]) for k in flagged], invoke=invoke)
    final = [r[2] for r in rows]
    if llm is not None:
        for k, s in zip(flagged, llm):
            final[k] = s
    method = "language model" if llm is not None and flagged else "keyword"

    out: dict = {}
    for i in picked:
        if not ctxs.get(i):
            continue
        out[i] = {"supporting": 0, "contrasting": 0, "mentioning": 0, "total": 0, "method": method, "examples": []}
    for (i, c, _), s in zip(rows, final):
        d = out[i]
        d[s] += 1
        d["total"] += 1
        if s != "mentioning" and len(d["examples"]) < 4:
            d["examples"].append({"stance": s, "text": c["text"][:500], "year": c["year"], "title": c["title"][:200]})
    return out


# ---------------------------------------------------------------------------
# Graph node
# ---------------------------------------------------------------------------

def verifier_node(state: dict) -> dict:
    """Reads the answer, its citation links and the papers; writes
    support_check and citation_stance. Never fails the run."""
    if not enabled():
        return {"support_check": [], "citation_stance": {}}
    answer = state.get("synthesized_position") or ""
    links = (state.get("citation_check") or {}).get("links") or {}
    papers = list(state.get("retrieved_papers") or [])[:8]
    cited = sorted({int(t[1:]) - 1 for t in links.values() if t.startswith("P") and t[1:].isdigit()})

    def _guard(label, fn, empty):
        try:
            return fn()
        except Exception:  # noqa: BLE001
            logger.exception(f"{label} failed")
            return empty

    # The two checks use different sources (PDFs, Semantic Scholar), so they run at once.
    with ThreadPoolExecutor(max_workers=2) as pool:
        support_job = pool.submit(_guard, "Support check", lambda: support_check(answer, links, papers), [])
        stance_job = pool.submit(_guard, "Citation stance", lambda: citation_stance(papers, cited), {})
        support, stance = support_job.result(), stance_job.result()
    return {"support_check": support, "citation_stance": {str(k): v for k, v in stance.items()}}


def summary(support: list[dict]) -> dict:
    judged = [r for r in support if r.get("verdict") in (SUPPORTED, PARTIAL, NOT_SUPPORTED)]
    return {"checked": len(judged), "supported": sum(r["verdict"] == SUPPORTED for r in judged),
            "partial": sum(r["verdict"] == PARTIAL for r in judged),
            "not_supported": sum(r["verdict"] == NOT_SUPPORTED for r in judged),
            "full_text": sum(r.get("source") == "full text" for r in support)}
