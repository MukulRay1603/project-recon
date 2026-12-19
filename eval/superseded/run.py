"""Check RECON's reliability labels against known replacements.

For each pair in pairs.json (an older paper and the later work that replaced
its result for the question), fetch both papers from OpenAlex, score them
with src.reliability.score_papers for that question, and report:

  For pairs where the later paper replaced the older one (kind "replaced"):
    pairwise      share where the replacement scores higher than the older paper
    flagged       share of older papers labelled DECLINING, SUPERSEDED or RETRACTED
    foundational  share of older papers labelled FOUNDATIONAL (defensible for some questions)
    false_flag    share of replacement papers labelled DECLINING or SUPERSEDED
  For control pairs, where a later paper did not displace the original (kind "control"):
    pairwise      share where the original scores at least as high as the later paper
    kept          share of originals NOT labelled DECLINING, SUPERSEDED or RETRACTED

Usage:
  python eval/superseded/run.py            # LLM coherence if configured, else without
  python eval/superseded/run.py --no-llm   # citation centrality and recency only
Results are written to eval/superseded/results/<name>.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import requests  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

load_dotenv(os.path.join(ROOT, ".env"))

from src import llm_config  # noqa: E402
from src.openalex_utils import _parse_work  # noqa: E402
from src.reliability import score_papers  # noqa: E402
from src.state import Paper  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FLAGGED = {"DECLINING", "SUPERSEDED", "RETRACTED"}
SELECT = ("id,title,publication_year,doi,cited_by_count,abstract_inverted_index,authorships,"
          "primary_location,best_oa_location,is_retracted")


def fetch(work_id: str) -> Paper:
    for attempt in range(3):
        params = {"select": SELECT}
        if os.environ.get("OPENALEX_API_KEY"):
            params["api_key"] = os.environ["OPENALEX_API_KEY"]
        r = requests.get(f"https://api.openalex.org/works/{work_id}", params=params, timeout=30)
        if r.status_code == 200:
            d = _parse_work(r.json())
            fields = Paper.__dataclass_fields__
            return Paper(**{k: v for k, v in d.items() if k in fields})
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"OpenAlex returned {r.status_code} for {work_id}")


def run(pairs: list[dict], use_llm: bool) -> dict:
    rows = []
    for pair in pairs:
        old, new = fetch(pair["old"]), fetch(pair["new"])
        old.paper_id, new.paper_id = "old", "new"
        s = score_papers([old, new], pair["question"], use_llm=use_llm)
        control = pair.get("kind") == "control"
        rows.append({
            "id": pair["id"], "kind": "control" if control else "replaced",
            "old": {"title": old.title, "year": old.year, "score": s["old"].score, "label": s["old"].dominant_signal},
            "new": {"title": new.title, "year": new.year, "score": s["new"].score, "label": s["new"].dominant_signal},
            "ranked_right": s["old"].score >= s["new"].score if control else s["new"].score > s["old"].score,
        })
        time.sleep(0.5)
    rep = [r for r in rows if r["kind"] == "replaced"]
    ctl = [r for r in rows if r["kind"] == "control"]

    def share(items, test):
        return round(sum(1 for r in items if test(r)) / len(items), 3) if items else None

    metrics = {
        "replaced": {"pairs": len(rep), "pairwise": share(rep, lambda r: r["ranked_right"]),
                     "flagged": share(rep, lambda r: r["old"]["label"] in FLAGGED),
                     "foundational": share(rep, lambda r: r["old"]["label"] == "FOUNDATIONAL"),
                     "false_flag": share(rep, lambda r: r["new"]["label"] in FLAGGED)},
        "control": {"pairs": len(ctl), "pairwise": share(ctl, lambda r: r["ranked_right"]),
                    "kept": share(ctl, lambda r: r["old"]["label"] not in FLAGGED)},
    }
    return {"metrics": metrics, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true", help="skip the LLM coherence rating")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    use_llm = not args.no_llm and llm_config.llm_configured()
    pairs = json.load(open(os.path.join(HERE, "pairs.json"), encoding="utf-8"))["pairs"]
    out = run(pairs, use_llm)
    out.update({"date": dt.date.today().isoformat(), "llm_coherence": use_llm,
                "model": llm_config.model_name() if use_llm else None})
    for r in out["rows"]:
        mark = "ok " if r["ranked_right"] else "BAD"
        print(f"{mark} {r['kind'][:4]} {r['id']:<24} old {r['old']['year']} {r['old']['label']:<12} {r['old']['score']:.2f}"
              f"   new {r['new']['year']} {r['new']['label']:<12} {r['new']['score']:.2f}")
    print(json.dumps(out["metrics"]))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    name = args.name or f"{out['date']}_{'llm' if use_llm else 'no-llm'}"
    with open(os.path.join(HERE, "results", f"{name}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
