"""Fetch and normalise the benchmark datasets.

    python -m cosmobench.data fetch      download CosmoPaperQA, write data/cosmopaperqa.jsonl

The claim-check item set is built by cosmobench.build into data/claimcheck/.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

from .common import CLAIMCHECK, DATA, read_jsonl, write_jsonl

SOURCES = {
    "cosmopaperqa": ("ASTROANTS/CosmoPaperQA", "CosmoPaperQA.parquet"),
}
COVERED = ("1807.06209", "2503.14454")  # Planck 2018 parameters, ACT DR6: heavily cited in the skills


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def arxiv_id(text: str | None) -> str:
    m = re.search(r"(\d{4}\.\d{4,5})", text or "")
    return m.group(1) if m else ""


def normalise_cosmopaperqa(table) -> list[dict]:
    items = []
    for i, r in enumerate(table.to_pylist()):
        src = arxiv_id(r.get("source file"))
        items.append({
            "id": f"cpqa-{i:03d}",
            "bench": "cosmopaperqa",
            "prompt_fields": {"question": r["question"]},
            "reference": {
                "ideal": r.get("ideal") or "",
                "key_passage": r.get("key passage") or "",
                "source": r.get("source file") or "",
                "location": r.get("Location") or "",
                "doi": r.get("doi") or "",
            },
            "domain": src,
            "source_arxiv": src,
            "stratum": "covered" if src in COVERED else "thin",
        })
    return items


def load_items(bench: str, data_dir: Path = DATA, subset: bool = True, built: bool = False) -> list[dict]:
    """The claim check is data/claimcheck/claimcheck.jsonl (after the audit; claimcheck_built.jsonl
    before it). CosmoPaperQA is cut to data/cpqa_subset.json (8 items per paper) when it exists."""
    if bench == "claimcheck":
        folder = CLAIMCHECK if Path(data_dir) == DATA else Path(data_dir) / "claimcheck"
        return read_jsonl(folder / ("claimcheck_built.jsonl" if built else "claimcheck.jsonl"))
    items = read_jsonl(Path(data_dir) / f"{bench}.jsonl")
    if bench == "cosmopaperqa" and subset:
        sub = Path(data_dir) / "cpqa_subset.json"
        if sub.exists():
            keep = set(json.loads(sub.read_text())["ids"])
            items = [it for it in items if it["id"] in keep]
    return items


def _download(repo: str, file: str, dest: Path) -> None:
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{file}"
    req = urllib.request.Request(url, headers={"User-Agent": "cosmoskill-bench"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        dest.write_bytes(resp.read())


def fetch(data_dir: Path = DATA) -> None:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    sums = []
    for bench, (repo, file) in SOURCES.items():
        dest = data_dir / f"{bench}.parquet"
        if not dest.exists():
            _download(repo, file, dest)
        sums.append(f"{hashlib.sha256(dest.read_bytes()).hexdigest()}  {dest.name}")
        table = pq.read_table(dest)
        items = normalise_cosmopaperqa(table)
        write_jsonl(data_dir / f"{bench}.jsonl", items)
        print(f"{bench}: {len(items)} items")
    (data_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["fetch"]:
        fetch()
    else:
        sys.exit(__doc__)
