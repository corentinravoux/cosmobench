"""The skill plugin under test, described by its own checkout (cosmoskill or thcosmoskill).

Both suites have the same shape: `plugin/.claude-plugin/plugin.json` names the plugin, one skill
(the hub) holds `scripts/fetch_paper.py`, the domain skills are `<prefix>*`, the bibliographies are
`references/sources.tsv` or, since cosmoskill 1.3.2, `sources.txt`, and a personal layer lives in
`~/.<name>` or in the directory that `<NAME>_HOME` gives.
"""
from __future__ import annotations

import csv
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

SUITES = ("cosmoskill", "thcosmoskill")   # both personal layers are hidden and both names blinded, whichever is tested
LAYER_VARS = tuple(f"{s.upper()}_HOME" for s in SUITES)
TEXT_SUFFIXES = (".md", ".tsv", ".txt", ".json", ".yaml", ".yml", ".py", ".csv")


@dataclass(frozen=True)
class Plugin:
    repo: Path
    name: str
    hub: str

    @property
    def skills(self) -> Path:
        return self.repo / "plugin" / "skills"

    @property
    def prefix(self) -> str:
        """`cosmo-` for cosmoskill, `thcosmo-` for thcosmoskill."""
        return self.name.removesuffix("skill") + "-"

    @property
    def fetch_paper(self) -> Path:
        return self.skills / self.hub / "scripts" / "fetch_paper.py"

    def sources(self) -> Iterator[tuple[str, dict[str, str]]]:
        """(skill, row) of every bibliography, rows by column name (the two suites differ in columns)."""
        for table in sorted(p for ext in ("tsv", "txt") for p in self.skills.glob(f"*/references/sources.{ext}")):
            with table.open(encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
                    yield table.parent.parent.name, row

    def texts(self) -> Iterator[tuple[Path, str]]:
        """(file, text) of every text file of the plugin. The paper index (`references/coverage/`) also lists
        papers that no skill cites: only its lines with places are kept."""
        for f in sorted((self.repo / "plugin").rglob("*")):
            if not (f.is_file() and f.suffix in TEXT_SUFFIXES):
                continue
            text = f.read_text(encoding="utf-8", errors="replace")
            if f.parent.name == "coverage":
                text = "\n".join(line for line in text.splitlines() if line.rsplit("\t", 1)[-1].strip())
            yield f, text


def load(repo: Path) -> Plugin:
    repo = Path(repo)
    manifest = repo / "plugin" / ".claude-plugin" / "plugin.json"
    if not manifest.is_file():
        raise SystemExit(f"{repo} is not a skill-plugin checkout: no {manifest.relative_to(repo)}")
    hubs = sorted((repo / "plugin" / "skills").glob("*/scripts/fetch_paper.py"))
    if len(hubs) != 1:
        raise SystemExit(f"{repo}: expected one skill with scripts/fetch_paper.py, found {len(hubs)}")
    return Plugin(repo, json.loads(manifest.read_text(encoding="utf-8"))["name"], hubs[0].parent.parent.name)


def pinned(pin: dict) -> tuple[str, str | None]:
    """(plugin, commit) of a pin file; pins written before 5.1 name cosmoskill only."""
    return pin.get("plugin", "cosmoskill"), pin.get("plugin_commit") or pin.get("cosmoskill_commit")


LAYER_RE = re.compile(rf"\.(?:{'|'.join(SUITES)})\b")
