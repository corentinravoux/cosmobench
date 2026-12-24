"""A stand-in for a plugin checkout, shared by the tests."""
from __future__ import annotations

import json
from pathlib import Path


def stub_checkout(root: Path, name: str = "cosmoskill", hub: str = "observational-cosmology") -> Path:
    """A minimal plugin checkout: the manifest and the hub's fetch_paper.py."""
    (root / "plugin" / ".claude-plugin").mkdir(parents=True)
    (root / "plugin" / ".claude-plugin" / "plugin.json").write_text(json.dumps({"name": name}))
    scripts = root / "plugin" / "skills" / hub / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "fetch_paper.py").write_text("")
    return root
