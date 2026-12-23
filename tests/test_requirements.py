"""Every package the app imports must be installed on the server."""
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Import name -> package name, where they differ.
PACKAGES = {"dotenv": "python-dotenv", "tavily": "tavily-python"}
# Imported only when the matching setting asks for them (README).
OPTIONAL = {"langchain_ollama", "langchain_openai", "sentence_transformers"}


def test_every_import_is_in_requirements():
    listed = {re.split(r"[<>=\[ ]", line)[0].lower().replace("_", "-")
              for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
              if line.strip() and not line.startswith("#")}
    used = set()
    for f in [ROOT / "api.py", *(ROOT / "src").rglob("*.py")]:
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                used |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                used.add(node.module.split(".")[0])
    used -= set(sys.stdlib_module_names) | {"src"} | OPTIONAL
    missing = {m for m in used if PACKAGES.get(m, m).lower().replace("_", "-") not in listed}
    assert not missing
