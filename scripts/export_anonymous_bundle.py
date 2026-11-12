"""
export_anonymous_bundle.py
Creates an anonymized ZIP archive (`foa-vapf-anonymous-supplement.zip`) suitable for
double-blind peer review portals, stripping author names, emails, ORCIDs, and institutional
affiliations from metadata files while keeping 100% of `src/`, `data/`, `scripts/`, and `figures/`.

Usage:
    python scripts/export_anonymous_bundle.py
"""

import os
import re
import zipfile

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_ZIP = os.path.join(REPO_ROOT, "foa-vapf-anonymous-supplement.zip")

ANON_CITATION = """cff-version: 1.2.0
title: "FOA-VAPF: Companion Simulation Code and Experimental Dataset for Ackermann Autonomous Ground Vehicles"
message: "Anonymized code and experimental dataset supplement for double-blind peer review."
type: software
version: "0.1.0-anonymous"
license: MIT
authors:
  - name: "Anonymous Authors (Under Double-Blind Review)"
"""

SKIP_DIRS = {"__pycache__", ".git", ".venv", "venv", ".pytest_cache"}
SKIP_FILES = {"foa-vapf-anonymous-supplement.zip", ".DS_Store", "Thumbs.db"}


def scrub_text(text: str) -> str:
    patterns = [
        (r"Aries Jehan Tamamy.*", "Anonymous Authors"),
        (r"Adha Imam Cahyadi.*", ""),
        (r"Igi Ardiyanto.*", ""),
        (r"Universitas Gadjah Mada.*", "Anonymous Institution"),
        (r"Universitas Dian Nuswantoro.*", "Anonymous Institution"),
        (r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", "anonymous@example.org"),
        (r"https://orcid\.org/\S+", "https://orcid.org/0000-0000-0000-0000"),
        (r"https://github\.com/Jehantamamy/foa-vapf-agv(?:\.git)?", "https://anonymous-repo.example.org/foa-vapf-agv"),
        (r"Jehantamamy", "anonymous-author"),
    ]
    out = text
    for pat, rep in patterns:
        out = re.sub(pat, rep, out)
    return out


def main():
    count = 0
    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for dirpath, dirnames, filenames in os.walk(REPO_ROOT):
            dirnames[:] = [d for d in sorted(dirnames) if d not in SKIP_DIRS]
            rel_dir = os.path.relpath(dirpath, REPO_ROOT)
            for fname in sorted(filenames):
                if fname in SKIP_FILES or fname.endswith((".pyc", ".pkl")):
                    continue
                full_p = os.path.join(dirpath, fname)
                arc_p = fname if rel_dir == "." else os.path.join(rel_dir, fname).replace("\\", "/")

                if fname == "CITATION.cff":
                    zf.writestr(arc_p, ANON_CITATION)
                elif fname in ("LICENSE", "pyproject.toml", "README.md", "REPRODUCIBILITY.md"):
                    raw = open(full_p, "r", encoding="utf-8").read()
                    zf.writestr(arc_p, scrub_text(raw))
                else:
                    zf.write(full_p, arcname=arc_p)
                count += 1

    print(f"[OK] Created double-blind anonymous archive: {OUT_ZIP} ({count} files)")


if __name__ == "__main__":
    main()

