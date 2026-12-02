"""Edit the R package's served documentation in one file: docs/r_docstrings.md.

Everything a user of the R package reads: its README (shown on GitHub and
R-universe), the Title and Description of its DESCRIPTION (the package page
and ?communityhierarchy), and every help page (?ch_fit, ...), whose .Rd files
roxygen2 generates from the #' comment blocks in R-package/R/.  This script
copies them into a single markdown file, one section per help topic, and back,
as tools/docstrings.py does for the Python docstrings:

    python tools/r_docstrings.py pull    # sources -> docs/r_docstrings.md (refuses to
                                         # overwrite unpushed edits; --force to discard)
    python tools/r_docstrings.py push    # docs/r_docstrings.md -> sources
    python tools/r_docstrings.py check   # exit 1 if the two differ

Edit the text between a block's markers in docs/r_docstrings.md, then push.  A
roxygen block appears without its #' prefixes (@param, @return, @examples, ...
tags as in the sources).  After a push, regenerate the help pages:

    python tools/sync_r_core.py && cd R-package && Rscript -e 'roxygen2::roxygenise()'

Blocks of tags only (the print and summary methods' @export), which make no
help page, are left out.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RPKG = ROOT / "R-package"
OUT = ROOT / "docs" / "r_docstrings.md"

# The R files whose roxygen blocks are help pages, in the order of the Python API
# page (docs/api.md).
R_FILES = ["communityhierarchy-package.R", "config.R", "fit.R", "result.R", "plots.R"]
DESCRIPTION_FIELDS = ["Title", "Description"]

MARK = re.compile(r"<!-- doc (\S+) -->\n(.*?)\n<!-- end -->", re.S)
DEF = re.compile(r"^([A-Za-z_.][A-Za-z0-9_.]*)\s*<-\s*function\b")


class Entry:
    """One editable piece of text: its help topic, key, file, and how to read and
    write it in that file's text."""

    def __init__(self, topic, key, path, get, put):
        self.topic, self.key, self.path, self._get, self._put = topic, key, path, get, put

    def text(self) -> str:
        return _strip(self._get(self.path.read_text(encoding="utf-8")))

    def write(self, source: str, new: str) -> str:
        return self._put(source, new)


# --- README ----------------------------------------------------------------------

def _readme():
    path = RPKG / "README.md"
    return [Entry("README.md", "README", path, lambda s: s,
                  lambda s, new: new.rstrip("\n") + "\n")]


# --- DESCRIPTION fields (Debian control format: continuation lines indented) -----

def _field_span(lines, field):
    i = next(k for k, ln in enumerate(lines) if ln.startswith(field + ":"))
    j = i + 1
    while j < len(lines) and lines[j][:1] in (" ", "\t") and lines[j].strip():
        j += 1
    return i, j


def _get_field(field):
    def get(source):
        lines = source.split("\n")
        i, j = _field_span(lines, field)
        return "\n".join([lines[i][len(field) + 1:].strip()] + [ln.strip() for ln in lines[i + 1:j]])
    return get


def _put_field(field):
    def put(source, new):
        lines = source.split("\n")
        i, j = _field_span(lines, field)
        body = [ln.strip() for ln in new.strip().split("\n") if ln.strip()]
        lines[i:j] = [f"{field}: {body[0]}"] + ["    " + ln for ln in body[1:]]
        return "\n".join(lines)
    return put


def _description():
    path = RPKG / "DESCRIPTION"
    return [Entry("communityhierarchy", f"DESCRIPTION:{f}", path, _get_field(f), _put_field(f))
            for f in DESCRIPTION_FIELDS]


# --- roxygen blocks --------------------------------------------------------------

def _block_spans(lines):
    """(topic, first line, end line) of each block that makes a help page."""
    out, i = [], 0
    while i < len(lines):
        if not lines[i].startswith("#'"):
            i += 1
            continue
        j = i
        while j < len(lines) and lines[j].startswith("#'"):
            j += 1
        target = lines[j].strip() if j < len(lines) else ""
        m = DEF.match(target)
        if target == '"_PACKAGE"':
            out.append(("communityhierarchy", i, j))
        elif m and any(ln[2:].strip() and not ln[2:].strip().startswith("@") for ln in lines[i:j]):
            out.append((m.group(1), i, j))
        i = j
    return out


def _get_block(topic):
    def get(source):
        lines = source.split("\n")
        _, a, b = next(s for s in _block_spans(lines) if s[0] == topic)
        return "\n".join(ln[3:] if ln.startswith("#' ") else ln[2:] for ln in lines[a:b])
    return get


def _put_block(topic):
    def put(source, new):
        lines = source.split("\n")
        _, a, b = next(s for s in _block_spans(lines) if s[0] == topic)
        lines[a:b] = [("#' " + ln) if ln else "#'" for ln in new.strip("\n").split("\n")]
        return "\n".join(lines)
    return put


def _roxygen():
    out = []
    for f in R_FILES:
        path = RPKG / "R" / f
        for topic, _, _ in _block_spans(path.read_text(encoding="utf-8").split("\n")):
            out.append(Entry(topic, f"roxygen:{topic}", path, _get_block(topic), _put_block(topic)))
    return out


def _entries() -> list[Entry]:
    return _readme() + _description() + _roxygen()


# --- the markdown file -----------------------------------------------------------

def _strip(text: str) -> str:
    return "\n".join(ln.rstrip() for ln in text.strip("\n").split("\n"))


def render() -> str:
    lines = [
        "# R documentation",
        "",
        "Everything the R package serves, by help topic: the README, the package page",
        "(`?communityhierarchy`, from the DESCRIPTION and the package's roxygen block)",
        "and each function's help page, in the order of the API page.  Edit the text",
        "between a block's markers, then run `python tools/r_docstrings.py push` to write",
        "it back into `R-package/` (`pull` regenerates this file from the sources), and",
        "regenerate the help pages with",
        "`python tools/sync_r_core.py && cd R-package && Rscript -e 'roxygen2::roxygenise()'`.",
        "",
    ]
    topic = None
    for e in _entries():
        if e.topic != topic:
            topic = e.topic
            lines += [f"## `{topic}`" if topic == "README.md" else f"## `?{topic}`", ""]
        rel = e.path.relative_to(ROOT).as_posix()
        lines += [f"### {e.key}", "", f"<!-- doc {e.key} -->", e.text(), "<!-- end -->",
                  f"<sub>{rel}</sub>", ""]
    return "\n".join(lines).rstrip() + "\n"


def _canonical(md: str) -> str:
    """The markdown with each block's text as push reads it (blank lines at its
    ends do not count)."""
    return _strip(MARK.sub(lambda m: f"<!-- doc {m.group(1)} -->\n{_strip(m.group(2))}\n<!-- end -->", md))


def _edited() -> dict[str, str]:
    return {k: _strip(v) for k, v in MARK.findall(OUT.read_text(encoding="utf-8"))}


def push() -> int:
    edited = _edited()
    entries = _entries()
    files: set[Path] = set()
    for e in entries:
        if e.key not in edited:
            print(f"not in {OUT.name}: {e.key} (left unchanged)")
        elif edited[e.key] != e.text():
            source = e.path.read_text(encoding="utf-8")
            e.path.write_text(e.write(source, edited[e.key]), encoding="utf-8")
            files.add(e.path)
            print(f"updated {e.key} in {e.path.relative_to(ROOT).as_posix()}")
    for key in sorted(set(edited) - {e.key for e in entries}):
        print(f"no such block in the sources: {key} (ignored)")
    if any(p.suffix == ".R" or p.name == "DESCRIPTION" for p in files):
        print("now regenerate the help pages: python tools/sync_r_core.py && "
              "cd R-package && Rscript -e 'roxygen2::roxygenise()'")
    if not files:
        print("no changes")
    return 0


def _unpushed() -> list[str]:
    """Blocks whose text in the markdown differs from the sources."""
    if not OUT.exists():
        return []
    edited = _edited()
    return [e.key for e in _entries() if e.key in edited and edited[e.key] != e.text()]


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd == "pull":
        pending = _unpushed()
        if pending and "--force" not in argv:
            print(f"{OUT.relative_to(ROOT).as_posix()} has edits not yet pushed to the sources:")
            for key in pending:
                print(f"  {key}")
            print("push them first, or pull --force to discard them")
            return 1
        OUT.write_text(render(), encoding="utf-8")
        print(f"wrote {OUT.relative_to(ROOT).as_posix()}")
        return 0
    if cmd == "push":
        return push()
    if cmd == "check":
        if not OUT.exists() or _canonical(OUT.read_text(encoding="utf-8")) != _canonical(render()):
            print(f"{OUT.relative_to(ROOT).as_posix()} differs from the sources: "
                  "run `python tools/r_docstrings.py push` (to keep its edits) or `pull`")
            return 1
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
