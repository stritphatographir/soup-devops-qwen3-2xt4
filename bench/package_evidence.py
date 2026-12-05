"""Package the README and its local evidence links as a reproducible ZIP."""

import argparse
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
import posixpath
import re
from tempfile import NamedTemporaryFile
from urllib.parse import unquote, urlsplit
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
README = Path("README.md")
MARKDOWN_LINK = re.compile(r"\]\(\s*(?:<([^>\n]+)>|([^\s)]+))[^\n)]*\)")
CREDENTIAL = re.compile(
    rb"\b(?:hf_[A-Za-z0-9]{24,}|gh[pousr]_[A-Za-z0-9]{24,}|github_pat_[A-Za-z0-9_]{24,}"
    rb"|AKIA[A-Z0-9]{16}|KGAT_[A-Za-z0-9]{24,})\b|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)


class LocalLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = []

    def handle_starttag(self, tag, attrs):
        self.targets.extend(value for name, value in attrs if name in {"src", "href"} and value)


def readme_links(markdown):
    html = LocalLinks()
    html.feed(markdown)
    for target in html.targets + [match[0] or match[1] for match in MARKDOWN_LINK.findall(markdown)]:
        url = urlsplit(target)
        if url.scheme or url.netloc or not url.path:
            continue
        yield unquote(url.path)


def evidence_path(filename):
    rel = PurePosixPath(filename)
    if rel.is_absolute() or ".." in rel.parts or "\\" in filename:
        raise ValueError(f"expected a repository-relative evidence path: {filename}")
    private_name = rel.name.lower() in {"kaggle.json", "kaggle.toml"}
    private_path = any(
        part.startswith(".") or PurePosixPath(part.lower()).stem in {"credentials", "secrets"}
        for part in rel.parts
    )
    if private_name or private_path:
        raise ValueError(f"hidden or private path: {filename}")
    if rel.parts[:1] == ("notes",) and rel.name.startswith("competitors"):
        raise ValueError(f"competitor research cannot be packaged: {filename}")
    path = ROOT / rel
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"expected an existing regular file, with no symlinks: {filename}")
    return path


def package(output, extra_paths):
    paths = set()
    pending = [ROOT / README, *(evidence_path(path) for path in extra_paths)]
    while pending:
        path = pending.pop()
        if path in paths:
            continue
        paths.add(path)
        if path.suffix.lower() == ".md":
            parent = path.parent.relative_to(ROOT)
            for link in readme_links(path.read_text(encoding="utf-8")):
                pending.append(evidence_path(posixpath.normpath(str(parent / link))))
    output = output.resolve()
    if output.suffix != ".zip" or output in paths:
        raise ValueError("output must be a separate .zip file")

    with NamedTemporaryFile(dir=output.parent, prefix=f".{output.name}.", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with ZipFile(temporary, "w") as archive:
            for path in sorted(paths):
                data = path.read_bytes()
                name = path.relative_to(ROOT).as_posix()
                if CREDENTIAL.search(data):
                    raise ValueError(f"possible credential in {name}")
                member = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                member.create_system = 3
                member.external_attr = 0o100644 << 16
                archive.writestr(member, data, compress_type=ZIP_DEFLATED, compresslevel=9)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return len(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("evidence.zip"))
    parser.add_argument("--include", metavar="REPO_PATH", action="append", default=[],
                        help="add a repository-relative evidence file; repeat for more files")
    args = parser.parse_args()
    try:
        count = package(args.output, args.include)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"evidence: {exc}\n")
    print(f"Wrote {args.output} with {count} files.")


if __name__ == "__main__":
    main()
