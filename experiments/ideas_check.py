"""Check research handoffs and repository-local Markdown links, without network."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IDEAS = ROOT / "ideas"
HEADINGS = (
    "Trực giác",
    "Công thức",
    "Bằng chứng",
    "Thực thi",
    "Điều kiện quyết định",
    "Bàn giao",
)


def check():
    index = (IDEAS / "README.md").read_text()
    folders = sorted(
        p
        for p in IDEAS.rglob("*")
        if p.is_dir()
        and not any(s.startswith((".", "__")) for s in p.relative_to(IDEAS).parts)
    )
    primary = [x for x in folders if x.parent == IDEAS]
    errors = []
    for i in range(1, 11):
        if sum(p.name.startswith(f"{i:02d}-") for p in primary) != 1:
            errors.append(f"Expected one folder for direction {i}")
    for folder in folders:
        p = folder / "README.md"
        relative = p.relative_to(IDEAS)
        if not p.is_file() or f"]({relative})" not in index:
            errors.append(f"Missing or not indexed: {relative}")
            continue
        data = p.read_text()
        last = -1
        for title in HEADINGS:
            pos = data.find(f"\n## {title}\n")
            if pos <= last:
                errors.append(f"Missing or out-of-order heading {title} in {relative}")
            last = pos
        if not re.search(r"^(?:> |```text\n)\S", data[last:], re.M):
            errors.append(f"No transfer prompt in {relative}")
    files = list(IDEAS.rglob("*.md")) + [ROOT / "AGENTS.md", ROOT / "README.md"]
    files.extend(
        ROOT / "docs" / f"{s}.md"
        for s in (
            "ROTATION_PAPER",
            "ANGULAR_REPRO",
            "ANGULAR_RESULTS",
            "PIVOT_THEOREM",
            "ROTATION_BITS",
            "ANGULAR_THEORY",
            "FINITE_GUARD",
        )
    )
    links = 0
    for p in files:
        for href in re.findall(r"\[[^\]\n]+\]\(([^)\n]+)\)", p.read_text()):
            if href.startswith(("http://", "https://", "#")):
                continue
            target = (p.parent / href.split("#")[0]).resolve()
            if not target.is_relative_to(ROOT) or not target.exists():
                errors.append(f"{p.relative_to(ROOT)} -> {href}")
            links += 1
    if errors:
        raise SystemExit("\n".join(errors))
    print(
        f"{len(primary)} directions, {len(folders) - len(primary)} subtopics, {links} local links OK"
    )


if __name__ == "__main__":
    check()
