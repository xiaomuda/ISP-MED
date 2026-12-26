"""Build an offline reader for the course report. Requires Python-Markdown 3.4.1."""
import base64
import json
from pathlib import Path
import re
from urllib.parse import unquote

import markdown

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "report.md"
TEMPLATE = ROOT / "scripts" / "reader.html"
LINK = re.compile(r'(?:href|src)="([^"]+)"')
LINES = re.compile(r"L([0-9]+)-L([0-9]+)$")
SNIPPETS = {}


def local(path):
    file = (ROOT / unquote(path)).resolve()
    if not file.is_relative_to(ROOT) or not file.is_file():
        raise FileNotFoundError(path)
    return file


def validate(html):
    for target in LINK.findall(html):
        if target.startswith(("https://", "http://", "#")):
            continue
        path, _, fragment = target.partition("#")
        file = local(path)
        if fragment:
            match = LINES.fullmatch(fragment)
            if not match:
                raise ValueError(target)
            a, b = map(int, match.groups())
            lines = file.read_text(encoding="utf-8").splitlines()
            if not 1 <= a <= b <= len(lines):
                raise ValueError(target)
            SNIPPETS[target] = dict(path=path, start=a, stop=b, lines=lines[a-1:b])


def picture(m):
    path = local(m.group(1))
    assert path.suffix == ".png"
    return 'src="data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode("ascii") + '"'


def main():
    article = markdown.markdown(SOURCE.read_text(encoding="utf-8"),
                                extensions=["fenced_code", "tables", "sane_lists"], output_format="html")
    validate(article)
    contents = []

    def section(m):
        title = m.group(1)
        index = len(contents) + 1
        contents.append(f'<a href="#s{index}">{title}</a>')
        return f'<h2 id="s{index}">{title}</h2>'

    article = re.sub(r"<h2>(.*?)</h2>", section, article)
    article = re.sub(r'src="([^"]+.png)"', picture, article)
    article = article.replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>")
    assert len(contents) == 7 and len(SNIPPETS) >= 16
    code = json.dumps(SNIPPETS, ensure_ascii=False).replace("<", "\\u003c")
    view = TEMPLATE.read_text(encoding="utf-8")
    for tag, value in (("INDEX", "\n".join(contents)), ("ARTICLE", article), ("CODE", code)):
        view = view.replace("%%" + tag + "%%", value)
    (ROOT / "report.html").write_bytes(view.encode("utf-8"))
    (ROOT / "README.md").write_bytes(SOURCE.read_bytes())
    print(f"Checked {len(LINK.findall(article))} links and images, {len(SNIPPETS)} code excerpts.")
    print("Wrote report.html and README.md")


if __name__ == "__main__":
    main()
