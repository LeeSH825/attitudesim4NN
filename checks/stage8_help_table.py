"""Print the node-network help copy as a Markdown table."""
import argparse
import json
import sys
from pathlib import Path


SOURCE = Path(__file__).resolve().parents[1] / "stage2_web/static/cluster-help.js"


def entries():
    source = SOURCE.read_text(encoding="utf-8")
    text = source.split("const entries = ", 1)[1]
    return json.JSONDecoder().raw_decode(text)[0]


def table():
    lines = ["| 화면 | 항목 | 문구 | 키 |", "| --- | --- | --- | --- |"]
    for key, entry in entries().items():
        cells = [entry["screen"], entry["item"], entry["text"], key]
        lines.append("| " + " | ".join(cell.replace("|", r"\|") for cell in cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path)
    path = parser.parse_args().output
    if path:
        path.write_text(table(), encoding="utf-8", newline="\n")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stdout.write(table())


if __name__ == "__main__":
    main()
