"""Draw the ASCII charts in README.md from the files in this repository.

    python3 tools/readme_charts.py

Standard library only. Reads train/logs/*.tsv and weights/wordrate.json and
prints two code blocks; paste them over the ones in README.md.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def val_curve(name):
    with open(ROOT / "train" / "logs" / f"{name}.tsv") as f:
        return [(int(r["step"]), float(r["val"])) for r in csv.DictReader(f, delimiter="\t")]


def loss_chart(width=44, height=14, lo=1.3, hi=2.6):
    curves = {"d": val_curve("diffusion"), "g": val_curve("gpt")}
    last = max(s for c in curves.values() for s, _ in c)
    grid = [[" "] * width for _ in range(height)]
    for mark, curve in curves.items():
        for step, val in curve:
            if not lo <= val <= hi:
                continue
            x = round(step / last * (width - 1))
            y = round((hi - val) / (hi - lo) * (height - 1))
            grid[y][x] = mark if grid[y][x] in (" ", mark) else "*"
    lines = []
    for i, row in enumerate(grid):
        v = hi - i * (hi - lo) / (height - 1)
        label = f"{v:4.2f}" if i % 3 == 0 or i == height - 1 else "    "
        lines.append(f"{label} |{''.join(row).rstrip()}")
    lines.append("     +" + "-" * width)
    lines.append("      0" + " " * (width - 12) + f"{last:,} steps")
    lines.append("      d = diffusion   g = GPT twin")
    lines.append("      validation loss, nats per letter")
    lines.append(f"      (both start at 4.2, above the top)")
    return "\n".join(lines)


def words_chart(width=30):
    w = json.loads((ROOT / "weights" / "wordrate.json").read_text())
    rows = []
    for k in ("8", "16", "32", "64", "128"):
        rows.append((f"K {k:>3}  on ", w[k + "r"]["diffusion"]))
        rows.append((f"       off", w[k]["diffusion"]))
    rows.append(("GPT twin  ", w["gpt"]))
    lines = []
    for label, share in rows:
        bar = "#" * round(share * width)
        lines.append(f"{label} {share * 100:4.1f}% |{bar}")
    lines.append(f"real words, seeds 1-{w['seeds']}   on / off = remasking")
    return "\n".join(lines)


if __name__ == "__main__":
    for chart in (loss_chart(), words_chart()):
        print("```text\n" + chart + "\n```\n")
