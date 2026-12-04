"""Draws the Elo of every version of the AI over time: docs/elo.svg (for the README) and docs/elo.html.

    python tools/elo_chart.py

To add a version: play it against earlier ones with tournament.py --out elo/games.jsonl, add it to
elo/versions.json (player name as in tournament.py, label, date), and run this again. All games are
fitted together, so earlier ratings can shift by a few points.
"""
import json
import os
from datetime import date
from html import escape

import elo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANCHOR, ANCHOR_ELO, ANCHOR_NAME = "web-gus", 700, "playabalone.com Grandmaster Gus (level 8)"
W, H = 860, 560
LEFT, RIGHT, TOP, BOTTOM = 64, 24, 76, 52
# The page overrides these by class, for dark mode.
INK, MUTED, LINE, SURFACE, ACCENT = "#2a2622", "#776f66", "#e6dfd3", "#fffdf9", "#2f6fdb"


def month_starts(first, last):
    y, m = first.year, first.month
    while date(y, m, 1) <= last:
        if date(y, m, 1) >= first:
            yield date(y, m, 1)
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def draw(points):
    x0, last = points[0]["day"].replace(day=1), points[-1]["day"]
    span = max((last - x0).days, 30)
    x1 = x0.toordinal() + span * 1.42  # room for the labels on the right
    lo = min(p["elo"] for p in points) // 200 * 200
    hi = -(-(max(p["elo"] for p in points) + 40) // 200) * 200
    px = lambda d: LEFT + (d.toordinal() - x0.toordinal()) / (x1 - x0.toordinal()) * (W - LEFT - RIGHT)
    py = lambda e: H - BOTTOM - (e - lo) / (hi - lo) * (H - TOP - BOTTOM)

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" '
         f'aria-label="Elo of each version of the Abalone AI over time" font-family="system-ui, sans-serif">',
         f'<rect width="{W}" height="{H}" rx="12" class="surface" fill="{SURFACE}"/>',
         f'<text x="{LEFT}" y="34" font-size="20" font-weight="700" class="ink" fill="{INK}">Abalone AI progress</text>',
         f'<text x="{LEFT}" y="55" font-size="13" class="muted" fill="{MUTED}">Elo, with {escape(ANCHOR_NAME)} = {ANCHOR_ELO}</text>']
    for e in range(int(lo), int(hi) + 1, 200):
        o.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{py(e):.1f}" y2="{py(e):.1f}" class="grid" stroke="{LINE}"/>')
        o.append(f'<text x="{LEFT - 10}" y="{py(e) + 4:.1f}" font-size="12" text-anchor="end" class="muted" fill="{MUTED}">{e:,}</text>')
    months = list(month_starts(x0, date.fromordinal(int(x1))))
    for d in months[::-(-len(months) // 8)]:
        label = d.strftime("%b %Y") if d == months[0] or d.month == 1 else d.strftime("%b")
        o.append(f'<text x="{px(d):.1f}" y="{H - BOTTOM + 24}" font-size="12" text-anchor="middle" class="muted" fill="{MUTED}">{label}</text>')
    path = " ".join(f'{px(p["day"]):.1f},{py(p["elo"]):.1f}' for p in points)
    o.append(f'<polyline points="{path}" class="line" fill="none" stroke="{ACCENT}" stroke-width="2" stroke-linejoin="round"/>')
    for i, p in enumerate(points):
        x, y = px(p["day"]), py(p["elo"])
        under = i + 1 < len(points) and px(points[i + 1]["day"]) - x > 80  # the line would run through the label
        tx, ty = (x - 5, y + 24) if under else (x + 13, y + 4.5)
        o.append(f'<g class="point" data-i="{i}"><circle cx="{x:.1f}" cy="{y:.1f}" r="14" fill="transparent"/>'
                 f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" class="dot" fill="{ACCENT}" stroke="{SURFACE}" stroke-width="2"/>'
                 f'<text x="{tx:.1f}" y="{ty:.1f}" font-size="13" class="ink" fill="{INK}">{escape(p["name"])} '
                 f'<tspan font-weight="700">{p["elo"]:,}</tspan></text></g>')
    o.append("</svg>")
    return "\n".join(o)


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Abalone AI progress</title>
<link rel="stylesheet" href="style.css">
<script src="theme.js"></script>
<style>
main { max-width: 900px; margin: 0 auto; padding: 20px; display: grid; gap: 16px; }
.chart { position: relative; border: 1px solid var(--line); border-radius: 12px; overflow-x: auto; background: var(--panel); }
.chart svg { display: block; width: 100%; min-width: 620px; }
.surface { fill: var(--panel); }
.ink { fill: var(--ink); }
.muted { fill: var(--muted); }
.grid { stroke: var(--line); }
.line { stroke: var(--accent); }
.dot { fill: var(--accent); stroke: var(--panel); }
.point { outline: none; }
.point:hover circle:last-of-type, .point:focus circle:last-of-type { r: 7; }
#tip { position: fixed; pointer-events: none; background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 8px 10px; font-size: 13px; box-shadow: 0 2px 8px #0002; }
#tip strong { display: block; font-size: 16px; }
.table { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { text-align: left; padding: 8px; border-bottom: 1px solid var(--line); white-space: nowrap; }
.n { text-align: right; font-variant-numeric: tabular-nums; }
p { margin: 0; color: var(--muted); font-size: 14px; }
</style>
</head>
<body>
<main>
<div class="links"><a href="./">Play Abalone</a><button class="theme" id="theme" type="button">Dark mode</button></div>
<div class="chart">
@SVG@
</div>
<div class="table"><table>
<thead><tr><th>Version</th><th>Date</th><th class="n">Elo</th><th class="n">95% interval</th><th class="n">Gain</th></tr></thead>
<tbody>
@ROWS@
</tbody>
</table></div>
<p>@NOTE@</p>
</main>
<div id="tip" hidden><strong></strong><span></span></div>
<script>
document.querySelector(".chart").scrollLeft = 9999;  // narrow screens start at the newest versions
const tip = document.getElementById("tip");
const rows = document.querySelectorAll("tbody tr");
for (const g of document.querySelectorAll(".point")) {
  const c = rows[g.dataset.i].cells;
  g.setAttribute("tabindex", "0");
  const show = () => {
    tip.firstChild.textContent = `${c[2].textContent} Elo`;
    tip.lastChild.textContent = `${c[0].textContent}, ${c[1].textContent} (${c[3].textContent})`;
    tip.hidden = false;
    const b = g.querySelector("circle").getBoundingClientRect();
    tip.style.left = `${Math.max(8, Math.min(b.left, innerWidth - tip.offsetWidth - 8))}px`;
    tip.style.top = `${Math.max(8, b.top - tip.offsetHeight - 4)}px`;
  };
  const hide = () => { tip.hidden = true; };
  g.addEventListener("pointerenter", show);
  g.addEventListener("pointerleave", hide);
  g.addEventListener("focus", show);
  g.addEventListener("blur", hide);
}
</script>
</body>
</html>
"""


def main():
    games = elo.load([os.path.join(ROOT, "elo", "games.jsonl")])
    ratings = elo.rate(games, ANCHOR, ANCHOR_ELO)
    points = []
    for v in json.load(open(os.path.join(ROOT, "elo", "versions.json"), encoding="utf-8")):
        r, lo, hi = ratings[v["player"]]
        points.append({**v, "day": date.fromisoformat(v["date"]), "elo": round(r), "lo": round(lo), "hi": round(hi)})
    points.sort(key=lambda p: p["day"])  # stable: versions from the same day keep their order
    svg = draw(points)
    rows = []
    for i, p in enumerate(points):
        gain = f'{p["elo"] - points[i - 1]["elo"]:+,}' if i else ""
        rows.append(f'<tr><td>{escape(p["name"])}</td><td>{p["date"]}</td><td class="n">{p["elo"]:,}</td>'
                    f'<td class="n">{p["lo"]:,} to {p["hi"]:,}</td><td class="n">{gain}</td></tr>')
    note = (f"Fitted to {len(games)} games on the standard layout, about 1 second per move, with {ANCHOR_NAME} set "
            f"to {ANCHOR_ELO}. These numbers only compare Abalone AIs with each other, not with chess ratings.")
    with open(os.path.join(ROOT, "docs", "elo.svg"), "w", encoding="utf-8") as f:
        f.write(svg + "\n")
    with open(os.path.join(ROOT, "docs", "elo.html"), "w", encoding="utf-8") as f:
        f.write(PAGE.replace("@SVG@", svg).replace("@ROWS@", "\n".join(rows)).replace("@NOTE@", escape(note)))
    for p in points:
        print(f'{p["date"]}  {p["elo"]:5d}  ({p["lo"]} to {p["hi"]})  {p["name"]}')


if __name__ == "__main__":
    main()
