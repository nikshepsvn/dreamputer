#!/usr/bin/env python3
"""Draw the README's figures from the committed result files.

Every number in every image is read from a file under results/ (or the film's run
data under video/assets/data/); nothing is typed in. Labels and wording are the
only hand-written parts.

    python3 -m venv .venv && .venv/bin/pip install playwright && .venv/bin/playwright install chromium
    .venv/bin/python scripts/readme_figures.py

Writes assets/readme/{hero,e5_text_vs_injection,e3_practice_vs_text,ladder}.png at 2x.
The pages load Inter from Google Fonts (or a locally installed Inter), so rendering
needs network access the first time. The look follows the film (video/SPEC.md):
paper #f5f3ee, ink #1b1c19, lava #a8452e, one green accent #2e6b45.
"""

from __future__ import annotations

import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "readme"

PAPER, INK, LAVA, GREEN = "#f5f3ee", "#1b1c19", "#a8452e", "#2e6b45"
GRID, MUTED, AMBER = "#dcd8cc", "#b9b4a7", "#9a6a12"
# Same arm, same colour, in every chart: the computer's channel is green, text is ink.
COMPUTER, TEXT, OTHER = GREEN, INK, MUTED
DOTTED = 'stroke-dasharray="2 4"'


def load(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text())


def pts(x: float) -> str:
    """A rate as percentage points to one decimal, rounded half up (16.55 -> 16.6)."""
    return str((Decimal(str(x)) * 100).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def grouped(n: int) -> str:
    return f"{n:,}"


# --------------------------------------------------------------------------- page

BASE_CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=block');
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ background: transparent; }}
#card {{ display: inline-block; background: {PAPER}; color: {INK}; border: 1px solid {GRID};
  border-radius: 18px; font-family: Inter, 'Helvetica Neue', Arial, sans-serif;
  -webkit-font-smoothing: antialiased; }}
.title {{ font-weight: 700; font-size: 26px; letter-spacing: -0.015em; line-height: 1.2; }}
.sub {{ font-size: 16px; color: rgba(27,28,25,.65); margin-top: 6px; line-height: 1.4; }}
.src {{ font-size: 13px; color: rgba(27,28,25,.55); line-height: 1.45; }}
code {{ font-family: 'JetBrains Mono', Menlo, monospace; font-size: 12px; }}
"""


def page(body: str, width: int, extra_css: str = "") -> str:
    return (f"<!doctype html><html><head><meta charset='utf-8'><style>{BASE_CSS}{extra_css}"
            f"</style></head><body><div id='card' style='width:{width}px'>{body}</div></body></html>")


def render(html: str, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        tab = browser.new_page(device_scale_factor=2, viewport={"width": 1600, "height": 1200})
        tab.set_content(html, wait_until="networkidle")
        tab.evaluate("document.fonts.ready")
        tab.locator("#card").screenshot(path=str(OUT / name), omit_background=True)
        browser.close()
    print("wrote", (OUT / name).relative_to(ROOT))


# --------------------------------------------------------------------------- hero

def maze_svg(run: dict, cell: int) -> str:
    w, h, rows = run["w"], run["h"], run["map"]
    last = run["episodes"][-1]
    value = last["value"]
    top = max(v for v in value if v > 0)
    low = min(v for v in value if v < 0)
    exit_state = next(y * w + x for y, r in enumerate(rows) for x, c in enumerate(r) if c == "E")
    path = list(last["evalPath"]) + ([exit_state] if last["evalOk"] else [])
    parts = []
    for y, r in enumerate(rows):
        for x, c in enumerate(r):
            s, px, py = y * w + x, x * cell, y * cell
            fill = {"#": INK, "~": LAVA, "E": GREEN}.get(c, PAPER)
            parts.append(f"<rect x='{px}' y='{py}' width='{cell}' height='{cell}' fill='{fill}'/>")
            if c in ".S" and value[s] > 0:
                parts.append(f"<rect x='{px}' y='{py}' width='{cell}' height='{cell}' fill='{GREEN}' "
                             f"fill-opacity='{0.38 * value[s] / top:.3f}'/>")
            elif c in ".S" and value[s] < 0:
                parts.append(f"<rect x='{px}' y='{py}' width='{cell}' height='{cell}' fill='{LAVA}' "
                             f"fill-opacity='{0.22 * value[s] / low:.3f}'/>")
    for i in range(w + 1):
        parts.append(f"<line x1='{i*cell}' y1='0' x2='{i*cell}' y2='{h*cell}' stroke='{GRID}' stroke-width='1.5'/>")
    for j in range(h + 1):
        parts.append(f"<line x1='0' y1='{j*cell}' x2='{w*cell}' y2='{j*cell}' stroke='{GRID}' stroke-width='1.5'/>")
    pts_ = " ".join(f"{(s % w) * cell + cell / 2},{(s // w) * cell + cell / 2}" for s in path)
    parts.append(f"<polyline points='{pts_}' fill='none' stroke='{GREEN}' stroke-width='6' "
                 f"stroke-linejoin='round' stroke-linecap='round'/>")
    sx, sy = path[0] % w, path[0] // w
    parts.append(f"<circle cx='{sx*cell+cell/2}' cy='{sy*cell+cell/2}' r='{cell*0.22}' fill='{INK}'/>")
    return (f"<svg width='{w*cell}' height='{h*cell}' viewBox='0 0 {w*cell} {h*cell}' "
            f"xmlns='http://www.w3.org/2000/svg'>{''.join(parts)}</svg>")


def hero() -> None:
    run = load("video/assets/data/run.json")
    e5 = load("results/e5/bars_s2.json")["bars"]["H1"]["correct_minus_text"]
    gap, lo, hi = pts(-e5["diff"]), pts(-e5["hi"]), pts(-e5["lo"])
    steps = run["episodes"][-1]["evalSteps"]
    css = """
    .wrap { display: flex; gap: 56px; padding: 56px 60px 44px; align-items: center; }
    .left { flex: 1; }
    .mark { font-weight: 900; font-size: 88px; letter-spacing: -0.045em; line-height: .95; }
    .paper { font-weight: 700; font-size: 25px; letter-spacing: -0.01em; margin-top: 22px; }
    .paper span { font-weight: 400; color: rgba(27,28,25,.65); }
    .rule { height: 2px; background: #1b1c19; width: 64px; margin: 28px 0 22px; }
    .find { font-weight: 700; font-size: 30px; letter-spacing: -0.015em; line-height: 1.22; }
    .find b { color: #2e6b45; }
    .cap { font-size: 13px; color: rgba(27,28,25,.55); margin-top: 10px; line-height: 1.45; }
    .foot { display: flex; justify-content: space-between; padding: 16px 60px 22px;
            border-top: 1px solid #dcd8cc; font-size: 15px; color: rgba(27,28,25,.65); }
    """
    body = f"""
    <div class='wrap'>
      <div class='left'>
        <div class='mark'>Dreamputer</div>
        <div class='paper'>Just Write It Down <span>&middot; pre-registered tests of whether a
          language model gains from skills learned on an exact computer inside its own weights</span></div>
        <div class='rule'></div>
        <div class='find'>Writing the computer&rsquo;s 32 values as text beat injecting them into
          the model by {gap} points.</div>
        <div class='cap'>E5, hardest questions (T4 binding, held-out worlds), Qwen3.5-0.8B.
          95% interval {lo} to {hi} points. Source: <code>results/e5/bars_s2.json</code></div>
      </div>
      <div>
        {maze_svg(run, 34)}
        <div class='cap' style='width:408px'>The learner running on the exact RV32 machine: its greedy
          route after {len(run['episodes'])} episodes, {steps} steps, lava maze {run['w']}&times;{run['h']}.
          Tint is its learned value. From <code>video/assets/data/run.json</code></div>
      </div>
    </div>
    <div class='foot'><span>Built on Qwenputer by Divyansh Agrawal</span><span>Mixed result, leaning negative</span></div>
    """
    render(page(body, 1280, css), "hero.png")


# --------------------------------------------------------------------------- E5

def e5_chart() -> None:
    run_dir = "results/e5/test/job_{0}/runs/test/{0}/A-test-world/summary.json"
    acc = lambda job, cond: load(run_dir.format(job))["conds"][cond]["T4_binding"]  # noqa: E731
    rows = [
        ("The 32 values as text", "condition 5, own LoRA", acc("text", "text"), TEXT),
        ("The 32 values injected", "S2-KD: projection + LoRA", acc("s2", "correct"), COMPUTER),
        ("Practice log as text", "B2", acc("b2", "b2"), OTHER),
        ("Injection arm, no readout", "S2-KD, none", acc("s2", "none"), OTHER),
        ("Base Qwen, no readout", "B0", acc("base", "base"), OTHER),
    ]
    n = {r[2]["n"] for r in rows}
    assert len(n) == 1, n
    bars = load("results/e5/bars_s2.json")["bars"]["H1"]
    cmt = bars["correct_minus_text"]
    gap, lo, hi = pts(-cmt["diff"]), pts(-cmt["hi"]), pts(-cmt["lo"])
    h1 = (pts(bars["diff"]), pts(bars["lo"]), pts(bars["hi"]))

    scale, label_w, row_h = 600, 290, 54  # 600 px = 100%
    svg = []
    axis_y = len(rows) * row_h + 6
    for t in (0, 25, 50, 75, 100):  # grid first, so the bars sit on top of it
        x = label_w + t * scale / 100
        svg.append(f"<line x1='{x}' y1='0' x2='{x}' y2='{axis_y}' stroke='{GRID}' stroke-width='1' "
                   f"{'' if t == 0 else DOTTED}/>")
        svg.append(f"<text x='{x}' y='{axis_y+18}' font-size='13' fill='rgba(27,28,25,.6)' "
                   f"text-anchor='middle'>{t}%</text>")
    for i, (name, note, a, colour) in enumerate(rows):
        y = i * row_h
        wpx = max(a["acc"] * scale, 3)
        svg.append(f"<text x='0' y='{y+22}' font-size='16' font-weight='600' fill='{INK}'>{name}</text>")
        svg.append(f"<text x='0' y='{y+41}' font-size='13' fill='rgba(27,28,25,.6)'>{note}</text>")
        svg.append(f"<rect x='{label_w}' y='{y+8}' width='{wpx:.1f}' height='30' rx='4' fill='{colour}'/>")
        svg.append(f"<text x='{label_w+wpx+10:.1f}' y='{y+29}' font-size='16' font-weight='700' "
                   f"fill='{INK}'>{pts(a['acc'])}%</text>")
    # bracket between the two arms: the paired difference with its interval
    bx = label_w + rows[0][2]["acc"] * scale + 90
    svg.append(f"<path d='M{bx-8},{23} H{bx} V{row_h+23} H{bx-8}' fill='none' stroke='{INK}' stroke-width='2'/>")
    svg.append(f"<text x='{bx+12}' y='{row_h/2+18}' font-size='22' font-weight='800' fill='{INK}'>+{gap} pts</text>")
    svg.append(f"<text x='{bx+12}' y='{row_h/2+38}' font-size='13' fill='rgba(27,28,25,.65)'>text minus injection,</text>")
    svg.append(f"<text x='{bx+12}' y='{row_h/2+55}' font-size='13' fill='rgba(27,28,25,.65)'>95% CI {lo} to {hi}</text>")
    width, height = label_w + scale + 330, axis_y + 28
    chart = f"<svg width='{width}' height='{height}' xmlns='http://www.w3.org/2000/svg'>{''.join(svg)}</svg>"
    body = f"""
    <div style='padding:36px 44px 30px'>
      <div class='title'>Text beat injection by {gap} points on E5&rsquo;s hardest questions</div>
      <div class='sub'>Share of T4 binding episodes solved, held-out worlds, Qwen3.5-0.8B
        ({grouped(n.pop())} episodes each). Injection does carry usable information
        (+{h1[0]} pts over no readout, 95% CI {h1[1]} to {h1[2]}), but text carries more.</div>
      <div style='margin-top:26px'>{chart}</div>
      <div class='src' style='margin-top:14px'>Accuracies: <code>results/e5/test/job_*/runs/test/*/A-test-world/summary.json</code>.
        Paired difference: 95% cluster bootstrap over worlds, <code>results/e5/bars_s2.json</code> (<code>H1.correct_minus_text</code>).</div>
    </div>"""
    render(page(body, width + 90), "e5_text_vs_injection.png")


# --------------------------------------------------------------------------- E3

def e3_chart() -> None:
    s = load("results/e3/stageB_full/summary.json")
    sens = load("results/e3/stageB_full/sensitivity.json")["practice_vs_text_exp"]
    prereg = (ROOT / "results/e3/PREREGISTRATION.md").read_text()
    bar = float(re.search(r"success_any\(3\) − success_any\(2\) \*\*≥ ([0-9.]+)\*\*", prereg).group(1))
    cap = {j["model"]["max_new_tokens"] for j in s["batch_layout"].values()}
    assert len(cap) == 1, cap
    cap = cap.pop()
    pr, tx = s["conditions"]["practice"], s["conditions"]["text_exp"]
    paired = s["preregistered"]["practice_vs_text_exp"]["paired"]
    ex = sens["excluding_truncated_either"]
    wins, trunc_wins = sens["wins"], sens["text_exp_failure_kind_in_wins"]["truncated"]
    n = s["worlds"]
    margin_worlds, bar_worlds = round(paired["diff"] * n), round(bar * n)

    scale = 380  # px per 100%
    def bar_row(y: float, label: str, rate: float, ci: list | None, colour: str) -> str:
        w = rate * scale
        out = [f"<text x='0' y='{y+21}' font-size='15' font-weight='600' fill='{INK}'>{label}</text>",
               f"<rect x='150' y='{y+4}' width='{w:.1f}' height='26' rx='4' fill='{colour}'/>",
               f"<text x='{150+w+10:.1f}' y='{y+23}' font-size='15' font-weight='700' fill='{INK}'>{pts(rate)}%"]
        if ci:
            out.append(f"<tspan font-weight='400' font-size='12' fill='rgba(27,28,25,.6)'>"
                       f" &#160;95% CI {pts(ci[0])}&#8211;{pts(ci[1])}</tspan>")
        out.append("</text>")
        return "".join(out)

    def panel(title: str, note: str, p_rate, p_ci, t_rate, t_ci) -> str:
        svg = [f"<text x='0' y='16' font-size='16' font-weight='700' fill='{INK}'>{title}</text>",
               f"<text x='0' y='36' font-size='13' fill='rgba(27,28,25,.6)'>{note}</text>"]
        for t in (0, 50, 100):
            x = 150 + t * scale / 100
            svg.append(f"<line x1='{x}' y1='48' x2='{x}' y2='126' stroke='{GRID}' "
                       f"{'' if t == 0 else DOTTED}/>")
            svg.append(f"<text x='{x}' y='142' font-size='12' fill='rgba(27,28,25,.6)' text-anchor='middle'>{t}%</text>")
        svg += [bar_row(52, "Practice (3)", p_rate, p_ci, COMPUTER), bar_row(90, "Text (2)", t_rate, t_ci, TEXT)]
        return f"<svg width='700' height='150' xmlns='http://www.w3.org/2000/svg'>{''.join(svg)}</svg>"

    # gap strip: one axis in points, the bar drawn as a line, both gaps on it
    gmax, gx0, gw = 25, 260, 560
    gx = lambda v: gx0 + v / gmax * gw  # noqa: E731
    g = [f"<line x1='{gx(0)}' y1='8' x2='{gx(0)}' y2='118' stroke='{GRID}'/>"]
    for t in (0, 5, 10, 15, 20, 25):
        g.append(f"<text x='{gx(t)}' y='136' font-size='12' fill='rgba(27,28,25,.6)' text-anchor='middle'>+{t}</text>")
    g.append(f"<line x1='{gx(bar*100)}' y1='0' x2='{gx(bar*100)}' y2='118' stroke='{LAVA}' stroke-width='2' stroke-dasharray='6 4'/>")
    g.append(f"<text x='{gx(bar*100)+8}' y='12' font-size='13' font-weight='700' fill='{LAVA}'>pre-registered bar: +{pts(bar)}</text>")
    rows = [(42, f"All {n} worlds", paired["diff"], paired["bootstrap_ci95"]),
            (92, f"{ex['worlds']} worlds, no capped turn", ex["diff"], None)]
    for y, label, d, ci in rows:
        g.append(f"<text x='0' y='{y+5}' font-size='15' font-weight='600' fill='{INK}'>{label}</text>")
        if ci:
            g.append(f"<line x1='{gx(ci[0]*100)}' y1='{y}' x2='{gx(ci[1]*100)}' y2='{y}' stroke='{INK}' stroke-width='2'/>")
            for c in ci:
                g.append(f"<line x1='{gx(c*100)}' y1='{y-6}' x2='{gx(c*100)}' y2='{y+6}' stroke='{INK}' stroke-width='2'/>")
        g.append(f"<circle cx='{gx(d*100)}' cy='{y}' r='7' fill='{INK}' stroke='{PAPER}' stroke-width='2'/>")
        g.append(f"<text x='{gx(d*100)}' y='{y+26}' font-size='14' font-weight='800' fill='{INK}' "
                 f"text-anchor='middle'>+{pts(d)}</text>")
    gap_svg = f"<svg width='{gx0+gw+20}' height='142' xmlns='http://www.w3.org/2000/svg'>{''.join(g)}</svg>"

    body = f"""
    <div style='padding:36px 44px 30px'>
      <div class='title'>Practice cleared its bar by one world, and the margin is mostly capped text turns</div>
      <div class='sub'>E3, Qwen3.5-4B, {n} held-out worlds: share of worlds solved. Pre-registered verdict: PASS, fragile.
        {trunc_wins} of the {wins} practice-only wins are text-condition turns cut at the {grouped(cap)}-token cap.</div>
      <div style='display:flex;gap:28px;margin-top:24px'>
        {panel(f"All {n} worlds (pre-registered)", "Wilson 95% intervals beside each rate",
               pr['success_any'], pr['success_any_ci95'], tx['success_any'], tx['success_any_ci95'])}
        {panel(f"{ex['worlds']} worlds with no truncated turn in either arm", "post hoc, descriptive only",
               ex['practice'], None, ex['text_exp'], None)}
      </div>
      <div style='margin-top:22px;padding-top:18px;border-top:1px solid {GRID}'>
        <div style='font-size:16px;font-weight:700;margin-bottom:10px'>Gap, practice minus text, in points
          <span style='font-weight:400;color:rgba(27,28,25,.6);font-size:13px'>&nbsp; margin {margin_worlds} worlds against a bar of {bar_worlds}; whisker is the bootstrap 95% interval</span></div>
        {gap_svg}
      </div>
      <div class='src' style='margin-top:12px'>Sources: <code>results/e3/stageB_full/summary.json</code>,
        <code>results/e3/stageB_full/sensitivity.json</code>, bar from <code>results/e3/PREREGISTRATION.md</code>.</div>
    </div>"""
    render(page(body, 1520), "e3_practice_vs_text.png")


# --------------------------------------------------------------------------- ladder

# The verdict column of results/ALL_RESULTS.md's TL;DR, mapped to a status. An
# unknown verdict string stops the script rather than guessing.
STATUS = {
    "**PASS**": ("Pass", GREEN, "✓"),
    "**measured** (no pass bar)": ("Measured, no bar", MUTED, "•"),
    "**PASS, fragile**": ("Pass, fragile", AMBER, "!"),
    "**CPU stage only; pass bar never evaluated**": ("No verdict", MUTED, "–"),
    "**FAIL**": ("Fail", LAVA, "✗"),
    "**negative** (modelling)": ("Negative", LAVA, "✗"),
    "**designed, reviewed, not run**": ("Not run", MUTED, "–"),
}
ASKED = {
    "E1": "Does the learner run exactly on the compiled layers, at speed?",
    "E2": "How many learners run side by side?",
    "E3": "Does practice on the inner computer beat the same experience as text? (4B)",
    "E4": "Does an on-machine bandit learn preferences faster than Qwen with text notes?",
    "E5": "Can Qwen use computer-written skill state injected without text? (0.8B)",
    "E6": "Does a fused TD-update instruction cut learning cost 10–20×?",
    "Stage 1": "Can Qwen query the whole skill table through gated cross-attention?",
}


def ladder_rows() -> list[tuple[str, str]]:
    text = (ROOT / "results/ALL_RESULTS.md").read_text()
    table = text.split("## TL;DR", 1)[1].split("\n\n", 2)[1]
    rows = []
    for line in table.splitlines()[2:]:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append((cells[0].strip("*"), cells[2]))
    return rows


def ladder() -> None:
    rows = ladder_rows()
    assert [r[0] for r in rows] == list(ASKED), rows
    row_h, w = 58, 1180
    svg = []
    for i, (exp, verdict) in enumerate(rows):
        label, colour, glyph = STATUS[verdict]
        y = i * row_h
        if i:
            svg.append(f"<line x1='0' y1='{y}' x2='{w}' y2='{y}' stroke='{GRID}'/>")
        svg.append(f"<text x='0' y='{y+36}' font-size='20' font-weight='800' fill='{INK}'>{exp}</text>")
        svg.append(f"<text x='100' y='{y+35}' font-size='16' fill='{INK}'>{ASKED[exp]}</text>")
        filled = colour != MUTED
        cx = w - 200
        svg.append(f"<rect x='{cx}' y='{y+13}' width='200' height='32' rx='16' "
                   f"fill='{colour if filled else PAPER}' stroke='{colour if filled else '#8d887b'}' stroke-width='1.5'/>")
        tc = PAPER if filled else INK
        svg.append(f"<text x='{cx+20}' y='{y+35}' font-size='15' font-weight='800' fill='{tc}'>{glyph}</text>")
        svg.append(f"<text x='{cx+40}' y='{y+35}' font-size='15' font-weight='700' fill='{tc}'>{label}</text>")
    chart = f"<svg width='{w}' height='{len(rows)*row_h}' xmlns='http://www.w3.org/2000/svg'>{''.join(svg)}</svg>"
    body = f"""
    <div style='padding:34px 44px 28px'>
      <div class='title'>The computer runs exactly; what it learns beat text once, narrowly, and lost when injected</div>
      <div class='sub'>Each experiment&rsquo;s final verdict as recorded in the results file. E2 had no pass bar; E6 is modelling only.</div>
      <div style='margin-top:22px'>{chart}</div>
      <div class='src' style='margin-top:14px'>Source: the TL;DR table of <code>results/ALL_RESULTS.md</code>.</div>
    </div>"""
    render(page(body, w + 90), "ladder.png")


if __name__ == "__main__":
    hero()
    e5_chart()
    e3_chart()
    ladder()
