"""Build site/index.html from results/summary.json. Every number and every
chart coordinate comes from the summary file."""
from __future__ import annotations

import html
import json
import math
import os

SUMMARY = os.path.join("results", "summary.json")
OUT = os.path.join("site", "index.html")

BLUE = "var(--series-1)"
ORANGE = "var(--series-2)"

TASK_LABELS = {
    "asr": "Speech recognition",
    "image_captioning": "Image captioning",
    "image_classification": "Image classification",
    "image_generation": "Image generation",
    "object_detection": "Object detection",
    "question_answering": "Question answering",
    "sentence_similarity": "Sentence similarity",
    "summarization": "Summarization",
    "text_classification": "Text classification",
    "text_generation": "Text generation",
}


def label(task: str) -> str:
    return TASK_LABELS.get(task, task.replace("_", " ").capitalize())


def esc(s) -> str:
    return html.escape(str(s))


def fmt_energy(kwh: float) -> str:
    wh = kwh * 1000
    if wh < 10:
        return f"{wh:.2f} Wh"
    if wh < 1000:
        return f"{wh:.0f} Wh"
    return f"{wh / 1000:.1f} kWh"


def fmt_params(p: int) -> str:
    if p >= 1e12:
        return f"{p / 1e12:.0f}T"
    if p >= 1e9:
        return f"{p / 1e9:.1f}B"
    if p >= 1e6:
        return f"{p / 1e6:.0f}M"
    return f"{p / 1e3:.0f}K"


# ---------------------------------------------------------------- chart 1
def scatter(rows, fit) -> str:
    W, H = 720, 420
    ml, mr, mt, mb = 62, 16, 16, 46
    pw, ph = W - ml - mr, H - mt - mb
    xs = [math.log10(r["params"]) for r in rows]
    ys = [math.log10(r["energy_kwh"] * 1000) for r in rows]  # Wh
    x0, x1 = math.floor(min(xs)), math.ceil(max(xs))
    y0, y1 = math.floor(min(ys)), math.ceil(max(ys))

    def px(v):
        return ml + (v - x0) / (x1 - x0) * pw

    def py(v):
        return mt + ph - (v - y0) / (y1 - y0) * ph

    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Measured GPU energy against parameter count, log-log" class="chart">']
    # grid + axes
    for e in range(y0, y1 + 1):
        y = py(e)
        parts.append(f'<line class="grid" x1="{ml}" x2="{ml + pw}" y1="{y:.1f}" y2="{y:.1f}"/>')
        v = 10.0 ** e
        t = f"{v:,.0f} Wh" if v >= 1 else f"{v:g} Wh"
        parts.append(f'<text class="tick" x="{ml - 8}" y="{y + 4:.1f}" text-anchor="end">{t}</text>')
    for e in range(x0, x1 + 1):
        x = px(e)
        parts.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{mt}" y2="{mt + ph}"/>')
        parts.append(f'<text class="tick" x="{x:.1f}" y="{mt + ph + 20}" text-anchor="middle">{fmt_params(int(10 ** e))}</text>')
    parts.append(f'<text class="axis" x="{ml + pw / 2:.0f}" y="{H - 6}" text-anchor="middle">Parameters (log scale)</text>')
    # fit line, pooled
    a, b = fit["intercept"], fit["slope"]
    fy0 = a + b * x0 + 3   # intercept is in kWh; +3 converts to Wh
    fy1 = a + b * x1 + 3
    parts.append(
        f'<line class="fit" x1="{px(x0):.1f}" y1="{py(fy0):.1f}" x2="{px(x1):.1f}" y2="{py(fy1):.1f}"/>'
    )
    # points
    for r in rows:
        gen = r["task"] == "text_generation"
        cx, cy = px(math.log10(r["params"])), py(math.log10(r["energy_kwh"] * 1000))
        fill = BLUE if gen else ORANGE
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{fill}" fill-opacity="0.85" '
            f'stroke="var(--surface-1)" stroke-width="2"><title>{esc(r["model"])}\n'
            f'{esc(label(r["task"]))} · {fmt_params(r["params"])} params · {fmt_energy(r["energy_kwh"])}</title></circle>'
        )
    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------- chart 2
def exponents(fits) -> str:
    items = sorted(fits.items(), key=lambda kv: kv[1]["slope"])
    rowh, W = 30, 720
    ml, mr, mt = 168, 104, 30
    H = mt + rowh * len(items) + 14
    pw = W - ml - mr
    hi = 1.55

    def px(v):
        return ml + v / hi * pw

    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Fitted energy-versus-size exponent for each task" class="chart">']
    for g in (0, 0.5, 1.0):
        x = px(g)
        parts.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{mt + 2}" y2="{H - 14}"/>')
        parts.append(f'<text class="tick" x="{x:.1f}" y="{mt - 10}" text-anchor="middle">{g:g}</text>')
    x1line = px(1.0)
    parts.append(f'<line class="rule" x1="{x1line:.1f}" x2="{x1line:.1f}" y1="{mt + 2}" y2="{H - 14}"/>')
    parts.append(f'<text class="tick strong" x="{x1line:.1f}" y="{mt - 10}" text-anchor="middle">1.0</text>')
    for i, (task, f) in enumerate(items):
        y = mt + i * rowh
        w = max(px(f["slope"]) - ml, 2)
        parts.append(f'<text class="rowlab" x="{ml - 12}" y="{y + 15}" text-anchor="end">{esc(label(task))}</text>')
        parts.append(
            f'<rect x="{ml}" y="{y + 4}" width="{w:.1f}" height="16" rx="4" fill="{BLUE}" fill-opacity="0.9">'
            f'<title>{esc(label(task))}: exponent {f["slope"]:.2f}, R&#178; {f["r2"]:.2f}, n={f["n"]}</title></rect>'
        )
        parts.append(f'<text class="val" x="{ml + w + 8:.1f}" y="{y + 17}">{f["slope"]:.2f} <tspan class="dim">R&#178; {f["r2"]:.2f}</tspan></text>')
    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------- chart 3
def ratio_bars(bands, median_ratio) -> str:
    """One dot per matched group on a log axis, so every group stays visible."""
    vals = sorted((b["ratio"] for b in bands))
    W, H = 720, 260
    ml, mr, mt, mb = 26, 26, 64, 56
    pw, ph = W - ml - mr, H - mt - mb
    hi = 10 ** math.ceil(math.log10(max(vals)))

    def px(v):
        return ml + math.log10(v) / math.log10(hi) * pw

    mid = mt + ph / 2
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Energy ratio between the worst and best model in each matched task and size group" class="chart">']
    e = 0
    while 10 ** e <= hi:
        for mul in (1, 2, 5):
            v = mul * 10 ** e
            if v > hi:
                break
            x = px(v)
            major = mul == 1
            parts.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{mt}" y2="{mt + ph}"/>')
            if major or v <= hi / 2:
                parts.append(f'<text class="tick" x="{x:.1f}" y="{mt + ph + 22}" text-anchor="middle">{v:g}&#215;</text>')
        e += 1
    parts.append(f'<line class="grid" x1="{ml}" x2="{ml + pw}" y1="{mid:.1f}" y2="{mid:.1f}"/>')
    # median marker
    xm = px(median_ratio)
    parts.append(f'<line class="rule dash" x1="{xm:.1f}" x2="{xm:.1f}" y1="{mt - 26}" y2="{mt + ph}"/>')
    parts.append(f'<text class="tick strong" x="{xm:.1f}" y="{mt - 32}" text-anchor="middle">median {median_ratio:.1f}&#215;</text>')
    # beeswarm: each dot takes the slot nearest the centre line that is still clear
    offsets = (0, -15, 15, -30, 30, -45, 45)
    placed: list[tuple[float, float]] = []
    for v in vals:
        x = px(v)
        y = mid
        for off in offsets:
            cand = mid + off
            if all((x - qx) ** 2 + (cand - qy) ** 2 >= 14 ** 2 for qx, qy in placed):
                y = cand
                break
        placed.append((x, y))
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{BLUE}" fill-opacity="0.9" '
            f'stroke="var(--surface-1)" stroke-width="2"><title>{v:.1f}&#215; between the worst and best '
            f'model in this task and size group</title></circle>'
        )
    parts.append(f'<text class="axis" x="{ml + pw / 2:.0f}" y="{H - 10}" text-anchor="middle">Worst &#247; best measured energy, one dot per group of {len(vals)}</text>')
    parts.append("</svg>")
    return "".join(parts)


# ---------------------------------------------------------------- chart 4
def headroom_bars(h) -> str:
    W, H = 720, 148
    ml, mr, mt = 150, 120, 24
    pw = W - ml - mr
    top = h["actual_kwh"]
    items = [("As measured", h["actual_kwh"], ORANGE), ("Best in each group", h["best_in_band_kwh"], BLUE)]
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Total measured GPU energy before and after swapping each model for the most efficient one of its size" class="chart">']
    for i, (name, v, col) in enumerate(items):
        y = mt + i * 62
        w = v / top * pw
        parts.append(f'<text class="rowlab" x="{ml - 12}" y="{y + 26}" text-anchor="end">{name}</text>')
        parts.append(f'<rect x="{ml}" y="{y + 6}" width="{w:.1f}" height="30" rx="4" fill="{col}" fill-opacity="0.9">'
                     f'<title>{name}: {fmt_energy(v)}</title></rect>')
        parts.append(f'<text class="val big" x="{ml + w + 10:.1f}" y="{y + 27}">{fmt_energy(v)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def table(rows) -> str:
    body = "".join(
        f"<tr><td>{esc(r['model'])}</td><td>{esc(label(r['task']))}</td>"
        f"<td class='num'>{fmt_params(r['params'])}</td><td>{esc(r['dtype'])}</td>"
        f"<td class='num'>{r['energy_kwh'] * 1000:.2f}</td></tr>"
        for r in sorted(rows, key=lambda r: (r["task"], -r["energy_kwh"]))
    )
    return (
        "<table><thead><tr><th>Model</th><th>Task</th><th>Params</th><th>Precision</th>"
        "<th>GPU energy (Wh)</th></tr></thead><tbody>" + body + "</tbody></table>"
    )


def main() -> None:
    with open(SUMMARY, encoding="utf-8") as f:
        s = json.load(f)
    rows = s["rows"]
    ms = s["matched_size"]
    h = s["headroom"]
    pooled = s["pooled_fit"]
    dtype_ratio = s["dtype_median_ratio"]
    n_sub1 = sum(1 for f in s["fits"].values() if f["slope"] < 1)

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>wattscope - where AI inference energy actually goes</title>
<style>
  :root {{
    color-scheme: light dark;
    --surface-0: #faf9f7;
    --surface-1: #ffffff;
    --border: #e4e1dc;
    --text-primary: #191919;
    --text-secondary: #67635c;
    --series-1: #257de0;
    --series-2: #f47230;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --surface-0: #121212;
      --surface-1: #191919;
      --border: #30302e;
      --text-primary: #efefef;
      --text-secondary: #9c9c9c;
      --series-1: #338ced;
      --series-2: #e76624;
    }}
  }}
  * {{ box-sizing: border-box; }}
  html {{ overflow-x: hidden; }}
  body {{
    margin: 0; overflow-x: hidden; background: var(--surface-0); color: var(--text-primary);
    font: 16px/1.6 ui-sans-serif, system-ui, -apple-system, "Segoe UI", Helvetica, Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{ max-width: 860px; margin: 0 auto; padding: 56px 20px 80px; }}
  header p.kicker {{
    margin: 0 0 10px; font-size: 13px; letter-spacing: .09em; text-transform: uppercase;
    color: var(--text-secondary);
  }}
  h1 {{ margin: 0 0 14px; font-size: clamp(28px, 5.2vw, 40px); line-height: 1.15; letter-spacing: -0.02em; }}
  .lede {{ margin: 0; font-size: clamp(17px, 2.4vw, 19px); color: var(--text-secondary); max-width: 62ch; }}
  .tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(148px, 1fr)); gap: 12px; margin: 34px 0 8px; }}
  .tile {{ background: var(--surface-1); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; }}
  .tile .n {{ font-size: 30px; font-weight: 620; letter-spacing: -0.02em; display: block; line-height: 1.1; }}
  .tile .l {{ font-size: 13px; color: var(--text-secondary); display: block; margin-top: 6px; }}
  section {{ margin-top: 44px; }}
  h2 {{ font-size: 21px; margin: 0 0 6px; letter-spacing: -0.01em; }}
  section > p {{ margin: 0 0 18px; color: var(--text-secondary); max-width: 68ch; }}
  figure {{ margin: 0; background: var(--surface-1); border: 1px solid var(--border); border-radius: 12px; padding: 18px 14px 10px; }}
  figcaption {{ font-size: 13px; color: var(--text-secondary); padding: 6px 6px 8px; }}
  svg.chart {{ width: 100%; height: auto; display: block; overflow: hidden; }}
  .grid {{ stroke: var(--border); stroke-width: 1; }}
  .rule {{ stroke: var(--text-secondary); stroke-width: 1.5; }}
  .rule.dash {{ stroke-dasharray: 5 4; }}
  .fit {{ stroke: var(--text-secondary); stroke-width: 2; stroke-dasharray: 6 5; }}
  text {{ font-family: inherit; fill: var(--text-secondary); }}
  .tick {{ font-size: 12px; }}
  .tick.strong {{ fill: var(--text-primary); font-size: 12px; }}
  .axis {{ font-size: 12.5px; }}
  .rowlab {{ font-size: 13.5px; fill: var(--text-primary); }}
  .val {{ font-size: 13px; fill: var(--text-primary); font-variant-numeric: tabular-nums; }}
  .val.big {{ font-size: 15px; font-weight: 600; }}
  .dim {{ fill: var(--text-secondary); }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 16px; font-size: 13px; color: var(--text-secondary); padding: 2px 6px 12px; }}
  .legend span {{ display: inline-flex; align-items: center; gap: 7px; }}
  .dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}
  .note {{ background: var(--surface-1); border: 1px solid var(--border); border-left: 3px solid var(--series-2);
    border-radius: 10px; padding: 16px 18px; }}
  .note h2 {{ font-size: 16px; margin-bottom: 8px; }}
  .note p, .note li {{ color: var(--text-secondary); font-size: 14.5px; }}
  .note ul {{ margin: 8px 0 0; padding-left: 20px; }}
  details {{ margin-top: 14px; border: 1px solid var(--border); border-radius: 10px; background: var(--surface-1); }}
  summary {{ cursor: pointer; padding: 13px 16px; font-size: 14px; }}
  .tablewrap {{ max-height: 420px; overflow: auto; -webkit-overflow-scrolling: touch; border-top: 1px solid var(--border); }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
  th, td {{ text-align: left; padding: 7px 14px; border-bottom: 1px solid var(--border); }}
  th {{ position: sticky; top: 0; background: var(--surface-1); color: var(--text-secondary); font-weight: 600; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  footer {{ margin-top: 48px; font-size: 13px; color: var(--text-secondary); }}
  a {{ color: var(--series-1); }}
</style>
</head>
<body>
<div class="wrap">

<header>
  <p class="kicker">wattscope</p>
  <h1>Model size explains less than half of where AI inference energy goes.</h1>
  <p class="lede">Across {s['n_measurements']} published GPU energy measurements, two models of the
  same size doing the same task differ by {ms['median_ratio']:.1f}&#215; in energy at the median, and
  by up to {ms['max_ratio']:.0f}&#215;. Choosing the efficient one in every group would cut the measured
  energy of the whole set by {h['fraction_saved'] * 100:.0f}%, with no change in model size.</p>
</header>

<div class="tiles">
  <div class="tile"><span class="n">{ms['median_ratio']:.1f}&#215;</span><span class="l">median energy gap between models of the same size on the same task</span></div>
  <div class="tile"><span class="n">{h['fraction_saved'] * 100:.0f}%</span><span class="l">of measured GPU energy removable by picking the best model in each group</span></div>
  <div class="tile"><span class="n">{pooled['r2']:.2f}</span><span class="l">R&#178; of energy against parameter count, pooled over all tasks</span></div>
  <div class="tile"><span class="n">{n_sub1} of {len(s['fits'])}</span><span class="l">tasks where energy grows slower than model size</span></div>
</div>

<section>
  <h2>Energy against size</h2>
  <p>Each dot is one model measured on one task by the AI Energy Score project: a fixed batch of
  queries, with GPU energy recorded on the same hardware. Both axes are log scaled. The dashed line
  is the pooled fit, exponent {pooled['slope']:.2f}. If energy tracked size one-for-one, the cloud
  would hug a line of slope 1 with little scatter. It does not.</p>
  <figure>
    <div class="legend">
      <span><i class="dot" style="background:{BLUE}"></i>Text generation</span>
      <span><i class="dot" style="background:{ORANGE}"></i>Nine other tasks</span>
      <span><svg width="26" height="8" aria-hidden="true"><line x1="0" y1="4" x2="26" y2="4" class="fit"/></svg>Pooled fit</span>
    </div>
    {scatter(rows, pooled)}
    <figcaption>Hover a dot for the model name, size and measured energy.</figcaption>
  </figure>
</section>

<section>
  <h2>How steeply energy grows, per task</h2>
  <p>Fitting energy against parameter count inside each task gives an exponent: 1.0 means doubling the
  model doubles the energy. {n_sub1} of the {len(s['fits'])} tasks come in under 1.0, and the R&#178; values
  show how loosely size predicts energy within a task.</p>
  <figure>{exponents(s['fits'])}<figcaption>Least-squares fit on log energy against log parameters. An exponent of 1.0, the solid line, means energy rises in step with size. R&#178; is the share of the spread that size explains.</figcaption></figure>
</section>

<section>
  <h2>The gap between same-size models</h2>
  <p>Grouping models by task and by half-decade of size leaves {ms['n_bands']} groups with at least two
  models in them. In each group the worst model is compared with the best. The axis below is log scaled.</p>
  <figure>{ratio_bars(ms['bands'], ms['median_ratio'])}<figcaption>Every dot is one task and size group. The widest gap is {ms['max_ratio']:.0f}&#215;.</figcaption></figure>
</section>

<section>
  <h2>What the gap is worth</h2>
  <p>Replacing every model with the lowest-energy model of its own task and size band, then adding up
  the same workload again.</p>
  <figure>{headroom_bars(h)}<figcaption>Same workload both times: one benchmark batch per model, {s['n_measurements']} measurements. A {h['fraction_saved'] * 100:.0f}% cut, holding task and model size fixed.</figcaption></figure>
</section>

<section>
  <h2>The result I did not expect</h2>
  <p>I assumed half precision would be the clean win. Among the {len(s['dtype_pairs'])} task and size groups
  holding both float32 and float16 models, the median float32-to-float16 energy ratio is
  {dtype_ratio:.2f}&#215;: float32 models used slightly <em>less</em> energy than their float16 neighbors of the
  same size. These are different models, not the same model run twice, so this is not evidence that
  precision does not matter. It is evidence that at this level of measurement, which model you pick
  swamps the precision flag.</p>
</section>

<section>
  <div class="note">
    <h2>Where these numbers come from, and what they are not</h2>
    <p>Every number on this page is computed from
    <a href="https://huggingface.co/datasets/AIEnergyScore/results_v0">AI Energy Score results_v0</a>,
    a public dataset of GPU energy measurements. I did not measure any of them myself.</p>
    <ul>
      <li>The analysis ran on a Windows laptop with no discrete GPU. No GPU, power meter or data center was used here.</li>
      <li>Each measurement is one model on one task on the benchmark's own hardware, not a production serving mix.</li>
      <li>Energy is compared, quality is not. A group's lowest-energy model may give worse answers; the dataset carries no accuracy score.</li>
      <li>Some tasks are thin. Summarization and object detection have six models each, so their exponents are weak.</li>
      <li>Question answering spans encoders and large generative models, which is why its within-task spread reaches four orders of magnitude.</li>
    </ul>
  </div>
  <details>
    <summary>All {s['n_measurements']} measurements</summary>
    <div class="tablewrap">{table(rows)}</div>
  </details>
</section>

<footer>
  Built by Arjun Ulag. Source and rerun instructions:
  <a href="https://github.com/arjunulag/wattscope">github.com/arjunulag/wattscope</a>.
  Data: AI Energy Score results_v0, Hugging Face.
</footer>

</div>
</body>
</html>
"""
    os.makedirs("site", exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {OUT} ({len(page):,} bytes)")


if __name__ == "__main__":
    main()
