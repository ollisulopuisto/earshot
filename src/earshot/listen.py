"""A listening page: every take of a comparison playing in sync.

    earshot listen out/kuuntelu

Numbers here disagree with each other on purpose, and the only thing that
settles a disagreement between them is an ear. An ear is easily fooled in
two ways this page exists to prevent:

* **Louder sounds better.** Every take is loudness-matched to the first one
  in its folder, measured on the loud part of the speech, and the match can
  be switched off to hear what the engine did to the level.
* **Restarting is not comparing.** A timbre difference is gone from memory
  in the second it takes to reload a player. All takes of a comparison are
  decoded up front and started together, and switching only moves a gain,
  so the switch lands mid-syllable.

A folder of WAV files is a comparison; the first file alphabetically is the
reference the others are matched to. An optional ``about.json`` beside them
names the comparison, says what to listen for, and labels the takes:

    {"title": "...", "listen_for": "...",
     "takes": {"02-dehum(50).wav": {"label": "...", "note": "..."}}}

The page is a single HTML file next to the folders and loads the audio by
relative path, so the same directory works opened locally and published.
"""

from __future__ import annotations

import hashlib
import html
import ipaddress
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from . import audio as audio_io
from .degrade import _speech_rms

# No 0/O, 1/I/L, or other pairs that are taken for each other when read out or typed.
SAMPLE_LETTERS = "234679ACDEFGHJKMNPQRTUVWXYZ"


def _sample_id(files: list[Path]) -> str:
    """Four letters that name this sound, the same on any page until the sound changes."""
    whole = hashlib.sha256()
    for path in files:
        whole.update(hashlib.sha256(path.read_bytes()).digest())
    number, letters = int.from_bytes(whole.digest()[:8], "big"), ""
    for _ in range(4):
        number, at = divmod(number, len(SAMPLE_LETTERS))
        letters += SAMPLE_LETTERS[at]
    return letters


def _level_db(x: np.ndarray, rate: int) -> float:
    if not np.any(x):
        return -120.0
    return 20 * np.log10(_speech_rms(np.asarray(x, dtype=np.float64), rate) + 1e-12)


def manifest(directory: Path) -> list[dict]:
    comparisons = []
    for folder in sorted(p for p in directory.iterdir() if p.is_dir()):
        files = sorted(folder.glob("*.wav"))
        if len(files) < 2:
            continue
        about = {}
        if (folder / "about.json").exists():
            about = json.loads((folder / "about.json").read_text(encoding="utf-8"))
        labels = about.get("takes", {})
        takes, reference = [], None
        for path in files:
            audio, rate = audio_io.read(path)
            level = _level_db(audio, rate)
            if reference is None:
                reference = level
            info = labels.get(path.name, {})
            takes.append({
                "file": f"{folder.name}/{path.name}",
                "label": info.get("label") or path.stem.split("-", 1)[-1],
                "note": info.get("note", ""),
                # Gain to bring this take to the reference's speech level,
                # capped so a take that is mostly silence is not blown up.
                "match_db": float(np.clip(reference - level, -24.0, 24.0)),
                "peak_db": float(20 * np.log10(np.max(np.abs(audio)) + 1e-12)),
            })
        comparisons.append({
            "id": folder.name,
            "sample": _sample_id(files),
            "title": about.get("title", folder.name),
            "listen_for": about.get("listen_for", ""),
            "takes": takes,
        })
    return comparisons


# What can be wrong with a take, on a page that asks for scores.
FAULTS = ("kurina", "sihinä", "metallinen", "tukkoinen", "kohina", "kaiku", "ääni muuttui",
          "jotain puuttuu")


def build(directory: Path, title: str = "Earshot-kuuntelu", intro: str = "",
          scores: bool = False) -> Path:
    """Write the page. With ``scores`` it asks where every take, the reference too, is beside
    the others and what is wrong with it, in place of the best and the worst."""
    directory = Path(directory)
    data = manifest(directory)
    page = TEMPLATE.replace("__TITLE__", html.escape(title))
    page = page.replace("__INTRO__", intro)
    # No "<" at all: "</script" in a label ends the script, and "<!--<script"
    # makes the browser read past the end of it.
    page = page.replace("__SCORES__", json.dumps(scores))
    page = page.replace("__FAULTS__", json.dumps(FAULTS, ensure_ascii=False))
    page = page.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c"))
    target = directory / "index.html"
    target.write_text(page, encoding="utf-8")
    return target


TEMPLATE = r"""<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>__TITLE__</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,700&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<style>
:root {
  --ground: #eaeeec;
  --surface: #ffffff;
  --sunk: #f3f6f4;
  --ink: #16201c;
  --muted: #56645e;
  --line: #cfd8d3;
  --accent: #2f6f5e;
  --accent-ink: #ffffff;
  --live: #c77d05;
  --live-soft: #fbefd9;
  --focus: #1f5fbf;
  --display: "Bricolage Grotesque", "Avenir Next", "Segoe UI", sans-serif;
  --body: "IBM Plex Sans", "Helvetica Neue", Arial, sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --ground: #101614;
    --surface: #18201d;
    --sunk: #131a17;
    --ink: #e3eae6;
    --muted: #93a39b;
    --line: #2b3632;
    --accent: #72b7a0;
    --accent-ink: #0e1512;
    --live: #eaa938;
    --live-soft: #3a2c12;
    --focus: #8ab4ff;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --ground: #101614;
  --surface: #18201d;
  --sunk: #131a17;
  --ink: #e3eae6;
  --muted: #93a39b;
  --line: #2b3632;
  --accent: #72b7a0;
  --accent-ink: #0e1512;
  --live: #eaa938;
  --live-soft: #3a2c12;
  --focus: #8ab4ff;
}
* { box-sizing: border-box; }
body {
  background: var(--ground);
  color: var(--ink);
  font: 15px/1.55 var(--body);
  padding: 0 16px;
  padding-block: 0 48px;
}
.wrap { max-width: 780px; margin: 0 auto; min-width: 0; }
html, body { overflow-x: hidden; }
header.top {
  position: sticky; top: env(safe-area-inset-top, 0px); z-index: 5;
  background: var(--ground);
  border-bottom: 1px solid var(--line);
  padding-block: 12px;
  display: flex; flex-wrap: wrap; gap: 8px 16px; align-items: center;
}
header.top h1 {
  font: 700 22px/1.1 var(--display); margin: 0; letter-spacing: -0.01em;
  flex: 1 1 200px;
}
.switches { display: flex; flex-wrap: wrap; gap: 6px; }
.switch {
  font: 500 12px/1 var(--mono); letter-spacing: 0.04em; text-transform: uppercase;
  border: 1px solid var(--line); background: var(--surface); color: var(--muted);
  padding: 8px 10px; border-radius: 4px; cursor: pointer;
}
.switch[aria-pressed="true"] { background: var(--accent); color: var(--accent-ink); border-color: var(--accent); }
.intro { color: var(--muted); max-width: 65ch; margin: 18px 0 8px; }
.intro p { margin: 0 0 10px; }
.keys { font: 12px/1.5 var(--mono); color: var(--muted); margin: 0 0 8px; }
section.cmp {
  background: var(--surface); border: 1px solid var(--line); border-radius: 6px;
  padding: 16px; margin-top: 18px;
}
section.cmp.playing { border-color: var(--live); }
.cmp h2 { font: 600 18px/1.25 var(--display); margin: 0 0 4px; text-wrap: balance; }
.cmp .for { color: var(--muted); margin: 0 0 12px; max-width: 65ch; }
.transport { display: flex; gap: 10px; align-items: center; margin-bottom: 12px; }
.play {
  flex: none; width: 44px; height: 44px; border-radius: 50%;
  border: none; background: var(--accent); color: var(--accent-ink);
  font: 600 16px/1 var(--mono); cursor: pointer;
}
.play[data-state="loading"] { opacity: 0.6; }
.bar {
  flex: 1; min-width: 0; height: 28px; position: relative; cursor: pointer;
  background: var(--sunk); border: 1px solid var(--line); border-radius: 4px; overflow: hidden;
}
.bar .fill { position: absolute; inset: 0 auto 0 0; width: 0; background: var(--live-soft); }
.bar .head { position: absolute; top: 0; bottom: 0; width: 2px; background: var(--live); left: 0; }
.time { flex: none; font: 12px/1 var(--mono); color: var(--muted); font-variant-numeric: tabular-nums; text-align: right; }
.takes { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(210px, 100%), 1fr)); gap: 8px; }
.take {
  text-align: left; cursor: pointer; font: inherit; color: inherit;
  border: 1px solid var(--line); background: var(--sunk); border-radius: 4px;
  padding: 9px 10px; display: grid; grid-template-columns: auto 1fr; gap: 2px 10px; align-items: baseline;
}
.take .n { font: 500 12px/1 var(--mono); color: var(--muted); grid-row: span 2; padding-top: 3px; }
.take .label { font-weight: 600; overflow-wrap: anywhere; }
.take .note { grid-column: 2; font-size: 13px; color: var(--muted); }
.take .gain { grid-column: 2; font: 11px/1.4 var(--mono); color: var(--muted); font-variant-numeric: tabular-nums; }
.take[aria-pressed="true"] { border-color: var(--live); background: var(--live-soft); }
.take[aria-pressed="true"] .n { color: var(--live); }
.row { display: grid; grid-template-columns: 1fr auto auto; gap: 4px; }
.pick {
  cursor: pointer; font: inherit; font-size: 12px; font-weight: 600; color: var(--muted);
  border: 1px solid var(--line); background: var(--sunk); border-radius: 4px; padding: 0 10px;
  min-width: 44px; min-height: 44px;
}
.pick[aria-pressed="true"] { background: var(--accent); color: var(--accent-ink); border-color: var(--accent); }
.pick.worst[aria-pressed="true"] { background: var(--live); color: var(--accent-ink); border-color: var(--live); }
.takes.placed { display: block; }
.placed .ends { display: flex; justify-content: space-between; margin: 4px 0 0 58px; font-size: 13px; color: var(--muted); }
.line { display: grid; grid-template-columns: 48px 1fr; column-gap: 10px; align-items: center; padding: 3px 0; }
.line input { width: 100%; height: 44px; margin: 0; accent-color: var(--accent); }
.line .unset { opacity: 0.4; }
.line .said { grid-column: 2; font-size: 13px; color: var(--muted); }
.letter, .fault {
  cursor: pointer; font: inherit; color: var(--ink); border: 1px solid var(--line);
  background: var(--sunk); border-radius: 4px; min-height: 44px;
}
.letter { font: 600 17px/1 var(--mono); }
.letter[aria-pressed="true"] { border-color: var(--live); background: var(--live-soft); color: var(--live); }
.marks { display: flex; flex-wrap: wrap; gap: 6px; border-top: 1px solid var(--line); margin-top: 10px; padding-top: 10px; }
.marks p { flex: 1 1 100%; margin: 0; font-size: 14px; color: var(--muted); }
.fault { font-size: 14px; padding: 0 12px; }
.fault[aria-pressed="true"] { background: var(--live); color: var(--accent-ink); border-color: var(--live); }
.saved { font-size: 12px; color: var(--muted); margin-top: 6px; min-height: 1em; }
.reveal { margin-top: 10px; }
button:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }
.err { color: var(--live); font-size: 13px; margin-top: 8px; }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>

<div class="wrap">
  <header class="top">
    <h1>__TITLE__</h1>
    <div class="switches">
      <button class="switch" id="sw-match" aria-pressed="true">Tasoitus</button>
      <button class="switch" id="sw-blind" aria-pressed="true">Sokko</button>
      <button class="switch" id="sw-loop" aria-pressed="true">Silmukka</button>
    </div>
  </header>
  <div class="intro">__INTRO__</div>
  <p class="keys">välilyönti soita/pysäytä · 1–9 vaihda ottoa · ←/→ 2 s taakse/eteen</p>
  <div id="list"></div>
</div>

<script>
const DATA = __DATA__;
const SCORES = __SCORES__;
const FAULTS = __FAULTS__;
const state = { match: true, blind: true, loop: true, active: null };
let ctx = null;

function store(key, value) { try { localStorage.setItem("earshot." + key, value); } catch (e) {} }
function recall(key) { try { return localStorage.getItem("earshot." + key); } catch (e) { return null; } }

function shuffle(n, seed) {
  const order = [...Array(n).keys()];
  let s = seed;
  for (let i = n - 1; i > 0; i--) {
    s = (s * 1103515245 + 12345) & 0x7fffffff;
    const j = s % (i + 1);
    [order[i], order[j]] = [order[j], order[i]];
  }
  return order;
}

function fmt(t) { const m = Math.floor(t / 60), s = (t % 60).toFixed(1).padStart(4, "0"); return m + ":" + s; }

class Comparison {
  constructor(cmp, index) {
    this.cmp = cmp; this.index = index; this.buffers = null; this.sources = [];
    this.gains = []; this.selected = 0; this.offset = 0; this.startedAt = 0;
    this.playing = false; this.revealed = false;
    this.picks = {};
    for (const kind of ["best", "worst"]) {
      const remembered = recall(kind + "." + cmp.id);
      this.picks[kind] = remembered === null ? null : Number(remembered);
    }
    // By the ID of the sound, so that another page's marks are never shown here.
    try { this.marks = JSON.parse(recall("marks." + cmp.sample)) || {}; } catch (e) { this.marks = {}; }
    // Blind order: the reference stays first, the rest are shuffled.
    const rest = shuffle(cmp.takes.length - 1, 7919 * (index + 3));
    this.order = [0, ...rest.map(i => i + 1)];
    this.el = document.createElement("section");
    this.el.className = "cmp";
    this.el.id = cmp.id.replace(/[^A-Za-z0-9._~-]/g, "-");
    this.el.innerHTML = `
      <h2></h2><p class="for"></p>
      <div class="transport">
        <button class="play" aria-label="Soita">▶</button>
        <div class="bar" role="slider" aria-label="Kohta" tabindex="0"><div class="fill"></div><div class="head"></div></div>
        <span class="time">0:00.0</span>
      </div>
      <div class="takes"></div>
      <p class="saved" aria-live="polite"></p>
      <button class="switch reveal" hidden>Paljasta nimet</button>
      <div class="err" hidden></div>`;
    this.el.querySelector("h2").textContent = cmp.sample + " · " + cmp.title;
    const why = this.el.querySelector(".for");
    const asked = cmp.takes.length === 2 ? "Onko otto A parempi vai huonompi kuin referenssi?" : "";
    why.textContent = [cmp.listen_for, asked].filter(Boolean).join(" "); why.hidden = !why.textContent;
    this.el.querySelector(".play").onclick = () => this.toggle();
    this.el.querySelector(".bar").onclick = (e) => {
      const r = e.currentTarget.getBoundingClientRect();
      this.seek(((e.clientX - r.left) / r.width) * this.duration());
    };
    this.el.querySelector(".reveal").onclick = () => { this.revealed = true; this.render(); };
    this.render();
  }
  duration() { return this.buffers ? Math.min(...this.buffers.map(b => b.duration)) : 0; }
  visibleOrder() { return state.blind && !this.revealed ? this.order : this.cmp.takes.map((_, i) => i); }
  // The letter is the take's place in the blind order, also when names are showing.
  sampleOf(takeIndex) {
    const pos = this.order.indexOf(takeIndex);
    return this.cmp.sample + "-" + (pos === 0 ? "R" : String.fromCharCode(64 + pos));
  }
  // A single take has nothing to be best of; it is better or worse than the reference.
  words() {
    const only = this.cmp.takes.length === 2;
    return { best: only ? "Parempi" : "Paras", worst: only ? "Huonompi" : "Huonoin" };
  }
  render() {
    const words = this.words();
    const box = this.el.querySelector(".takes");
    box.innerHTML = "";
    const blind = state.blind && !this.revealed;
    box.classList.toggle("placed", SCORES);
    if (SCORES) this.place(box, blind);
    else this.visibleOrder().forEach((takeIndex, pos) => {
      const t = this.cmp.takes[takeIndex];
      const b = document.createElement("button");
      b.className = "take";
      b.setAttribute("aria-pressed", String(takeIndex === this.selected));
      const name = blind ? (pos === 0 ? "Referenssi" : "Otto " + String.fromCharCode(64 + pos)) : t.label;
      const note = blind ? "" : t.note;
      const gain = state.match ? `tasoitus ${t.match_db >= 0 ? "+" : ""}${t.match_db.toFixed(1)} dB` : `huippu ${t.peak_db.toFixed(1)} dBFS`;
      b.innerHTML = `<span class="n">${pos + 1}</span><span class="label"></span><span class="note"></span><span class="gain"></span>`;
      b.querySelector(".label").textContent = name + " · " + this.sampleOf(takeIndex);
      b.querySelector(".note").textContent = note; b.querySelector(".note").hidden = !note;
      b.querySelector(".gain").textContent = gain;
      b.onclick = () => { this.select(takeIndex); if (!this.playing) this.play(); };
      const row = document.createElement("div");
      row.className = "row";
      const button = (kind, text) => {
        const pick = document.createElement("button");
        pick.className = "pick " + kind;
        pick.textContent = text;
        pick.setAttribute("aria-pressed", String(takeIndex === this.picks[kind]));
        pick.setAttribute("aria-label", text + ": " + name);
        pick.onclick = () => this.choose(kind, takeIndex, name, blind);
        return pick;
      };
      // The reference is the original before damage: best by definition.
      row.append(b);
      if (takeIndex !== 0) row.append(button("best", words.best), button("worst", words.worst));
      box.appendChild(row);
    });
    this.el.querySelector(".reveal").hidden = !(state.blind && !this.revealed);
  }
  // All takes on lines of one length under each other: where they are beside each other
  // says more than any number. An untouched line is no opinion.
  place(box, blind) {
    const nameOf = (i, pos) => !blind ? this.cmp.takes[i].label
      : pos === 0 ? "Referenssi" : "Otto " + String.fromCharCode(64 + pos);
    box.innerHTML = `<p class="ends"><span>huonompi</span><span>parempi</span></p>`;
    this.visibleOrder().forEach((takeIndex, pos) => {
      const mark = this.markOf(takeIndex), name = nameOf(takeIndex, pos);
      const line = document.createElement("div"), letter = document.createElement("button");
      const range = document.createElement("input"), said = document.createElement("span");
      line.className = "line";
      letter.className = "letter"; letter.textContent = this.sampleOf(takeIndex).slice(-1);
      letter.setAttribute("aria-label", "Soita: " + name);
      letter.setAttribute("aria-pressed", String(takeIndex === this.selected));
      letter.onclick = () => { this.select(takeIndex); if (!this.playing) this.play(); };
      Object.assign(range, { type: "range", min: 0, max: 100, step: 1, value: mark.score ?? 50 });
      range.setAttribute("aria-label", "Paikka: " + name);
      range.className = mark.score === undefined ? "unset" : "";
      range.oninput = () => { mark.score = Number(range.value); range.className = ""; };
      range.onchange = () => {
        mark.score = Number(range.value); this.keepMarks();
        this.send({ kind: "score", value: mark.score }, takeIndex, name, blind, "Paikka");
      };
      said.className = "said";
      said.textContent = [blind ? (pos === 0 ? "referenssi" : "") : name, ...Object.keys(mark.faults)].filter(Boolean).join(" · ");
      line.append(letter, range, said); box.append(line);
      if (takeIndex === this.selected) this.heard = [takeIndex, name];
    });
    box.append(this.faultsOf(...this.heard, blind));
  }
  markOf(takeIndex) { return this.marks[takeIndex] = this.marks[takeIndex] || { faults: {} }; }
  keepMarks() { store("marks." + this.cmp.sample, JSON.stringify(this.marks)); }
  // What is wrong, with the moment it was heard at.
  faultsOf(takeIndex, name, blind) {
    const mark = this.markOf(takeIndex);
    const el = document.createElement("div");
    el.className = "marks";
    const which = document.createElement("p");
    which.textContent = "Mikä vikana? " + name + " (valittu):";
    el.append(which);
    FAULTS.forEach(fault => {
      const b = document.createElement("button");
      b.className = "fault";
      const show = () => {
        const at = mark.faults[fault];
        b.setAttribute("aria-pressed", String(at !== undefined));
        b.textContent = fault + (typeof at === "number" ? " " + at.toFixed(1) + " s" : "");
      };
      b.onclick = () => {
        const on = mark.faults[fault] === undefined, sent = { kind: "tag", tag: fault, on: on };
        if (on) {
          const heard = this.selected === takeIndex && this.position() > 0;
          mark.faults[fault] = heard ? Math.round(this.position() * 10) / 10 : null;
          if (heard) sent.time = mark.faults[fault];
        } else delete mark.faults[fault];
        this.keepMarks(); this.render();
        this.send(sent, takeIndex, name, blind, fault);
      };
      show(); el.append(b);
    });
    return el;
  }
  // One pick per comparison, changeable. Sent to the server with the real
  // take behind the blind label and whether its name was showing, so a
  // pick made blind can be told from one made with names visible.
  async choose(kind, takeIndex, shownAs, blind) {
    this.picks[kind] = takeIndex; store(kind + "." + this.cmp.id, String(takeIndex)); this.render();
    await this.send({ kind: kind }, takeIndex, shownAs, blind, this.words()[kind]);
  }
  async send(mark, takeIndex, shownAs, blind, what) {
    const t = this.cmp.takes[takeIndex];
    const status = this.el.querySelector(".saved");
    try {
      const r = await fetch("vote", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ comparison: this.cmp.id, sample: this.sampleOf(takeIndex), file: t.file, label: t.label,
                               shown_as: shownAs, blind: blind, page: document.title, ...mark }) });
      status.textContent = r.ok ? what + " tallennettu." : what + " jäi vain tähän selaimeen (palvelin ei tallentanut).";
    } catch (e) {
      status.textContent = what + " jäi vain tähän selaimeen (palvelin ei tallentanut).";
    }
  }
  async load() {
    if (this.buffers) return;
    const btn = this.el.querySelector(".play");
    btn.dataset.state = "loading"; btn.textContent = "…";
    try {
      this.buffers = await Promise.all(this.cmp.takes.map(async t => {
        const res = await fetch(t.file);
        if (!res.ok) throw new Error(t.file + ": " + res.status);
        return await ctx.decodeAudioData(await res.arrayBuffer());
      }));
    } catch (e) {
      const err = this.el.querySelector(".err");
      err.hidden = false; err.textContent = "Äänen lataus epäonnistui: " + e.message;
      throw e;
    } finally { btn.dataset.state = ""; btn.textContent = "▶"; }
  }
  level(i) {
    const t = this.cmp.takes[i];
    const db = state.match ? t.match_db : 0;
    return i === this.selected ? Math.pow(10, db / 20) : 0;
  }
  async play() {
    if (!ctx) ctx = new (window.AudioContext || window.webkitAudioContext)();
    if (ctx.state === "suspended") await ctx.resume();
    if (state.active && state.active !== this) state.active.stop();
    await this.load();
    this.stopSources();
    const when = ctx.currentTime + 0.05;
    this.sources = this.buffers.map((buf, i) => {
      const src = ctx.createBufferSource(); src.buffer = buf;
      src.loop = state.loop; src.loopEnd = this.duration();
      const g = ctx.createGain(); g.gain.value = this.level(i);
      src.connect(g).connect(ctx.destination);
      src.start(when, this.offset % this.duration());
      this.gains[i] = g;
      return src;
    });
    this.sources[0].onended = () => { if (this.playing && !state.loop) { this.offset = 0; this.stop(); } };
    this.startedAt = when - this.offset; this.playing = true; state.active = this;
    this.el.classList.add("playing"); this.el.querySelector(".play").textContent = "■";
    this.tick();
  }
  position() {
    if (!this.playing) return this.offset;
    const d = this.duration(), t = ctx.currentTime - this.startedAt;
    return state.loop ? ((t % d) + d) % d : Math.min(t, d);
  }
  stopSources() { this.sources.forEach(s => { try { s.onended = null; s.stop(); } catch (e) {} }); this.sources = []; }
  stop() {
    if (this.playing) this.offset = this.position();
    this.stopSources(); this.playing = false;
    this.el.classList.remove("playing"); this.el.querySelector(".play").textContent = "▶";
    if (state.active === this) state.active = null;
  }
  toggle() { this.playing ? this.stop() : this.play(); }
  seek(t) { this.offset = Math.max(0, Math.min(t, this.duration() - 0.01)); if (this.playing) this.play(); else this.draw(); }
  select(i) {
    this.selected = i;
    if (this.playing) {
      const now = ctx.currentTime;
      this.gains.forEach((g, k) => { g.gain.cancelScheduledValues(now); g.gain.setTargetAtTime(this.level(k), now, 0.004); });
    }
    this.render();
  }
  draw() {
    const d = this.duration() || 1, p = this.position();
    this.el.querySelector(".fill").style.width = (100 * p / d) + "%";
    this.el.querySelector(".head").style.left = (100 * p / d) + "%";
    this.el.querySelector(".time").textContent = fmt(p) + " / " + fmt(this.duration());
  }
  tick() { this.draw(); if (this.playing) requestAnimationFrame(() => this.tick()); }
}

const views = DATA.map((c, i) => new Comparison(c, i));
views.forEach(v => document.getElementById("list").appendChild(v.el));

function bindSwitch(id, key, storeAs = key) {
  const el = document.getElementById(id);
  const saved = recall(storeAs);
  if (saved !== null) state[key] = saved === "1";
  el.setAttribute("aria-pressed", String(state[key]));
  el.onclick = () => {
    state[key] = !state[key]; store(storeAs, state[key] ? "1" : "0");
    el.setAttribute("aria-pressed", String(state[key]));
    views.forEach(v => { v.render(); if (v.playing && (key === "loop")) v.play(); if (v.playing && key === "match") v.select(v.selected); });
  };
}
// Blind is stored under a key no earlier page used, so a browser that
// remembered "off" before blind became the default starts blind once too.
bindSwitch("sw-match", "match"); bindSwitch("sw-blind", "blind", "blind-default-on"); bindSwitch("sw-loop", "loop");
views.forEach(v => v.render());

// One registry owns listening-page commands; focused controls keep their keys.
const LISTEN_SHORTCUTS = Object.freeze([
  {id: "toggle", code: "Space"},
  ...Array.from({length: 9}, (_, i) => ({id: "take", key: String(i + 1), index: i})),
  {id: "seek", key: "ArrowLeft", seconds: -2},
  {id: "seek", key: "ArrowRight", seconds: 2},
]);
function listeningShortcut(e) {
  if (e.defaultPrevented || e.isComposing || e.keyCode === 229 ||
      e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return null;
  const owned = el => Boolean(el?.isContentEditable || el?.closest?.(
    'input, textarea, select, [role="textbox"], [contenteditable]:not([contenteditable="false"])'));
  const targets = [e.target, e.composedPath?.()[0], document.activeElement];
  if (targets.some(owned)) return null;
  // Buttons/links own native activation, not listening arrows or take digits.
  if ((e.code === "Space" || e.key === "Enter") && targets.some(el =>
      el?.closest?.('button, a, [role="button"]'))) return null;
  if ([...document.querySelectorAll('dialog[open], [role="dialog"][aria-modal="true"]')]
      .some(el => el.getClientRects().length > 0)) return null;
  return LISTEN_SHORTCUTS.find(row => row.code ? row.code === e.code : row.key === e.key);
}
document.addEventListener("keydown", (e) => {
  const command = listeningShortcut(e);
  if (!command) return;
  const target = e.composedPath?.()[0] || e.target;
  const v = views.find(view => view.el?.contains(target) || view.el?.contains(document.activeElement))
    || state.active || views[0];
  if (!v) return;
  if (command.id === "take") {
    const order = v.visibleOrder();
    if (command.index >= order.length) return;
    e.preventDefault(); v.select(order[command.index]);
  } else if (command.id === "toggle") {
    e.preventDefault(); v.toggle();
  } else if (command.id === "seek") {
    e.preventDefault(); v.seek(v.position() + command.seconds);
  }
});
</script>
"""


# ------------------------------------------------------------------ votes

VOTE_LIMIT = 4096
VOTE_FIELDS = ("comparison", "file", "label", "shown_as", "blind")
MARKS = ("score", "tag")
KINDS = ("best", "worst", *MARKS)
# Seconds a connection may stay silent before its thread is freed.
SILENCE_S = 60
# `earshot votes` prints picks, and a terminal obeys these. Half a surrogate
# pair is not printed but cannot be written to the file either.
_UNPRINTABLE = re.compile("[\x00-\x1f\x7f-\x9f\ud800-\udfff]")


def _mark(vote: dict) -> dict | None:
    """What a score or a fault says, or None if it makes no sense."""
    value, on, time = vote.get("value"), vote.get("on"), vote.get("time")
    if vote["kind"] == "score":
        return {"value": value} if type(value) is int and 0 <= value <= 100 else None
    if vote.get("tag") not in FAULTS or type(on) is not bool:
        return None
    if time is None:
        return {"tag": vote["tag"], "on": on}
    sane = type(time) in (int, float) and 0 <= time < 86400  # never true of NaN
    return {"tag": vote["tag"], "on": on, "time": time} if sane else None


def _is_ours(header: str, host: str) -> bool:
    """Whether a Host header names this server rather than some website.

    A website can point its own name at 127.0.0.1 or at an address on the home
    network, and the browser then takes this server for that site and lets the
    site read the recordings (DNS rebinding). The header still says the site's
    name. An address, a name without dots and a ``.local`` name cannot belong to
    a website; any other name has to be the one the page is served under.
    """
    try:
        name = urlsplit(f"//{header}").hostname or ""
    except ValueError:
        return False
    if "." not in name or name.endswith(".local") or name == host.lower():
        return True
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


def serve(directory: Path, port: int = 8000, host: str = "127.0.0.1"):
    """Serve a listening set, and keep the takes picked as best.

    A plain file server cannot hear a pick, so this adds one endpoint:
    ``POST /vote`` appends the pick to ``votes.jsonl`` beside the page, with
    the real take behind the blind label and the time in UTC. Returns the
    server; the caller runs ``serve_forever``.

    Only this machine can open it unless ``host`` names another address: the
    takes are people's voices and there is no password.
    """
    import datetime
    import functools
    import http.server

    directory = Path(directory)
    log = directory / "votes.jsonl"

    class Handler(http.server.SimpleHTTPRequestHandler):
        timeout = SILENCE_S

        def parse_request(self):
            if not super().parse_request():
                return False
            if _is_ours(self.headers.get("Host") or "", host):
                return True
            self.send_error(403, "Open the page by its address, or serve it with --host NAME")
            return False

        def do_POST(self):
            if self.path.rstrip("/") != "/vote":
                self.send_error(404)
                return
            # A browser says which site a request comes from. Without this any
            # page the listener has open could put picks in the file.
            origin = self.headers.get("Origin")
            if origin and origin.partition("://")[2] != self.headers.get("Host"):
                self.send_error(403)
                return
            length = self.headers.get("Content-Length") or ""
            if not (length.isascii() and length.isdigit()):
                self.send_error(400)  # reading -1 bytes would wait for ever
                return
            length = int(length)
            if length > VOTE_LIMIT:
                self.send_error(413)
                return
            try:
                vote = json.loads(self.rfile.read(length))
                if not isinstance(vote, dict) or any(k not in vote for k in VOTE_FIELDS):
                    raise ValueError("missing fields")
                sent = {k: vote[k] for k in (*VOTE_FIELDS, "page", "sample") if k in vote}
                # A comparison that is a list would stop `votes` reading any pick.
                if any(not isinstance(v, bool if k == "blind" else str) for k, v in sent.items()):
                    raise ValueError("a field of the wrong kind")
            except ValueError:
                self.send_error(400)
                return
            kept = {k: _UNPRINTABLE.sub("", v) if k != "blind" else v for k, v in sent.items()}
            kept["kind"] = vote.get("kind") if vote.get("kind") in KINDS else "best"
            if kept["kind"] in MARKS:
                mark = _mark(vote)
                if mark is None:
                    self.send_error(400)
                    return
                kept.update(mark)
            kept["at"] = datetime.datetime.now(datetime.timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ")
            with open(log, "a", encoding="utf-8") as out:
                out.write(json.dumps(kept, ensure_ascii=False) + "\n")
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    handler = functools.partial(Handler, directory=str(directory))
    return http.server.ThreadingHTTPServer((host, port), handler)


def votes(directory: Path) -> list[dict]:
    """The latest best and worst pick per comparison and mark per take, with how many picks
    of that kind it took to get there. Picks from before the worst button
    existed carry no kind and count as best."""
    log = Path(directory) / "votes.jsonl"
    if not log.exists():
        return []
    latest: dict[tuple[str, ...], dict] = {}
    count: dict[tuple[str, ...], int] = {}
    for line in log.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        vote = json.loads(line)
        vote.setdefault("kind", "best")
        key = (vote["comparison"], vote["kind"])
        if vote["kind"] in MARKS:  # one for each take, and each fault
            key += (vote["file"], vote.get("tag", ""))
        count[key] = count.get(key, 0) + 1
        if key not in latest or vote.get("at", "") >= latest[key].get("at", ""):
            latest[key] = vote
    return [dict(latest[k], picks=count[k]) for k in sorted(latest)]
