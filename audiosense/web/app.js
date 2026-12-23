"use strict";
const $ = (id) => document.getElementById(id);
const RATE = 16000, COL_SEC = 0.05, BANDS = 64, CHUNK = 600, GUTTER = 104;
const NAMES = { ast: "Sound events", asr: "Speech", clap: "Emotion", diarization: "Speakers", pitch: "Pitch",
  rate: "Speaking rate", ast_partial: "Sound events, provisional", fusion: "Fusion", verdict: "Verdict", revision: "Verdict, judged again" };
const EMOTIONS = ["high_agitation", "stress", "pain", "agony", "despair", "cry"];
const SESSION_TEXT = { HAZARD: "Hazard", NO_HAZARD: "No hazard so far", UNKNOWN: "Unknown" };
const PHASES = { setup: "Ready to start", loading: "Loading models", live: "Live", draining: "Finishing the last bins", finished: "Finished" };

let S; // everything received so far
function reset() {
  S = { info: {}, sources: {}, bins: new Map(), rows: new Map(), words: [], tentative: [], asrUntil: 0, latency: {},
    partial: null, alarms: [], peaks: [], chunks: [], columns: 0, audioEnd: 0, frameAt: 0, speakers: [] };
}
reset();

// ---------------------------------------------------------------- helpers
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const clock = (t, digits = 0) => `${Math.floor(t / 60)}:${(t % 60).toFixed(digits).padStart(digits ? digits + 3 : 2, "0")}`;
const sec = (v) => (v == null ? "–" : v < 1 ? `${Math.round(v * 1000)} ms` : `${v.toFixed(1)} s`);
function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text != null) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}
const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));

let C, LUT;
function readTheme() {
  C = {};
  for (const n of ["surface", "ink", "ink-2", "grid", "axis", "pending", "series", "good", "warning", "critical", "unknown"]) C[n] = css(`--${n}`);
  const stops = [css("--surface"), css("--series"), css("--ramp-end")].map(hex);
  LUT = Array.from({ length: 256 }, (_, i) => {
    const x = (i / 255) * 2, a = stops[Math.min(1, Math.floor(x))], b = stops[Math.min(2, Math.floor(x) + 1)], f = x - Math.min(1, Math.floor(x));
    return a.map((v, j) => Math.round(v + (b[j] - v) * f));
  });
}
readTheme();
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { readTheme(); S.chunks.forEach(paintChunk); });

// ---------------------------------------------------------------- incoming data
function onAudio(buffer) {
  const [start, n] = new Uint32Array(buffer, 0, 2);
  const cols = new Uint8Array(buffer, 8, n * BANDS), pcm = new Int16Array(buffer.slice(8 + n * BANDS));
  const end = (start + pcm.length) / RATE;
  if (end <= S.audioEnd) return;
  const first = Math.round(start / RATE / COL_SEC), step = RATE * COL_SEC;
  for (let i = 0; i * step < pcm.length; i++) {
    let lo = 0, hi = 0;
    for (let j = i * step; j < Math.min(pcm.length, (i + 1) * step); j++) { if (pcm[j] < lo) lo = pcm[j]; if (pcm[j] > hi) hi = pcm[j]; }
    S.peaks[first + i] = [lo / 32768, hi / 32768];
  }
  for (let i = 0; i < n; i++) addColumn(first + i, cols.subarray(i * BANDS, (i + 1) * BANDS));
  S.audioEnd = end;
  S.frameAt = performance.now();
  play(pcm);
}
function addColumn(i, col) {
  const c = Math.floor(i / CHUNK);
  if (!S.chunks[c]) {
    const canvas = document.createElement("canvas");
    canvas.width = CHUNK; canvas.height = BANDS;
    S.chunks[c] = { canvas, ctx: canvas.getContext("2d"), data: new Uint8Array(CHUNK * BANDS) };
  }
  const chunk = S.chunks[c], x = i % CHUNK;
  chunk.data.set(col, x * BANDS);
  paintColumns(chunk, x, 1);
}
function paintColumns(chunk, x0, n) {
  const img = chunk.ctx.createImageData(n, BANDS);
  for (let x = 0; x < n; x++) for (let b = 0; b < BANDS; b++) {
    const [r, g, bl] = LUT[chunk.data[(x0 + x) * BANDS + b]], p = ((BANDS - 1 - b) * n + x) * 4;
    img.data[p] = r; img.data[p + 1] = g; img.data[p + 2] = bl; img.data[p + 3] = 255;
  }
  chunk.ctx.putImageData(img, x0, 0);
}
function paintChunk(chunk) { if (chunk) paintColumns(chunk, 0, CHUNK); }

function onResult(m) {
  if (!S.bins.has(m.bin)) S.bins.set(m.bin, {});
  S.bins.get(m.bin)[m.source] = m;
  if (m.source === "diarization") for (const [, , s] of m.data.segments || []) if (!S.speakers.includes(s)) { S.speakers.push(s); S.speakers.sort(); }
  if (m.lag != null) touch(m.source, m.lag);
}
function touch(source, lag) { (S.latency[source] ||= {}).now = lag; }

const handlers = {
  home(m) { showPage("home", m); showHome(); },
  batch(m) { showPage("batch", m); showBatch(m); },
  failed(m) { Object.assign(S.info, { phase: "finished", notice: `The run ended with an error: ${m.notice}` }); player.done = true; showInfo(); showLlm(); showRun(); showSession(m.session); },
  snapshot(m) {
    showPage("", null);
    reset();
    view.follow = true; say("");
    $("home-button").hidden = false;
    Object.assign(S, { info: m, sources: m.sources, words: m.words, tentative: m.tentative, asrUntil: m.asr_until });
    m.results.forEach(onResult);
    m.rows.forEach((r) => S.rows.set(r.bin, r));
    $("log").tBodies[0].replaceChildren();
    m.rows.forEach(showRow);
    mergeLatency(m.latency);
    showSetup(); showLlm(); showRuns(m.runs);
    showInfo(); showSession(m.session); showLatest(); showHealth(); showTranscript(); showSounds();
  },
  phase(m) {
    Object.assign(S.info, { phase: m.phase, stopped: m.stopped });
    showInfo(); showLlm(); showRun(); showSession(m.session); showRuns(m.runs);
  },
  hold() {}, // only the player follows it
  llm(m) {
    const field = $("setup").elements.llm;
    if (field.value === S.info.llm) field.value = m.llm;
    S.info.llm = m.llm; showLlm(`In use from ${clock(m.from)}.`); showRun();
  },
  source(m) { S.sources[m.source] = m; showHealth(); },
  result(m) { onResult(m); showHealth(); if (m.source === "ast") showSounds(); },
  partial(m) { S.partial = m; touch(m.source + "_partial", m.lag); showSounds(); },
  asr(m) {
    S.words.push(...m.final); S.tentative = m.tentative; S.asrUntil = m.done_until; S.info.language = m.language || S.info.language; S.info.language_sure = m.language_sure;
    touch("asr", m.lag); showHealth(); showInfo(); showTranscript();
  },
  session(m) { showSession(m.session); },
  row(m) {
    m.row.verdict ||= S.rows.get(m.row.bin)?.verdict; // corrected words that were sent before the verdict
    S.rows.set(m.row.bin, m.row); showRow(m.row);
    if (m.latency) mergeLatency(m.latency);
    if (m.session) { showSession(m.session); showLatest(); }
    showHealth();
  },
};
function mergeLatency(l) { for (const [s, d] of Object.entries(l)) Object.assign((S.latency[s] ||= {}), d, { now: d.lag?.last }); }

const apply = (m) => (m.type === "audio" ? onAudio(m.buffer) : handlers[m.type]?.(m));

// ---------------------------------------------------------------- replayed file
// Results are shown when the video reaches the moment they describe, and the
// video waits when the analysis has not got there yet.
const video = $("video");
const player = {
  on: false, free: false, stopped: false, want: true, waiting: true, ready: 0, done: false, head: 0, held: [], bins: new Set(),
  receive(m) {
    if (m.type === "row" && (m.row.verdict || S.info.llm === "off")) {
      this.bins.add(m.row.bin);
      while (this.bins.has(this.ready / S.info.bin_sec)) this.ready += S.info.bin_sec;
    }
    if (m.type === "hold") { this.want = !m.on; showPlayer(); showRun(); return; } // paused here or in another window
    if (m.type === "phase" && m.phase === "finished") { // a stopped run shows at once what it has
      Object.assign(this, { done: true, stopped: m.stopped });
      if (m.stopped) this.want = false;
      showLlm(); showRun();
    }
    const at = m.type === "phase" && m.phase !== "live" ? Infinity : m.at ?? m.audio_until;
    if (at == null) apply(m); else this.held.push({ at, m });
  },
  step() {
    if (!this.on) return;
    const t = video.currentTime, limit = this.done ? Infinity : this.ready;
    this.head = Math.max(this.head, t);
    if (t >= limit - 0.05) this.waiting = true;
    else if (limit >= t + 4) this.waiting = false; // a small cushion, so that it does not stutter
    const go = this.want && !this.waiting && !video.ended;
    if (!this.free) {
      if (go && video.paused) video.play().catch((e) => { if (e.name === "NotAllowedError" && !video.muted) { video.muted = true; showPlayer(); } });
      if (!go && !video.paused) video.pause();
      if (this.done) { this.free = true; showPlayer(); } // all is analyzed: the viewer can move about
    }
    const upTo = this.done && (this.stopped || video.ended) ? Infinity : this.head + 0.05;
    const due = this.held.filter((h) => h.at <= upTo).sort((a, b) => a.at - b.at);
    if (due.length) { this.held = this.held.filter((h) => h.at > upTo); due.forEach((h) => apply(h.m)); }
    $("buffering").hidden = !this.waiting || video.ended;
    $("buffering").textContent = waitingFor();
    const total = video.duration || 0, analyzed = this.done ? total : Math.min(this.ready, total || Infinity);
    $("progress").textContent = `${clock(t)} of ${clock(total)}, analyzed to ${clock(analyzed)}`;
  },
};
function waitingFor() {
  const all = Object.values(S.sources), ready = all.filter((s) => s.state !== "waiting" && s.state !== "loading").length;
  if (S.info.phase !== "loading" || ready === all.length) return "Waiting for the analysis…";
  return `Loading the models, ${ready} of ${all.length} ready. This takes about a minute, only the first time.`;
}
function startPlayer(url, preview) {
  const same = url && video.getAttribute("src") === url;
  Object.assign(player, { on: !!url && !preview, free: preview, stopped: false, want: true, ready: 0, done: false, head: 0, held: [], bins: new Set(), waiting: true });
  if (!same || !preview) video.pause();
  if (!url) { video.removeAttribute("src"); video.load(); } else if (!same) video.src = url; else if (!preview) video.currentTime = 0;
  $("player").hidden = !url; $("listen").hidden = !!url;
  document.body.classList.toggle("replay", !!url);
  if (same && video.error) giveUp(); else if (url) { $("screen").hidden = false; $("unplayable").hidden = true; showPlayer(); }
}
function showPlayer() { // the browser's own controls, except while the picture has to wait for the analysis
  video.controls = player.free;
  $("play").parentElement.hidden = player.free;
  if (player.free) $("buffering").hidden = true;
  $("play").textContent = player.want ? "Pause" : "Go on"; $("mute").textContent = video.muted ? "Unmute" : "Mute";
}
function giveUp() { // a format the browser cannot play: show the results as they come
  Object.assign(player, { on: false, free: true });
  $("screen").hidden = true; $("unplayable").hidden = false; showPlayer(); showRun();
  player.held.splice(0).forEach((h) => apply(h.m));
}
$("play").addEventListener("click", async () => { // the analysis pauses with the picture, and with it the paid requests
  player.want = !player.want; showPlayer(); showRun();
  const error = player.done ? "" : await order("/hold", { on: !player.want });
  if (error && !player.done) $("setup-error").textContent = `The analysis was not paused: ${error}`;
});
$("mute").addEventListener("click", () => { video.muted = !video.muted; showPlayer(); });
video.addEventListener("timeupdate", () => player.step()); // also runs while the tab is in the background
video.addEventListener("loadedmetadata", () => { $("screen").classList.toggle("sound-only", !video.videoWidth); showCostOfRun(); });
video.addEventListener("error", () => { if (video.getAttribute("src")) giveUp(); });

function connect() {
  const ws = new WebSocket(`ws://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onmessage = (e) => {
    const m = typeof e.data === "string" ? JSON.parse(e.data) : { type: "audio", buffer: e.data, at: new Uint32Array(e.data, 0, 1)[0] / RATE };
    if (["snapshot", "home", "batch"].includes(m.type)) startPlayer(m.type === "snapshot" ? m.media : "", m.phase === "setup");
    if (player.on) player.receive(m); else apply(m);
  };
  ws.onclose = () => {
    if (S.info.phase === "finished") $("subtitle").textContent = "Finished. The monitor has been closed.";
    else $("subtitle").textContent = "Connection to the monitor lost. What you see is no longer live. Reconnecting…";
    setTimeout(connect, 1500);
  };
}

// ---------------------------------------------------------------- panels
const heardLanguage = (i) => (i.language_sure !== false ? i.language : i.phase === "finished" ? `${i.language} (uncertain)` : `not clear yet, perhaps ${i.language}`);
function showInfo() {
  const i = S.info;
  $("notice").hidden = !i.notice; $("notice").textContent = `⚠ ${i.notice}`;
  $("name").textContent = i.name; $("placement").textContent = i.placement;
  showPolicyNow($("log").closest("section"), i.llm !== "off" && choice("context", i.context)?.policy, i.verdict_bins);
  $("home-button").textContent = !running() ? "Another video or folder" : "Stop, choose another";
  $("subtitle").textContent = [i.stopped && i.phase === "finished" ? "Stopped, results so far" : PHASES[i.phase], `policy: ${i.context}`, i.phase !== "setup" && `speech: ${choice("asr_engine", i.asr_engine)?.label.split(",")[0]}`, i.phase !== "setup" && i.llm !== "off" && `verdicts from ${binSpan(i.verdict_bins)}`, i.language && `language: ${heardLanguage(i)}`].filter(Boolean).join("  ·  ");
}
// ---------------------------------------------------------------- policy
const binSpan = (bins) => `${bins} bin${bins === 1 ? "" : "s"} (${2 * bins} s)`; // a bin is 2 s
function policyView(p) {
  const list = el("dl"), link = el("a", "Show full policy, as the model gets it");
  const share = `The whole session counts as hazardous when at least ${Math.round(100 * p.hazardous_from_share)}% of its bins do.`;
  for (const [title, text] of [...p.points, ["Whole session", share]]) list.append(el("dt", title), el("dd", text));
  Object.assign(link, { href: `/policy/${p.name}`, target: "_blank", rel: "noopener" });
  const parts = [list];
  if (!p.points.length) parts.unshift(el("p", "Nobody has written the main points of this policy yet."));
  if (p.limits.length) {
    const box = el("div", "⚠ What this app cannot do for this policy:", "muted"), limits = el("ul");
    limits.append(...p.limits.map((t) => el("li", t)));
    box.append(limits); parts.push(box);
  }
  return [...parts, link];
}
const looksFurther = (p, bins) => (bins < p.looks_back_bins ? `⚠ The policy “${p.name}” looks back up to ${2 * p.looks_back_bins} s. For that it needs at least ${p.looks_back_bins} bins.` : "");
function showPolicyNow(card, p, bins) { // stays reachable during a run and after it
  const box = card.querySelector(".policy-now"), key = `${p?.name} ${bins}`;
  box.hidden = !p;
  if (!p || box.dataset.key === key) return;
  box.dataset.key = key;
  const inside = el("div"), warning = looksFurther(p, bins);
  inside.append(...policyView(p));
  box.replaceChildren(el("summary", `Policy: ${p.name}. Each verdict is made from ${binSpan(bins)}, the current one last.`), ...(warning ? [el("p", warning)] : []), inside);
}
// ---------------------------------------------------------------- choices
const choice = (field, id) => S.info.choices?.[field].find((o) => o.id === id);
function fill(select, options, value) {
  select.replaceChildren(...options.map((o) => { const e = el("option", o.label); e.value = o.id; e.disabled = o.disabled; return e; }));
  select.value = value;
}
async function order(path, body) { // returns an error text, or ""
  try {
    const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    return r.ok ? "" : (await r.json()).detail || `Error ${r.status}`;
  } catch { return "The monitor does not answer."; }
}
function showSetup() {
  const on = S.info.phase === "setup", form = $("setup");
  document.body.classList.toggle("setup", on); form.hidden = false; $("clock").hidden = on;
  if (!S.info.media) $("listen").hidden = on;
  fillChoices(form);
  form.querySelector(".policy-box").open = on;
  $("setup-error").textContent = "";
  showRun();
}
// ---------------------------------------------------------------- run, stop, run again
const FIELDS = ["context", "verdict_bins", "language", "llm", "asr_engine", "gpu"];
const running = () => S.info.type === "snapshot" && !["setup", "finished"].includes(S.info.phase) && !player.done;
const label = (field, id) => choice(field, id)?.label.split(",")[0] ?? id;
const settingsText = (o) => [o.context, binSpan(o.verdict_bins), label("language", o.language), o.llm === "off" ? "no verdicts" : `verdicts by ${label("llm", o.llm)}`, label("asr_engine", o.asr_engine)].join(", ");
let stopping = false, runAfterStop = false;
function showRun() {
  if (S.info.type !== "snapshot") return;
  const i = S.info, f = $("setup").elements, used = { ...i, language: i.asked_language }, live = running();
  const changed = i.phase !== "setup" && FIELDS.some((x) => f[x].value !== String(used[x]));
  if (!live) stopping = false;
  document.body.classList.toggle("running", live);
  $("results-from").textContent = i.phase === "setup" ? `${i.media ? "Play it first if you like. " : ""}Nothing is analyzed or paid before you press Analyze.`
    : `${live && player.on && !player.want ? "Paused: nothing new is analyzed or sent. " : ""}${live ? "This run uses" : "Results are from"}: ${settingsText(used)}.${changed ? " The settings below are different and count from the next run." : ""}`;
  $("results-from").classList.toggle("changed", changed);
  $("run").textContent = live ? "Stop and run again" : i.phase === "setup" ? "Analyze" : "Run again";
  $("run").hidden = live && !changed; $("run").disabled = $("stop").disabled = stopping;
  $("stop").hidden = !live; $("stop").textContent = stopping ? "Stopping…" : "Stop";
  showCostOfRun();
  if (!live && runAfterStop) { runAfterStop = false; run(); }
}
function showCostOfRun() {
  const f = $("setup").elements, sec = video.duration, known = S.info.media && Number.isFinite(sec), parts = [];
  if (!f.llm) return;
  if (f.llm.value.startsWith("openai:")) parts.push(known ? `about ${Math.max(1, Math.floor((sec + 1.5) / 2))} requests to ${f.llm.value.slice(7)}, and up to ${f.asr_engine.value !== "openai" && f.language.value === "auto" ? "" : "half "}as many again where words are corrected later` : `one request to ${f.llm.value.slice(7)} every 2 s, and more where words are corrected later`);
  if (f.asr_engine.value === "openai") parts.push(known ? `${(sec / 60).toFixed(1)} minutes of audio for transcription` : "transcription by the minute");
  $("run-cost").textContent = parts.length ? `⚠ Paid, to OpenAI, for a whole run: ${parts.join("; ")}.` : "Nothing is sent to OpenAI and nothing is paid.";
}
async function run() {
  $("run").disabled = true;
  const error = await order("/start", Object.fromEntries(new FormData($("setup"))));
  $("run").disabled = false;
  $("setup-error").textContent = error;
}
async function stop(again) {
  stopping = true; runAfterStop = again; $("setup-error").textContent = "";
  showRun();
  const error = await order("/stop", {});
  if (error && running()) { stopping = runAfterStop = false; $("setup-error").textContent = error; showRun(); }
}
$("stop").addEventListener("click", () => stop(false));
function showRuns(runs = []) {
  $("runs").hidden = !runs.length;
  $("runs").querySelector("tbody").replaceChildren(...runs.map((r, n) => {
    const tr = el("tr"), c = r.counts, signs = r.state === "NO_HAZARD" && c.YES > 0, mark = el("td"), judged = r.bins - c.UNKNOWN;
    mark.dataset.state = r.bins ? (signs ? "SIGNS" : r.state) : "UNKNOWN";
    const box = el("span", null, "mark");
    box.append(el("span", null, "icon"), !r.bins ? "No verdicts" : signs ? "Some hazard signs" : r.state === "NO_HAZARD" ? "No hazard" : SESSION_TEXT[r.state]);
    mark.append(box);
    const heard = r.language === "auto" && r.language_heard ? `Auto: ${label("language", r.language_heard)}${r.language_certain === false ? " (uncertain)" : ""}` : label("language", r.language);
    tr.append(el("td", n + 1), el("td", r.context), el("td", r.verdict_bins), el("td", heard), el("td", r.models.join(", ") || "–"),
      el("td", clock(r.seconds) + (r.stopped ? ", stopped" : "")),
      el("td", r.bins ? `${c.YES} of ${judged} (${Math.round(100 * r.ratio)}%)${c.UNSURE ? `, ${c.UNSURE} unsure` : ""}${c.UNKNOWN ? `, ${c.UNKNOWN} unknown` : ""}` : "–"),
      el("td", r.alarms.map((a) => `${clock(a.start)}–${a.end == null ? "end" : clock(a.end)}`).join(", ") || "none"), mark);
    tr.title = `Speech by ${label("asr_engine", r.asr_engine)}. Files in runs/${r.folder}`;
    return tr;
  }));
}
function fillChoices(form) {
  const i = S.info, now = { asr_engine: i.asr_engine, language: i.asked_language, llm: i.llm, context: i.context, gpu: i.gpu };
  form.querySelector(".choices").replaceChildren($("choices").content.cloneNode(true));
  form.elements.verdict_bins.value = i.verdict_bins;
  for (const [field, value] of Object.entries(now)) fill(form.elements[field], i.choices[field], value);
  showNotes(form);
}
function showNotes(form) {
  form.querySelector(".notes").replaceChildren(...["asr_engine", "llm", "gpu"].map((f) => choice(f, form.elements[f].value)).filter((o) => o?.note)
    .map((o) => el("p", `⚠ ${o.label.split(",")[0]}: ${o.note}`)));
  const box = form.querySelector(".policy"), p = choice("context", form.elements.context.value).policy;
  if (box.dataset.name !== p.name) { box.dataset.name = p.name; box.replaceChildren(...policyView(p)); }
  showBins(form);
}
function showBins(form) {
  const field = form.elements.verdict_bins, bins = field.valueAsNumber, p = choice("context", form.elements.context.value).policy;
  form.querySelector(".bins-time").textContent = field.validity.valid ? `= ${2 * bins} s` : `a whole number from ${field.min} to ${field.max}`;
  form.querySelector(".bins-note").textContent = !field.validity.valid ? "" : [looksFurther(p, bins),
    bins > 5 && "With many bins an event stays in view after it has ended, so later bins can still be judged hazardous. That raises the hazardous share and can hold the live alarm on."].filter(Boolean).join(" ");
}
$("setup").addEventListener("change", (e) => { showNotes(e.currentTarget); showRun(); });
for (const id of ["setup", "plan"]) $(id).addEventListener("input", (e) => { if (e.target.name === "verdict_bins") { showBins(e.currentTarget); if (id === "setup") showRun(); } });
$("setup").addEventListener("submit", (e) => { e.preventDefault(); if (running()) stop(true); else run(); });
function showLlm(message = "") {
  const i = S.info, on = !["setup", "finished"].includes(i.phase) && i.llm !== "off" && !player.done;
  $("llm-form").hidden = !on;
  if (!on) return;
  fill($("llm"), i.choices.llm.filter((o) => o.id !== "off"), i.llm);
  $("llm-use").hidden = true;
  $("llm-note").textContent = [message, choice("llm", i.llm)?.note].filter(Boolean).join(" ");
}
$("llm").addEventListener("change", () => { // nothing is sent anywhere before the button is pressed
  const o = choice("llm", $("llm").value);
  $("llm-use").hidden = o.id === S.info.llm;
  $("llm-note").textContent = o.note || (o.id === S.info.llm ? "" : "A local model takes the GPU memory that the other models leave free. "
    + "If that is too little, part of it runs on the CPU and verdicts are slower; the next run makes room for it.");
});
$("llm-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const error = await order("/llm", { llm: $("llm").value });
  if (error) $("llm-note").textContent = `Not changed: ${error}`;
});

// ---------------------------------------------------------------- first page, dropped videos and folders
let plan = null; // the folder as the monitor found it
function showPage(page, m) {
  for (const p of ["home", "batch"]) { document.body.classList.toggle(p, p === page); $(p).hidden = p !== page; }
  if (!page) return;
  reset();
  S.info = m;
  document.body.classList.remove("setup", "running");
  for (const id of ["setup", "clock", "listen", "llm-form"]) $(id).hidden = true;
  $("name").textContent = "Audio hazard monitor";
  $("notice").hidden = !m.notice; $("notice").textContent = `⚠ ${m.notice}`;
  $("home-button").hidden = page === "home" || m.running;
  $("home-button").textContent = "Another video or folder";
}
function showHome() {
  $("subtitle").textContent = "Choose what to analyze";
  plan = null; $("plan").hidden = $("subfolders").hidden = true; $("folder-error").textContent = "";
}
async function ask(path, body = {}) { // {error} or the answer
  try {
    const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }), m = await r.json();
    return r.ok ? m : { error: m.detail || `Error ${r.status}` };
  } catch { return { error: "The monitor does not answer." }; }
}
async function look() {
  plan = null; $("plan").hidden = $("subfolders").hidden = true; $("folder-error").textContent = "";
  const m = await ask("/folder/check", { folder: $("folder-path").value });
  if (m.error) { $("folder-error").textContent = m.error; return; }
  showSubfolders(m);
  if (!m.items.length) return;
  plan = m;
  $("plan").hidden = false;
  $("plan").querySelector("tbody").replaceChildren(...m.items.map((i, n) => {
    const tr = el("tr"), box = el("input"), tick = el("td"), name = el("td"), label = el("label", i.file);
    Object.assign(box, { type: "checkbox", id: `file-${n}`, checked: i.status !== "skip", disabled: i.status === "skip" });
    label.htmlFor = box.id; tick.append(box); name.append(label);
    tr.append(tick, name, el("td", i.duration ? clock(i.duration) : "–"), el("td", i.status === "skip" ? "none" : i.output),
      el("td", i.status === "ready" ? i.detail : `⚠ ${i.status === "skip" ? "Skipped" : "Only an error entry"}: ${i.detail}`));
    return tr;
  }));
  fillChoices($("plan")); showCost();
}
function showSubfolders(m) {
  const box = $("subfolders"), many = 20, none = m.items.length ? "" : `⚠ There are no videos or recordings directly in ${m.folder}. `;
  box.hidden = !none && !m.subfolders.length;
  box.querySelector("p").textContent = none + (!m.subfolders.length ? "Its subfolders have none either." : none ? "Did you mean one of its subfolders?"
    : "Subfolders are not searched. To use one of them instead:") + (m.subfolders.length > many ? ` These are the first ${many} of ${m.subfolders.length}.` : "");
  box.querySelector(".row").replaceChildren(...m.subfolders.slice(0, many).map((d) => {
    const b = el("button", d.label);
    b.type = "button"; b.addEventListener("click", () => { $("folder-path").value = d.path; look(); });
    return b;
  }));
}
const ticks = () => [...$("plan").querySelectorAll("tbody input")];
const chosen = () => { const t = ticks(); return plan.items.filter((_, n) => t[n].checked); };
function showCost() {
  const files = chosen(), good = files.filter((i) => i.status === "ready"), sum = (key) => good.reduce((a, i) => a + i[key], 0);
  const many = (n) => `${n} file${n === 1 ? "" : "s"}`, offered = plan.items.filter((i) => i.status !== "skip").length;
  $("plan-title").textContent = `${files.length} of ${many(plan.items.length)} chosen, ${clock(sum("duration"))} in all`;
  $("plan-all").checked = files.length > 0 && files.length === offered;
  $("plan-all").indeterminate = files.length > 0 && files.length < offered; $("plan-all").disabled = !offered;
  ticks().forEach((t) => t.closest("tr").classList.toggle("off", !t.checked));
  const f = $("plan").elements, parts = [], paidLlm = f.llm.value.startsWith("openai:"), paidAsr = f.asr_engine.value === "openai";
  if (paidLlm) parts.push(`about ${sum("bins")} requests to ${f.llm.value.slice(7)}, and up to ${!paidAsr && f.language.value === "auto" ? "" : "half "}as many again where words are corrected later`);
  if (paidAsr) parts.push(`${(sum("duration") / 60).toFixed(1)} minutes of audio for transcription`);
  $("plan-cost").textContent = parts.length ? `⚠ Paid, to OpenAI: ${parts.join("; ")}.` : "Nothing is sent to OpenAI and nothing is paid.";
  const b = $("plan").querySelector("button.primary");
  b.textContent = !files.length ? "Choose at least one file" : !good.length ? "Write only the error entries" : `${parts.length ? "Start and pay for" : "Start"} ${many(good.length)}`;
  b.disabled = !files.length;
}
$("folder").addEventListener("submit", (e) => { e.preventDefault(); look(); });
$("folder-path").addEventListener("input", () => { plan = null; $("plan").hidden = $("subfolders").hidden = true; });
$("pick").addEventListener("click", async () => {
  $("pick").disabled = true; $("folder-error").textContent = "The folder window is open. It may be behind the browser.";
  const m = await ask("/folder/pick");
  $("pick").disabled = false; $("folder-error").textContent = m.error || "";
  if (m.folder) { $("folder-path").value = m.folder; look(); }
});
$("plan-all").addEventListener("change", (e) => { ticks().forEach((t) => { if (!t.disabled) t.checked = e.target.checked; }); });
$("plan").addEventListener("change", (e) => { showNotes(e.currentTarget); showCost(); });
$("plan").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("plan-error").textContent = (await ask("/batch", { ...Object.fromEntries(new FormData(e.target)), plan: plan.plan, files: chosen().map((i) => i.file) })).error || "";
});
$("home-button").addEventListener("click", async () => {
  $("home-button").disabled = true;
  const wasRunning = running(), m = await ask("/home");
  $("home-button").disabled = false;
  if (m.error) say(`⚠ ${m.error}`); else if (running && S.info.type === "snapshot") $("subtitle").textContent = "Stopping. What was heard so far is being saved…";
});

const STATES = { ready: "Waiting", bad: "Cannot be analyzed", skip: "Skipped", running: "Running", done: "Done", error: "Error", stopped: "Stopped" };
function showBatch(m) {
  const over = (i) => !["ready", "running"].includes(i.status), items = m.items.filter((i) => i.status !== "skip"), total = items.reduce((a, i) => a + i.duration, 0) || 1;
  const done = items.filter(over).reduce((a, i) => a + i.duration, 0), n = items.filter((i) => over(i) && i.status !== "bad").length, now = m.now;
  const current = m.items.find((i) => i.status === "running");
  $("subtitle").textContent = m.running ? (m.stopping ? "Stopping" : "Batch running") : "Batch ended";
  $("batch-title").textContent = `${m.folder}: ${n} of ${items.length} files`;
  $("batch-stop").hidden = !m.running; $("batch-stop").disabled = m.stopping;
  $("batch-now").textContent = !current ? "" : now?.phase === "loading" || !now ? `${current.file}: loading models`
    : `${current.file}: ${clock(now.heard)} of ${clock(current.duration)}, ${now.yes} hazardous bin${now.yes === 1 ? "" : "s"} so far`;
  $("batch-bar").value = m.running ? Math.min(1, (done + (current && now ? Math.min(now.heard, current.duration) : 0)) / total) : 1;
  $("batch-bar").hidden = !m.running;
  $("notice").hidden = !now?.notice; $("notice").textContent = `⚠ ${now?.notice}`;
  $("batch").querySelector("tbody").replaceChildren(...m.items.map((i) => {
    const tr = el("tr"), v = i.verdict, mark = el("td"), c = v?.counts;
    if (v) {
      const signs = v.state === "NO_HAZARD" && c.YES > 0;
      mark.dataset.state = signs ? "SIGNS" : v.state;
      const box = el("span", null, "mark"); box.append(el("span", null, "icon"), signs ? "Some hazard signs" : v.state === "NO_HAZARD" ? "No hazard" : SESSION_TEXT[v.state]);
      mark.append(box);
    }
    tr.append(el("td", i.file), el("td", STATES[i.status]), mark,
      el("td", v ? `${c.YES} of ${v.bins}${c.UNSURE ? `, ${c.UNSURE} unsure` : ""}${c.UNKNOWN ? `, ${c.UNKNOWN} unknown` : ""}` : ""),
      el("td", v ? v.alarm_periods.map((a) => `${clock(a.start)}–${a.end == null ? "end" : clock(a.end)}`).join(", ") || "none" : ""),
      el("td", [["done", "error"].includes(i.status) && !i.detail.startsWith("the JSON") && i.output, i.detail].filter(Boolean).join(". ")));
    return tr;
  }));
  $("batch-settings").textContent = m.settings; $("batch-placement").textContent = m.placement;
  showPolicyNow($("batch"), m.policy, m.verdict_bins);
}
$("batch-stop").addEventListener("click", () => ask("/batch/stop"));

function say(text) { $("upload").textContent = text; $("upload").hidden = !text; }
let sending = false;
function openVideo(files) {
  if (!files.length || sending) return;
  if (files.length > 1) return say("⚠ Drop one video at a time. For several, use a folder.");
  if (S.info.type === "batch" ? S.info.running : running()) return say("⚠ Something is still running. Stop it first.");
  const file = files[0], r = new XMLHttpRequest(); // fetch does not tell how far an upload is
  sending = true;
  say(`Opening ${file.name}…`);
  r.open("POST", "/upload");
  r.setRequestHeader("X-File-Name", encodeURIComponent(file.name));
  r.upload.onprogress = (e) => say(`Opening ${file.name}… ${Math.round((e.loaded / e.total) * 100)}%`);
  r.onloadend = () => {
    sending = false;
    let detail = "the monitor does not answer, or this is a folder and not a video";
    try { detail = JSON.parse(r.responseText).detail || detail; } catch { /* no answer */ }
    say(r.status === 200 ? "" : `⚠ ${file.name} was not opened: ${detail}`);
  };
  r.send(file);
}
const carriesFiles = (e) => e.dataTransfer?.types.includes("Files");
// On the whole window: otherwise a near miss makes the browser leave the page and play the file.
addEventListener("dragover", (e) => { if (carriesFiles(e)) { e.preventDefault(); $("dropping").hidden = false; } });
addEventListener("dragleave", (e) => { if (!e.relatedTarget) $("dropping").hidden = true; });
addEventListener("drop", (e) => { if (!carriesFiles(e)) return; e.preventDefault(); $("dropping").hidden = true; openVideo([...e.dataTransfer.files]); });
$("browse").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", () => { openVideo([...$("file").files]); $("file").value = ""; });

const ALARM_TEXT = { ALARM: "ALARM", NO_ALARM: "No alarm", CANNOT_JUDGE: "Cannot judge" };
function showAlarm(a, bins) {
  S.alarms = a.alarms;
  $("alarm").hidden = S.info.phase === "setup" || S.info.llm === "off";
  const over = S.info.phase === "finished", label = bins ? ALARM_TEXT[a.state] : "Waiting", current = a.alarms.find((x) => x.end == null);
  $("alarm").dataset.state = bins ? a.state : "WAIT";
  if ($("alarm-label").textContent !== label) $("alarm-label").textContent = label; // announced once, not at every bin
  $("alarm-detail").textContent = `${current ? `${over ? "On at the end, since" : "Since"} ${clock(current.start)}. ` : ""}`
    + `${a.yes} of the last ${Math.min(bins, a.window)} verdicts are hazardous. The alarm is on from ${a.needed} of ${a.window}.`;
  const past = a.alarms.filter((x) => x.end != null).map((x) => `${clock(x.start)}–${clock(x.end)}`);
  $("alarm-past").textContent = past.length ? `Earlier alarms: ${past.join(", ")}` : "";
}
function showSession(s) {
  showAlarm(s.alarm, s.bins);
  const waiting = !s.bins;
  // Hazardous bins below the alarm level must not look like an all-clear.
  const signs = !waiting && s.state === "NO_HAZARD" && s.counts.YES > 0;
  $("session").dataset.state = waiting ? "WAIT" : signs ? "SIGNS" : s.state;
  $("session-label").textContent = waiting ? "Waiting" : signs ? "Some hazard signs" : S.info.phase === "finished" && s.state === "NO_HAZARD" ? "No hazard" : SESSION_TEXT[s.state];
  const c = s.counts, judged = s.bins - c.UNKNOWN;
  $("session-detail").textContent = waiting ? "No bins judged yet"
    : `${c.YES} of ${judged} judged bins hazardous (${Math.round(s.ratio * 100)}%, a hazardous session from ${Math.round(s.threshold * 100)}%)`
      + (s.first_yes != null ? `, first at ${clock(s.first_yes)}` : "") + (c.UNSURE ? `. ${c.UNSURE} unsure` : "") + (c.UNKNOWN ? `. ${c.UNKNOWN} unknown` : "")
      + (s.models.length > 1 ? `. Mixes verdicts of ${s.models.join(" and ")}` : "");
}
function showLatest() {
  const r = [...S.rows.values()].filter((x) => x.verdict).sort((a, b) => b.bin - a.bin)[0];
  if (!r) { $("latest").dataset.state = "WAIT"; $("latest-label").textContent = "Waiting"; $("latest-text").textContent = $("latest-time").textContent = ""; return; }
  $("latest").dataset.state = r.verdict.label;
  $("latest-label").textContent = r.verdict.label;
  $("latest-text").replaceChildren(reason(r.verdict), ...remarks(r.verdict));
  $("latest-time").textContent = `${clock(r.t0)}–${clock(r.t1)}, ${sec(r.verdict.lag)} after the bin ended, by ${r.verdict.model}`;
}
const remarks = (v) => [
  v.first && `↻ Judged again at ${clock(v.revised_at)}, after its words were corrected. The first verdict was ${v.first.label}: ${reason(v.first)}`,
  v.revision_failed && `⚠ Its words were corrected later, but judging again failed at ${clock(v.revision_failed_at)}: ${v.revision_failed}`,
  v.unheard?.length && `⚠ Quotes words that were not heard: ${v.unheard.map((q) => `“${q}”`).join(", ")}.` + (v.label === "UNSURE" && v.answer !== "UNSURE" ? ` The model said ${v.answer}; counted as unsure.` : ""),
  v.unheard_sounds?.length && `⚠ Mentions sounds not in the evidence: ${v.unheard_sounds.join(", ")}.`,
].filter(Boolean).map((t) => el("div", t, "unheard"));
const reason = (v) => v.text.replace(/^\W*(YES|NO)\b[\s\-–—:,.]*/i, "") || v.text;

function showTranscript() {
  const recent = S.words.filter((w) => w.end > S.asrUntil - 20), text = (list) => list.map((w) => w.word.trim()).join(" ");
  $("transcript").replaceChildren(text(recent) + " ", el("span", text(S.tentative)));
  if (!recent.length && !S.tentative.length) $("transcript").replaceChildren(el("span", has("asr") ? "No words in the last 20 s" : "Speech recognition is off"));
}

function showSounds() {
  const last = Math.max(-1, ...[...S.bins].filter(([, b]) => b.ast?.data.top3).map(([k]) => k)), p = S.partial;
  const provisional = p && p.audio_until > (last + 1) * S.info.bin_sec;
  const tags = provisional ? p.data.top3 : S.bins.get(last)?.ast.data.top3;
  $("sounds").textContent = tags ? `Sounds: ${tags.join(", ")}` : "";
  $("sounds").classList.toggle("final", !provisional);
}

function showHealth() {
  const order = ["ast", "asr", "clap", "diarization", "pitch", "rate"].filter((s) => S.sources[s]).concat(["ast_partial", "fusion", "verdict", "revision"].filter((s) => S.latency[s]));
  $("health").tBodies[0].replaceChildren(...order.map((s) => {
    const tr = el("tr"), src = S.sources[s], l = S.latency[s] || {};
    const state = src ? src.state : "ready";
    tr.append(el("td", NAMES[s]), el("td", state === "failed" || state === "error" ? `⚠ ${state}` : state, state === "failed" || state === "error" ? "bad" : ""),
      el("td", src?.device || "", src?.device?.includes("failed") ? "bad" : ""),
      el("td", sec(l.now)), el("td", sec(l.lag?.p95)), el("td", sec(l.proc?.p50)));
    if (src?.detail) tr.title = src.detail;
    return tr;
  }));
}
function showRow(r) {
  const body = $("log").tBodies[0];
  let tr = body.querySelector(`tr[data-bin="${r.bin}"]`);
  if (!tr) { tr = el("tr"); tr.dataset.bin = r.bin; body.prepend(tr); }
  const evidence = el("td", r.cells.filter(Boolean).join("  |  "));
  const missing = Object.entries(r.sources).filter(([, s]) => !["ok", "gated"].includes(s)).map(([n, s]) => `${NAMES[n]}: ${s}`);
  if (missing.length) evidence.append(el("div", `Missing at decision time – ${missing.join(", ")}`, "missing"));
  const verdict = el("td", null, "verdict");
  if (r.verdict) { tr.dataset.state = r.verdict.label; verdict.append(el("span", null, "icon"), r.verdict.label); }
  else verdict.textContent = "…";
  const why = el("td");
  if (r.verdict) why.append(reason(r.verdict), ...remarks(r.verdict), el("div", r.verdict.model, "missing"));
  tr.replaceChildren(el("td", `${clock(r.t0)}–${clock(r.t1)}`), evidence, verdict, why, el("td", r.verdict ? sec(r.verdict.lag) : ""));
}

// ---------------------------------------------------------------- timeline
const canvas = $("tracks"), ctx = canvas.getContext("2d");
let view = { follow: true, end: 0 }, hover = null, drag = null;
const span = () => +$("span").value;
const now = () => player.on ? Math.min(S.audioEnd, player.head) : S.info.phase === "live" && S.frameAt ? S.audioEnd + Math.min(0.15, (performance.now() - S.frameAt) / 1000) : S.audioEnd;
const has = (s) => s in S.sources;

function layout() {
  const lanes = Math.max(2, Math.min(8, S.speakers.length));
  return [["alarm", "Alarm", 10, S.info.llm !== "off"], ["verdict", "Verdict", 24, true], ["wave", "Audio", 54, true], ["spec", "Spectrum", 84, true], ["ast", NAMES.ast, 57, has("ast")],
    ["asr", NAMES.asr, 14, has("asr")], ["clap", NAMES.clap, EMOTIONS.length * 14, has("clap")], ["pitch", NAMES.pitch, 64, has("pitch")],
    ["diarization", NAMES.diarization, lanes * 14, has("diarization")]].filter((t) => t[3]);
}
function analyzedUntil(source) {
  if (source === "asr") return S.asrUntil;
  let k = -1;
  for (const [bin, r] of S.bins) if (r[source] && bin > k) k = bin;
  return (k + 1) * S.info.bin_sec;
}
function fit(text, width) {
  if (ctx.measureText(text).width <= width) return text;
  while (text && ctx.measureText(text + "…").width > width) text = text.slice(0, -1);
  return text ? text + "…" : "";
}

function draw() {
  requestAnimationFrame(draw);
  player.step();
  $("clock").textContent = clock(now(), 1);
  const tracks = layout(), GAP = 12, height = tracks.reduce((h, t) => h + t[2] + GAP, 0) + 18;
  const w = canvas.clientWidth, dpr = devicePixelRatio || 1;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(height * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(height * dpr); canvas.style.height = `${height}px`;
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, height);
  const T = span(), end = view.follow ? Math.max(T, now()) : view.end, t0 = end - T, pw = w - GUTTER;
  const X = (t) => GUTTER + ((t - t0) / T) * pw;
  const bin = S.info.bin_sec || 2, k0 = Math.floor(t0 / bin), k1 = Math.ceil(end / bin);
  $("live").hidden = view.follow;

  const tickStep = T <= 60 ? 10 : T <= 120 ? 20 : 60;
  ctx.font = "11px system-ui, sans-serif"; ctx.textBaseline = "middle"; ctx.textAlign = "center";
  for (let t = Math.ceil(t0 / tickStep) * tickStep; t <= end; t += tickStep) {
    ctx.fillStyle = C.grid; ctx.fillRect(Math.round(X(t)), 0, 1, height - 18);
    ctx.fillStyle = C["ink-2"]; ctx.fillText(clock(t), Math.min(w - 14, X(t)), height - 8);
  }
  let y = 0;
  for (const [key, label, h] of tracks) {
    ctx.textAlign = "left"; ctx.fillStyle = C.ink; ctx.font = "600 12px system-ui, sans-serif";
    ctx.fillText(label, 0, y + 8);
    ctx.save(); ctx.beginPath(); ctx.rect(GUTTER, y - 1, pw, h + 2); ctx.clip();
    if (key in S.sources) { const a = X(analyzedUntil(key)); ctx.fillStyle = C.pending; ctx.fillRect(a, y, X(now()) - a, h); }
    ctx.font = "11px system-ui, sans-serif";
    painters[key](y, h, X, k0, k1, bin, t0, end);
    ctx.restore();
    gutter[key]?.(y, h);
    y += h + GAP;
  }
  if (hover) {
    ctx.fillStyle = C["ink-2"]; ctx.fillRect(hover.x, 0, 1, height - 18);
    showTip(t0 + ((hover.x - GUTTER) / pw) * T, bin);
  }
}
const small = (text, y) => { ctx.font = "10px system-ui, sans-serif"; ctx.fillStyle = C["ink-2"]; ctx.textAlign = "right"; ctx.fillText(text, GUTTER - 6, y); };
const gutter = {
  clap(y) { EMOTIONS.forEach((e, i) => small(i ? e.replace("high_", "") : "", y + i * 14 + 7)); small("agitation", y + 7); },
  pitch(y, h) { small("500 Hz", y + 5); small("50", y + h - 5); },
  spec(y, h) { small("8 kHz", y + 5); small("50 Hz", y + h - 5); },
  diarization(y) { S.speakers.slice(0, 8).forEach((s, i) => small(s, y + i * 14 + 7)); },
};
const F0Y = (hz, y, h) => y + h - (Math.log(hz / 50) / Math.log(10)) * h;
const painters = {
  alarm(y, h, X) {
    ctx.fillStyle = C.critical;
    for (const a of S.alarms) ctx.fillRect(X(a.start), y, Math.max(2, X(a.end ?? now()) - X(a.start)), h);
  },
  verdict(y, h, X, k0, k1, bin) {
    const style = { YES: ["critical", "!"], NO: ["good", "✓"], UNSURE: ["warning", "~"], UNKNOWN: ["unknown", "?"] };
    for (let k = k0; k < k1; k++) {
      const v = S.rows.get(k)?.verdict, a = X(k * bin), bw = X((k + 1) * bin) - a;
      if (!v) { if (S.audioEnd >= (k + 1) * bin) { ctx.fillStyle = C.pending; ctx.fillRect(a + 1, y, bw - 2, h); } continue; }
      const [color, mark] = style[v.label];
      ctx.fillStyle = C[color]; ctx.beginPath(); ctx.roundRect(a + 1, y, Math.max(1, bw - 2), h, 3); ctx.fill();
      if (bw > 12) { ctx.fillStyle = v.label === "UNSURE" ? "#0b0b0b" : "#fff"; ctx.textAlign = "center"; ctx.font = "600 13px system-ui"; ctx.fillText(mark, a + bw / 2, y + h / 2); }
      if (v.first || v.revision_failed) { ctx.fillStyle = C.ink; ctx.fillRect(a + 1, y + h - 3, bw - 2, 3); } // judged again, see the legend
    }
  },
  wave(y, h, X, _a, _b, _c, t0, end) {
    ctx.fillStyle = C.series;
    const cw = Math.max(1, X(COL_SEC) - X(0) - 0.5);
    for (let i = Math.max(0, Math.floor(t0 / COL_SEC)); i < Math.min(S.peaks.length, end / COL_SEC + 1); i++) {
      const p = S.peaks[i]; if (!p) continue;
      const top = y + h / 2 - p[1] * h / 2, bottom = y + h / 2 - p[0] * h / 2;
      ctx.fillRect(X(i * COL_SEC), top, cw, Math.max(1, bottom - top));
    }
  },
  spec(y, h, X, _a, _b, _c, t0, end) {
    const len = CHUNK * COL_SEC;
    for (let c = Math.max(0, Math.floor(t0 / len)); c <= end / len; c++) if (S.chunks[c]) ctx.drawImage(S.chunks[c].canvas, X(c * len), y, X((c + 1) * len) - X(c * len), h);
  },
  ast(y, h, X, k0, k1, bin) {
    // Equal neighbours merge into one block, so a lasting sound reads as one event.
    for (let row = 0; row < 3; row++) for (let k = k0 - 30; k < k1;) {
      const name = S.bins.get(k)?.ast?.data.top3?.[row];
      if (!name) { if (row === 0) missing(k, "ast", y, h, X, bin); k++; continue; }
      let n = 1; while (S.bins.get(k + n)?.ast?.data.top3?.[row] === name) n++;
      const a = X(k * bin) + 1, bw = X((k + n) * bin) - a - 1, top = y + row * 19;
      ctx.fillStyle = C.pending; ctx.beginPath(); ctx.roundRect(a, top, Math.max(1, bw), 17, 3); ctx.fill();
      const left = Math.max(a, GUTTER);
      ctx.fillStyle = row ? C["ink-2"] : C.ink; ctx.textAlign = "left"; ctx.fillText(fit(name, a + bw - left - 6), left + 4, top + 9);
      k += n;
    }
  },
  asr(y, h, X, k0, k1, bin) {
    for (let k = k0; k < k1; k++) if (["error", "off"].includes(S.rows.get(k)?.sources.asr)) {
      ctx.strokeStyle = C.axis; ctx.strokeRect(X(k * bin) + 1.5, y + 0.5, X(bin) - X(0) - 3, h - 1);
      ctx.fillStyle = C["ink-2"]; ctx.textAlign = "center"; ctx.fillText(fit("failed", X(bin) - X(0) - 4), X((k + 0.5) * bin), y + h / 2);
    }
    // Marks where words were spoken; the text itself is in the transcript, the tooltip and the table.
    const put = (w, color) => { ctx.fillStyle = color; ctx.fillRect(X(w.start), y + 2, Math.max(1, X(w.end) - X(w.start) - 1), h - 4); };
    S.words.forEach((w) => put(w, C.series)); S.tentative.forEach((w) => put(w, C.axis));
  },
  clap(y, h, X, k0, k1, bin) {
    for (let k = k0; k < k1; k++) {
      const s = S.bins.get(k)?.clap; if (!s) continue;
      if (missing(k, "clap", y, h, X, bin)) continue;
      const a = X(k * bin), bw = X((k + 1) * bin) - a;
      EMOTIONS.forEach((e, i) => {
        const v = s.data.scores?.[e] || 0, [r, g, b] = LUT[Math.min(255, Math.round(v * 255))];
        ctx.fillStyle = `rgb(${r},${g},${b})`; ctx.fillRect(a + 1, y + i * 14 + 1, bw - 2, 12);
        if (s.data.flags.some((f) => f.startsWith(e + ","))) { ctx.fillStyle = C.ink; ctx.fillRect(a + 1, y + i * 14 + 12, bw - 2, 2); }
      });
    }
  },
  pitch(y, h, X, k0, k1, bin) {
    for (let k = k0; k < k1; k++) {
      const p = S.bins.get(k)?.pitch; if (!p || missing(k, "pitch", y, h, X, bin)) continue;
      ctx.fillStyle = C.series;
      (p.data.f0 || []).forEach((hz, i, all) => { if (hz) ctx.fillRect(X((k + i / all.length) * bin), F0Y(hz, y, h) - 1, Math.max(2, (X(bin) - X(0)) / all.length), 2); });
      const f = p.data.flags.filter((x) => /PITCH/.test(x)).map((x) => ({ HIGH_PITCH: "high", LOW_PITCH: "low", WIDE_PITCH_SWINGS: "swings" })[x]).join(", ");
      ctx.fillStyle = C["ink-2"]; ctx.textAlign = "left"; ctx.font = "10px system-ui, sans-serif"; ctx.fillText(fit(f, X(bin) - X(0) - 4), X(k * bin) + 2, y + 6);
    }
  },
  diarization(y, h, X, k0, k1, bin) {
    for (let k = k0; k < k1; k++) {
      const d = S.bins.get(k)?.diarization; if (!d || missing(k, "diarization", y, h, X, bin)) continue;
      ctx.fillStyle = C.series;
      for (const [a, b, s] of d.data.segments || []) { const i = S.speakers.indexOf(s); if (i < 8) ctx.fillRect(X(a), y + i * 14 + 3, Math.max(1, X(b) - X(a)), 8); }
    }
  },
};
function missing(k, source, y, h, X, bin) {
  const r = S.bins.get(k)?.[source];
  if (!r || r.status === "ok" || r.status === "gated") return false;
  ctx.strokeStyle = C.axis; ctx.strokeRect(X(k * bin) + 1.5, y + 0.5, X(bin) - X(0) - 3, h - 1);
  ctx.fillStyle = C["ink-2"]; ctx.textAlign = "center"; ctx.font = "10px system-ui"; ctx.fillText(fit(r.status, X(bin) - X(0) - 4), X((k + 0.5) * bin), y + h / 2);
  return true;
}

function showTip(t, bin) {
  const tip = $("tip"), k = Math.floor(t / bin), b = S.bins.get(k) || {}, r = S.rows.get(k);
  if (t < 0 || t > S.audioEnd) { tip.hidden = true; return; }
  const lines = [el("b", `${clock(k * bin)}–${clock((k + 1) * bin)}`)];
  const add = (n, text) => text && lines.push(el("div", `${n}: ${text}`));
  for (const s of ["ast", "clap", "diarization", "pitch", "rate"]) if (b[s] && b[s].status !== "ok") add(NAMES[s], b[s].detail || b[s].status);
  add("Sounds", b.ast?.data.tags?.slice(0, 5).map(([n, p]) => `${n} ${p.toFixed(2)}`).join(", "));
  if (["error", "off"].includes(r?.sources.asr)) add("Words", "speech recognition failed here");
  add(S.words.some((w) => w.approx) ? "Words, times approximate" : "Words", [...S.words, ...S.tentative].filter((w) => w.end > k * bin && w.start < (k + 1) * bin).map((w) => w.word.trim()).join(" "));
  add("Emotion", b.clap?.data.scores && Object.entries(b.clap.data.scores).sort((x, z) => z[1] - x[1]).slice(0, 3).map(([n, v]) => `${n} ${v.toFixed(2)}`).join(", "));
  const d = b.diarization?.data.stats; add("Speakers", d && `${d.distinct_speakers}, overlap ${Math.round(d.overlap_pct * 100)}%, ${d.switches} switches`);
  add("Pitch", b.pitch?.data.median_hz && `${b.pitch.data.median_hz} Hz median, ${b.pitch.data.flags.join(" ")}`);
  add("Speaking rate", b.rate?.data.syllables_per_sec != null && `${b.rate.data.syllables_per_sec} syllables/s`);
  if (r?.verdict) add(r.verdict.label, reason(r.verdict));
  if (r?.verdict?.first) add(`First verdict, until ${clock(r.verdict.revised_at)}`, r.verdict.first.label);
  tip.replaceChildren(...lines); tip.hidden = false;
  tip.style.left = `${Math.min(hover.x + 14, canvas.clientWidth - tip.offsetWidth)}px`;
  if (hover.x + 14 + tip.offsetWidth > canvas.clientWidth) tip.style.left = `${Math.max(0, hover.x - 14 - tip.offsetWidth)}px`;
  tip.style.top = `${Math.max(0, Math.min(hover.y, canvas.clientHeight - tip.offsetHeight))}px`;
}

function panTo(end) {
  view.end = Math.max(span(), Math.min(end, Math.max(span(), now())));
  view.follow = view.end >= now() - 0.2;
}
canvas.addEventListener("pointermove", (e) => {
  const r = canvas.getBoundingClientRect();
  hover = e.clientX - r.left > GUTTER ? { x: e.clientX - r.left, y: e.clientY - r.top + 14 } : null;
  if (!hover) $("tip").hidden = true;
  if (drag) panTo(drag.end - ((e.clientX - drag.x) / (r.width - GUTTER)) * span());
});
canvas.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, end: view.follow ? Math.max(span(), now()) : view.end }; canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener("pointerup", () => { drag = null; });
canvas.addEventListener("pointerleave", () => { hover = null; $("tip").hidden = true; });
$("live").addEventListener("click", () => { view.follow = true; });

// ---------------------------------------------------------------- listening
let audio = null, playAt = 0;
$("listen").addEventListener("click", async () => {
  if (audio) { await audio.close(); audio = null; } else { audio = new AudioContext({ sampleRate: RATE }); playAt = 0; }
  $("listen").textContent = audio ? "Mute" : "Listen"; $("listen").setAttribute("aria-pressed", String(!!audio));
});
function play(pcm) {
  if (!audio || !pcm.length) return;
  if (playAt < audio.currentTime + 0.05 || playAt > audio.currentTime + 1) playAt = audio.currentTime + 0.25; // (re)start with a small cushion
  const buffer = audio.createBuffer(1, pcm.length, RATE), out = buffer.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) out[i] = pcm[i] / 32768;
  const node = audio.createBufferSource(); node.buffer = buffer; node.connect(audio.destination); node.start(playAt);
  playAt += pcm.length / RATE;
}

connect();
draw();
