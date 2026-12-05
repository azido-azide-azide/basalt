"use strict";
/* The Console view: the dashboard (model, slots, live numbers). It registers with shell.js, which calls start() when the view is shown and
   stop() when it is hidden; everything that runs on its own (the log stream, the animation frames, the saver) lives between the two. */
(globalThis.BTViews ??= {}).console = (() => {
const { $, clamp, num, fmt, clock, gib, esc, html, text, storeGet, storeSet, tail, stats, nice, lines, poly, area, baseLine, spark, miniChart, hoverChart, big, dur, cached, usd, heatAt, heatTop } = BTConsoleKit;
const { link, bar, kv, drawSlots, ctxHistory, lastList, cacheList, drawReq } = BTConsolePanes;
const apiKey = () => BTLock.key();
let M = null;          // the last combined state snapshot
let active = false;    // shown: the only time anything here draws or runs

/* ---- fields the page draws once the server sends them. Each is read only through ahead(); until it arrives, its panel is
   hidden or shows what the server sends now, never a made-up figure. Keyed by where the field lives. ---- */
const PENDING = {
  hardware: ["ram_bw_gbs"],                              // RAM bandwidth, measured while serving
};
const ahead = (o, k) => o == null ? undefined : o[k];

let gid = 0;
// a hardware chart: filled line between lo and hi; `limit` draws a dashed line at the top
function sbChart(a, lo, hi, accent, limit) {
  const id = `sbg${++gid}`, tint = accent ? "255,122,61" : "154,164,173";
  const segs = lines(a, v => clamp(100 - (v - lo) / (hi - lo) * 100, 1, 99));
  return `<div class="sb-ch"><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><defs><linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1">`
    + `<stop offset="0" stop-color="rgba(${tint},.16)"/><stop offset="1" stop-color="rgba(${tint},.02)"/></linearGradient></defs>${baseLine}`
    + (limit ? `<line x1="0" y1="1" x2="100" y2="1" stroke="var(--basalt-500)" stroke-width="1" stroke-dasharray="2 3" vector-effect="non-scaling-stroke"/>` : "")
    + segs.map(p => area(p, `url(#${id})`) + poly(p, `stroke="${accent ? "var(--accent)" : "var(--fg-2)"}" stroke-width="1.5"`)).join("")
    + `</svg></div>`;
}
/* ---- session figures ---- */
const uptime = () => M && M.totals && num(M.totals.since) ? dur(Date.now() - M.totals.since * 1000) : "-";
function drawTotals(t) {
  const n = t && num(t.requests) ? t : null;
  const cost = n && num(n.cost_usd) && n.cost_usd > 0 ? `<b>${usd(n.cost_usd)}</b> · ` : "";
  html($("#totals"), n ? `${cost}<b>${esc(BTI18N.t('totals.line', { requests: fmt(n.requests), prompt: big(n.prompt), output: big(n.written) }))}</b>` : "");
  const tip = n ? BTI18N.t('totals.tip', { since: new Date((n.since || 0) * 1000).toLocaleDateString(BTI18N.tag), prompt: fmt(n.prompt), reused: fmt(n.reused), reading: dur(n.prompt_ms), generating: dur(n.decode_ms) }) : "";
  const ci = n ? (n.cost_input_per_million || 0) : 0;
  const cachePrices = n && ((n.cost_cache_write_per_million != null && n.cost_cache_write_per_million !== ci) || (n.cost_cache_hit_per_million != null && n.cost_cache_hit_per_million !== ci));
  const pricing = n && (ci || n.cost_output_per_million) ? BTI18N.t(cachePrices ? 'totals.pricingCache' : 'totals.pricingBase', { input: ci, output: n.cost_output_per_million, write: n.cost_cache_write_per_million ?? ci, hit: n.cost_cache_hit_per_million ?? ci }) : "";
  $("#totals").title = (tip + (pricing ? `\n${pricing}` : "")) || BTI18N.t('totals.pricingAndTotals');
  lastTotals = t;
  $("#totals").onclick = () => openPricing();
}



/* ---- Speed: each figure is a number and one 60 s chart. Best, the cache, the last prompt and the prefix hit are in the number's
   tooltip and in Requests; the per-slot lines are in Slots ---- */
function drawHero(live, hist, reqs, best, slots, total) {
  const generating = live.state === "generating", reading = live.state === "reading";
  // the live rate while generating, else the newest finished request's that has one
  const r = reqs[0], rd = reqs.find(x => num(x.decode_tok_s)), last = rd ? rd.decode_tok_s : null;
  const liveDec = generating && num(live.tok_s), dec = liveDec ? live.tok_s : last;
  html($("#dec-k"), `${esc(BTI18N.t('hero.decode'))}${!liveDec && last != null ? `<span>${esc(BTI18N.t('hero.decodeLastRequest'))}</span>` : total > 1 && liveDec ? `<span>${esc(BTI18N.t('hero.allSlots'))}</span>` : ""}`);
  html($("#dec-v"), num(dec) ? `${dec.toFixed(1)}<small>tok/s</small>` : "-");
  $("#dec-v").classList.toggle("idle", !liveDec);
  $("#dec-v").style.color = liveDec ? heatAt(Math.max(.56, clamp(dec / heatTop(best.decode && best.decode.tok_s, dec), 0, 1))) : "";
  html($("#dec-chart"), miniChart(tail(hist.tok_s), liveDec ? "var(--accent)" : "var(--fg-2)", liveDec ? "rgba(255,122,61,.14)" : "rgba(154,164,173,.08)", dec));
  hoverChart($("#dec-chart"), tail(hist.tok_s));
  const bd = best.decode, bp = bestRead(best, reqs), conv = M.conversation;
  const act = slots.filter(x => x.is_processing).length;
  text($("#dec-sub"), total > 1 ? act ? BTI18N.t('hero.slotsBusy', { total, active: act }) : BTI18N.t('hero.slotsIdle', { total }) : act ? BTI18N.t('hero.oneSlotBusy') : BTI18N.t('hero.oneSlotIdle'));
  $("#dec-v").title = [bd ? BTI18N.t('hero.bestDecodeTitle', { rate: fmt(bd.tok_s, 1), id: bd.id, tokens: fmt(bd.output_tokens), time: clock(bd.time * 1000) }) : "",
    cached(conv, live) ? BTI18N.t('hero.chatCachedLine', { n: conv.parked, gib: gib(conv.bytes) }) : ""].filter(Boolean).join("\n");

  // the live read rate while reading, else the newest finished request's that really read its prompt (a follow-up that read a
  // few tokens past its cache has no meaningful rate)
  const rp = reqs.find(realRead), lastPre = rp ? readRate(rp) : null;
  const livePre = reading && num(live.prefill_tok_s_mean) && live.prefill_tok_s_mean > 0;
  const pre = livePre ? live.prefill_tok_s_mean : lastPre;
  html($("#pre-k"), `${esc(BTI18N.t('hero.prefill'))}${!livePre && lastPre != null ? `<span>${rp === reqs[0] ? esc(BTI18N.t('hero.prefillLastRequest')) : esc(BTI18N.t('hero.lastRead'))}</span>` : ""}`);
  html($("#pre-v"), num(pre) ? `${fmt(pre)}<small>tok/s</small>` : "-");
  $("#pre-v").classList.toggle("idle", !livePre);
  $("#pre-v").style.color = livePre ? heatAt(Math.max(.56, clamp(pre / heatTop(bp && bp.tok_s, pre), 0, 1))) : "";
  const pa = tail(hist.prefill_tok_s_mean).map(v => v > 0 ? v : v === 0 ? 0 : null);
  html($("#pre-chart"), miniChart(pa, livePre ? "var(--accent)" : "var(--fg-2)", "rgba(154,164,173,.08)", pre));
  hoverChart($("#pre-chart"), pa);
  const lp = r && num(r.prompt_tokens) ? { tokens: fmt(r.prompt_tokens), seconds: num(r.prompt_ms) ? (r.prompt_ms / 1000).toFixed(2) : null } : null;
  const hit = r && r.prompt_tokens > 0 && num(r.reused) ? Math.round(r.reused / r.prompt_tokens * 100) : null;
  text($("#pre-sub"), lp ? BTI18N.t(lp.seconds != null ? (hit != null ? 'hero.lastPromptTimedCached' : 'hero.lastPromptTimed') : (hit != null ? 'hero.lastPromptPlainCached' : 'hero.lastPromptPlain'), { ...lp, pct: hit }) : "");
  $("#pre-v").title = [lp ? BTI18N.t(lp.seconds != null ? 'hero.lastPromptTitleTimed' : 'hero.lastPromptTitlePlain', lp) : "", hit != null ? BTI18N.t('hero.prefixCacheHitLine', { pct: hit }) : "",
    bp ? BTI18N.t('hero.bestPrefillTitle', { rate: fmt(bp.tok_s), id: bp.id, tokens: fmt(bp.read_tokens) }) : ""].filter(Boolean).join("\n");
}

/* ---- the expert map. Its cells fill the column. Without a per-expert map from the server (PENDING) it is the last request's lookup
   split drawn as cells: one cell per 1/N of the lookups, in tier order, static until the next request. A dense model's weights
   are drawn the same way, by bytes. With a map, each cell is a slice of the model's (layer, expert) pairs, 576 of them: colour for the slowest tier serving over a
   quarter of its lookups, a light outline for a lookup off the GPUs in the last second; the heat drawn over it is the routing. Cells change only when the data does. ---- */
const T_VRAM = "var(--t-vram)", T_PEER = "var(--t-peer)", T_CPU = "var(--t-cpu)", T_SSD = "var(--warn)";
const TIERS = ["t0", "t1", "t2", "t3"], SPLIT_CELLS = 640;
let mapKey = "";
const MAP_CELLS = 576;   // the engine's map: every model's experts (or a dense model's weights) over 576 cells
const MAP_SHAPES = [72, 64, 48, 36, 32, 24, 18, 16, 12];   // column counts that make a full block of 576
let mapCols = 36;   // the drawn block's columns: each row is a band of layers, top to bottom
function mapLayout(N, W, H, g = 2, pad = 0) {
  if (N === MAP_CELLS) {   // a full block in the shape whose cells come out largest for the panel (pad: columns kept free on the left)
    let best = null;
    for (const c of MAP_SHAPES) {
      const r = N / c, wW = W / (c + .5 + pad) - g, wH = ((H - r * g * .87) / (r * .75 + .25)) / 1.1547, w = Math.max(3, Math.min(wW, wH));
      if (!best || w > best.w + .01 || (Math.abs(w - best.w) <= .01 && c === 36)) best = { c, r, w, h: w * 1.1547 };
    }
    return best;
  }
  let best = null;
  for (let c = 8; c <= 90; c++) {
    const w = W / (c + .5) - g, r = Math.ceil(N / c), h = w * 1.1547, need = r * (h * .75 + g * .87) + h * .25;
    if (w > 3 && need <= H && (!best || w > best.w)) best = { c, r, w, h };
  }
  return best || { c: 40, r: Math.ceil(N / 40), w: 8, h: 9.2 };
}
function buildMap(N, pad = 0) {
  const el = $("#exp-map"), W = el.clientWidth, H = el.clientHeight;
  if (!W || !H) return false;
  const key = `${N}|${W}x${H}|${pad}`;
  if (key === mapKey) return true;
  mapKey = key;
  const { c, r, w, h } = mapLayout(N, W, H, 2, pad), g = 2, sx = w + g, sy = h * .75 + g * .87;
  mapCols = c;
  const usedW = c * sx + sx / 2 - g, usedH = r * sy + h * .25, ox = 1 + pad * sx, oy = (H - usedH) / 2;   // flush left with the text above, centred in the height
  const pts = (cx, cy) => [0, 1, 2, 3, 4, 5].map(k => { const a = Math.PI / 3 * k - Math.PI / 2; return `${(cx + Math.cos(a) * h / 2).toFixed(1)},${(cy + Math.sin(a) * h / 2).toFixed(1)}`; }).join(" ");
  let p = "";
  const xs = new Float32Array(N), ys = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const row = Math.floor(i / c), col = i % c;
    xs[i] = ox + w / 2 + col * sx + (row % 2 ? sx / 2 : 0); ys[i] = oy + h / 2 + row * sy;
    p += `<polygon points="${pts(xs[i], ys[i])}"/>`;
  }
  el.classList.remove("eased");     // a rebuilt map paints at once; only later changes ease
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" aria-hidden="true">${p}</svg><canvas class="act" aria-hidden="true"></canvas>`;
  actGeom(el.lastElementChild, W, H, xs, ys, h / 2, sx);
  requestAnimationFrame(() => requestAnimationFrame(() => el.classList.add("eased")));
  return true;
}
// cls[i], op[i]: each cell's class and fill opacity ("" keeps the stylesheet's)
function paintMap(cls, op, pad = 0) {
  if (!buildMap(cls.length, pad)) return;
  $("#exp-map").querySelectorAll("polygon").forEach((el, i) => {
    if (el.getAttribute("class") !== cls[i]) el.setAttribute("class", cls[i]);
    if (el.style.fillOpacity !== op[i]) el.style.fillOpacity = op[i];
  });
}
// a tier split as cells: largest remainder, so the cells add up to n; no split leaves every cell an outline
function splitCells(tiers, n) {
  const tot = tiers.reduce((a, t) => a + (t[2] || 0), 0);
  if (!tot) return Array(n).fill("off");
  const share = tiers.map(t => (t[2] || 0) / tot * n), whole = share.map(Math.floor);
  let left = n - whole.reduce((a, b) => a + b, 0);
  share.map((c, i) => [c - Math.floor(c), i]).sort((a, b) => b[0] - a[0]).forEach(([, i]) => { if (left > 0) { whole[i]++; left--; } });
  return whole.flatMap((k, i) => Array(k).fill(`${tiers[i][3]} flat`));
}
function drawSplit(tiers, tip) {
  const cls = splitCells(tiers, SPLIT_CELLS);
  paintMap(cls, cls.map(() => ""));
  $("#exp-map").title = tip;
}
function drawExpertMap(map) {
  const per = Math.max(1, Math.round(map.total / map.tier.length));
  // the stone: each cell's tier at a low opacity, lifted by its recent lookups against the typical cell's
  const med = [...map.recent].sort((a, b) => a - b)[map.recent.length >> 1] || 1;
  paintMap(map.tier.map(t => TIERS[t] || "t2"), map.recent.map(v => (.14 + .26 * (1 - Math.exp(-(v || 0) / med / 6))).toFixed(2)));
  XA.sweep = null;
  actFeed(map.routed);
  $("#exp-map").title = BTI18N.t('experts.mapTitle', { cells: fmt(map.tier.length), total: fmt(map.total), per: fmt(per) });
}

/* ---- the experts at work: a canvas over the cells draws the routing in every mode, over the tier colours. Each cell's lookups a second
   (the server's map, once a second, the sum of its experts') set its heat, which rises fast and cools slowly in the ember scale of the decode
   number; between frames each cell sparks at its own measured rate (scaled down so the whole map sparks ~90 times a
   second at most), and the busiest cells send out a hex ripple. Only drawn while there is heat, paused in a hidden tab;
   prefers-reduced-motion keeps the heat and drops the sparks and ripples, one still frame a second. ---- */
const XA = { sweep: null, cv: null, W: 0, H: 0, xs: null, ys: null, R: 0, sx: 0, rate: null, base: 0, scale: 1, heat: null, spark: null, rip: [], raf: 0, last: 0, spr: 0 };
function actGeom(cv, W, H, xs, ys, R, sx) {
  const dpr = Math.min(2, devicePixelRatio || 1);
  cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
  cv.getContext("2d").setTransform(dpr, 0, 0, dpr, 0, 0);
  const n = xs.length, keep = XA.heat && XA.heat.length === n;
  Object.assign(XA, { cv, W, H, xs, ys, R, sx, rip: [] });
  if (!keep) { XA.heat = new Float32Array(n); XA.spark = new Float32Array(n); XA.rate = null; }
  actKick();
}
// rates: each cell's lookups a second, or null when there is no map
function actFeed(rates) {
  if (!XA.cv) return;
  if (!rates || rates.length !== XA.heat.length) { XA.rate = null; XA.rip = []; actKick(); return; }
  XA.rate = Float32Array.from(rates, v => v > 0 ? v : 0);
  // the scale: from the quieter cells (the 30th percentile) to the busy end (the 97th), so a cell glows for being busier than
  // most, not for being looked up at all (a cell sums a cluster of experts: nearly every one is)
  const all = Array.from(XA.rate).sort((a, b) => a - b), on = all.filter(v => v > 0);
  XA.base = all.length ? all[Math.floor(all.length * .3)] : 0;
  XA.scale = Math.max(1, (all.length ? all[Math.min(all.length - 1, Math.floor(all.length * .97))] : 0) - XA.base);
  XA.spr = on.reduce((a, b) => a + b, 0);
  if (still()) { for (let i = 0; i < XA.heat.length; i++) XA.heat[i] = actTarget(i); XA.spark.fill(0); actFrame(0); return; }
  actKick();
}
// a cell's heat for its rate: 0 at the quieter cells, 1 at the busy end
const actTarget = i => XA.rate ? Math.min(1, Math.max(0, XA.rate[i] - XA.base) / XA.scale) : 0;
function actKick() {
  if (XA.raf || still()) { if (still() && XA.cv) actFrame(0); return; }
  XA.last = performance.now();
  XA.raf = requestAnimationFrame(actLoop);
}
function actLoop(now) {
  XA.raf = 0;
  if (!active || !XA.cv || !XA.cv.isConnected) return;
  const dt = Math.min(.1, (now - XA.last) / 1000);
  if (document.hidden) { XA.last = now; XA.raf = requestAnimationFrame(actLoop); return; }
  if (dt < .022) { XA.raf = requestAnimationFrame(actLoop); return; }   // ~45 frames a second is plenty
  XA.last = now;
  const busy = actFrame(dt);
  if (busy) XA.raf = requestAnimationFrame(actLoop);
}
function actHex(g, x, y, R) {
  g.beginPath();
  for (let k = 0; k < 6; k++) { const a = Math.PI / 3 * k - Math.PI / 2, px = x + Math.cos(a) * R, py = y + Math.sin(a) * R; k ? g.lineTo(px, py) : g.moveTo(px, py); }
  g.closePath();
}
// one frame, dt seconds after the last (0: a still frame); true while anything is left to draw
function sweepFrame(dt) {
  // the forward pass a row at a time: each row a band of layers, top to bottom; the row being read lights whole, the ones
  // above fade behind it. One pass shown per sweep, quicker as decode is (log scale)
  const g = XA.cv.getContext("2d"), n = XA.heat.length, R = XA.R, sw = XA.sweep, rows = Math.ceil(n / mapCols);
  g.clearRect(0, 0, XA.W, XA.H);
  const period = clamp(3.4 - .5 * Math.log2(Math.max(1, sw.tps) / 25), 1.6, 3.4);
  const row0 = Math.floor(sw.pos) % rows;
  if (sw.on && dt) { sw.pos += dt * rows / period * (sw.slow[row0] ? .3 : 1); if (sw.pos >= rows) sw.pos -= rows; }
  const row = Math.floor(sw.pos) % rows, band = sw.prefill ? 3 : 1, down = 1 - Math.exp(-dt / (period / rows * 3.2));   // a trail of a few rows
  let busy = sw.on;
  for (let i = 0; i < n; i++) {
    let d = row - Math.floor(i / mapCols); if (d < 0) d += rows;
    const t = sw.on && d < band ? 1 : 0;
    let h = XA.heat[i]; h = t > h ? t : h + (t - h) * down; XA.heat[i] = h;
    if (h > .01) busy = true;
    if (h < .04) continue;
    const col = heatAt(.3 + .5 * h);
    g.globalAlpha = Math.min(1, h * 1.05); g.fillStyle = col; actHex(g, XA.xs[i], XA.ys[i], R * .96); g.fill();
    if (h > .6) { g.globalAlpha = (h - .6) * .5; g.lineWidth = 1; g.strokeStyle = heatAt(.86); actHex(g, XA.xs[i], XA.ys[i], R * .96); g.stroke(); }
  }
  g.globalAlpha = 1;
  return busy;
}
function actFrame(dt) {
  if (XA.sweep) return sweepFrame(dt);
  const g = XA.cv.getContext("2d"), n = XA.heat.length, R = XA.R, rate = XA.rate;
  g.clearRect(0, 0, XA.W, XA.H);
  const up = 1 - Math.exp(-dt / .25), down = 1 - Math.exp(-dt / 1.4), fade = Math.exp(-dt / .28);
  // sparks: Poisson at each cell's own rate, all of them scaled to ~90 a second at most
  const k = rate && XA.spr > 0 ? Math.min(1, 70 / XA.spr) : 0;
  let busy = false;
  for (let i = 0; i < n; i++) {
    const t = actTarget(i);
    let h = XA.heat[i];
    if (dt) h += (t - h) * (t > h ? up : down);
    XA.heat[i] = h;
    let s = XA.spark[i] * (dt ? fade : 1);
    if (dt && k && rate[i] > 0 && Math.random() < rate[i] * k * dt) {
      s = 1;
      if (t > .6 && XA.rip.length < 10 && Math.random() < .12) XA.rip.push({ i, a: 0 });
    }
    XA.spark[i] = s;
    const v = Math.max(h, s * .9);
    if (v > .01) busy = true;
    if (v < .04) continue;
    // the cell: the ember scale by heat, a spark lifts it toward gold
    const col = heatAt(.3 + .56 * Math.min(1, h + s * .45));
    g.globalCompositeOperation = "source-over";
    g.globalAlpha = Math.min(1, v * 1.15);
    g.fillStyle = col;
    actHex(g, XA.xs[i], XA.ys[i], R * .96); g.fill();
    g.globalCompositeOperation = "lighter";
    if (s > .3) { g.globalAlpha = (s - .3) * .8; g.fillStyle = heatAt(.9); actHex(g, XA.xs[i], XA.ys[i], R * .5); g.fill(); }
    // the glow: a wider, faint hex around the hot ones
    if (v > .5) { g.globalAlpha = (v - .5) * .3; g.fillStyle = col; actHex(g, XA.xs[i], XA.ys[i], R * 2); g.fill(); }
  }
  g.globalCompositeOperation = "lighter";
  // the ripples: an ember hex outline that widens and fades over ~0.9 s
  g.lineWidth = 1;
  XA.rip = XA.rip.filter(r => (r.a += dt / .9) < 1);
  for (const r of XA.rip) {
    g.globalAlpha = .28 * (1 - r.a) * (1 - r.a);
    g.strokeStyle = heatAt(.7 + .16 * (1 - r.a));
    actHex(g, XA.xs[r.i], XA.ys[r.i], R * (1.1 + r.a * 2.4)); g.stroke();
  }
  g.globalAlpha = 1; g.globalCompositeOperation = "source-over";
  return busy || XA.rip.length > 0 || (rate != null && XA.spr > 0);
}
new ResizeObserver(() => { mapKey = ""; if (M) draw(); }).observe($("#exp-map"));
// the column reads like decode and prefill: the first tier is the figure, the others and the held count are the line under it.
// ram: the CPU swatch drawn as the map draws a RAM cell (dark with an outline)
const swatch = (t, ram, inner) => `<span class="sw${ram && t[3] !== "t0" && t[3] !== "t1" ? " ram" : ""}" style="--c:${t[1]}">${inner}</span>`;
function legend(tiers, ram, value, unit, extra) {
  const [first, ...rest] = tiers;
  html($("#exp-v"), `${first[2] == null || first[4] ? "-" : esc(value(first[2]))}<small>${unit ? `${esc(unit)} ` : ""}${swatch(first, ram, esc(first[0]))}</small>`);
  html($("#exp-leg"), [...rest.map(t => swatch(t, ram, `${esc(t[0])} <b>${t[2] == null || t[4] ? "-" : esc(value(t[2]) + (unit ? ` ${unit}` : ""))}</b>`)),
    ...(extra ? [`<span>${esc(extra)}</span>`] : [])].join(""));   // the entries are spaced by the legend's gap, no separator
}
function drawExperts(eng, r, peers) {
  // a dense model has no experts: the column says where its weights live, and flags any that are off the GPU
  const wmap = M.experts_map && M.experts_map.kind === "weights" ? M.experts_map : null, dense = wmap || num(eng.host_weight_bytes);
  html($("#exp-h"), `${esc(dense ? BTI18N.t('experts.weights') : BTI18N.t('experts.experts'))}${!dense && r ? `<span>${esc(BTI18N.t('hero.decodeLastRequest'))}</span>` : ""}`);
  if (dense) { actFeed(null); return drawWeights(eng, wmap); }
  // the tier split of the last request's routed lookups; the peer tier shows only when the engine reports it, the SSD tier and
  // the warning only while experts are read from the SSD. Every expert in VRAM: no lookup ledger exists, and the split is all VRAM
  const resident = !eng.spill && num(eng.expert_slots) && num(eng.expert_total) && eng.expert_total > 0 && eng.expert_slots >= eng.expert_total;
  const peer = r && num(r.pcie_share) ? r.pcie_share : null, hit = resident ? 1 : r && num(r.hit_rate) ? r.hit_rate : null;
  const spill = eng.spill, ssd = spill ? (r && num(r.ssd_share) ? r.ssd_share : hit == null ? null : 0) : 0;
  const tiers = [["VRAM", T_VRAM, hit == null ? null : hit * (1 - (peer || 0)), "t0"]];
  if (peer != null) tiers.push([peers > 1 ? BTI18N.t('experts.peerCards', { n: peers }) : peers === 1 ? BTI18N.t('experts.peerCard') : BTI18N.t('experts.overPcie'), T_PEER, peer, "t1"]);
  tiers.push(["CPU", T_CPU, hit == null ? null : Math.max(0, (1 - hit) * (1 - (peer || 0)) - (ssd || 0)), "t2"]);
  if (spill) tiers.push(["SSD", T_SSD, ssd, "t3"]);
  $(".exp").classList.toggle("spill", !!spill);
  const held = num(eng.expert_slots) && num(eng.expert_total) ? BTI18N.t('experts.heldLine', { slots: fmt(Math.min(eng.expert_slots, eng.expert_total)), total: fmt(eng.expert_total) }) : "";
  $("#exp-leg").title = [spill ? BTI18N.t('experts.ssdInUse') : resident ? BTI18N.t('experts.allInVram') : BTI18N.t('experts.whereLastRequestLookupsServed'), held].filter(Boolean).join("\n");
  legend(tiers, !!M.experts_map, x => `${(x * 100).toFixed(1)}%`, "", "");
  const map = M.experts_map;
  const gb = spill ? (spill.bytes / 1024 ** 3).toFixed(1) : "";
  html($("#exp-key"), spill ? `<span class="warn"><b>${esc(BTI18N.t('experts.ssdLine', { n: spill.experts, gib: gb }))}</b></span>`
    : map ? `<span>${esc(BTI18N.t('experts.shownLine', { shown: fmt(map.tier.length), total: fmt(map.total), per: fmt(Math.max(1, Math.round(map.total / map.tier.length))) }))}</span>`
    : `<span>${held ? esc(BTI18N.t('experts.heldInVramLine', { slots: fmt(Math.min(eng.expert_slots, eng.expert_total)), total: fmt(eng.expert_total) })) : ""}</span><span>${resident ? esc(BTI18N.t('experts.allInVram')) : hit == null ? (r ? esc(BTI18N.t('experts.noLookupsReported')) : esc(BTI18N.t('experts.noRequestYet'))) : esc(BTI18N.t('experts.lastRequestLookups'))}</span>`);
  if (map) return drawExpertMap(map);
  actFeed(null);
  drawSplit(tiers, hit == null ? "" : [BTI18N.t('experts.splitTitle', { cells: SPLIT_CELLS }), held].filter(Boolean).join("\n"));
}
// the weights of a dense model, drawn like the experts: where they sit (VRAM, RAM, SSD), by bytes. The token embedding and the
// vision encoder kept in RAM on purpose count in the RAM tier; weights spilled to RAM or the SSD add a warning
function drawWeights(eng, wmap) {
  const B = n => num(n) && n > 0 ? n : 0, G = n => `${(n / 1024 ** 3).toFixed(1)}`;
  const spillRam = B(eng.host_weight_bytes), ssd = eng.spill ? B(eng.spill.bytes) : 0, emb = B(eng.host_embedding_bytes), vis = B(eng.host_vision_bytes);
  const gpu = num(eng.gpu_weight_bytes) ? eng.gpu_weight_bytes : null, ram = spillRam + emb + vis, bad = spillRam > 0 || ssd > 0;
  const tiers = [["VRAM", T_VRAM, gpu || 0, "t0", gpu == null], ["RAM", T_CPU, ram, "t2", false]];
  if (ssd > 0) tiers.push(["SSD", T_SSD, ssd, "t3", false]);
  $(".exp").classList.toggle("spill", bad);
  $("#exp-leg").title = ssd > 0 ? BTI18N.t('experts.ssdInUse') : spillRam > 0 ? BTI18N.t('experts.ramInUse') : BTI18N.t('experts.onTheGpu');
  const warn = ssd > 0 ? BTI18N.t('experts.weightsOnSsd', { gib: G(ssd) }) : BTI18N.t('experts.weightsInRam', { gib: G(spillRam) });
  legend(tiers, false, G, BTI18N.t('ui.gibAmount', { n: "" }).trim(), "");
  html($("#exp-key"), bad ? `<span class="warn"><b>${warn}</b> · ${esc(BTI18N.t('experts.slowerDecode'))}</span>` : "");
  if (!wmap) { XA.sweep = null; return drawSplit(tiers, BTI18N.t('experts.weightsSplitTitle', { cells: SPLIT_CELLS })); }
  // the weights in 576 slices, layer by layer, each where most of its bytes live; a forward pass sweeps them while a slot runs
  paintMap(wmap.tier.map(t => TIERS[t] || "t2"), wmap.tier.map(() => ".16"));
  const slots = M.slots || [], on = slots.some(s => s.is_processing), prefill = slots.some(s => s.is_processing && s.state === "prefill");
  const live = M.live || {}, tps = num(live.tok_s) && live.tok_s > 0 ? live.tok_s : 60;
  // a row is slow where most of its slices live in RAM or on the SSD
  const slow = Array.from({ length: Math.ceil(wmap.tier.length / mapCols) }, (_, r) => wmap.tier.slice(r * mapCols, (r + 1) * mapCols).filter(t => t >= 2).length * 2 > mapCols);
  if (!XA.sweep) XA.sweep = { pos: 0 };
  Object.assign(XA.sweep, { on, prefill, tps, slow });
  XA.rate = null; XA.rip = [];
  actKick();
  $("#exp-map").title = BTI18N.t('experts.weightsMapTitle');
}

/* ---- tabs: Requests | Stats | Slots | Hardware | Logs (keys 1-5 and L; #tab=req|stats|slots|hw|logs opens one) ---- */
const TABS = ["req", "stats", "slots", "hw", "logs"];
const fromHash = (/tab=(\w+)/.exec(location.hash) || [])[1];
let tab = (t => TABS.includes(t) ? t : "req")(fromHash || storeGet("basalt.tab3"));
function setTab(t) {
  if (!TABS.includes(t)) return;
  tab = t; storeSet("basalt.tab3", tab);
  draw(); drawPanes();
}
$("#tabs").addEventListener("click", e => { const b = e.target.closest("button[data-t]"); if (b) setTab(b.dataset.t); });
const onKey = e => {
  if (e.target.closest("input, textarea, .top") || e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k >= "1" && k <= "5") setTab(TABS[+k - 1]);
  else if (k === "l") setTab("logs");
};
$("#ticker").addEventListener("click", () => setTab("logs"));
function drawTabs(live, reqs, slots, total, G) {
  const n = live.queued || 0, active = slots.filter(s => s.is_processing).length;
  // while a slot runs, busy over all; otherwise the slot count, in grey
  const T = [["req", BTI18N.t('tabs.requests'), n ? BTI18N.t('tabs.queuedBadge', { n }) : reqs.length ? String(reqs.length) : "", n ? "hot" : ""],
    ["stats", BTI18N.t('tabs.stats'), "", ""],
    ["slots", BTI18N.t('tabs.slots'), active ? (total > 1 ? BTI18N.t('tabs.activeOf', { active, total }) : BTI18N.t('tabs.oneActive')) : total > 1 ? "" : BTI18N.t('tabs.oneSlot'), active ? "hot" : ""],
    ["hw", BTI18N.t('tabs.hardware'), G.length ? BTI18N.t(G.length === 1 ? 'tabs.gpuOne' : 'tabs.gpus', { n: G.length }) : "", ""],
    ["logs", BTI18N.t('tabs.logs'), warnCount ? BTI18N.t('tabs.warnBadge', { n: warnCount }) : logCount ? fmt(logCount) : "", warnCount ? "warn" : ""]];
  html($("#tabs"), T.map(t => `<button type="button" role="tab" data-t="${t[0]}" aria-selected="${t[0] === tab}">`
    + `<span>${esc(t[1])}</span>${t[2] ? `<em class="${t[3]}">${esc(t[2])}</em>` : ""}</button>`).join(""));
  $("#tabs").lastElementChild.title = warnCount ? BTI18N.t('tabs.logLinesWarnings', { n: fmt(logCount), warnings: warnCount }) : BTI18N.t('tabs.logLines', { n: fmt(logCount) });
}
function drawPanes() {
  TABS.forEach(t => { $(`#p-${t}`).hidden = t !== tab; });
  $("#lfilter").hidden = tab !== "logs"; if (tab !== "logs") $("#jump").hidden = true;
  if (tab === "logs" && follow) logEl.scrollTop = logEl.scrollHeight;   // a hidden log cannot scroll; catch up when shown
}

/* ---- Slots: 1 slot is one card across the panel, 2 side by side, 4 a 2x2 grid; past 4, two columns of compact rows ---- */
const link = g => num(g.pcie_gen_max ?? g.pcie_gen) ? `Gen${g.pcie_gen_max ?? g.pcie_gen}${num(g.pcie_width) ? ` x${g.pcie_width}` : ""}` : "";
const bar = f => `<div class="bar4"><i style="width:${(clamp(f || 0, 0, 1) * 100).toFixed(1)}%"></i></div>`;
const kc = n => n >= 1e6 ? `${n / 1048576 >= 10 ? Math.round(n / 1048576) : +(n / 1048576).toFixed(1)}M` : kt(n).replace("k", "K");
const kn = n => n >= 1e6 ? kc(n) : kt(n);   // a slot's context: 262k, 1M from a million up
const pctOf = (a, b) => b ? Math.round(a / b * 100) : 0;
const slotWord = s => !s.is_processing ? BTI18N.t('slots.idle') : s.state === "prefill" ? BTI18N.t('slots.reading') : BTI18N.t('slots.decoding');

const accept = s => s.drafts_offered > 20 ? Math.round(s.drafts_accepted / s.drafts_offered * 100) : null;
const prefixHit = s => num(s.reused) && s.prompt_tokens > 0 ? Math.round(s.reused / s.prompt_tokens * 100) : null;
const ACC_NOTE = BTI18N.t('ui.draftAcceptanceNote');
const drafts = s => num(s.drafts_offered) || num(s.draft_len);     // a model with no drafting has no figures to show
// a slot's requests; a request the server did not place in a slot ran in the only one
const mine = (reqs, s) => reqs.filter(r => r.slot === s.id || (r.slot == null && s.id === 0));
function slotRows(rows, series, all = rows) {
  if (all === rows && rows.length > 4) {   // past 4 slots, two columns of compact rows
    const h = Math.ceil(rows.length / 2);
    return `<div class="sl2">${slotRows(rows.slice(0, h), series, all)}${slotRows(rows.slice(h), series, all)}</div>`;
  }
  const dense = all.length > 4, max = nice(Math.max(20, ...rows.flatMap(s => series[s.id].filter(num))));
  let h = `<div class="sl${dense ? " dense" : ""}"><div class="rw h"><span style="grid-column:1" title="${esc(BTI18N.t('slots.idleFiguresTitle'))}">${esc(BTI18N.t('slots.slot'))}</span><span class="e" style="grid-column:2">${esc(BTI18N.t('slots.tokS'))}</span><span class="sk" style="grid-column:3">${esc(BTI18N.t('slots.last60s'))}</span><span class="e" style="grid-column:4">${esc(BTI18N.t('slots.outputTok'))}</span><span class="e cx" style="grid-column:5">${esc(BTI18N.t('slots.context'))}</span><span class="e" style="grid-column:6" title="${esc(ACC_NOTE)}">${esc(BTI18N.t('slots.accept'))}</span></div>`;
  rows.forEach(s => {
    const a = series[s.id], st = busyStats(a), api = API[s.api] || s.api || "", acc = accept(s), hit = prefixHit(s);
    const pre = s.state === "prefill", run = s.is_processing;
    const rate = !run ? "-" : pre ? (num(s.prefill_done) && s.prompt_tokens ? `${Math.min(100, Math.round(s.prefill_done / s.prompt_tokens * 100))}%` : "…") : fmt(s.tok_s);
    h += `<div class="rw${run ? "" : " idle"}"><span class="p nm" style="grid-column:1" title="${esc(BTI18N.t('slots.slotTitle', { n: s.id + 1, state: slotWord(s) }))}">${esc(BTI18N.t('slots.slotNamed', { n: s.id + 1 }))}${dense ? `<span class="u"> · </span><span class="${run ? "api hot" : "api"}">${esc(api)}</span>` : ""}</span>`
      + `<span class="p rate e" style="grid-column:2">${rate}</span>${spark(a, max)}`
      + `<span class="p e" style="grid-column:4">${run ? `${fmt(s.generated)}${num(s.max_tokens) ? `<span class="u">/${lim(s.max_tokens)}</span>${bar(s.generated / s.max_tokens)}` : ""}` : "-"}</span>`
      + `<span class="p e cx" style="grid-column:5">${kn(s.ctx_used || 0)}<span class="u">/${kn(s.n_ctx || 0)}</span>${bar(s.n_ctx ? s.ctx_used / s.n_ctx : 0)}</span>`
      + `<span class="p e" style="grid-column:6">${acc != null ? `${acc}<span class="u">%</span>` : "-"}</span>`
      + (dense ? "" : `<span class="s" style="grid-column:1">${run ? esc(api) : esc(BTI18N.t('slots.idle'))}</span>`
        + `<span class="s e" style="grid-column:2">${pre ? esc(BTI18N.t('slots.read')) : st ? esc(BTI18N.t('slots.avgRate', { n: Math.round(st.avg) })) : ""}</span>`
        + `<span class="s e" style="grid-column:4">${num(s.ttft_s) ? esc(BTI18N.t('slots.ttft', { n: s.ttft_s.toFixed(1) })) : ""}</span>`
        + `<span class="s e cx" style="grid-column:5">${hit != null ? esc(BTI18N.t('slots.hitPct', { pct: hit })) : ""}</span>`
        + `<span class="s e" style="grid-column:6">${num(s.draft_len) ? esc(BTI18N.t('slots.draftLen', { n: s.draft_len.toFixed(1) })) : ""}</span>`) + `</div>`;
  });
  return h + `</div>`;
}
const seg = parts => `<div class="sbar">${parts.map(p => `<i style="width:${(clamp(p[1], 0, 1) * 100).toFixed(2)}%;background:${p[0]}"></i>`).join("")}</div>`;
const ep = p => String(p || "-").replace("/v1/", "").replace("chat/completions", "chat");
const kv = (k, v) => `<div><dt>${k}</dt><dd>${v}</dd></div>`;
const kvs = rows => `<dl class="kv sm">${rows.filter(Boolean).map(r => kv(r[0], r[1])).join("")}</dl>`;
// each section: heading, the headline figure, its graphic right under it, then the rows that detail it. A row whose field the
// server does not send yet (PENDING) is left out
// an idle slot keeps its context and drafting counts but no request figures; those come from its last request
function settled(s, last) {
  if (s.is_processing || !last) return s;
  return { ...s, prompt_tokens: last.prompt_tokens, reused: last.reused, generated: last.output_tokens, ttft_s: last.ttft_s,
           draft_len: s.draft_len ?? last.draft_len, drafts_offered: s.drafts_offered ?? last.drafts_offered,
           drafts_accepted: s.drafts_accepted ?? last.drafts_accepted };
}
function slotParts(s) {
  const prompt = s.prompt_tokens || 0, cachedTok = clamp(s.reused || 0, 0, prompt), read = prompt - cachedTok, gen = s.generated || 0;
  const n = s.n_ctx || 1, used = s.ctx_used || 0, known = cachedTok + read + gen, k = known > 0 ? Math.min(1, used / known) : 0;
  return { n, used, cached: cachedTok * k, read: read * k, gen: gen * k, other: Math.max(0, used - known * k) };
}
function slotSections(slot, series, reqs, size) {
  const last = mine(reqs, slot)[0] || null, s = settled(slot, last);
  const run = s.is_processing, st = busyStats(series), acc = accept(s), now = Date.now() / 1000;
  const C = slotParts(s), hit = s.hit;
  const started = s.started, path = s.path, readMs = run ? s.prompt_ms : last ? last.prompt_ms : null;
  const pct = v => `${(v * 100).toFixed(1)}%`, per = v => num(v) ? `${big(v)} <span class="u">/ s</span>` : "-";
  const rate = run ? s.tok_s : last && num(last.decode_tok_s) ? last.decode_tok_s : st ? st.avg : null;
  const head = (h, fig) => `<h4>${h}</h4><div class="big">${fig}</div>`;
  const where = run ? path : last ? last.path : null, reading = run && s.state === "prefill";
  const prompt = s.prompt_tokens;
  // a slot reading its prompt shows how much it has read; a decoding one its rate
  const fig = reading ? `${num(s.prefill_done) && s.prompt_tokens ? Math.min(100, Math.round(s.prefill_done / s.prompt_tokens * 100)) + "%" : "-"}<small>${esc(BTI18N.t('slots.readSmall'))}</small>`
    : `${num(rate) ? fmt(rate, 1) : "-"}<small>tok/s</small>`;
  const request = `<section><h4>${run ? esc(BTI18N.t('slots.currentRequest')) : esc(BTI18N.t('slots.lastRequest'))}</h4><div class="xl${run ? " hot" : ""}">${fig}</div>`
    + kvs([[esc(BTI18N.t('slots.output')), run && num(s.max_tokens) ? `${fmt(s.generated)} <span class="u">/ ${lim(s.max_tokens)}</span>` : run ? fmt(s.generated) : last ? `${fmt(last.output_tokens)} <span class="u">tok</span>` : "-"],
      [esc(BTI18N.t('slots.prompt')), num(prompt) && prompt > 0 ? `${fmt(prompt)} <span class="u">tok</span>` : "-"],
      ["TTFT", num(s.ttft_s) ? esc(BTI18N.t('ui.seconds', { n: s.ttft_s.toFixed(1) })) : "-"],
      run ? (num(started) ? [esc(BTI18N.t('slots.elapsed')), esc(dur((now - started) * 1000))] : null) : [esc(BTI18N.t('slots.duration')), last && num(last.duration_s) ? esc(BTI18N.t('ui.seconds', { n: last.duration_s.toFixed(1) })) : "-"]])
    + `</section>`;
  const context = `<section>${head(esc(BTI18N.t('slots.context')), `<b>${kc(C.used)}</b><span class="u"> / ${kc(C.n)} · ${pctOf(C.used, C.n)}%</span>`)}`
    + `<div class="vis">${seg([["var(--fg-2)", C.cached / C.n], ["var(--fg-3)", (C.read + C.other) / C.n], ["var(--accent)", C.gen / C.n]])}</div>`
    + kvs([[esc(BTI18N.t('slots.cacheHit')), prefixHit(s) != null ? `${prefixHit(s)}%` : "-"],
      [esc(BTI18N.t('slots.cachedPrefix')), kc(Math.round(C.cached))], [esc(BTI18N.t('slots.promptRead')), kc(Math.round(C.read + C.other))],
      num(readMs) ? [esc(BTI18N.t('slots.readTime')), esc(BTI18N.t('ui.seconds', { n: (readMs / 1000).toFixed(2) }))] : null]) + `</section>`;
  const pos = s.accept_pos || [];
  const drafting = !drafts(s) ? "" : `<section>${head(esc(BTI18N.t('slots.drafting')), `<b>${acc != null ? `${acc}%` : "-"}</b><span class="u"> ${esc(BTI18N.t('slots.accepted'))}</span>`)}`
    + `<div class="vis grow">${pos.length ? `<div class="pos" title="${esc(BTI18N.t('slots.acceptanceTitle', { n: pos.length }))}">${pos.map((p, i) => `<i style="height:${(p * 100).toFixed(0)}%" title="${esc(BTI18N.t('slots.positionTitle', { n: i + 1, pct: Math.round(p * 100) }))}"></i>`).join("")}</div>` : ""}</div>`
    + kvs([[esc(BTI18N.t('slots.avgWindow')), num(s.draft_len) ? s.draft_len.toFixed(1) : "-"], [esc(BTI18N.t('slots.drafts')), num(s.drafts_offered) ? `${fmt(s.drafts_accepted)} <span class="u">/ ${fmt(s.drafts_offered)}</span>` : "-"],
      [esc(BTI18N.t('slots.tokensStep')), num(s.draft_len) && acc != null ? (1 + s.draft_len * acc / 100).toFixed(2) : "-"], [esc(BTI18N.t('slots.rejected')), num(s.drafts_offered) ? fmt(s.drafts_offered - s.drafts_accepted) : "-"]]) + `</section>`;
  const tiers = hit ? [["var(--t-vram)", hit.vram], ["var(--t-peer)", hit.peer || 0], ["var(--t-cpu)", hit.cpu]] : null;
  const experts = !hit ? "" : `<section>${head(esc(BTI18N.t('slots.expertLookups')), `<b>${pct(hit.vram)}</b><span class="u"> ${esc(BTI18N.t('slots.inVram'))}</span>`)}`
    + `<div class="vis grow">${size === "quarter" ? seg(tiers) : cellBlock(tiers)}</div>`
    + kvs([hit.peer != null ? [esc(BTI18N.t('slots.peerCard')), pct(hit.peer)] : null, [esc(BTI18N.t('slots.lookups')), per(hit.lookups_s)],
      hit.peer != null ? [esc(BTI18N.t('slots.overPcie')), per(hit.peer_s)] : null, [esc(BTI18N.t('slots.fromRam')), per(hit.ram_s)]]) + `</section>`;
  const H = mine(reqs, s).slice(0, 6);
  const history = `<section><h4>${esc(BTI18N.t('slots.recent'))}</h4>${H.length ? `<table class="mini"><thead><tr><th>${esc(BTI18N.t('slots.thTime'))}</th><th>${esc(BTI18N.t('slots.thEndpoint'))}</th><th class="r">${esc(BTI18N.t('slots.thOut'))}</th><th class="r">${esc(BTI18N.t('slots.tokS'))}</th></tr></thead><tbody>${H.map(r => `<tr><td>${clock(r.time * 1000)}</td><td class="dim">${esc(ep(r.path))}</td><td class="r">${fmt(r.output_tokens)}</td><td class="r">${num(r.decode_tok_s) ? r.decode_tok_s.toFixed(1) : "-"}</td></tr>`).join("")}</tbody></table>` : `<div class="dim">${esc(BTI18N.t('slots.noneYet'))}</div>`}</section>`;
  return { request, context, drafting, experts, history, where };
}
// a small block of hex cells in the tier colours, echoing the hero map: 60 cells, one per 1/60 of this slot's lookups
function cellBlock(parts) {
  const C = 15, R = 4, n = C * R, tot = parts.reduce((a, p) => a + p[1], 0) || 1;
  const k = parts.map(p => Math.round(p[1] / tot * n)); k[0] += n - k.reduce((a, b) => a + b, 0);
  const col = []; parts.forEach((p, i) => { for (let j = 0; j < k[i]; j++) col.push(p[0]); });
  const w = 10, h = w * 1.1547, sx = w + 1.6, sy = h * .75 + 1.4;
  let g = "";
  for (let r = 0, i = 0; r < R; r++) for (let c = 0; c < C; c++, i++) {
    const cx = w / 2 + c * sx + (r % 2 ? sx / 2 : 0), cy = h / 2 + r * sy;
    g += `<polygon points="${[0, 1, 2, 3, 4, 5].map(q => { const a = Math.PI / 3 * q - Math.PI / 2; return `${(cx + Math.cos(a) * h / 2).toFixed(1)},${(cy + Math.sin(a) * h / 2).toFixed(1)}`; }).join(" ")}" fill="${col[i]}"/>`;
  }
  return `<svg class="cb" viewBox="0 0 ${(C * sx + sx / 2).toFixed(1)} ${((R - 1) * sy + h).toFixed(1)}" preserveAspectRatio="xMinYMax meet" aria-hidden="true">${g}</svg>`;
}
// the one chart that spans a card: the slot's decode rate over 60 s; tokens accepted per window as faint ticks under it (PENDING)
function slotStrip(s, series, max) {
  const A = tail(s.accept_hist || []).map(v => v > 0 ? v : null), amax = Math.max(1, ...A.filter(num));
  const y = v => 100 - 6 - Math.min(v, max) / max * 90;
  const ticks = A.map((v, i) => v == null ? "" : `<line x1="${(i / (A.length - 1) * 100).toFixed(2)}" x2="${(i / (A.length - 1) * 100).toFixed(2)}" y1="100" y2="${(100 - v / amax * 22).toFixed(1)}" stroke="var(--basalt-500)" stroke-width="1" vector-effect="non-scaling-stroke"/>`).join("");
  const run = s.is_processing, line = lines(series, y).map(p => poly(p, `stroke="${run ? "var(--accent)" : "var(--fg-3)"}" stroke-width="1.4"`)).join("");
  const a = stats(A);
  return `<div class="strip"><div class="sh"><span>${esc(BTI18N.t('slots.decodeLast60Max', { max: tick(max) }))}</span><span>${a ? esc(BTI18N.t('slots.avgTokWindow', { avg: a.avg.toFixed(2) })) : ""}</span></div>`
    + `<div class="sc"><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">${baseLine}${ticks}${line}</svg></div></div>`;
}
function slotCard(s, series, reqs, max, size, want) {
  const run = s.is_processing, X = slotSections(s, series, reqs, size), gap = "<section></section>";
  // "Slot 1 · OpenAI · chat", the API name in orange while the slot runs, then the request's endpoint; the state word is the tooltip
  const head = `<header title="${esc(BTI18N.t('slots.slotTitle', { n: s.id + 1, state: slotWord(s) }))}"><b>${esc(BTI18N.t('slots.slotNamed', { n: s.id + 1 }))}</b><span class="sep">·</span><span class="${run ? "hot" : ""}">${esc(API[s.api] || s.api || slotWord(s))}</span>`
    + `${X.where ? `<span class="sep">·</span><span>${esc(ep(X.where))}</span>` : ""}</header>`;
  // a section another slot shows and this one lacks keeps its column, empty, so the cards line up
  const body = X.request + X.context + (want.draft ? X.drafting || gap : "") + (want.hit ? X.experts || gap : "") + (size === "full" ? X.history : "");
  return `<article class="scard ${size}${run ? "" : " idle"}">${head}<div class="secs" style="--secs:${want.cols}">${body}</div>${size === "quarter" ? "" : slotStrip(s, series, max)}</article>`;
}
// no slot is up (no model, a load, sleep): the cards' layout, quiet
function slotsDown(total) {
  const n = Math.min(Math.max(1, total), 4), size = n === 1 ? "full" : n === 2 ? "half" : "quarter";
  const card = k => `<article class="scard ${size} idle"><header><b>${esc(BTI18N.t('slots.slotNamed', { n: k + 1 }))}</b></header><div class="secs" style="--secs:repeat(2, minmax(0, 1fr))">`
    + `<section><h4>${esc(BTI18N.t('slots.lastRequest'))}</h4><div class="xl">-<small>tok/s</small></div></section>`
    + `<section><h4>${esc(BTI18N.t('slots.context'))}</h4><div class="big"><b>-</b></div><div class="vis">${seg([])}</div></section></div></article>`;
  return `<div class="sdown"><div class="scards n${n}">${Array.from({ length: n }, (_, k) => card(k)).join("")}</div></div>`;
}
// with many slots only the busy ones and those that ran in the last 60 s are listed, the rest being idle capacity
function drawSlots(all, allSeries, reqs, total) {
  const slots = all.filter((s, k) => total <= 4 || s.is_processing || allSeries[k].some(x => x > 0)), series = [];
  all.forEach((s, k) => { series[s.id] = allSeries[k]; });
  const n = slots.length;
  if (!all.length) return html($("#p-slots"), slotsDown(total));
  if (!n) return html($("#p-slots"), `<div class="sidle"><b>${esc(BTI18N.t('slots.noSlotsInUse'))}</b><span> ${esc(BTI18N.t('slots.slotsAvailable', { total }))}</span></div>`);
  if (n > 4) return html($("#p-slots"), slotRows(slots, series));
  // the strips' axis covers each card's number too, so an idle strip's axis is not under it
  const shown = slots.map(s => s.is_processing ? s.tok_s : (mine(reqs, s)[0] || {}).decode_tok_s).filter(num);
  const max = nice(Math.max(20, ...shown, ...series.flatMap(a => a.filter(num)))), size = n === 1 ? "full" : n === 2 ? "half" : "quarter";
  // one column per section any slot shows
  const draft = slots.some(drafts), hit = slots.some(s => s.hit != null);
  const want = { draft, hit, cols: `repeat(${2 + draft + hit}, minmax(0, 1fr))${size === "full" ? " minmax(0, 1.3fr)" : ""}` };
  html($("#p-slots"), `<div class="scards n${n}">${slots.map(s => slotCard(s, series[s.id], reqs, max, size, want)).join("")}</div>`);
}

/* ---- Requests: queue and history | tokens per request | last and best, cache | totals ---- */
function requestsPane(live, reqs, multi) {
  const rows = [];
  if (!multi && (live.state === "reading" || live.state === "generating"))
    rows.push({ t: Date.now() / 1000 - (live.elapsed_s || 0), id: BTI18N.t('requests.running'), path: "", out: live.generated, tps: live.tok_s, dur: live.elapsed_s, live: true });
  reqs.forEach(r => rows.push({ t: r.time, id: r.id, slot: r.slot, path: r.path, out: r.output_tokens, tps: r.decode_tok_s, dur: r.duration_s, finish: r.finish }));
  if (!rows.length) return `<div class="qnone">${esc(BTI18N.t('requests.noRequestsYet'))}</div>`;
  return `<table><thead><tr><th>${esc(BTI18N.t('requests.thTime'))}</th><th>${esc(BTI18N.t('requests.thId'))}</th>${multi ? `<th>${esc(BTI18N.t('requests.thSlot'))}</th>` : ""}<th>${esc(BTI18N.t('requests.thEndpoint'))}</th><th class="r">${esc(BTI18N.t('requests.thOutput'))}</th><th class="r">${esc(BTI18N.t('requests.thRate'))}</th><th class="r">${esc(BTI18N.t('requests.thDuration'))}</th></tr></thead><tbody>`
    + rows.map(r => {
      // a request that did not simply stop is marked on its id, with the reason
      const odd = r.finish && r.finish !== "stop" ? (r.finish === "error" ? "err" : "warn") : "";
      return `<tr${r.live ? ` class="live"` : ""}><td>${clock(r.t * 1000)}</td><td class="${odd}">${esc(r.id)}${odd ? ` · ${esc(r.finish)}` : ""}</td>`
        + (multi ? `<td class="dim">${num(r.slot) ? esc(BTI18N.t('requests.slotLabel', { n: r.slot + 1 })) : "-"}</td>` : "")
        + `<td>${r.live ? "-" : esc(ep(r.path))}</td><td class="r">${num(r.out) ? fmt(r.out) : "-"}</td><td class="r">${num(r.tps) ? r.tps.toFixed(1) : "-"}</td>`
        + `<td class="r">${num(r.dur) ? esc(BTI18N.t('ui.seconds', { n: r.dur.toFixed(1) })) : "-"}</td></tr>`;
    }).join("") + `</tbody></table>`;
}
const mss = s => `${Math.floor(s / 60)}:${p2(Math.floor(s % 60))}`;
function queuePane(live) {
  const q = live.queue || [], n = live.queued || 0;
  if (!n && !q.length) return `<div class="qnone">${esc(BTI18N.t('requests.queueEmpty'))}</div>`;
  const toks = q.reduce((t, r) => t + (num(r.prompt_tokens) ? r.prompt_tokens : 0), 0);
  return `<div class="qsum"><span>${esc(BTI18N.t('requests.promptWaiting', { n: fmt(Math.max(n, q.length)) }))}</span><span>${esc(BTI18N.t('requests.tokToRead', { n: fmt(toks) }))}</span></div>`
    + `<table><thead><tr><th>${esc(BTI18N.t('requests.thApi'))}</th><th class="r">${esc(BTI18N.t('requests.thPromptTok'))}</th><th class="r">${esc(BTI18N.t('requests.thWaiting'))}</th></tr></thead><tbody>`
    + q.map(r => `<tr><td>${esc(API[r.api] || r.api || "-")}</td><td class="r">${num(r.prompt_tokens) ? fmt(r.prompt_tokens) : "-"}</td><td class="r">${mss(r.waited_s || 0)}</td></tr>`).join("")
    + `</tbody></table>`;
}
// stacked columns, one per recent request, oldest first: prompt read (the uncached part) / generated, scaled to the largest
function ctxHistory(reqs) {
  const h = reqs.slice(0, 24).reverse().map(r => ({ p: (r.prompt_tokens || 0) - clamp(r.reused || 0, 0, r.prompt_tokens || 0), g: r.output_tokens || 0 }));
  if (!h.length) return `<h3>${esc(BTI18N.t('requests.tokensPerRequest'))}</h3><div class="qnone">${esc(BTI18N.t('requests.noRequestsYet'))}</div>`;
  const W = 480, H = 100, step = W / h.length, bw = step * .62;
  const top = nice(Math.max(1, ...h.map(r => r.p + r.g)) / 1.15);
  let g = "";
  h.forEach((r, i) => {
    let y = H; const x = i * step + (step - bw) / 2;
    [["p", "rgba(154, 164, 173, .5)"], ["g", "var(--accent)"]].forEach(([k, col]) => {
      const hh = r[k] / top * H; y -= hh;
      g += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${hh.toFixed(1)}" fill="${col}"/>`;
    });
  });
  return `<div class="cx-hist"><h3>${esc(BTI18N.t('requests.tokensPerRequest'))}<span>${esc(BTI18N.t('requests.lastN', { n: h.length }))}</span></h3>`
    + `<div class="lg"><span style="--c:rgba(154,164,173,.6)">${esc(BTI18N.t('requests.legendPromptRead'))}</span><span style="--c:var(--accent)">${esc(BTI18N.t('requests.legendGenerated'))}</span></div><div class="cx-chart">`
    + `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="${esc(BTI18N.t('requests.tokensPerRequest'))}">`
    + `<line x1="0" x2="${W}" y1="${H}" y2="${H}" stroke="var(--line)"/><line x1="0" x2="${W}" y1="${H / 2}" y2="${H / 2}" stroke="var(--line-soft)" stroke-dasharray="2 4"/>${g}</svg>`
    + `<span class="tk" style="top:0">${kc(top)}</span><span class="tk" style="top:50%">${kc(top / 2)}</span><span class="tk" style="top:100%">0</span>`
    + `<div class="xl"><span>${esc(BTI18N.t('requests.oldest'))}</span><span>${esc(BTI18N.t('requests.latest'))}</span></div></div></div>`;
}
function lastList(reqs, best) {
  const r = reqs[0], bd = best.decode, bp = bestRead(best, reqs);
  return `<h3>${esc(BTI18N.t('requests.lastRequest'))}</h3><dl class="kv">`
    + kv(esc(BTI18N.t('requests.prompt')), r && num(r.prompt_tokens) ? num(r.prompt_ms) ? esc(BTI18N.t('requests.promptTokensTimed', { tokens: fmt(r.prompt_tokens), seconds: (r.prompt_ms / 1000).toFixed(2) })) : esc(BTI18N.t('requests.promptTokensPlain', { tokens: fmt(r.prompt_tokens) })) : "-")
    + kv(esc(BTI18N.t('requests.prefixCacheHit')), r && r.prompt_tokens > 0 && num(r.reused) ? `${Math.round(r.reused / r.prompt_tokens * 100)}%` : "-")
    + kv(esc(BTI18N.t('requests.decode')), r && num(r.decode_tok_s) ? `${r.decode_tok_s.toFixed(1)} tok/s` : "-") + `</dl>`
    + `<h3>${esc(BTI18N.t('requests.bestSinceStarted'))}</h3><dl class="kv">`
    + (bd ? `<div title="${esc(BTI18N.t('requests.bestDecodeTitle', { id: bd.id, tokens: fmt(bd.output_tokens), time: clock(bd.time * 1000) }))}"><dt>${esc(BTI18N.t('requests.decode'))}</dt><dd>${fmt(bd.tok_s, 1)} tok/s</dd></div>` : kv(BTI18N.t('requests.decode'), "-"))
    + (bp ? `<div title="${esc(BTI18N.t('requests.bestPrefillTitle', { id: bp.id, tokens: fmt(bp.read_tokens), time: clock(bp.time * 1000) }) + (bp.recent ? `, ${esc(BTI18N.t('requests.fastestRecent'))}` : ""))}"><dt>${esc(BTI18N.t('requests.prefill'))}</dt><dd>${fmt(bp.tok_s)} tok/s</dd></div>` : kv(BTI18N.t('requests.prefill'), "-")) + `</dl>`;
}
function cacheList(conv, live) {
  const up = !["unloaded", "asleep", "loading"].includes(live.state) && conv, refused = up && num(conv.refused) && conv.refused > 0;
  if (!cached(conv, live) && !refused) return "";
  return `<h3>${esc(BTI18N.t('requests.conversationCache'))}</h3><dl class="kv">${cached(conv, live) ? kv(esc(BTI18N.t('requests.cached')), esc(BTI18N.t('requests.chatCachedLine', { n: conv.parked, gib: gib(conv.bytes) }))) : ""}`
    + (num(conv.evictions) && cached(conv, live) ? kv(esc(BTI18N.t('requests.evictedToMakeRoom')), fmt(conv.evictions)) : "")
    + (refused ? kv(esc(BTI18N.t('requests.parkingRefused')), fmt(conv.refused)) : "")
    + (num(conv.restored) && cached(conv, live) ? kv(esc(BTI18N.t('requests.lastRestore')), num(conv.restored_ms) ? esc(BTI18N.t('requests.restoredTimed', { tokens: fmt(conv.restored), ms: Math.round(conv.restored_ms) })) : esc(BTI18N.t('requests.restoredPlain', { tokens: fmt(conv.restored) }))) : "") + `</dl>`;
}
