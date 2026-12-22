// Every portfolio is ₹100 crore, so ₹1 crore is 1%. A model's limit is its one-day 99% VaR.
// In each picture losses hang from the zero line, the limit is the surface of the ground, and the
// part of a loss that goes through the ground is pink.
{
const el = id => document.getElementById(id);
const D = JSON.parse(el("data").textContent);
const raw = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer;
for (const b of Object.values(D.books)) for (const k in b) b[k] = new Float32Array(raw(b[k]));
for (const k in D.lead) D.lead[k] = Array.from(new Float64Array(raw(D.lead[k])));

const STD = "GJR-FHS", ML = "GBM+CP", YEAR = 250, SHALLOW = 0.3, DEEP = 8, PASS = 1.645;
const DAYS = D.dates.length - D.first;
const ABOUT = {
  "Nifty 50": "the Nifty 50 index", "Bank Nifty": "the Bank Nifty index",
  "Large cap": "the 30 most traded shares", "Mid cap": "the shares ranked 101 to 200 by trading",
  "Financials": "15 financial companies", "Technology": "10 technology companies",
  "Momentum": "30 of last year’s winners", "Momentum long-short": "last year’s winners bought and losers sold short",
};
const EVENTS = {
  "2020-03-23": "Covid lockdown", "2021-04-12": "second Covid wave", "2022-02-24": "Russia invades Ukraine",
  "2023-01-27": "Adani sell-off", "2024-03-13": "small-cap rout", "2024-06-04": "election count",
  "2024-08-05": "global sell-off", "2025-04-07": "US tariffs", "2026-03-23": "Iran conflict",
};
const style = getComputedStyle(document.documentElement);
const C = Object.fromEntries(["sky", "rule", "ground", "ink", "soft", "snow", "mist", "loss", "hit", "ml"]
  .map(k => [k, style.getPropertyValue("--" + k).trim()]));
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

const at = date => D.dates.indexOf(date);
const nice = i => new Date(D.dates[i] + "T00:00").toLocaleDateString("en-GB", {day: "numeric", month: "long", year: "numeric"});
const named = i => nice(i) + (EVENTS[D.dates[i]] ? ` (${EVENTS[D.dates[i]]})` : "");
const cr = v => "₹" + v.toFixed(1) + " crore";
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const ease = p => 1 - (1 - p) ** 3;
const gutter = w => Math.max(18, w * .05);
const font = (px, weight = 500) => `${weight} ${px}px Archivo, sans-serif`;

function fit(cv) {
  const r = Math.min(devicePixelRatio || 1, 2.5), w = cv.clientWidth, h = cv.clientHeight;
  const W = Math.round(w * r), H = Math.round(h * r);
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  const c = cv.getContext("2d");
  c.setTransform(r, 0, 0, r, 0, 0);
  c.clearRect(0, 0, w, h);
  return [c, w, h];
}

function animate(ms, step) {
  if (still) return step(1);
  const t0 = performance.now(), go = t => { const p = clamp((t - t0) / ms, 0, 1); step(p); if (p < 1) requestAnimationFrame(go); };
  requestAnimationFrame(go);
}

/* ---- losses, limit and what broke through, for days a to b ---- */
function terrain(c, w, h, {a, b, x, step, top, unit, loss, limit, tail, grow = () => 1, every, labels = h, other}) {
  const y = v => top + v * unit;
  const bar = step > 6 ? Math.min(24, step * .7) : Math.max(1.2, step * .72);
  const rod = (i, len, wide = bar) => {
    const r = Math.min(4, wide / 2);
    c.beginPath(); c.roundRect(x(i) + (step - wide) / 2, top, wide, len, [0, 0, r, r]); c.fill();
  };

  const ground = new Path2D();
  ground.moveTo(-4, h + 4);
  ground.lineTo(-4, y(limit(a)));
  for (let i = a; i <= b; i++) { ground.lineTo(x(i), y(limit(i))); ground.lineTo(x(i) + step, y(limit(i))); }
  const end = y(tail ?? limit(b));
  ground.lineTo(x(b) + step, end); ground.lineTo(w + 4, end); ground.lineTo(w + 4, h + 4);
  ground.closePath();

  const marks = [];
  if (every) for (let v = every; y(v) < h - 14; v += every) marks.push(v);
  c.fillStyle = C.rule;
  for (const v of marks) c.fillRect(0, Math.round(y(v)), w, 1);
  for (let i = a; i <= b; i++) {
    const l = loss(i);
    if (l > 0) { if (l <= limit(i)) { c.fillStyle = C.loss; rod(i, l * unit * grow(i)); } }
    else { c.fillStyle = C.rule; c.fillRect(x(i) + (step - bar) / 2, top - 4, bar, 4); }
  }
  c.fillStyle = C.ground;
  c.fill(ground);
  c.save(); c.clip(ground); c.fillStyle = "rgba(169,203,216,.13)";
  for (const v of marks) c.fillRect(0, Math.round(y(v)), w, 1);
  c.restore();
  c.fillStyle = C.hit;
  for (let i = a; i <= b; i++) if (loss(i) > limit(i)) rod(i, loss(i) * unit * grow(i), Math.max(bar, 2.6));
  c.fillStyle = C.ink;
  c.fillRect(0, top - 1, w, 1.5);

  if (other) {
    c.beginPath();
    for (let i = a; i <= b; i++) { c.lineTo(x(i), y(other(i))); c.lineTo(x(i) + step, y(other(i))); }
    c.lineJoin = "round";
    c.strokeStyle = C.sky; c.lineWidth = 5; c.globalAlpha = .55; c.stroke();
    c.strokeStyle = C.ml; c.lineWidth = 3; c.globalAlpha = 1; c.stroke();
  }
  c.font = font(12.5); c.textBaseline = "bottom"; c.textAlign = "left";
  const side = gutter(w);
  const i0 = clamp(a + Math.floor((side - 4 - x(a)) / step), a, b), i1 = clamp(a + Math.ceil((side + 40 - x(a)) / step), a, b);
  const edges = [];                                      // what a label must not sit on
  for (let i = i0; i <= i1; i++) edges.push(y(limit(i)), ...(other ? [y(other(i))] : []));
  const lo = Math.min(...edges) - 2, hi = Math.max(...edges) + 2;
  for (const v of marks) if (y(v) < labels && (y(v) < lo || y(v) - 17 > hi)) {
    c.fillStyle = y(v) < lo ? C.soft : C.mist;
    c.fillText("₹" + v + " cr", side, y(v) - 2);
  }
  return y;
}

/* ---- opening picture: the Covid crash ---- */
const hero = el("hero"), tape = el("tape"), edge = el("edge"), pop = el("pop");
let mode = "idle", shown = 0;

function idle() {
  const [c, w, h] = fit(tape), small = w < 820, b = D.books["Large cap"], k = at("2020-03-23");
  const top = el("pitch").offsetTop + el("pitch").offsetHeight + (small ? 24 : 40), unit = (h - top) / 19.6;
  const px = w * (small ? .66 : .7), step = Math.max(8, px / k), x = i => px + (i - k - .5) * step;
  const a = Math.max(0, Math.floor(k - px / step - 1)), z = Math.ceil(k + (w - px) / step + 1);
  const y = terrain(c, w, h, {a, b: Math.max(a, Math.round(a + (z - a) * shown)), x, step, top, unit, every: 5, labels: small ? 0 : h - 140,
    loss: i => b.loss[i], limit: i => b[STD][i]});
  const s = el("spike"), l = el("legend");
  s.style.cssText = `right:${w - px + step / 2 + 12}px;top:${y(12.5)}px;opacity:${shown > .75 ? 1 : 0}`;
  l.style.cssText = small ? `bottom:auto;top:${y(5.6)}px` : "";
}

/* ---- the game ---- */
let G = null, frame = 0, before = 0;
const FIRST = ["Momentum", at("2023-09-05")];

function begin(book, first) {
  const b = D.books[book];
  G = {book, first, b, mine: [], clock: 0, wait: 1.3, speed: 5.6, limit: clamp(b[STD][first - 1], 1, 5), cost: [0, 0, 0], hits: [0, 0, 0], pop: 0, paused: false, key: 0, born: performance.now()};
  mode = "play";
  el("result").hidden = true; hero.hidden = false;
  for (const id of ["pitch", "legend", "spike"]) el(id).hidden = true;
  hero.querySelector("nav").hidden = true;
  el("hud").hidden = edge.hidden = false;
  el("hint").textContent = "Your limit for tomorrow. Drag it" + (matchMedia("(pointer: coarse)").matches ? " up or down" : ", or hold ↑ or ↓");
  hero.classList.add("play");
  el("pause").textContent = "Pause"; el("fast").setAttribute("aria-pressed", "false");
  for (const [k, v] of Object.entries({role: "slider", tabindex: 0, "aria-label": "Your limit for tomorrow, in crore", "aria-valuemin": SHALLOW, "aria-valuemax": DEEP})) tape.setAttribute(k, v);
  hero.scrollIntoView({behavior: "instant", block: "start"});
  tape.focus({preventScroll: true});
  scores();
  before = performance.now();
  cancelAnimationFrame(frame);
  frame = requestAnimationFrame(tick);
}

function setLimit(v) {
  G.limit = clamp(v, SHALLOW, DEEP);
  G.moved = true;
}

function settle(quiet) {
  const k = G.mine.length, i = G.first + k, l = G.b.loss[i];
  G.mine.push(G.limit);
  [G.limit, G.b[STD][i], G.b[ML][i]].forEach((v, j) => { G.cost[j] += Score.points(l, v); G.hits[j] += l > v; });
  if (quiet) return;
  if (l > G.limit) {
    pop.textContent = `${cr(l)} lost`;
    pop.classList.remove("on"); hero.classList.remove("hit"); G.pop = pop.offsetWidth;   // reading it restarts the animation
    pop.classList.add("on"); hero.classList.add("hit");
    el("say").textContent = `Day ${k + 1}: lost ${cr(l)}, limit ${cr(G.limit)}. Broke through.`;
  }
  scores();
}

function scores() {
  el("dayno").textContent = Math.min(G.mine.length + 1, YEAR);
  const low = Math.min(...G.cost.map(v => +v.toFixed(1)));
  G.cost.forEach((v, j) => {
    el("p" + j).textContent = v.toFixed(1);
    el("h" + j).style.setProperty("--n", G.hits[j]);
    el("p" + j).parentElement.classList.toggle("lead", G.mine.length > 0 && +v.toFixed(1) === low);
  });
}

function geometry() {
  const w = tape.clientWidth, h = tape.clientHeight, small = w < 820, hud = el("hud");
  const top = hud.offsetTop + hud.offsetHeight + (small ? 16 : 28);
  return {small, top, unit: (h - top - 10) / DEEP, now: w * (small ? .56 : .74), step: small ? 9 : 14};
}

function drawGame() {
  const [c, w, h] = fit(tape), {small, top, unit, now, step} = geometry();
  const rise = still ? 1 : ease(clamp((performance.now() - G.born) / 800, 0, 1)), sink = (1 - rise) * DEEP * 1.1;
  const x = k => now + (k - G.clock) * step, a = Math.floor(G.clock - now / step) - 1, b = G.mine.length - 1;
  const past = k => (k < 0 ? G.b[STD][G.first + k] : G.mine[k]) + sink;
  const y = terrain(c, w, h, {a, b, x, step, top, unit, every: 2, tail: G.limit + sink, loss: k => G.b.loss[G.first + k], limit: past,
    grow: k => k === b && b >= 0 && !still ? clamp((G.clock - k - 1) / G.speed / .11, .12, 1) : rise});
  edge.style.transform = `translate(${now}px,${y(G.limit + sink)}px)`;
  edge.classList.toggle("up", h - y(G.limit) < (small ? 120 : 112));
  el("mine").textContent = cr(G.limit);
  pop.style.transform = `translate(${Math.min(now + (small ? 8 : 34), w - G.pop - 12)}px,${top + 10}px)`;
  tape.setAttribute("aria-valuenow", G.limit.toFixed(1));
  tape.setAttribute("aria-valuetext", cr(G.limit));
}

function tick(t) {
  if (mode !== "play") return;
  const dt = Math.min(.05, (t - before) / 1000);
  before = t;
  if (G.key) setLimit(G.limit + G.key * 3.4 * dt);
  if (!G.paused) {
    if (G.wait > 0) G.wait -= dt;
    else if (G.mine.length < YEAR || G.clock < YEAR) G.clock += dt * G.speed;
    while (G.mine.length < Math.min(YEAR, Math.floor(G.clock))) settle();
    if (G.clock > 20 && G.moved) el("hint").textContent = `costs you ${(G.limit / 100).toFixed(3)} points a day`;
  }
  drawGame();
  if (G.mine.length === YEAR && G.clock >= YEAR + .6) return finish();
  if (G.mine.length === YEAR) G.clock += dt;
  frame = requestAnimationFrame(tick);
}

function pause(on) {
  if (mode !== "play") return;
  G.paused = on;
  el("pause").textContent = on ? "Carry on" : "Pause";
}

el("start").onclick = () => begin(...FIRST);
el("again").onclick = () => {
  const names = Object.keys(D.books);
  let book;
  do book = names[Math.floor(Math.random() * names.length)]; while (book === G.book);
  begin(book, D.first + Math.floor(Math.random() * (DAYS - YEAR)));
};
el("pause").onclick = () => { pause(!G.paused); tape.focus({preventScroll: true}); };
el("fast").onclick = e => {
  const on = G.speed < 8;
  G.speed = on ? 12 : 5.6;
  e.currentTarget.setAttribute("aria-pressed", on);
  tape.focus({preventScroll: true});
};
el("skip").onclick = () => { while (G.mine.length < YEAR) settle(true); finish(); };

tape.addEventListener("pointerdown", e => {
  if (mode !== "play") return;
  tape.setPointerCapture(e.pointerId);
  const y0 = e.clientY, v0 = G.limit, {unit} = geometry();
  const move = m => setLimit(v0 + (m.clientY - y0) / unit);
  const up = () => { tape.removeEventListener("pointermove", move); };
  tape.addEventListener("pointermove", move);
  tape.addEventListener("pointerup", up, {once: true});
  tape.addEventListener("pointercancel", up, {once: true});
});
tape.addEventListener("keydown", e => {
  if (mode !== "play") return;
  if (e.key === "ArrowUp" || e.key === "ArrowDown") { G.key = e.key === "ArrowUp" ? -1 : 1; e.preventDefault(); }
  if (e.key === " ") { pause(!G.paused); e.preventDefault(); }
});
tape.addEventListener("keyup", () => { if (G) G.key = 0; });
tape.addEventListener("blur", () => { if (G) G.key = 0; });
document.addEventListener("visibilitychange", () => { if (document.hidden) pause(true); });
const heroSeen = new IntersectionObserver(([e]) => { if (e.intersectionRatio < .3) pause(true); }, {threshold: .3});
heroSeen.observe(hero);

/* ---- result ---- */
function finish() {
  mode = "done";
  cancelAnimationFrame(frame);
  hero.classList.remove("play", "hit");
  hero.hidden = true;
  el("result").hidden = false;
  const pts = G.cost.map(v => +v.toFixed(1)), low = Math.min(...pts), beat = [1, 2].filter(j => pts[0] < pts[j]);
  const who = ["You", "the standard model", "the ML model"];
  el("won").textContent = beat.length === 2 ? "You beat both models."
    : beat.length === 0 ? "Both models beat you."
    : `You beat ${who[beat[0]]}, but not ${who[3 - beat[0]]}.`;
  el("ran").textContent = `You ran the ${G.book} portfolio: ${ABOUT[G.book]}. The year was ${nice(G.first)} to ${nice(G.first + YEAR - 1)}.`;
  const limits = [k => G.mine[k], k => G.b[STD][G.first + k], k => G.b[ML][G.first + k]];
  limits.forEach((f, j) => {
    let sum = 0;
    for (let k = 0; k < YEAR; k++) sum += f(k);
    el("r" + j).textContent = pts[j].toFixed(1);
    el("r" + j).closest("figure").classList.toggle("win", pts[j] === low);
    el("n" + j).textContent = `${G.hits[j]} broke through (Basel ${Score.zone(G.hits[j])} zone). Average limit ${cr(sum / YEAR)}.`;
    el("c" + j).setAttribute("aria-label", `${pts[j].toFixed(1)} points. ${el("n" + j).textContent}`);
  });
  let worst = 0;
  for (let k = 0; k < YEAR; k++) if (G.b.loss[G.first + k] > G.b.loss[G.first + worst]) worst = k;
  G.worst = worst;
  const l = G.b.loss[G.first + worst], v = limits.map(f => f(worst));
  el("worst").innerHTML = "";
  const lead = document.createElement("b");
  lead.textContent = `The worst day was ${named(G.first + worst)}. `;
  el("worst").append(lead, `The portfolio lost ${cr(l)}. Your limit was ${cr(v[0])}, the standard model’s ${cr(v[1])} and the ML model’s ${cr(v[2])}.`
    + (v.every(z => l > z) ? " Nobody saw it coming." : v[0] >= l ? " You were ready for it." : ""));
  panels();
  el("result").scrollIntoView({behavior: "instant", block: "start"});
  el("result").focus({preventScroll: true});
}

function panels() {
  if (el("result").hidden) return;
  const loss = k => G.b.loss[G.first + k], top = 14;
  [k => G.mine[k], k => G.b[STD][G.first + k], k => G.b[ML][G.first + k]].forEach((limit, j) => {
    const [c, w, h] = fit(el("c" + j)), step = w / YEAR, x = k => k * step;
    const y = terrain(c, w, h, {a: 0, b: YEAR - 1, x, step, top, unit: (h - top) / Math.max(DEEP, loss(G.worst) * 1.12), loss, limit});
    const over = loss(G.worst) - limit(G.worst);
    if (over <= 0) return;
    const left = x(G.worst) > w / 2;
    const text = cr(over) + " through";
    c.font = font(15, 650); c.textBaseline = "middle"; c.textAlign = "left";
    const wide = c.measureText(text).width + 16, tx = x(G.worst) + (left ? -wide : 2), ty = Math.min(h - 15, y(loss(G.worst)) - 13);
    c.fillStyle = C.hit; c.fillRect(tx, ty - 13, wide, 26);
    c.fillStyle = C.ink; c.fillText(text, tx + 8, ty + 1);
  });
}

/* ---- every dot is a day ---- */
const MODELS = [
  ["HS", "Historical simulation", "Copies the worst days of the past year, so it notices trouble late. {{tests_hs}}"],
  ["EWMA", "RiskMetrics", "Reacts fast, but assumes mild bell-curve losses. It breaks more than twice as often as it should. {{tests_ewma}}"],
  ["GARCH-t", "GARCH-t", "Follows volatility well but still underrates the very worst losses. {{tests_garch}}"],
  [STD, "Standard model", "GJR-GARCH with filtered historical simulation. Almost exactly on target. {{tests_std}}"],
  [ML, "ML model", "Starts from the standard model’s forecast and adjusts it to market conditions. {{tests_ml}} Can you see the difference?"],
];
const names = Object.keys(D.books), dots = el("dots"), HIGH = -1.55, LOW = 4.75;
const ratio = Object.fromEntries(MODELS.map(([m]) => [m, Float32Array.from({length: DAYS * 8}, (_, n) => {
  const b = D.books[names[n % 8]], i = D.first + Math.floor(n / 8);
  return b.loss[i] / b[m][i];
})]));
let model = STD, now = ratio[STD].slice();

function drawDots() {
  const [c, w, h] = fit(dots), foot = 30, y = v => (v - HIGH) / (LOW - HIGH) * (h - foot), x = n => (Math.floor(n / 8) + .5) / DAYS * w;
  c.fillStyle = C.ground;
  c.fillRect(0, y(1), w, h);
  const r = w < 600 ? 1.7 : 2.4;
  c.fillStyle = C.loss; c.globalAlpha = .62;
  for (let n = 0; n < now.length; n++) if (now[n] <= 1) c.fillRect(x(n) - r / 2, y(now[n]) - r / 2, r, r);
  c.globalAlpha = 1;
  c.fillStyle = C.ink; c.fillRect(0, y(0), w, 1);
  c.fillStyle = "rgba(169,203,216,.13)";
  for (const v of [2, 3, 4]) c.fillRect(0, y(v), w, 1);
  const big = w < 600 ? 3.4 : 5;
  c.strokeStyle = C.ground; c.lineWidth = 2; c.fillStyle = C.hit;
  for (let n = 0; n < now.length; n++) if (now[n] > 1) { c.beginPath(); c.arc(x(n), y(now[n]), big, 0, 7); c.stroke(); c.fill(); }
  c.font = font(12.5); c.textBaseline = "bottom"; c.textAlign = "right";
  const side = w - gutter(w);
  const tag = (s, v, ink, paper) => {
    const wide = c.measureText(s).width;
    c.fillStyle = paper; c.fillRect(side - wide - 6, y(v) - 21, wide + 12, 19);
    c.fillStyle = ink; c.fillText(s, side, y(v) - 5);
  };
  tag("no gain or loss", 0, C.ink, C.snow);
  tag("the limit", 1, C.ink, C.snow);
  tag("2 times the limit", 2, C.mist, C.ground); tag("3 times", 3, C.mist, C.ground); tag("4 times", 4, C.mist, C.ground);
  const vote = at("2024-06-04") - D.first, vx = (vote + .5) / DAYS * w;
  c.textAlign = "left"; c.fillStyle = C.snow; c.font = font(14, 650);
  c.fillText("4 June 2024", vx + 14, y(3.3)); c.font = font(13); c.fillStyle = C.mist; c.fillText("Election count", vx + 14, y(3.3) + 18);
  c.font = font(12.5);
  for (let yr = 2022; yr <= 2026; yr++) {
    const i = D.dates.findIndex(d => d >= yr + "-01-01") - D.first;
    c.fillText(yr, Math.max(gutter(w), i / DAYS * w + 4), h - 8);
  }
  dots.near = (px, py) => {
    let best = -1, dist = 26 ** 2;
    for (let n = 0; n < now.length; n++) {
      const d = (x(n) - px) ** 2 + (y(now[n]) - py) ** 2 + (now[n] > 1 ? 0 : 500);
      if (d < dist) { dist = d; best = n; }
    }
    return best;
  };
  dots.where = n => [x(n), y(now[n])];
}

function choose(m) {
  model = m;
  const from = now.slice(), to = ratio[m], [, , say] = MODELS.find(z => z[0] === m);
  el("broke").textContent = to.reduce((s, v) => s + (v > 1), 0);
  el("about").textContent = say;
  for (const b of el("models").children) b.setAttribute("aria-pressed", b.dataset.m === m);
  animate(750, p => {
    if (model !== m) return;
    const q = ease(p);
    for (let n = 0; n < now.length; n++) now[n] = from[n] + (to[n] - from[n]) * q;
    drawDots();
  });
}
for (const [m, name] of MODELS) {
  const b = document.createElement("button");
  b.textContent = name; b.dataset.m = m; b.onclick = () => choose(m);
  el("models").append(b);
}

function tipAt(tip, x, y, head, lines) {
  const box = tip.parentElement, b = document.createElement("b");
  b.textContent = head;
  tip.replaceChildren(b, "\n" + lines.join("\n"));
  tip.hidden = false;
  const w = tip.offsetWidth, h = tip.offsetHeight;
  const left = x + 16 + w > box.clientWidth - 6 ? x - w - 16 : x + 16;
  tip.style.transform = `translate(${clamp(left, 6, box.clientWidth - w - 6)}px,${clamp(y - h - 12, 6, box.clientHeight - h - 6)}px)`;
}
const result = l => (l > 0 ? "Lost " : "Gained ") + cr(Math.abs(l));

dots.addEventListener("pointermove", e => {
  const n = dots.near(e.offsetX, e.offsetY);
  if (n < 0) return void (el("dottip").hidden = true);
  const b = names[n % 8], i = D.first + Math.floor(n / 8);
  tipAt(el("dottip"), ...dots.where(n), named(i), [`${b} portfolio`, `${result(D.books[b].loss[i])}. Limit ${cr(D.books[b][model][i])}`]);
});
dots.addEventListener("pointerleave", () => { el("dottip").hidden = true; });

/* ---- would you sign it off? ---- */
const REPLY = {
  yes: "You approved it, and by my own rules you are right. But a pass is not proof. Scroll on: it takes surprisingly little to undo this one.",
  no: "You kept the standard model, although the challenger passed everything. So did I. Scroll on for the reasons.",
};
for (const id of ["yes", "no"]) el(id).onclick = () => {
  el("yes").setAttribute("aria-pressed", id === "yes");
  el("no").setAttribute("aria-pressed", id === "no");
  el("reply").textContent = REPLY[id];
};

/* ---- break it ---- */
const Q = {drop: false, late: false, real: false, k: +el("kout").textContent};
const hill = el("hill"), from2024 = D.dates.findIndex(d => d >= "2024-01-01") - D.first;
let curve = new Array(DAYS).fill(0), gone = [], floor = -12;

function question() {
  const g = D.lead[Q.real ? "real" : "fair"], start = Q.late ? from2024 : 0;
  const part = g.slice(start), out = new Set(Q.drop ? Score.best(part, Q.k).map(i => i + start) : []);
  const t = Score.dm(part.filter((_, i) => !out.has(i + start)));
  let sum = 0;
  const line = g.map((v, i) => (sum += i < start || out.has(i) ? 0 : v));
  return {t, line, out: [...out], g, start};
}

// The surface of the ground is the lead. Below the zero line the ML model is behind.
function drawHill() {
  const [c, w, h] = fit(hill), hi = 50, foot = 26, y = v => (hi - v) / (hi - floor) * (h - foot), x = i => (i + .5) / DAYS * w, side = gutter(w);
  const marks = [40, 30, 20, 10, 0, -10, -20, -30, -40].filter(v => v > floor + 3);
  const ground = new Path2D();
  ground.moveTo(-4, h + 4);
  ground.lineTo(-4, y(curve[0]));
  curve.forEach((v, i) => ground.lineTo(x(i), y(v)));
  ground.lineTo(w + 4, y(curve[DAYS - 1])); ground.lineTo(w + 4, h + 4);
  ground.closePath();
  c.fillStyle = C.rule;
  for (const v of marks) c.fillRect(0, Math.round(y(v)), w, 1);
  c.fillStyle = C.ground;
  c.fill(ground);
  c.save(); c.clip(ground); c.fillStyle = "rgba(169,203,216,.2)";
  for (const v of marks) c.fillRect(0, Math.round(y(v)), w, 1);
  c.restore();
  c.fillStyle = C.hit;
  for (const i of gone) c.fillRect(x(i) - 1.5, y(curve[i]) - 26, 3, 26 + Math.max(14, y(0) - y(curve[i])));
  c.font = font(12.5); c.textBaseline = "bottom"; c.textAlign = "left";
  const near = curve.slice(Math.floor(DAYS * (side - 4) / w), Math.ceil(DAYS * (side + 34) / w)).map(y);
  const lo = Math.min(...near) - 2, low = Math.max(...near) + 2;
  for (const v of marks) if (y(v) < lo || y(v) - 17 > low) {
    c.fillStyle = y(v) < lo ? C.soft : C.mist;
    c.fillText(v > 0 ? "+" + v : v < 0 ? "\u2212" + -v : "level", side, y(v) - 2);
  }
  c.fillStyle = C.soft; c.textBaseline = "top"; c.fillText("Lead of the ML model, in forecast-score points", side, 6);
  c.fillStyle = C.mist; c.textBaseline = "bottom";
  for (let yr = 2022; yr <= 2026; yr++) c.fillText(yr, Math.max(side, (D.dates.findIndex(d => d >= yr + "-01-01") - D.first) / DAYS * w + 4), h - 6);
}

function ask(quick) {
  const a = question(), from = curve.slice(), floor0 = floor, floor1 = Math.min(-12, Math.min(...a.line) - 8);
  gone = a.out;
  const t = Math.max(0, a.t);
  el("tval").textContent = (a.t < 0 ? "\u2212" : "") + Math.abs(a.t).toFixed(2);
  el("tsay").textContent = a.t > PASS ? "Better than luck" : a.t > 0 ? "Could easily be luck" : "Not even ahead";
  el("tbar").style.width = clamp(t / 3 * 100, 0, 100) + "%";
  document.querySelector(".meter").classList.toggle("fail", a.t <= PASS);
  for (const id of ["drop", "late", "real"]) el(id).setAttribute("aria-pressed", Q[id]);
  el("kout").textContent = Q.k;
  const run = ++ask.n;
  animate(quick ? 0 : 650, p => {
    if (run !== ask.n) return;
    const q = ease(p);
    curve = a.line.map((v, i) => from[i] + (v - from[i]) * q);
    floor = floor0 + (floor1 - floor0) * q;
    drawHill();
  });
}
ask.n = 0;
for (const id of ["drop", "late", "real"]) el(id).onclick = () => { Q[id] = !Q[id]; ask(); };
el("less").onclick = () => { Q.k = Math.max(1, Q.k - 1); Q.drop = true; ask(); };
el("more").onclick = () => { Q.k = Math.min(20, Q.k + 1); Q.drop = true; ask(); };
hill.addEventListener("pointermove", e => {
  const i = clamp(Math.floor(e.offsetX / hill.clientWidth * DAYS), 0, DAYS - 1), v = D.lead[Q.real ? "real" : "fair"][i];
  const sign = z => (z < 0 ? "\u2212" : "+") + Math.abs(z).toFixed(1);
  tipAt(el("hilltip"), e.offsetX, e.offsetY, named(i + D.first), [`Lead so far ${sign(curve[i])}`, gone.includes(i) ? `This day (${sign(v)}) is removed` : `This day ${sign(v)}`]);
});
hill.addEventListener("pointerleave", () => { el("hilltip").hidden = true; });

/* ---- crashes ---- */
const CRASHES = [["2024-06-04", "Election, 2024"], ["2020-03-23", "Covid, 2020"], ["2021-04-12", "Second wave, 2021"],
  ["2022-02-24", "Ukraine, 2022"], ["2025-04-07", "Tariffs, 2025"], ["2026-03-23", "Iran, 2026"]];
const replay = el("replay"), pick = el("book"), R = {day: at(CRASHES[0][0]), book: "Large cap", want: "Large cap", hover: -1};

function drawReplay() {
  const [c, w, h] = fit(replay), b = D.books[R.book], n = w < 600 ? 46 : 96, step = w / n, top = 34;
  const a = Math.max(0, R.day - Math.round(n * .45)), z = Math.min(D.dates.length - 1, a + n - 1), x = i => (i - a) * step;
  let deep = 5;
  for (let i = a; i <= z; i++) deep = Math.max(deep, b.loss[i], b[STD][i], b[ML][i]);
  terrain(c, w, h, {a, b: z, x, step, top, unit: (h - top - 34) / deep, every: deep > 12 ? 5 : deep > 6 ? 2 : 1,
    loss: i => b.loss[i], limit: i => b[STD][i], other: i => b[ML][i]});
  c.font = font(13, 650); c.textBaseline = "bottom"; c.fillStyle = C.ink;
  c.textAlign = "center"; c.fillText(nice(R.day), clamp(x(R.day) + step / 2, 70, w - 70), top - 8);
  if (R.hover >= 0) { c.fillStyle = C.hit; c.globalAlpha = .8; c.fillRect(x(R.hover) + step / 2 - .75, top, 1.5, h); c.globalAlpha = 1; }
  replay.day = px => clamp(a + Math.floor(px / step), a, z);
}

// The momentum portfolios need a year of history, so they miss the early crashes.
const covers = book => D.books[book][STD][Math.max(0, R.day - 50)] > 0;

function crash() {
  for (const o of pick.options) o.disabled = !covers(o.value);
  pick.value = R.book = covers(R.want) ? R.want : "Large cap";
  const b = D.books[R.book], i = R.day, l = b.loss[i], v = m => cr(b[m][i]), n = m => cr(b[m][i + 1]);
  el("crashsay").textContent = `On ${named(i)} the ${R.book} portfolio ${l > 0 ? "lost" : "gained"} ${cr(Math.abs(l))}. The standard model’s limit was ${v(STD)} and the ML model’s ${v(ML)}. A day later they were ${n(STD)} and ${n(ML)}.`
    + (R.book === R.want ? "" : ` The ${R.want} portfolio starts later than this.`);
  for (const e of el("events").children) e.setAttribute("aria-pressed", e.dataset.d === D.dates[i]);
  drawReplay();
}
for (const [d, name] of CRASHES) {
  const b = document.createElement("button");
  b.textContent = name; b.dataset.d = d;
  b.onclick = () => { R.day = at(d); crash(); };
  el("events").append(b);
}
for (const b of names) pick.add(new Option(b, b, false, b === R.book));
pick.onchange = () => { R.want = pick.value; crash(); };
replay.addEventListener("pointermove", e => {
  const i = R.hover = replay.day(e.offsetX), b = D.books[R.book];
  drawReplay();
  tipAt(el("replaytip"), e.offsetX, e.offsetY, named(i), [result(b.loss[i]), `Standard limit ${cr(b[STD][i])}`, `ML limit ${cr(b[ML][i])}`]);
});
replay.addEventListener("pointerleave", () => { R.hover = -1; el("replaytip").hidden = true; drawReplay(); });

/* ---- start ---- */
for (const a of document.querySelectorAll('a[href^="#"]')) a.onclick = e => {
  e.preventDefault();                                  // plain #links would leave the page when it is embedded
  document.querySelector(a.getAttribute("href")).scrollIntoView();
};
function redraw() {
  if (mode === "idle") idle();
  if (mode === "play") drawGame();
  if (mode === "done") panels();
  drawDots(); drawHill(); drawReplay();
}
const sized = new ResizeObserver(redraw);
sized.observe(document.body);
choose(STD); ask(true); crash();
document.fonts.ready.then(redraw);
animate(2200, p => { shown = p * p * (3 - 2 * p); if (mode === "idle") idle(); });
}
