// One language for every picture. The sky holds money, on a log scale. Losses hang from the horizon. The dark
// ground is as far as something may go: a model's limit, or what is impossible. Pink is whatever breaks through.
{
  const el = id => document.getElementById(id);
  const D = JSON.parse(el("data").textContent);
  const raw = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer;
  const f32 = s => Array.from(new Float32Array(raw(s))),
    u16 = s => new Uint16Array(raw(s)),
    u8 = s => new Uint8Array(raw(s));

  const { PROOF } = Inspector,
    { clamp } = Models,
    YEAR = 250,
    STAKE = 0.1;
  const style = getComputedStyle(document.documentElement);
  const C = Object.fromEntries(
    ["sky", "rule", "ground", "ink", "soft", "snow", "mist", "loss", "hit", "ml"].map(k => [
      k,
      style.getPropertyValue("--" + k).trim(),
    ]),
  );
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

  const day0 = Date.UTC(1990, 0, 1);
  const nice = (d, o = { day: "numeric", month: "long", year: "numeric" }) =>
    new Date(day0 + d * 864e5).toLocaleDateString("en-GB", { ...o, timeZone: "UTC" });
  const rs = m => {
    const v = Math.exp(m);
    return v < 0.01 ? "under 1 paisa" : "₹" + (v < 100 ? v.toFixed(2) : v.toFixed(0));
  };
  const pct = v => (v * 100).toFixed(1) + "%";
  const cr = v => "₹" + (v * 100).toFixed(2) + " crore";
  const many = (n, one, more = one + "s") => `${n} ${n === 1 ? one : more}`;
  const ease = p => 1 - (1 - p) ** 3;
  const gutter = w => Math.max(18, w * 0.05);
  const font = (px, weight = 500) => `${weight} ${px}px Archivo, sans-serif`;

  function fit(cv) {
    const r = Math.min(devicePixelRatio || 1, 2.5),
      w = cv.clientWidth,
      h = cv.clientHeight;
    const W = Math.round(w * r),
      H = Math.round(h * r);
    if (cv.width !== W || cv.height !== H) {
      cv.width = W;
      cv.height = H;
    }
    const c = cv.getContext("2d");
    c.setTransform(r, 0, 0, r, 0, 0);
    c.clearRect(0, 0, w, h);
    return [c, w, h];
  }

  function animate(ms, step) {
    if (still) return step(1);
    const t0 = performance.now(),
      go = t => {
        const p = clamp((t - t0) / ms, 0, 1);
        step(p);
        if (p < 1) requestAnimationFrame(go);
      };
    requestAnimationFrame(go);
  }

  function tipAt(tip, x, y, head, lines) {
    const box = tip.parentElement,
      b = document.createElement("b");
    b.textContent = head;
    tip.replaceChildren(b, "\n" + lines.join("\n"));
    tip.hidden = false;
    const w = tip.offsetWidth,
      h = tip.offsetHeight;
    const left = x + 16 + w > box.clientWidth - 6 ? x - w - 16 : x + 16;
    tip.style.transform = `translate(${clamp(left, 6, box.clientWidth - w - 6)}px,${clamp(y - h - 12, 6, box.clientHeight - h - 6)}px)`;
  }

  function pills(id, items, choose) {
    // a row of buttons, one of which is on
    const set = key => {
      for (const b of el(id).children) b.setAttribute("aria-pressed", b.dataset.k === String(key));
    };
    for (const [key, name] of items) {
      const b = document.createElement("button");
      b.textContent = name;
      b.dataset.k = key;
      b.onclick = () => {
        set(key);
        choose(key);
      };
      el(id).append(b);
    }
    return set;
  }

  /* ---- the two halves of the picture ---- */
  function terrain(c, w, h, { a, b, x, step, top, unit, loss, limit, tail, grow = () => 1 }) {
    const y = v => top + v * unit,
      bar = step > 6 ? Math.min(24, step * 0.7) : Math.max(1.1, step * 0.72);
    const rod = (i, len, wide = bar) => {
      const r = Math.min(4, wide / 2);
      c.beginPath();
      c.roundRect(x(i) + (step - wide) / 2, top, wide, Math.max(0, len), [0, 0, r, r]);
      c.fill();
    };
    const ground = new Path2D();
    ground.moveTo(-4, h + 4);
    ground.lineTo(-4, y(limit(a)));
    for (let i = a; i <= b; i++) {
      ground.lineTo(x(i), y(limit(i)));
      ground.lineTo(x(i) + step, y(limit(i)));
    }
    const end = y(tail ?? limit(b));
    ground.lineTo(x(b) + step, end);
    ground.lineTo(w + 4, end);
    ground.lineTo(w + 4, h + 4);
    ground.closePath();
    for (let i = a; i <= b; i++) {
      const l = loss(i);
      if (l > 0) {
        if (l <= limit(i)) {
          c.fillStyle = C.loss;
          rod(i, l * unit * grow(i));
        }
      } else {
        c.fillStyle = C.rule;
        c.fillRect(x(i) + (step - bar) / 2, top - 3, bar, 3);
      }
    }
    c.fillStyle = C.ground;
    c.fill(ground);
    c.fillStyle = C.hit;
    for (let i = a; i <= b; i++) if (loss(i) > limit(i)) rod(i, loss(i) * unit * grow(i), Math.max(bar, 2.4));
    c.fillStyle = C.ink;
    c.fillRect(0, top - 1, w, 1.5);
    return y;
  }

  // goal: height of ₹20. foot: height of the smallest amount shown.
  const sky =
    (goal, foot, low = Math.log(0.05)) =>
    m =>
      foot - ((clamp(m, low, PROOF + 0.4) - low) / (PROOF - low)) * (foot - goal);

  function heights(c, w, Y, marks, paper) {
    const side = gutter(w);
    c.font = font(12.5, 600);
    c.textAlign = "left";
    c.textBaseline = "bottom";
    for (const v of marks) {
      const y = Math.round(Y(Math.log(v))),
        goal = v === 20,
        text = goal ? "₹20 is proof" : "₹" + v;
      c.fillStyle = goal ? C.ink : C.rule;
      c.fillRect(0, y - (goal ? 1 : 0), w, goal ? 2 : 1);
      if (paper) {
        c.fillStyle = paper;
        c.fillRect(side - 5, y - 21, c.measureText(text).width + 10, 19);
      }
      c.fillStyle = goal ? C.ink : C.soft;
      c.fillText(text, side, y - 4);
    }
  }

  function money(c, points, color, width) {
    if (points.length < 2) return;
    c.beginPath();
    for (const [x, y] of points) c.lineTo(x, y);
    c.lineJoin = c.lineCap = "round";
    c.strokeStyle = C.sky;
    c.lineWidth = width + 3;
    c.globalAlpha = 0.7;
    c.stroke();
    c.strokeStyle = color;
    c.lineWidth = width;
    c.globalAlpha = 1;
    c.stroke();
  }

  function dot(c, x, y, color, r = 6) {
    c.beginPath();
    c.arc(x, y, r, 0, 7);
    c.fillStyle = color;
    c.fill();
    c.lineWidth = 2;
    c.strokeStyle = C.sky;
    c.stroke();
  }

  /* ---- pieces of history ---- */
  // first: position of the first day one can bet on. Everything called k below counts betting days from 0.
  function ready(s) {
    const when = p => {
      const k = p ? p.findIndex(v => v >= PROOF) : -1;
      return k < 0 ? null : k;
    };
    s.hit = s.loss.slice(s.first).map((l, k) => l > s.var99[s.first + k]);
    const red = Inspector.redZone(s.hit)[0] ?? null;
    s.n = Math.min(YEAR, s.hit.length, red === null ? YEAR : red + 6);
    s.flags = { ai: when(s.ai), published: when(s.published), red };
    for (const k in s.flags) if (s.flags[k] !== null && s.flags[k] >= s.n) s.flags[k] = null;
    s.day = (k, month = "long") =>
      s.days ? nice(s.days[s.first + k], { day: "numeric", month, year: "numeric" }) : `day ${k + 1}`;
    return s;
  }
  const S = D.stories.map(t =>
    ready({
      ...t,
      days: u16(t.days),
      loss: f32(t.loss),
      var99: f32(t.var99),
      ai: f32(t.ai),
      published: f32(t.published),
    }),
  );
  const NETS = Object.keys(D.nets).sort(),
    LATEST = D.nets[NETS[NETS.length - 1]];

  function simulated(seed) {
    // a market whose model is right by construction
    const warm = 800,
      keep = 60,
      m = Models.rightModel(seed, warm + YEAR, D.right),
      limits = m.limits.slice(warm);
    const belief = Inspector.believe(m.returns, [LATEST], () => 0);
    return ready({
      right: true,
      name: "A simulated market",
      first: keep,
      loss: m.returns.slice(warm - keep).map(v => -v),
      var99: m.limits.slice(warm - keep).map(v => v.var99),
      ai: Inspector.inspect(m.returns, limits, warm, belief).money,
    });
  }

  /* ---- opening picture ---- */
  const hero = el("hero"),
    tape = el("tape"),
    pop = el("pop");
  let mode = "idle",
    shown = 0;

  function idle() {
    const s = S[1],
      [c, w, h] = fit(tape),
      small = w < 820,
      k0 = s.flags.ai,
      n = s.loss.length;
    const goal = el("pitch").offsetTop + el("pitch").offsetHeight + (small ? 58 : 66),
      zero = Math.round(goal + (h - goal) * (small ? 0.26 : 0.33));
    const px = w * (small ? 0.5 : 0.6),
      step = small ? 8 : Math.max(13, w / 100),
      x = i => px + (i - s.first - k0 - 1) * step;
    const a = Math.max(0, Math.floor(s.first + k0 - px / step)),
      z = Math.min(n - 1, Math.ceil(s.first + k0 + (w - px) / step) + 1);
    const b = Math.max(a, Math.round(a + (z - a) * shown));
    let deep = 0;
    for (let i = a; i <= z; i++) deep = Math.max(deep, s.loss[i], s.var99[i]);
    const Y = sky(goal, zero - 12, Math.log(0.5)),
      unit = (h - zero) / (deep * 1.22);
    heights(c, w, Y, [20]);
    terrain(c, w, h, { a, b, x, step, top: zero, unit, loss: i => s.loss[i], limit: i => s.var99[i] });
    const pts = [];
    for (let i = Math.max(a, s.first); i <= Math.min(b, s.first + k0); i++)
      pts.push([x(i) + step, Y(s.ai[i - s.first])]);
    money(c, pts, C.ml, small ? 3 : 4);
    if (pts.length) dot(c, ...pts[pts.length - 1], C.ml, small ? 5 : 7);
    el("flag").style.cssText =
      `left:${px + 14}px;top:${goal - (small ? 50 : 58)}px;opacity:${b >= s.first + k0 ? 1 : 0}`;
  }

  /* ---- the game ---- */
  let G = null,
    frame = 0,
    before = 0;
  const HINT = [
    "Holding puts a tenth of your money on a break tomorrow.",
    "A break makes your money grow elevenfold. A quiet day costs you the tenth.",
    "Breaks tend to come in storms. Bet when it gets rough.",
  ];

  function begin(s) {
    mode = "play";
    G = {
      s,
      k: 0,
      clock: 0,
      wait: 1.4,
      fast: 1,
      hold: false,
      money: 0,
      path: [],
      bets: [],
      caught: 0,
      last: -99,
      flags: {},
      born: performance.now(),
      paused: false,
    };
    el("result").hidden = true;
    hero.hidden = false;
    for (const id of ["pitch", "legend", "flag"]) el(id).hidden = true;
    hero.querySelector("nav").hidden = true;
    el("hud").hidden = el("bet").hidden = false;
    hero.classList.add("play");
    el("where").textContent = s.right ? "A simulated market whose model is right" : s.name;
    el("hint").textContent = HINT[0];
    el("pause").textContent = "Pause";
    el("fast").setAttribute("aria-pressed", "false");
    hero.scrollIntoView({ behavior: "instant", block: "start" });
    el("hold").focus({ preventScroll: true });
    before = performance.now();
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(tick);
  }

  function hold(on) {
    if (mode !== "play") return;
    G.hold = on && G.flags.you === undefined;
    el("hold").classList.toggle("on", G.hold);
  }

  function settle(quiet) {
    const { s, k } = G,
      hit = s.hit[k],
      bet = G.hold && G.flags.you === undefined;
    if (bet) G.money += Math.log(1 - STAKE + (hit ? STAKE * 100 : 0));
    G.path.push(G.money);
    G.bets.push(bet);
    if (G.flags.you === undefined && G.money >= PROOF) {
      G.flags.you = k;
      hold(false);
    }
    G.k++;
    if (hit) {
      G.last = k;
      G.caught += bet;
      if (!quiet)
        shout(
          G.flags.you === k ? `${rs(G.money)}: proof!` : bet ? "Your money × 11" : "Broken, and you sat out",
          s.loss[s.first + k],
        );
    }
  }

  function shout(text, loss) {
    pop.textContent = text;
    pop.classList.remove("on");
    hero.classList.remove("hit");
    G.pop = pop.offsetWidth; // reading it restarts the animation
    pop.classList.add("on");
    hero.classList.add("hit");
    el("say").textContent =
      `${G.s.day(G.k - 1)}: lost ${pct(loss)}, the limit broke. ${text}. You have ${rs(G.money)}.`;
  }

  function geometry() {
    const w = tape.clientWidth,
      h = tape.clientHeight,
      small = w < 820,
      hud = el("hud"),
      s = G.s;
    const goal = hud.offsetTop + hud.offsetHeight + (small ? 40 : 44),
      zero = Math.round(goal + (h - goal) * (small ? 0.47 : 0.5));
    let deep = 0;
    for (let i = s.first - 40; i < s.first + s.n; i++) deep = Math.max(deep, s.loss[i], s.var99[i]);
    return {
      w,
      h,
      small,
      goal,
      zero,
      unit: (el("bet").offsetTop - zero - 8) / deep,
      now: w * (small ? 0.6 : 0.72),
      step: small ? 9 : 15,
    };
  }

  function drawGame() {
    const [c, w, h] = fit(tape),
      { small, goal, zero, unit, now, step } = geometry(),
      { s } = G;
    const rise = still ? 1 : ease(clamp((performance.now() - G.born) / 800, 0, 1));
    const x = i => now + (i - s.first - G.clock) * step,
      a = Math.max(0, Math.floor(s.first + G.clock - now / step) - 1),
      b = s.first + G.k - 1;
    const Y = sky(goal, zero - 14),
      age = i => (i === b && G.k ? clamp((G.clock - G.k) / 0.35 + 0.2, 0.2, 1) : 1);
    heights(c, w, Y, small ? [20, 1] : [20, 5, 1, 0.2]);
    terrain(c, w, h, {
      a,
      b: Math.max(a, b),
      x,
      step,
      top: zero,
      unit: unit * rise,
      tail: s.var99[Math.min(b + 1, s.loss.length - 1)],
      loss: i => s.loss[i],
      limit: i => s.var99[i],
      grow: age,
    });
    c.fillStyle = C.ink;
    for (let k = Math.max(0, a - s.first); k < G.k; k++)
      if (G.bets[k]) c.fillRect(x(s.first + k) + 1, zero - 9, step - 2, 5);
    const line = (get, last) => {
      const out = a <= s.first ? [[x(s.first), Y(0)]] : [];
      for (let k = Math.max(0, a - s.first); k <= last; k++) out.push([x(s.first + k) + step, Y(get(k))]);
      return out;
    };
    const labels = [];
    for (const [name, get, end, color, wide] of [
      ["AI", k => s.ai[k], s.flags.ai, C.ml, 3],
      ["You", k => G.path[k], G.flags.you, C.ink, 4],
    ]) {
      const last = Math.min(G.k - 1, end ?? Infinity),
        pts = line(get, last),
        p = pts[pts.length - 1] ?? [now, Y(0)],
        v = last >= 0 ? get(last) : 0;
      money(c, pts, color, wide);
      dot(c, ...p, color);
      labels.push({
        name,
        color,
        x: p[0],
        y: p[1],
        text: `${name} ${rs(v)}`,
        done: end !== undefined && end !== null && G.k > end,
        day: end,
      });
    }
    labels.sort((p, q) => p.y - q.y);
    if (labels.every(l => !l.done) && labels[1].y - labels[0].y < 24) {
      const m = (labels[0].y + labels[1].y) / 2;
      labels[0].y = m - 12;
      labels[1].y = m + 12;
    }
    c.textBaseline = "middle";
    c.textAlign = "left";
    const flags = labels.filter(l => l.done).map(l => [l.day, `${l.name}: proof`, l.color]);
    for (const l of labels)
      if (!l.done) {
        c.font = font(small ? 17 : 22, 750);
        c.fillStyle = l.color;
        c.fillText(l.text, Math.min(l.x + 14, w - c.measureText(l.text).width - 8), l.y);
      }
    for (const [k, name] of [
      [s.flags.published, "Published rule: proof"],
      [s.flags.red, "Basel: red zone"],
    ])
      if (k !== null && G.k > k) flags.push([k, name, C.soft]);
    c.font = font(small ? 13 : 15, 700);
    flags
      .sort((p, q) => p[0] - q[0])
      .forEach(([k, name, color], i, all) => {
        const px = x(s.first + k) + step,
          wide = c.measureText(name).width + 16,
          row = i && x(s.first + all[i - 1][0]) + step + 190 > px ? i % 2 : 0;
        c.fillStyle = color;
        c.fillRect(px - 1, goal - 4 - row * 26, 2, zero - goal + 4 + row * 26);
        c.fillRect(px - 1, goal - 28 - row * 26, wide, 24);
        c.fillStyle = C.snow;
        c.fillText(name, px + 7, goal - 15 - row * 26);
      });
    pop.style.transform = `translate(${clamp(now - (G.pop ?? 0) / 2, 12, w - (G.pop ?? 0) - 12)}px,${zero + 10}px)`;
    el("date").textContent = s.days
      ? s.day(Math.min(G.k, s.n - 1), small ? "short" : "long")
      : `Day ${Math.min(G.k + 1, s.n)}`;
    el("holdsay").textContent =
      G.flags.you !== undefined
        ? "You have your proof"
        : G.hold
          ? `Betting ${rs(G.money + Math.log(STAKE))} a day`
          : "Hold to bet";
    el("hint").textContent =
      G.flags.you !== undefined
        ? "Now see how long the others take."
        : HINT[G.bets.some(Boolean) ? (G.k > 45 ? 2 : 1) : 0];
  }

  function tick(t) {
    if (mode !== "play") return;
    const dt = Math.min(0.05, (t - before) / 1000),
      { s } = G;
    before = t;
    if (!G.paused) {
      const over = G.flags.you !== undefined && (s.flags.ai === null || G.k > s.flags.ai),
        storm = G.k - G.last < 7;
      if (G.wait > 0) G.wait -= dt;
      else G.clock += dt * (over ? 40 : (storm ? 3 : 5.6) * G.fast); // time slows down after a break
      while (G.k < Math.min(s.n, Math.floor(G.clock))) settle();
    }
    drawGame();
    if (G.k >= s.n && G.clock > s.n + 0.8) return finish();
    frame = requestAnimationFrame(tick);
  }

  function pause(on) {
    if (mode !== "play") return;
    G.paused = on;
    hold(false);
    el("pause").textContent = on ? "Carry on" : "Pause";
  }

  el("start").onclick = () => begin(S[0]);
  el("pause").onclick = () => {
    pause(!G.paused);
    el("hold").focus({ preventScroll: true });
  };
  el("fast").onclick = e => {
    G.fast = G.fast > 1 ? 1 : 2;
    e.currentTarget.setAttribute("aria-pressed", G.fast > 1);
    el("hold").focus({ preventScroll: true });
  };
  el("skip").onclick = () => {
    hold(false);
    while (G.k < G.s.n) settle(true);
    finish();
  };
  for (const [target, only] of [
    [tape, true],
    [el("hold"), false],
  ]) {
    target.addEventListener("pointerdown", e => {
      if (mode === "play") {
        if (only) e.preventDefault();
        target.setPointerCapture(e.pointerId);
        hold(true);
      }
    });
    for (const k of ["pointerup", "pointercancel", "lostpointercapture"]) target.addEventListener(k, () => hold(false));
    target.addEventListener("contextmenu", e => {
      if (mode === "play") e.preventDefault();
    });
  }
  addEventListener("keydown", e => {
    if (
      mode !== "play" ||
      (e.key !== " " && e.key !== "Enter") ||
      (e.target.closest("button") && e.target.id !== "hold")
    )
      return;
    e.preventDefault();
    if (!e.repeat) hold(true);
  });
  addEventListener("keyup", e => {
    if (e.key === " " || e.key === "Enter") hold(false);
  });
  addEventListener("blur", () => hold(false));
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) pause(true);
  });
  const heroSeen = new IntersectionObserver(
    ([e]) => {
      if (e.intersectionRatio < 0.3) pause(true);
    },
    { threshold: 0.3 },
  );
  heroSeen.observe(hero);

  /* ---- result ---- */
  const WHO = [
    ["you", "You"],
    ["ai", "My AI inspector"],
    ["published", "Best published rule"],
    ["red", "Basel’s red zone"],
  ];

  function finish() {
    const { s } = G;
    mode = "done";
    cancelAnimationFrame(frame);
    hero.classList.remove("play", "hit");
    hero.hidden = true;
    el("result").hidden = false;
    G.done = { ...s.flags, you: G.flags.you ?? null };
    const { you, ai } = G.done,
      had = rs(G.money);
    el("won").textContent = s.right
      ? you !== null
        ? "You got to ₹20 by luck"
        : `You ended with ${had}`
      : you === null && ai === null
        ? "Nobody proved it wrong this time"
        : you === null
          ? `You ended with ${had}. The AI had its proof after ${ai + 1} days.`
          : ai === null
            ? `You proved it wrong after ${you + 1} days. The AI never did.`
            : you < ai
              ? `You beat the AI by ${many(ai - you, "day")}`
              : you === ai
                ? "You and the AI had your proof on the same day"
                : `You proved it wrong, ${many(you - ai, "day")} after the AI`;
    el("ran").textContent = s.right
      ? "This model knew the true risk of every single day, so there was nothing to find."
      : `The model was historical simulation: it copies the worst days of the last 250. ${s.note}`;
    el("flags").replaceChildren(
      ...WHO.filter(([k]) => !(s.right && k === "published")).map(([k, name]) => {
        const li = document.createElement("li"),
          b = document.createElement("b"),
          i = document.createElement("span"),
          d = G.done[k];
        li.className = k;
        b.textContent = name;
        i.textContent =
          d === null
            ? k === "red"
              ? "never got there"
              : k === "you"
                ? `no proof, ${had} left`
                : "no proof"
            : `${s.days ? s.day(d) + ", " : ""}day ${d + 1}`;
        li.append(b, i);
        return li;
      }),
    );
    const bets = G.bets.slice(0, (you ?? s.n - 1) + 1).filter(Boolean).length,
      breaks = s.hit.slice(0, (you ?? s.n - 1) + 1).filter(Boolean).length;
    const lead = document.createElement("b");
    lead.textContent = bets
      ? `You bet on ${many(bets, "day")} and caught ${G.caught} of ${many(breaks, "break")}. `
      : "You never placed a bet. ";
    el("lesson").replaceChildren(
      lead,
      s.right
        ? "When a model is right, its breaks come out of the blue, so no timing helps. Fewer than 1 game in 20 ends at ₹20. Every new round is a new market."
        : "This model learns slowly, so its breaks come in storms. Betting when it gets rough finds that out quickly. Basel’s rule only counts to ten.",
    );
    el("control").textContent = s.right ? "Another market with a right model" : "Now try a model that is right";
    showStory(s.right ? null : S.indexOf(s));
    drawResult();
    el("replay").setAttribute("aria-label", [...el("flags").children].map(li => li.textContent).join(". "));
    el("result").scrollIntoView({ behavior: "instant", block: "start" });
    el("result").focus({ preventScroll: true });
  }

  function drawResult() {
    if (el("result").hidden) return;
    const [c, w, h] = fit(el("replay")),
      { s } = G,
      small = w < 700,
      rows = small ? 4 : 2,
      goal = 10 + rows * 27,
      zero = Math.round(goal + (h - goal) * 0.47);
    const step = w / (s.n + 3),
      x = k => k * step,
      Y = sky(goal, zero - 10);
    let deep = 0;
    for (let i = s.first; i < s.first + s.n; i++) deep = Math.max(deep, s.loss[i], s.var99[i]);
    heights(c, w, Y, small ? [20, 1] : [20, 5, 1, 0.2]);
    terrain(c, w, h, {
      a: 0,
      b: s.n - 1,
      x,
      step,
      top: zero,
      unit: (h - zero) / (deep * 1.25),
      loss: k => s.loss[s.first + k],
      limit: k => s.var99[s.first + k],
    });
    c.fillStyle = C.ink;
    G.bets.forEach((b, k) => {
      if (b) c.fillRect(x(k), zero - 6, step + 0.3, 4);
    });
    for (const [get, end, color, wide] of [
      [k => s.ai[k], G.done.ai, C.ml, 2.5],
      [k => G.path[k], G.done.you, C.ink, 3.5],
    ]) {
      const pts = [[0, Y(0)]];
      for (let k = 0; k <= (end ?? s.n - 1); k++) pts.push([x(k) + step, Y(get(k))]);
      money(c, pts, color, wide);
    }
    const names = { you: "You", ai: "AI", published: "Published rule", red: "Basel" },
      color = { you: C.ink, ai: C.ml, published: C.loss, red: C.soft },
      ends = [];
    c.font = font(small ? 13 : 15, 700);
    c.textBaseline = "middle";
    c.textAlign = "left";
    for (const k of Object.keys(names)
      .filter(k => (G.done[k] ?? null) !== null)
      .sort((p, q) => G.done[p] - G.done[q])) {
      const px = x(G.done[k]) + step,
        wide = c.measureText(names[k]).width + 16,
        left = px + wide > w ? px - wide + 1 : px - 1;
      let row = 0;
      while (row < rows - 1 && ends[row] !== undefined && ends[row] > left - 4) row++;
      ends[row] = left + wide;
      const y = goal - 28 - row * 27;
      c.fillStyle = color[k];
      c.fillRect(px - 1, y, 2, zero - y);
      c.fillRect(left, y, wide, 24);
      c.fillStyle = C.snow;
      c.fillText(names[k], left + 8, y + 13);
    }
  }
  el("replay").addEventListener("pointermove", e => {
    const { s } = G,
      k = clamp(Math.floor((e.offsetX / el("replay").clientWidth) * (s.n + 3)), 0, s.n - 1),
      l = s.loss[s.first + k];
    const held = (p, end) => rs(p[Math.min(k, end ?? k)]);
    tipAt(el("replaytip"), e.offsetX, e.offsetY, s.days ? s.day(k) : `Day ${k + 1}`, [
      `${l > 0 ? "Lost" : "Gained"} ${pct(Math.abs(l))}. Limit ${pct(s.var99[s.first + k])}`,
      `You ${held(G.path, G.done.you)}, AI ${held(s.ai, G.done.ai)}`,
    ]);
  });
  el("replay").addEventListener("pointerleave", () => {
    el("replaytip").hidden = true;
  });
  const showStory = pills(
    "stories",
    S.map((s, i) => [i, s.title]),
    i => begin(S[i]),
  );
  el("control").onclick = () => begin(simulated(Math.floor(Math.random() * 2 ** 31)));

  /* ---- 1,000 gamblers ---- */
  const crowd = el("crowd"),
    TEN = 2500,
    EVERY = 10,
    TRUTHS = [
      [0.01, "1 day in 100, as it says"],
      [0.02, "2 days"],
      [0.03, "3 days"],
    ];
  const W = { q: 0.01, seed: 1939, run: 0, at: 0, g: [] };
  const SAY = {
    0.01: "The model is right, so these were just lucky. Statisticians accept as proof what luck brings to fewer than 1 in 20. That is why the bar is ₹20.",
    0.02: "The same gamblers and the same tickets, but the limit breaks twice as often as the model says. Now most of them find out.",
    0.03: "At three times the promised rate, nearly everyone finds out.",
  };

  function crowdY(h) {
    const goal = 34,
      zero = h - 200;
    return [goal, zero, sky(goal, zero - 4, Math.log(0.02))];
  }
  function drawCrowd(from, to) {
    const cv = crowd,
      w = cv.clientWidth,
      h = cv.clientHeight;
    let c;
    if (from === 0) [c] = fit(cv);
    else c = cv.getContext("2d");
    const [, zero, Y] = crowdY(h),
      x = i => (i / (TEN / EVERY)) * w;
    const thin = w < 600 ? 0.8 : 1;
    for (const pass of [0, 1]) {
      c.beginPath();
      for (const { path, done } of W.g) {
        const won = done > 0;
        if (won !== !!pass) continue;
        const end = won ? Math.min(to, Math.ceil(done / EVERY)) : to;
        if (end <= from) continue;
        c.moveTo(x(from), Y(path[from]));
        for (let i = from + 1; i <= end; i++) {
          if (path[i - 1] < -4.2 && path[i] < -4.2) c.moveTo(x(i), Y(path[i]));
          else c.lineTo(x(i), Y(path[i]));
        }
      }
      c.strokeStyle = pass ? C.hit : C.loss;
      c.lineWidth = pass ? thin * 1.2 : thin;
      c.globalAlpha = pass ? 0.7 : 0.17;
      c.stroke();
      c.globalAlpha = 1;
    }
    heights(c, w, Y, [20, 1, 0.1], C.snow);
    c.fillStyle = C.ground;
    c.fillRect(0, zero, w, h - zero);
    c.fillStyle = C.mist;
    c.font = font(12.5);
    c.textBaseline = "top";
    c.textAlign = "left";
    for (let yr = 0; yr < 10; yr += w < 600 ? 3 : 1)
      c.fillText(`Year ${yr + 1}`, Math.max(yr ? 0 : gutter(w), x((yr * YEAR) / EVERY) + 4), zero + 8);
  }
  function deal(quick) {
    const run = ++W.run,
      last = TEN / EVERY;
    W.g = Models.gamblers(W.seed, W.q);
    const when = W.g
      .filter(g => g.done > 0)
      .map(g => g.done)
      .sort((a, b) => a - b);
    el("madesay").textContent = SAY[W.q];
    W.at = 0;
    animate(quick ? 0 : 2600, p => {
      if (run !== W.run) return;
      const to = Math.max(1, Math.round(last * p));
      if (to > W.at) {
        drawCrowd(W.at, to);
        W.at = to;
      }
      el("made").textContent = when.filter(d => d <= to * EVERY).length;
    });
  }
  pills("truths", TRUTHS, q => {
    W.q = q;
    deal();
  })(0.01);
  el("deal").onclick = () => {
    W.seed = Math.floor(Math.random() * 2 ** 31);
    deal();
  };

  /* ---- the speed limit ---- */
  const wall = el("wall"),
    TOP = 12,
    Q0 = 0.01,
    Q1 = 0.05;
  let often = 0.02;
  const least = q => PROOF / Inspector.kl(q) / YEAR; // years that any test needs on average
  const span = v => (v < 1 ? `${Math.round(v * 12)} months` : `${v.toFixed(1)} years`);

  function drawWall() {
    const [c, w, h] = fit(wall),
      side = gutter(w),
      top = w < 820 ? 24 : 70,
      foot = h - 46,
      x = q => side + ((q - Q0) / (Q1 - Q0)) * (w - 2 * side),
      y = v => foot - (v / TOP) * (foot - top);
    const ground = new Path2D();
    ground.moveTo(-4, h + 4);
    ground.lineTo(-4, -4);
    for (let q = 0.0102; q <= 0.0521; q += 0.0002) ground.lineTo(x(q), Math.max(-4, y(least(q))));
    ground.lineTo(w + 4, y(least(0.0525)));
    ground.lineTo(w + 4, h + 4);
    ground.closePath();
    c.fillStyle = C.rule;
    c.font = font(12.5);
    c.textAlign = "right";
    c.textBaseline = "bottom";
    for (let v = 2; v <= TOP; v += 2) {
      c.fillStyle = C.rule;
      c.fillRect(0, y(v), w, 1);
      c.fillStyle = C.soft;
      c.fillText(`${v} years`, w - side, y(v) - 4);
    }
    c.fillStyle = C.ground;
    c.fill(ground);
    c.fillStyle = C.mist;
    c.textAlign = "center";
    const small = w < 820;
    for (let q = 1; q <= 5; q++)
      c.fillText(
        small ? `${q} in 100` : q === 1 ? "as often as it says" : `${q} times as often`,
        clamp(x(q / 100), side + (small ? 20 : 50), w - side - (small ? 20 : 44)),
        h - 8,
      );
    c.setLineDash([6, 5]);
    c.strokeStyle = C.hit;
    c.lineWidth = 2;
    c.beginPath();
    c.moveTo(0, y(1));
    c.lineTo(w, y(1));
    c.stroke();
    c.setLineDash([]);
    c.textAlign = "right";
    c.fillStyle = C.ink;
    c.font = font(14, 650);
    c.fillText("Basel’s rule looks at one year", w - side, y(1) - 8);
    c.textAlign = "left";
    c.fillStyle = C.snow;
    let size = 46; // the largest that stays inside the dark ground
    const fits = () => {
      let q = Q1;
      while (q > Q0 && y(least(q)) > y(1) - 16 - 0.75 * size) q -= 2e-4;
      return side + c.measureText("Impossible").width + 12 < x(q);
    };
    do c.font = font((size -= 2), 780);
    while (size > 14 && !fits());
    c.fillText("Impossible", side, y(1) - 12);
    const px = x(often),
      py = y(Math.min(TOP + 0.6, least(often)));
    c.fillStyle = C.ink;
    c.fillRect(px - 1, 0, 2, py);
    dot(c, px, py, C.hit, 13);
    wall.q = p => clamp(Q0 + ((p - side) / (w - 2 * side)) * (Q1 - Q0), 0.012, Q1);
    const box = document.querySelector(".wallsay"),
      right = px + box.offsetWidth < w - side - 70;
    box.style.transform = small ? "" : `translate(${right ? px + 18 : px - box.offsetWidth - 18}px,14px)`;
  }
  function setOften(q) {
    often = Math.round(q * 1000) / 1000;
    el("often").value = often * 100;
    el("years").textContent = span(least(often));
    el("yearsay").textContent =
      `at least, on average, if the limit breaks on ${(often * 100).toFixed(1)} days in 100 instead of 1`;
    drawWall();
  }
  el("often").oninput = e => setOften(e.target.value / 100);
  wall.addEventListener("pointerdown", e => {
    wall.setPointerCapture(e.pointerId);
    setOften(wall.q(e.offsetX));
    const move = m => setOften(wall.q(m.offsetX));
    wall.addEventListener("pointermove", move);
    const up = () => wall.removeEventListener("pointermove", move);
    for (const k of ["pointerup", "pointercancel"]) wall.addEventListener(k, up, { once: true });
  });

  /* ---- how close do the inspectors get? ---- */
  const RACERS = [
    ["ideal", "Someone who knows the truth"],
    ["AI", "My AI inspector"],
    ["published", "Best published rule"],
    ["counter", "Betting on the count alone"],
    ["red zone", "Basel’s red zone"],
  ];
  const ABOUT = {
    hs: "Historical simulation is right about how often, more or less, but not about when. A count hears only the first part.",
    ewma: "RiskMetrics reacts fast but assumes mild, bell-shaped losses. It breaks too often and too deep.",
    low: "The shape is right, but every limit is 15% too low. There is no timing to exploit, so a perfect count would already hear most of it.",
    thin: "Volatility is right, but the model expects bell-shaped losses. That is the hardest mistake to find. On its own the AI would lose money here, and the published half of its bets does the work.",
  };
  function suspect(k) {
    const l = D.lab[k];
    el("race").replaceChildren(
      ...RACERS.map(([id, name]) => {
        const li = document.createElement("li"),
          v = l.median[id],
          n = document.createElement("span"),
          b = document.createElement("i"),
          t = document.createElement("b");
        li.className = id === "AI" ? "ai" : id === "ideal" ? "ideal" : "";
        n.textContent = name;
        b.style.setProperty("--w", `${(v ?? 10) * 10}%`);
        t.textContent = v === null ? "over 10" : v.toFixed(1);
        if (v === null) b.className = "open";
        li.append(n, b, t);
        return li;
      }),
    );
    const parts = [
      ["how often", l.often],
      ["when", l.when - l.often],
      ["how deep", l.limit - l.when],
    ];
    el("leak").replaceChildren(
      ...parts.map(([name, v], i) => {
        const d = document.createElement("div"),
          b = document.createElement("b"),
          s = document.createElement("span");
        d.style.flexGrow = Math.max(v, 0.04);
        d.className = `p${i}`;
        b.textContent = v.toFixed(1);
        s.textContent = name;
        d.append(b, s);
        return d;
      }),
    );
    el("leak").style.setProperty("--w", `${(l.limit / 4.6) * 100}%`);
    const got = Math.max(0, l.ai / l.limit);
    el("leaksay").textContent =
      `In nats, where 3.0 make one proof. ${ABOUT[k]} ${got > 0 ? `My AI picks up ${Math.round(got * 100)}% of all there is.` : ""}`;
  }
  pills(
    "suspects",
    [
      ["hs", "Historical simulation"],
      ["ewma", "RiskMetrics"],
      ["low", "Limits 15% too low"],
      ["thin", "Tail too thin"],
    ],
    suspect,
  )("hs");

  /* ---- 36 markets ---- */
  const codes = el("codes"),
    B = { m: "HS", i: "AI", runs: [], hover: null, run: 0 };
  const MODELS = {
    HS: "historical simulation",
    EWMA: "RiskMetrics",
    "GARCH-t": "GARCH-t",
    "GJR-FHS": "GJR-FHS",
    Exchange: "the room’s limit",
  };
  const last = Math.max(...D.proofs.spans.flat(2));

  function rowsOf(w, h) {
    const label = w < 700 ? 0 : 150,
      side = gutter(w),
      top = 28,
      foot = 30,
      n = D.proofs.books.length,
      gaps = D.proofs.groups.length - 1;
    const row = (h - top - foot - gaps * 20) / n,
      group = i => D.proofs.groups.findIndex(g => i < g[1]);
    return {
      side,
      row,
      top,
      x: d => side + label + (d / last) * (w - 2 * side - label),
      y: i => top + i * row + group(i) * 20,
      label,
    };
  }
  function drawCodes(fade = 1, old = []) {
    const [c, w, h] = fit(codes),
      { side, row, top, x, y, label } = rowsOf(w, h),
      thick = Math.max(3, row - (row > 9 ? 4 : 2));
    c.fillStyle = C.rule;
    D.proofs.spans.forEach((s, i) => {
      for (const [a, b] of s) c.fillRect(x(a), y(i) + thick / 2 - 0.75, x(b) - x(a), 1.5);
    });
    c.fillStyle = C.hit;
    for (const [set, alpha] of [
      [old, 1 - fade],
      [B.runs, fade],
    ]) {
      c.globalAlpha = alpha;
      for (const [i, , b] of set) c.fillRect(x(b) - 1, y(i), w < 700 ? 1.6 : 2.2, thick);
    }
    c.globalAlpha = 1;
    if (B.hover) {
      const [i, , b] = B.hover;
      c.fillStyle = C.ink;
      c.fillRect(x(b) - 2, y(i) - 2, 5, thick + 4);
    }
    if (label) {
      c.font = font(12.5);
      c.fillStyle = C.ink;
      c.textAlign = "left";
      c.textBaseline = "middle";
      D.proofs.books.forEach((b, i) => c.fillText(b, side, y(i) + thick / 2 + 1));
    } else {
      c.font = font(12.5, 650);
      c.fillStyle = C.ink;
      c.textAlign = "left";
      c.textBaseline = "bottom";
      D.proofs.groups.forEach(([name], g) => c.fillText(name, side, y(g ? D.proofs.groups[g - 1][1] : 0) - 5));
    }
    c.font = font(12.5);
    c.fillStyle = C.soft;
    c.textAlign = "left";
    c.textBaseline = "bottom";
    for (let yr = 1990; yr <= 2025; yr += w < 700 ? 10 : 5)
      c.fillText(yr, x((Date.UTC(yr, 0, 1) - day0) / 864e5), h - 6);
    c.fillStyle = C.ink;
    c.textAlign = "center";
    c.font = font(12.5, 650);
    for (const [t, name] of [
      [Date.UTC(2008, 9, 1), "Lehman"],
      [Date.UTC(2020, 2, 12), "Covid"],
    ])
      c.fillText(name, x((t - day0) / 864e5), top - 6);
  }
  function chosen(quick) {
    const key = `${B.i}|${B.m}`,
      r = D.proofs.runs[key],
      old = B.runs,
      m = u8(r.m),
      a = u16(r.a),
      b = u16(r.b),
      run = ++B.run,
      t = D.rate[key];
    B.runs = Array.from(m, (v, k) => [v, a[k], b[k]]);
    B.hover = null;
    el("codetip").hidden = true;
    const verb = B.i === "red zone" ? "put into the red zone" : "proved wrong",
      name = MODELS[B.m];
    el("tally").textContent = `${name[0].toUpperCase() + name.slice(1)} was ${verb} ${t.proofs} times`;
    el("lines").textContent =
      B.i === "red zone"
        ? "Every pink line is a day on which the count reached 10 breaks within 250 days. It then starts again from zero."
        : `Every pink line is a day on which the inspector had turned ₹1 into ₹20. It then starts again with ₹1. A model that is right would collect at most ${el("lines").dataset.right} lines in this whole picture, on average.`;
    el("rate").textContent =
      `That is once every ${t.years.toFixed(1)} market-years.${t.proofs > 100 ? " The lines stand under each other because a shock hits every market at once." : ""}`;
    animate(quick ? 0 : 500, p => {
      if (run === B.run) drawCodes(p, old);
    });
  }
  pills(
    "models",
    [
      ["HS", "Historical simulation"],
      ["EWMA", "RiskMetrics"],
      ["GARCH-t", "GARCH-t"],
      ["GJR-FHS", "GJR-FHS"],
      ["Exchange", "The room"],
    ],
    m => {
      B.m = m;
      chosen();
    },
  )("HS");
  pills(
    "inspectors",
    [
      ["AI", "AI"],
      ["volatility", "Volatility"],
      ["published", "Published rule"],
      ["red zone", "Basel’s red zone"],
    ],
    i => {
      B.i = i;
      chosen();
    },
  )("AI");
  codes.addEventListener("pointermove", e => {
    const g = rowsOf(codes.clientWidth, codes.clientHeight);
    let near = null,
      dist = 20;
    for (const r of B.runs) {
      const d = Math.hypot(g.x(r[2]) - e.offsetX, 1.6 * (g.y(r[0]) + g.row / 2 - e.offsetY));
      if (d < dist) {
        dist = d;
        near = r;
      }
    }
    if (near !== B.hover) {
      B.hover = near;
      drawCodes();
    }
    if (!near) return void (el("codetip").hidden = true);
    const [i, a, b] = near;
    tipAt(el("codetip"), g.x(b), g.y(i), D.proofs.books[i], [
      `${B.i === "red zone" ? "Red zone" : "Proof"} on ${nice(b)}`,
      `Counting from ${nice(a)}`,
    ]);
  });
  codes.addEventListener("pointerleave", () => {
    B.hover = null;
    el("codetip").hidden = true;
    drawCodes();
  });

  /* ---- the room: you are the market ---- */
  const purse = el("purse"),
    NAMES = ["Historical simulation", "RiskMetrics", "GARCH-t", "GJR-FHS", "The AI"],
    SHORT = [["Hist.", "simul."], ["Risk", "Metrics"], ["GARCH-t"], ["GJR-FHS"], ["The AI"]];
  const RQ = f32(D.room.q),
    RL = f32(D.room.loss),
    ROOMDAYS = RL.length;
  const N = { w: [], view: [], day: 0, broke: 0, days: 0, timer: 0, real: false };
  const roomToday = () => {
    const q = NAMES.map((_, i) => RQ.slice((N.day * 5 + i) * 3, (N.day * 5 + i) * 3 + 3)),
      limit = Models.clear(N.w, q);
    return { q, limit, p: q.map(m => Models.curve(limit, m)) };
  };
  function drawPurse() {
    const [c, w, h] = fit(purse),
      side = gutter(w),
      tiny = w < 700,
      wide = (w - 2 * side) / 5,
      small = wide < 205,
      top = 54,
      foot = h - (small ? 62 : 70),
      { limit, p } = roomToday();
    c.fillStyle = "rgba(169,203,216,.35)";
    c.fillRect(0, top, w, 1.5);
    c.font = font(tiny ? 13 : 15, 650);
    c.fillStyle = C.mist;
    c.textBaseline = "bottom";
    c.textAlign = "left";
    c.fillText("₹5 is all the money there is", side, top - 8);
    c.textAlign = "right";
    c.fillText(tiny ? `Limit ${pct(limit)}` : `Tomorrow’s limit: a loss of ${pct(limit)}`, w - side, top - 8);
    N.view.forEach((v, i) => {
      const x = side + i * wide,
        bar = wide - (tiny ? 6 : 14),
        y = foot - v * (foot - top);
      c.fillStyle = i === 4 ? C.ml : C.loss;
      c.fillRect(x, y, bar, foot - y);
      c.fillStyle = C.snow;
      c.textAlign = "left";
      c.textBaseline = "bottom";
      c.font = font(tiny ? 17 : 26, 750);
      c.fillText("₹" + (v * 5).toFixed(2), x, y - 5);
      c.textBaseline = "top";
      c.font = font(tiny ? 13 : 15, 650);
      if (small) (tiny ? SHORT[i] : NAMES[i].split(/(?<=l) /)).forEach((s, k) => c.fillText(s, x, foot + 26 + 16 * k));
      else c.fillText(NAMES[i], x, foot + 10);
      c.fillStyle = C.mist;
      c.font = font(13.5);
      const seen = tiny ? pct(p[i]) : small ? `${pct(p[i])} chance` : `sees a ${pct(p[i])} chance of a break`;
      c.fillText(seen, x, foot + (small ? 8 : 32));
    });
  }
  function roomSay() {
    const top = N.w.indexOf(Math.max(...N.w)),
      rich = Math.max(...N.w) * 5;
    const lead = document.createElement("b");
    lead.textContent = N.days
      ? `The richest is ${NAMES[top][0] === "T" ? "the" + NAMES[top].slice(3) : NAMES[top]} with ₹${rich.toFixed(2)}. `
      : "Go ahead. ";
    el("rich").replaceChildren(
      lead,
      N.days
        ? `${N.real ? "S&P 500 from March 2007" : "Your market"}: ${many(N.days, "day")}, ${many(N.broke, "break")}. ${rich > 4.9 ? "One model owns almost everything, and ₹5 is still the end of the road." : rich > 3.5 ? "Getting there. But ₹5 is the ceiling." : "₹20 would prove the room wrong."}`
        : "A model gains when it saw the day coming better than the others did.",
    );
  }
  function night(broke, ms = 260) {
    const { p, limit } = roomToday();
    if (broke === null) broke = RL[N.day] > limit;
    N.w = Models.settle(N.w, p, broke);
    N.broke += broke;
    N.days++;
    N.day = (N.day + 1) % ROOMDAYS;
    const from = N.view.slice(),
      run = (N.run = (N.run ?? 0) + 1);
    animate(ms, t => {
      if (run !== N.run) return;
      const q = ease(t);
      N.view = N.w.map((v, i) => from[i] + (v - from[i]) * q);
      drawPurse();
    });
    roomSay();
    return broke;
  }
  function auto(n, broke, gap) {
    clearInterval(N.timer);
    if (still) {
      for (let i = 0; i < n; i++) night(broke, 0);
      return;
    }
    N.timer = setInterval(() => {
      if (n-- <= 0) return clearInterval(N.timer);
      night(broke, 60);
    }, gap);
  }
  function openRoom() {
    clearInterval(N.timer);
    Object.assign(N, { w: Array(5).fill(0.2), day: 0, broke: 0, days: 0, real: false });
    N.view = N.w.slice();
    drawPurse();
    roomSay();
  }
  el("crack").onclick = () => {
    clearInterval(N.timer);
    N.real = false;
    night(true);
  };
  el("quiet").onclick = () => {
    clearInterval(N.timer);
    N.real = false;
    night(false);
  };
  el("quiets").onclick = () => {
    N.real = false;
    auto(20, false, 40);
  };
  el("real").onclick = () => {
    openRoom();
    N.real = true;
    auto(ROOMDAYS, null, 32);
  };
  el("fresh").onclick = openRoom;

  /* ---- build a limit ---- */
  const works = el("works"),
    IND = {
      days: u16(D.books.days),
      first: D.books.first,
      r: Object.fromEntries(Object.entries(D.books.returns).map(([k, v]) => [k, f32(v)])),
    };
  const K = { kind: "mine", book: "Nifty 50", cache: {}, own: null, out: null };
  const netOf = d => {
    let k = 0;
    NETS.forEach((n, i) => {
      if (d >= (Date.parse(n) - day0) / 864e5) k = i;
    });
    return k;
  };
  const NETLIST = NETS.map(n => D.nets[n]);
  const halfLife = v => 3 * (500 / 3) ** (v / 100);

  function subject() {
    // the portfolio, and what the network believes about it
    if (K.own) return K.own;
    const r = IND.r[K.book],
      miss = IND.days.length - r.length,
      days = IND.days.slice(miss); // momentum starts a year later
    return (K.cache[K.book] ??= {
      r,
      loss: r.map(v => -v),
      days,
      first: IND.first - miss,
      belief: Inspector.believe(r, NETLIST, t => netOf(days[t])),
    });
  }
  function limitsOf(s) {
    const m = +el("margin").value;
    if (s.limits) return s.limits;
    return K.kind === "hs"
      ? Models.history(s.loss, s.first)
      : K.kind === "ewma"
        ? Models.riskMetrics(s.loss, s.first)
        : K.kind === "flat"
          ? Models.flat(s.loss, s.first, (m + 40) / 1000)
          : Models.yours(s.loss, s.first, halfLife(+el("memory").value), 1 + m / 100);
  }
  function work() {
    const s = subject(),
      limits = limitsOf(s),
      o = Inspector.inspect(s.r, limits, s.first, s.belief),
      mean = limits.reduce((a, l) => a + l.var99, 0) / limits.length;
    K.out = { ...o, s, limits, mean };
    const half = Math.round(halfLife(+el("memory").value)),
      m = +el("margin").value,
      n = o.proofs.length;
    el("d1").hidden = K.own || K.kind !== "mine";
    el("d2").hidden = K.own || !["mine", "flat"].includes(K.kind);
    el("o1").textContent = `half gone after ${many(half, "day")}`;
    el("d2").firstElementChild.firstChild.textContent = K.kind === "flat" ? "Limit " : "Safety margin ";
    el("o2").textContent =
      K.kind === "flat" ? cr((m + 40) / 1000) : (m > 0 ? "+" : m < 0 ? "\u2212" : "") + Math.abs(m) + "%";
    el("caught").textContent = n;
    const end = o.money[o.money.length - 1],
      room = K.own ? 0 : D.india[K.book].Exchange[1];
    el("caughtsay").textContent = n
      ? `${n === 1 ? "proof" : "proofs"} that this limit is wrong. The first came on ${nice(s.days[s.first + o.proofs[0]])}.`
      : K.own
        ? `proofs. The AI is left with ${rs(end)}, so it found nothing.`
        : mean >= room
          ? "proofs. It survived, but your limit is deeper than the room’s, and deep limits cost money."
          : "proofs, and shallower than the room. Well done! But you tuned it on the days it was judged on. The room could not.";
    board(n, mean);
    works.setAttribute("aria-label", `${n} proofs. Average limit ${cr(mean)}.`);
    drawWorks();
  }
  function board(n, mean) {
    const rows = [["Your model", n, mean]];
    if (!K.own)
      for (const [m, name] of [
        ["HS", "Historical simulation"],
        ["EWMA", "RiskMetrics"],
        ["Exchange", "The room"],
      ])
        rows.push([name, ...D.india[K.book][m]]);
    el("board").tBodies[0].replaceChildren(
      ...rows.map(([name, p, v], i) => {
        const tr = document.createElement("tr");
        [name, p, cr(v)].forEach((t, j) => {
          const c = document.createElement(j ? "td" : "th");
          if (!j) c.scope = "row";
          c.textContent = t;
          tr.append(c);
        });
        if (!i) tr.className = "me";
        return tr;
      }),
    );
  }
  function drawWorks() {
    const [c, w, h] = fit(works),
      { s, limits, money: m, proofs } = K.out,
      n = limits.length,
      step = w / n,
      x = i => i * step,
      goal = 44,
      zero = Math.round(h * 0.46),
      Y = sky(goal, zero - 8, Math.log(0.1));
    let deep = 0;
    for (let i = 0; i < n; i++) deep = Math.max(deep, s.loss[s.first + i], Math.min(limits[i].var99, 0.12));
    terrain(c, w, h, {
      a: 0,
      b: n - 1,
      x,
      step,
      top: zero,
      unit: (h - zero) / (deep * 1.15),
      loss: i => s.loss[s.first + i],
      limit: i => limits[i].var99,
    });
    let from = 0;
    for (const end of [...proofs, n - 1]) {
      const pts = [[x(from), Y(0)]];
      for (let i = from; i <= end; i++) pts.push([x(i) + step, Y(m[i])]);
      money(c, pts, C.ml, 2);
      if (proofs.includes(end)) {
        c.fillStyle = C.ml;
        c.fillRect(x(end) + step - 1, goal, 2, zero - goal);
      }
      from = end + 1;
    }
    heights(c, w, Y, [20, 1], C.sky);
    for (const end of proofs) dot(c, x(end) + step, goal, C.ml, 6);
    c.font = font(12.5);
    c.fillStyle = C.mist;
    c.textBaseline = "bottom";
    c.textAlign = "left";
    let seen = 0,
      year = "";
    for (let i = 0; i < n; i++) {
      const y = nice(s.days[s.first + i], { year: "numeric" });
      if (y !== year) {
        year = y;
        if (x(i) >= seen) {
          c.fillText(y, Math.max(gutter(w), x(i) + 4), h - 7);
          seen = x(i) + 56;
        }
      }
    }
  }
  works.addEventListener("pointermove", e => {
    if (!K.out) return; // not calculated yet
    const { s, limits, money: m } = K.out,
      i = clamp(Math.floor((e.offsetX / works.clientWidth) * limits.length), 0, limits.length - 1),
      l = s.loss[s.first + i];
    tipAt(el("worktip"), e.offsetX, e.offsetY, nice(s.days[s.first + i]), [
      `${l > 0 ? "Lost" : "Gained"} ${cr(Math.abs(l))}. Limit ${cr(limits[i].var99)}`,
      `The AI has ${rs(m[i])}`,
    ]);
  });
  works.addEventListener("pointerleave", () => {
    el("worktip").hidden = true;
  });
  let late = 0;
  for (const id of ["memory", "margin"])
    el(id).oninput = () => {
      cancelAnimationFrame(late);
      late = requestAnimationFrame(work);
    };
  const kind = pills(
    "kinds",
    [
      ["mine", "My own"],
      ["hs", "Historical simulation"],
      ["ewma", "RiskMetrics"],
      ["flat", "Always the same"],
    ],
    k => {
      K.kind = k;
      K.own = null;
      el("margin").value = k === "flat" ? -10 : 0;
      work();
    },
  );
  kind("mine");
  for (const b of Object.keys(IND.r)) el("book").add(new Option(b, b, false, b === K.book));
  el("book").onchange = () => {
    K.own = null;
    K.book = el("book").value;
    work();
  };

  /* ---- your own data ---- */
  function read(text) {
    const rows = text
      .trim()
      .split(/\r?\n/)
      .map(l => l.split(/[,;\t]/).map(v => v.trim()))
      .filter(r => r.length >= 3 && Number.isFinite(parseFloat(r[1])));
    if (rows.length < 300) return `I found ${many(rows.length, "day")}. The AI needs at least 300.`;
    const day = rows.map(r => (Date.parse(r[0]) - day0) / 864e5),
      num = j => rows.map(r => parseFloat(r[j]));
    if (day.some(d => !Number.isFinite(d))) return "I can’t read some of the dates. Please use 2024-01-31.";
    if (day.some((d, i) => i && d <= day[i - 1])) return "The dates must go forward, one line per day.";
    const r = num(1),
      v = num(2),
      lo = num(3),
      es = num(4),
      full = lo.every(Number.isFinite) && es.every(Number.isFinite),
      first = 60;
    const limits = v.slice(first).map((x, i) => ({
      var99: x / 100,
      ...(full ? { var975: lo[first + i] / 100, es975: es[first + i] / 100 } : {}),
    }));
    if (limits.some(l => !(l.var99 > 0))) return "Every 99% VaR must be a positive number.";
    if (full && limits.some(l => !(l.es975 > l.var975 && l.var975 > 0)))
      return "The 97.5% ES must be larger than the 97.5% VaR.";
    const ret = r.map(x => x / 100);
    return {
      r: ret,
      loss: ret.map(x => -x),
      days: day,
      first,
      limits,
      full,
      belief: Inspector.believe(ret, NETLIST, t => netOf(day[t])),
    };
  }
  el("check").onclick = () => {
    const got = read(el("csv").value);
    if (typeof got === "string") return void (el("ownsay").textContent = got);
    K.own = got;
    work();
    for (const b of el("kinds").children) b.setAttribute("aria-pressed", "false");
    el("ownsay").textContent =
      `Checked ${got.limits.length} days, after 60 days of history${got.full ? "" : ". Without the 97.5% numbers the AI can only bet on breaks"}. The result is above.`;
    works.scrollIntoView({ block: "center" });
  };
  el("file").onchange = async e => {
    const f = e.target.files[0];
    if (f) {
      el("csv").value = await f.text();
      el("check").click();
    }
  };

  /* ---- start ---- */
  for (const a of document.querySelectorAll('a[href^="#"]'))
    a.onclick = e => {
      e.preventDefault(); // plain #links would leave the page when it is embedded
      document.querySelector(a.getAttribute("href")).scrollIntoView();
    };
  let wide = 0;
  function redraw() {
    if (mode === "idle") idle();
    if (mode === "play") drawGame();
    if (mode === "done") drawResult();
    if (innerWidth !== wide) {
      wide = innerWidth;
      drawCrowd(0, W.at || 1);
    }
    drawWall();
    drawCodes();
    drawPurse();
    if (K.out) drawWorks();
  }
  openRoom();
  setOften(0.02);
  suspect("hs");
  chosen(true);
  const sized = new ResizeObserver(redraw);
  sized.observe(document.body);
  document.fonts.ready.then(redraw);
  animate(2000, p => {
    shown = p * p * (3 - 2 * p);
    if (mode === "idle") idle();
  });

  // The crowd and the workshop wait until they are nearly in view.
  const once = (id, run) => {
    const o = new IntersectionObserver(
      ([e]) => {
        if (e.isIntersecting) {
          o.disconnect();
          run();
        }
      },
      { rootMargin: "120px" },
    );
    o.observe(el(id));
  };
  once("crowd", () => deal());
  once("works", work);
}
