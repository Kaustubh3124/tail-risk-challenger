// The whole AI inspector, so the page can check any risk model without a server. Same formulas as
// src/tailrisk/bets.py and inspector.py; tests/test_page.py runs both and compares them.
const Inspector = (() => {
  const PROOF = Math.log(20),
    LEVELS = [0.2, 0.1, 0.05, 0.025, 0.0225, 0.0175, 0.0125, 0.01, 0.0075, 0.0025];
  const DEPTH = [0.5, ...LEVELS].map(p => -Math.log(p)),
    HALF_LIVES = [1.5, 5, 15, 45, 130, 390];
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

  // Gauss-Legendre nodes on (0, 1): between the two VaR levels, and beyond the 99% VaR (denser far out)
  function gauss(n) {
    const x = [],
      w = [];
    for (let i = 0; i < n; i++) {
      let z = Math.cos((Math.PI * (i + 0.75)) / (n + 0.5)),
        d;
      for (let k = 0; k < 100; k++) {
        let a = 1,
          b = 0;
        for (let j = 0; j < n; j++) [a, b] = [((2 * j + 1) * z * a - j * b) / (j + 1), a];
        d = (n * (z * a - b)) / (z * z - 1);
        const dz = a / d;
        z -= dz;
        if (Math.abs(dz) < 1e-15) break;
      }
      x.push((1 - z) / 2);
      w.push(1 / ((1 - z * z) * d * d));
    }
    return [x, w];
  }
  const [MID, MID_W] = gauss(3),
    [g10, w10] = gauss(10),
    FAR = g10.map(x => x * x),
    FAR_W = w10.map((w, i) => 2 * w * g10[i]);

  // Exponentially weighted mean, like pandas ewm(halflife, min_periods).mean()
  function smooth(x, half, least) {
    const keep = Math.exp(-Math.LN2 / half),
      out = new Array(x.length);
    let top = 0,
      bottom = 0;
    for (let t = 0; t < x.length; t++) {
      top = top * keep + x[t];
      bottom = bottom * keep + 1;
      out[t] = t + 1 >= least ? top / bottom : NaN;
    }
    return out;
  }

  // What the network sees at the close of each day, and the current volatility
  function features(r) {
    const sq = r.map(v => v * v),
      v = {},
      f = r.map(() => []);
    for (const h of HALF_LIVES) v[h] = smooth(sq, h, 20);
    const now = v[15].map(x => Math.max(Math.sqrt(x), 1e-9)),
      put = fn => f.forEach((row, t) => row.push(fn(t)));
    for (const h of HALF_LIVES) if (h !== 15) put(t => 0.5 * Math.log(clamp(v[h][t] / v[15][t], 1e-4, 1e4)));
    for (const h of [1.5, 5, 45]) {
      const down = smooth(
          sq.map((x, t) => (r[t] < 0 ? x : 0)),
          h,
          20,
        ),
        mean = smooth(r, h, 20);
      put(t => down[t] / Math.max(v[h][t], 1e-18) - 0.5);
      put(t => clamp(mean[t] / now[t], -4, 4));
    }
    put(t => clamp(r[t] / now[t], -6, 6));
    put(t => Math.abs(clamp(r[t] / now[t], -6, 6)));
    const size = smooth(r.map(Math.abs), 130, 60);
    put(t => Math.log(clamp(size[t] / Math.max(Math.sqrt(v[130][t]), 1e-9), 0.1, 1)));
    return { f, now };
  }

  // The network's belief at the close of each day: the losses that tomorrow's loss passes with the chances in LEVELS.
  // pick(t) names the network that judges from day t on, so that no day is judged by a network that has seen it.
  function believe(r, nets, pick) {
    const { f, now } = features(r);
    return f.map((row, t) => {
      const net = nets[pick(t)],
        x = row.map((v, i) => clamp((v - net.mean[i]) / net.sd[i], -8, 8));
      let s = 0;
      for (const p of net.p) {
        let a = p.out0[0];
        x.forEach((v, i) => {
          a += v * p.skip[i][0];
        });
        p.in0.forEach((b, j) => {
          a += Math.tanh(x.reduce((z, v, i) => z + v * p.in[i][j], b)) * p.out[j][0];
        });
        s += a / net.p.length;
      }
      return net.tail.map(k => k * Math.exp(s) * now[t]);
    });
  }

  // Belief curve: q[i] is the loss that is passed with chance LEVELS[i]
  function knots(q) {
    const v = [0];
    for (const x of q) v.push(Math.max(v[v.length - 1], x, 0));
    const last = v[v.length - 1];
    return v.map((x, i) => x + 1e-9 * last * i);
  }
  function chance(v, x) {
    let j = 0;
    while (j < v.length - 2 && v[j + 1] <= x) j++;
    return Math.exp(-(DEPTH[j] + ((x - v[j]) / (v[j + 1] - v[j])) * (DEPTH[j + 1] - DEPTH[j])));
  }
  function level(v, p) {
    const d = -Math.log(p);
    let j = 0;
    while (j < v.length - 2 && DEPTH[j + 1] < d) j++;
    return v[j] + ((d - DEPTH[j]) / (DEPTH[j + 1] - DEPTH[j])) * (v[j + 1] - v[j]);
  }

  // What one rupee in cash and in each ticket becomes. Without a 97.5% VaR and an ES only the break ticket exists.
  const pays = (l, m) => [
    1,
    l > m.var99 ? 100 : 0,
    m.es975 ? (l > m.var975 ? 40 : 0) : 0,
    m.es975 ? Math.max(l - m.var975, 0) / (0.025 * (m.es975 - m.var975)) : 0,
  ];

  // The split of the money that grows fastest if the belief is right (Cover's algorithm with SQUAREM steps)
  function best(q, m, steps = 30) {
    const v = knots(q),
      lo = m.es975 ? m.var975 : m.var99,
      b = Math.min(chance(v, m.var99), 0.5),
      a = m.es975 ? Math.max(Math.min(chance(v, lo), 0.5), b) : b;
    const p = [1 - a],
      x = [[1, 0, 0, 0]];
    if (m.es975)
      MID.forEach((u, i) => {
        p.push((a - b) * MID_W[i]);
        const l = clamp(level(v, b + (a - b) * u), m.var975, m.var99);
        x.push([1, 0, 40, Math.max(l - m.var975, 0) / (0.025 * (m.es975 - m.var975))]);
      });
    FAR.forEach((u, i) => {
      p.push(b * FAR_W[i]);
      const l = Math.max(level(v, b * u), m.var99);
      x.push([1, 100, m.es975 ? 40 : 0, m.es975 ? Math.max(l - m.var975, 0) / (0.025 * (m.es975 - m.var975)) : 0]);
    });
    const dot = (r, s) => r[0] * s[0] + r[1] * s[1] + r[2] * s[2] + r[3] * s[3];
    const improve = s => {
      const g = [0, 0, 0, 0];
      x.forEach((r, k) => {
        const w = p[k] / dot(r, s);
        for (let j = 0; j < 4; j++) g[j] += w * r[j];
      });
      return s.map((z, j) => z * g[j]);
    };
    let s = m.es975 ? [0.94, 0.02, 0.02, 0.02] : [0.98, 0.02, 0, 0];
    for (let n = 0; n < steps; n++) {
      const s1 = improve(s),
        s2 = improve(s1),
        r = s1.map((z, j) => z - s[j]),
        w = s2.map((z, j) => z - 2 * s1[j] + s[j]);
      const k = -Math.max(Math.sqrt(dot(r, r) / Math.max(dot(w, w), 1e-30)), 1),
        c = s.map((z, j) => z - 2 * k * r[j] + k * k * w[j]);
      s = improve(c.every(z => z >= 0) ? c : s2);
      const total = s[0] + s[1] + s[2] + s[3];
      s = s.map(z => z / total);
    }
    return s;
  }

  // The published rule (GREM of Wang, Wang and Ziegel): half the money on each of two ways to read the past record
  const GRID = Array.from({ length: 51 }, (_, i) => i / 100);
  function recordOnly(e) {
    const score = GRID.map(() => 0),
      out = [];
    let money = 0,
      stake = 0;
    for (const v of e) {
      money += Math.log1p(stake * (v - 1));
      out.push(money);
      let top = 0;
      GRID.forEach((g, i) => {
        score[i] += Math.log1p(g * (v - 1));
        if (score[i] > score[top]) top = i;
      });
      stake = GRID[top];
    }
    return out;
  }
  // t0: position of the first bet in the loss series. Prices the last 500 losses at today's limits.
  function repriced(loss, limits, e, t0) {
    return limits.map((m, i) => {
      const a = Math.max(0, t0 + i - 500),
        n = t0 + i - a,
        lo = m.es975 ? m.var975 : m.var99,
        hits = [];
      if (n < 100) return 1;
      for (let t = a; t < a + n; t++)
        if (loss[t] > lo) hits.push(m.es975 ? (loss[t] - lo) / (0.025 * (m.es975 - lo)) : 100);
      let top = 0,
        most = -Infinity;
      for (let g = 0; g < 51; g += 2) {
        let s = (n - hits.length) * Math.log1p(-GRID[g]);
        for (const h of hits) s += Math.log1p(GRID[g] * (h - 1));
        if (s > most) {
          most = s;
          top = GRID[g];
        }
      }
      return 1 + top * (e[i] - 1);
    });
  }
  const run = g => {
    let m = 0;
    return g.map(v => (m += Math.log(Math.max(v, 1e-300))));
  };
  const split = (a, b) =>
    a.map((v, i) => {
      const m = Math.max(v, b[i]);
      return m + Math.log((Math.exp(v - m) + Math.exp(b[i] - m)) / 2);
    });
  const careful = (g, e, n) => split(run(g), split(recordOnly(e), run(n)));

  // Bet from one rupee to twenty, then start again with a new rupee
  function play(g, e, n) {
    const money = [],
      proofs = [];
    for (let i = 0; i < g.length; ) {
      const w = careful(g.slice(i), e.slice(i), n.slice(i)),
        hit = w.findIndex(v => v >= PROOF),
        k = hit < 0 ? w.length : hit + 1;
      money.push(...w.slice(0, k));
      if (hit >= 0) proofs.push(i + hit);
      i += k;
    }
    return { money, proofs };
  }

  function redZone(hit) {
    const out = [];
    let seen = [];
    hit.forEach((h, t) => {
      if (!h) return;
      seen = seen.filter(s => t - s < 250).concat(t);
      if (seen.length >= 10) {
        out.push(t);
        seen = [];
      }
    });
    return out;
  }

  // returns: the portfolio's daily returns. limits[i]: the model's numbers for the day of returns[start + i].
  function inspect(returns, limits, start, belief) {
    const loss = Array.from(returns, v => -v),
      q = limits.map((_, i) => belief[start + i - 1]);
    const pay = limits.map((m, i) => pays(loss[start + i], m)),
      bets = limits.map((m, i) => best(q[i], m));
    const g = bets.map((b, i) => b.reduce((s, v, j) => s + v * pay[i][j], 0));
    const e = pay.map((p, i) => (limits[i].es975 ? p[3] : p[1])),
      hit = pay.map(p => p[1] > 0);
    const chances = limits.map((m, i) => chance(knots(q[i]), m.var99));
    return { ...play(g, e, repriced(loss, limits, e, start)), growth: g, bets, hit, chances, red: redZone(hit) };
  }

  const kl = (q, p = 0.01) => (q > 0 ? q * Math.log(q / p) : 0) + (1 - q) * Math.log((1 - q) / (1 - p));
  return {
    PROOF,
    LEVELS,
    features,
    believe,
    best,
    chance: (q, x) => chance(knots(q), x),
    recordOnly,
    repriced,
    careful,
    play,
    redZone,
    inspect,
    kl,
    pays,
  };
})();
if (typeof module !== "undefined") module.exports = Inspector;
