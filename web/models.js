// Risk models and markets the page needs. Same formulas as src/tailrisk/benchmarks.py, exchange.py and lab.py.
const Models = (() => {
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

  // Random numbers that can be repeated
  function dice(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const normal = u => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());
  function gamma(u, k) {
    const d = k - 1 / 3,
      c = 1 / Math.sqrt(9 * d);
    for (;;) {
      const x = normal(u),
        v = (1 + c * x) ** 3;
      if (v > 0 && Math.log(1 - u()) < (x * x) / 2 + d - d * v + d * Math.log(v)) return d * v;
    }
  }
  const student = (u, nu) => (normal(u) / Math.sqrt((gamma(u, nu / 2) * 2) / nu)) * Math.sqrt((nu - 2) / nu);

  // A market with storms and a model that is right by construction: it knows tomorrow's exact distribution
  function rightModel(seed, days, m) {
    const u = dice(seed),
      returns = [],
      limits = [];
    let s2 = 1.2;
    for (let t = 0; t < days; t++) {
      const s = Math.sqrt(s2),
        l = s * student(u, m.nu);
      returns.push(-l / 100);
      limits.push({ var99: (s * m.var99) / 100, var975: (s * m.var975) / 100, es975: (s * m.es975) / 100 });
      s2 = m.om + (l > 0 ? m.down : 0) * l * l + m.keep * s2;
    }
    return { returns, limits };
  }

  // Limits for the days first..end from the losses before each of them
  function quantile(sorted, p) {
    const i = p * (sorted.length - 1),
      k = Math.floor(i);
    return k + 1 < sorted.length ? sorted[k] + (i - k) * (sorted[k + 1] - sorted[k]) : sorted[k];
  }
  function place(sorted, v) {
    let lo = 0,
      hi = sorted.length;
    while (lo < hi) {
      const m = (lo + hi) >> 1;
      if (sorted[m] < v) lo = m + 1;
      else hi = m;
    }
    return lo;
  }
  function worst(sorted) {
    const v = quantile(sorted, 0.975);
    let sum = 0,
      n = 0;
    for (let i = sorted.length - 1; i >= 0 && sorted[i] >= v; i--) {
      sum += sorted[i];
      n++;
    }
    return { var99: quantile(sorted, 0.99), var975: v, es975: sum / n };
  }
  // The largest losses of a moving window, each divided by the volatility of its own day
  function windowed(x, first, window, scale) {
    const sorted = Array.from(x.slice(Math.max(0, first - window), first))
        .filter(Number.isFinite)
        .sort((a, b) => a - b),
      out = [];
    for (let t = first; t < x.length; t++) {
      const w = worst(sorted),
        k = scale ? scale(t) : 1;
      out.push({ var99: w.var99 * k, var975: w.var975 * k, es975: w.es975 * k });
      sorted.splice(place(sorted, x[t]), 0, x[t]);
      if (sorted.length > window) sorted.splice(place(sorted, x[t - window]), 1);
    }
    return out;
  }
  const history = (loss, first, window = 250) => windowed(loss, first, window);

  function volatility(loss, half) {
    // known the evening before day t
    const keep = Math.exp(-Math.LN2 / half),
      out = [NaN];
    let top = 0,
      bottom = 0;
    for (const l of loss) {
      top = top * keep + (1 - keep) * l * l;
      bottom = bottom * keep + (1 - keep);
      out.push(Math.sqrt(top / bottom));
    }
    return out;
  }
  function riskMetrics(loss, first) {
    const s = volatility(loss, Math.log(0.5) / Math.log(0.94));
    return loss.slice(first).map((_, i) => ({
      var99: 2.3263478740408408 * s[first + i],
      var975: 1.959963984540054 * s[first + i],
      es975: 2.3378027922014063 * s[first + i],
    }));
  }
  // Yours: volatility with a memory, times how large past surprises were (last 500 days), times a margin
  function yours(loss, first, half, margin) {
    const s = volatility(loss, half),
      z = loss.map((l, t) => (t > 20 ? l / s[t] : NaN));
    return windowed(z, first, 500, t => s[t] * margin);
  }
  const flat = (loss, first, v) => loss.slice(first).map(() => ({ var99: v, var975: 0.82 * v, es975: 1.05 * v }));

  // The room. A member is [VaR 97.5%, VaR 99%, ES 97.5%]; its curve goes through both VaRs and fits the ES.
  const L25 = Math.log(2.5),
    L20 = Math.log(20);
  function curve(x, [v, u0, e]) {
    const d = Math.max(u0 - v, 1e-3 * v),
      u = v + d,
      b = Math.max((0.025 * (e - v) - (0.015 * d) / L25) / 0.01, 0.05 * d);
    if (x < v) return 0.5 * Math.exp(-L20 * Math.max(x / v, 0) ** 1.4);
    return x < u ? 0.025 * Math.exp((-L25 * (x - v)) / d) : 0.01 * Math.exp(-(x - u) / b);
  }
  function clear(money, members, p = 0.01) {
    // the loss the room gives the chance p
    let lo = 0,
      hi = 8 * Math.max(...members.map(m => m[2]));
    for (let k = 0; k < 50; k++) {
      const m = (lo + hi) / 2;
      if (members.reduce((s, q, i) => s + money[i] * curve(m, q), 0) > p) lo = m;
      else hi = m;
    }
    return (lo + hi) / 2;
  }
  function settle(money, chances, broke) {
    const w = money.map((m, i) => m * (broke ? chances[i] : 1 - chances[i])),
      s = w.reduce((a, b) => a + b, 0);
    return w.map(v => v / s);
  }

  // 1,000 gamblers against a limit that breaks with chance q a day. Each has its own stake and carries on for years.
  function gamblers(seed, q, n = 1000, days = 2500, every = 10, goal = Math.log(20)) {
    const u = dice(seed),
      out = [];
    for (let g = 0; g < n; g++) {
      const s = 0.004 + 0.036 * u(),
        up = Math.log(1 + 99 * s),
        down = Math.log(1 - s),
        path = [0];
      let m = 0,
        done = -1;
      for (let t = 1; t <= days; t++) {
        if (done < 0) {
          m += u() < q ? up : down;
          if (m >= goal) done = t;
        }
        if (t % every === 0) path.push(m);
      }
      out.push({ path, done });
    }
    return out;
  }
  return {
    clamp,
    dice,
    student,
    rightModel,
    history,
    riskMetrics,
    yours,
    flat,
    volatility,
    curve,
    clear,
    settle,
    gamblers,
  };
})();
if (typeof module !== "undefined") module.exports = Models;
