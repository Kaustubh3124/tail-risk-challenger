// The scoring used on the page. Same formulas as src/tailrisk/backtest.py; tests/test_first_page.py
// runs both and checks that they agree.
const Score = {
  // Points for one day: 1% of the limit, plus the part of the loss beyond it. Lower is better.
  // This is the 99% quantile loss, minus a term that is the same for every player.
  points: (loss, limit) => 0.01 * limit + Math.max(loss - limit, 0),

  // Basel traffic light for breaches of a 99% limit in 250 days
  zone: n => (n <= 4 ? "green" : n <= 9 ? "yellow" : "red"),

  // Diebold-Mariano t-statistic of a daily series, with Newey-West errors
  dm(d, lags = 10) {
    const n = d.length, mean = d.reduce((a, b) => a + b, 0) / n, x = d.map(v => v - mean);
    let s = x.reduce((a, v) => a + v * v, 0) / n;
    for (let k = 1; k <= lags; k++) {
      let c = 0;
      for (let i = k; i < n; i++) c += x[i] * x[i - k];
      s += (2 * (1 - k / (lags + 1)) * c) / n;
    }
    return mean / Math.sqrt(s / n);
  },

  // Positions of the k largest values
  best: (d, k) => d.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, k).map(p => p[1]),
};
if (typeof module !== "undefined") module.exports = Score;
