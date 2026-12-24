// Used by test_page.py: opens the page on several screens, clicks through it and prints what it shows.
const { chromium } = require("playwright");
const text = (p, q) => p.textContent(q);

(async () => {
  const browser = await chromium.launch(),
    out = { errors: [], requests: [], overflow: [], tally: {}, caught: {}, own: [] };
  await Promise.all(
    [
      [360, 640],
      [390, 844],
      [844, 390],
      [1024, 768],
      [1440, 900],
    ].map(async ([width, height]) => {
      const p = await browser.newPage({ viewport: { width, height }, reducedMotion: "reduce" });
      p.on("pageerror", e => out.errors.push(String(e)));
      p.on("request", r => {
        if (/^https?:/.test(r.url())) out.requests.push(r.url());
      });
      const wide = async () =>
        out.overflow.push(await p.evaluate(() => document.documentElement.scrollWidth - innerWidth));
      await p.goto("file://" + process.argv[2]);
      await wide();
      await p.click("#start");
      await wide();
      await p.click("#skip");
      await wide();
      if (width === 390) out.game = await p.$$eval("#flags li", all => all.map(li => li.textContent));
      await p.click("#control"); // a market whose model is right
      await p.click("#skip");
      if (width === 1440) {
        for (const i of await p.$$eval("#inspectors button", all => all.map(b => b.dataset.k)))
          for (const m of await p.$$eval("#models button", all => all.map(b => b.dataset.k))) {
            await p.click(`#inspectors [data-k="${i}"]`);
            await p.click(`#models [data-k="${m}"]`);
            out.tally[`${i}|${m}`] = await text(p, "#tally");
          }
        for (const id of ["crack", "quiet", "quiets", "real", "fresh"]) await p.click("#" + id);
      }
      if (width === 1024) {
        await p.click("#build");
        for (const book of await p.$$eval("#book option", all => all.map(o => o.value))) {
          await p.selectOption("#book", book);
          for (const [k, m] of [
            ["hs", "HS"],
            ["ewma", "EWMA"],
          ]) {
            await p.click(`#kinds [data-k="${k}"]`);
            out.caught[`${book}|${m}`] = await text(p, "#caught");
          }
        }
      }
      if (width === 390) {
        // a very bad model of one's own: 99% VaR of 0.3%
        const rows = Array.from(
          { length: 500 },
          (_, i) =>
            `${new Date(Date.UTC(2023, 0, 1 + i)).toISOString().slice(0, 10)},${(Math.sin(i * i) * 1.2).toFixed(3)},0.30,0.25,0.35`,
        );
        await p.click("#own summary");
        await p.fill("#csv", rows.slice(0, 2).join("\n"));
        await p.click("#check");
        out.own.push(await text(p, "#ownsay"));
        await p.fill("#csv", rows.join("\n"));
        await p.click("#check");
        out.own.push(await text(p, "#caught"));
      }
      await wide();
      await p.close();
    }),
  );
  console.log(JSON.stringify(out));
  await browser.close();
})();
