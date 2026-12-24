// Used by test_first_page.py: opens the page on a desktop and a phone screen and prints what it shows.
const {chromium} = require("playwright");
const text = (p, id) => p.textContent("#" + id);

(async () => {
  const browser = await chromium.launch(), out = {errors: [], requests: [], overflow: []};
  for (const viewport of [{width: 390, height: 844}, {width: 1440, height: 900}]) {
    const p = await browser.newPage({viewport, reducedMotion: "reduce"});
    p.on("pageerror", e => out.errors.push(String(e)));
    p.on("request", r => { if (/^https?:/.test(r.url())) out.requests.push(r.url()); });
    await p.goto("file://" + process.argv[2]);
    await p.click("#start");
    await p.click("#skip");
    out.points = await Promise.all(["r0", "r1", "r2"].map(id => text(p, id)));
    out.breaks = await Promise.all(["n0", "n1", "n2"].map(id => text(p, id)));
    out.switches = [await text(p, "tval")];
    for (const id of ["drop", "late", "real"]) {
      await p.click("#" + id);
      out.switches.push(await text(p, "tval"));
      await p.click("#" + id);
    }
    out.overflow.push(await p.evaluate(() => document.documentElement.scrollWidth - innerWidth));
    await p.close();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})();
