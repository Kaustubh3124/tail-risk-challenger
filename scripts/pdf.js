// node scripts/pdf.js in.html out.pdf   (needs playwright)
const { chromium } = require('playwright');
(async () => { const b = await chromium.launch(), p = await b.newPage();
  await p.goto('file://' + require('path').resolve(process.argv[2]), { waitUntil: 'load' });
  await p.pdf({ path: process.argv[3], format: 'A4', printBackground: true, preferCSSPageSize: true }); await b.close(); })();
