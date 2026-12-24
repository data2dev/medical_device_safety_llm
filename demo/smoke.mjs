// Open the demo in a real browser, run a search and visit every tab.
//   node demo/smoke.mjs <url>        (needs `npm i playwright`)
import { chromium } from "playwright";

const url = process.argv[2] ?? "http://localhost:8899/";
const browser = await chromium.launch();
const page = await browser.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
await page.goto(url);
await page.click("#examples button:nth-child(2)");
await page.waitForSelector("#hits article", { timeout: 180000 });
const hits = await page.$$eval("#hits .narrative", (n) => n.map((x) => x.textContent));
if (hits.length !== 10 || !/safety mode/i.test(hits[0])) errors.push(`unexpected hits: ${hits[0]}`);
await page.click("#tab-answers");
if (!(await page.locator("#answer blockquote").count())) errors.push("no cited answer");
await page.click("#tab-trends");
if (!(await page.locator("#t-chart .alarm").count())) errors.push("no trend chart");
await page.click("#tab-results");
if ((await page.locator("#r-table tbody tr").count()) < 10) errors.push("scores missing");
await browser.close();
console.log(errors.length ? errors.join("\n") : `ok: ${url}\n1. ${hits[0].slice(0, 160)}`);
process.exit(errors.length ? 1 : 0);
