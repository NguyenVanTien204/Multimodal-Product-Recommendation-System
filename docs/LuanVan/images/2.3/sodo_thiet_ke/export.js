const puppeteer = require("puppeteer-core");
const path = require("path");
const fs = require("fs");

const [, , htmlPath, outDir, only] = process.argv;
const CHROME = "C:/Program Files/Google/Chrome/Application/chrome.exe";
const ALLOW = ["fonts.googleapis.com", "fonts.gstatic.com"];

(async () => {
  fs.mkdirSync(outDir, { recursive: true });
  const browser = await puppeteer.launch({ executablePath: CHROME, headless: "new", args: ["--no-sandbox"] });
  const page = await browser.newPage();
  await page.setViewport({ width: 1100, height: 900, deviceScaleFactor: 3 });
  await page.emulateMediaFeatures([{ name: "prefers-color-scheme", value: "light" }]);
  await page.setRequestInterception(true);
  page.on("request", (req) => {
    const url = req.url();
    if (url.startsWith("file:") || url.startsWith("data:")) return req.continue();
    try { if (ALLOW.includes(new URL(url).hostname)) return req.continue(); } catch (e) {}
    console.log("blocked", url);
    req.abort();
  });
  page.on("pageerror", (e) => console.log("pageerror", String(e).slice(0, 300)));
  page.on("console", (m) => { if (m.type() === "error") console.log("console.error", m.text().slice(0, 200)); });
  await page.goto("file:///" + htmlPath.replace(/\\/g, "/"), { waitUntil: "networkidle0", timeout: 120000 });
  await page.evaluate(() => document.fonts.ready);
  await new Promise((r) => setTimeout(r, 1500));
  const svgs = await page.$$("svg.dia");
  console.log("svgs:", svgs.length);
  let i = 0;
  for (const s of svgs) {
    const name = await s.evaluate((el) => el.getAttribute("data-name"));
    const w = await s.evaluate((el) => el.getAttribute("data-w"));
    if (only && !only.split(",").includes(name)) { i++; continue; }
    await s.evaluate((el, w) => { el.style.width = w + "px"; el.style.minWidth = "0"; el.style.maxWidth = "none"; el.parentNode.style.overflow = "visible"; }, w);
    const file = path.join(outDir, `${String(i + 1).padStart(2, "0")}_${name}.png`);
    await s.screenshot({ path: file });
    console.log(file);
    i++;
  }
  await browser.close();
})();
