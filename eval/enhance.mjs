// Push a dataset through the app's own WebGL shaders in headless Chromium.
// node eval/enhance.mjs LIST.txt OUTDIR  "tag:mode:strength,..."   (strength "auto" or 0..1)
// node eval/enhance.mjs LIST.txt features.json  --features
import { createRequire } from "node:module"; import fs from "node:fs"; import path from "node:path"; import { spawn } from "node:child_process";
const require = createRequire(import.meta.url); const { chromium } = require("playwright");
const [list, out, spec] = process.argv.slice(2), files = fs.readFileSync(list, "utf8").trim().split("\n");
const PORT = 5200 + (process.pid % 500), W = Number(process.env.WORKERS ?? 4);
const vite = spawn("npx", ["vite", "--port", PORT, "--strictPort", "--bypass-lock"], { stdio: "ignore", detached: true });
const url = `http://localhost:${PORT}/lab.html`;
for (let i = 0; i < 600; i++) { try { if ((await fetch(url)).ok) break; } catch {} await new Promise((r) => setTimeout(r, 200)); }
const jobs = spec === "--features" ? null : spec.split(",").map((s) => { const [tag, mode, k] = s.split(":"); return { tag, mode, strength: k === "auto" ? null : +k }; });
jobs?.forEach((j) => fs.mkdirSync(path.join(out, j.tag), { recursive: true }));
const meta = {}; let next = 0;
const browser = await chromium.launch({ args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"] });
await Promise.all(Array.from({ length: W }, async () => {
  const page = await browser.newPage(); page.on("pageerror", (e) => console.error(String(e)));
  await page.route("**/__img/*", (r) => r.fulfill({ body: fs.readFileSync(files[+r.request().url().split("/").pop()]) }));
  await page.goto(url); await page.waitForFunction(() => window.lab);
  for (let i; (i = next++) < files.length;) {
    const b = path.basename(files[i]).replace(/\.\w+$/, "");
    if (!jobs) { meta[files[i]] = await page.evaluate((u) => lab.measure(u), `/__img/${i}`); continue; }
    const r = await page.evaluate(([u, j]) => lab.run(u, j), [`/__img/${i}`, jobs]);
    r.out.forEach((d, k) => fs.writeFileSync(path.join(out, jobs[k].tag, b + ".png"), Buffer.from(d, "base64"))); meta[b] = r.stats;
  }
}));
fs.writeFileSync(jobs ? path.join(out, "stats.json") : out, JSON.stringify(meta)); await browser.close(); process.kill(-vite.pid);
console.log("done", files.length);
