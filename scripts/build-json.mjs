// Builds dist-json/: the same app for hosts that serve only common web file types and allow no service worker.
// Models become JSON arrays of base64 strings, about a third larger.
import { execSync } from "node:child_process"; import fs from "node:fs";
execSync("npx vite build --outDir dist-json --emptyOutDir", { stdio: "inherit", env: { ...process.env, VITE_JSON_MODELS: "1" } });
for (const f of fs.readdirSync("dist-json/models")) {
  const b = fs.readFileSync(`dist-json/models/${f}`), parts = [], n = 786432; // a multiple of 3, so each piece decodes alone
  for (let i = 0; i < b.length; i += n) parts.push(b.subarray(i, i + n).toString("base64"));
  fs.writeFileSync(`dist-json/models/${f.replace(".onnx", ".json")}`, JSON.stringify(parts)); fs.rmSync(`dist-json/models/${f}`);
}
fs.rmSync("dist-json/sw.js"); fs.rmSync("dist-json/manifest.webmanifest");
fs.writeFileSync("dist-json/index.html", fs.readFileSync("dist-json/index.html", "utf8").replace(/\s*<link rel="manifest"[^>]*>/, ""));
