/** Runs still images through the shipping shaders so the evaluation measures the real engine. */
import { features } from "./fog/analysis";
import { FogEngine } from "./fog/gpu";
import { autoStrength, paramsFor, type EnhanceParams } from "./fog/params";

const canvas = document.createElement("canvas");
const eng = new FogEngine(canvas);
const b64 = (b: Blob) => new Promise<string>((r) => { const f = new FileReader(); f.onload = () => r((f.result as string).split(",")[1]); f.readAsDataURL(b); });

async function load(url: string) { const i = new Image(); i.src = url; await i.decode(); return i; }

/** mode: dehazed = haze removal only (input B); enhanced = full chain (input C). strength null = automatic. */
async function run(url: string, jobs: { mode: "dehazed" | "enhanced"; strength: number | null }[]) {
  const img = await load(url), out: string[] = []; let fog = 0;
  for (const j of jobs) {
    eng.upload(img, img.naturalWidth, img.naturalHeight, 1920);
    const p = eng.settle((s) => {
      const q = paramsFor(j.strength ?? autoStrength(s), s);
      return j.mode === "dehazed" ? { ...q, clahe: 0, gamma: 1, saturation: 1, sharpen: 0 } satisfies EnhanceParams : q;
    });
    fog = eng.stats!.fog;
    eng.present(eng.process(p));
    const blob = await new Promise<Blob>((r) => canvas.toBlob((b) => r(b!), "image/png")); out.push(await b64(blob));
  }
  return { out, fog, stats: eng.stats };
}

async function measure(url: string) {
  const i = await load(url), k = 160 / Math.max(i.naturalWidth, i.naturalHeight), w = Math.round(i.naturalWidth * k), h = Math.round(i.naturalHeight * k);
  const c = new OffscreenCanvas(w, h), x = c.getContext("2d", { willReadFrequently: true })!; x.imageSmoothingQuality = "high"; x.drawImage(i, 0, 0, w, h);
  return features(x.getImageData(0, 0, w, h).data, w, h);
}
Object.assign(window, { lab: { run, measure } });
