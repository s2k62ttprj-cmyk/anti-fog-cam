import { useState } from "react";
import type { DetectorInput } from "../fog/gpu";
import type { InputTrial, Settings, Status } from "../pipeline";

const INPUTS: { id: DetectorInput; name: string }[] = [{ id: "original", name: "Original" }, { id: "dehazed", name: "Haze removed" }, { id: "enhanced", name: "Fully enhanced" }];
const ms = (v: number | null) => (v === null ? "Not measured" : v < 0.95 ? `${v.toFixed(2)} ms` : `${Math.round(v)} ms`), hz = (v: number | null) => (v === null ? "Not measured" : `${v.toFixed(v < 10 ? 1 : 0)} per second`);

export function Details({ s, set, status, compare, close }: { s: Settings; set: (p: Partial<Settings>) => void; status: Status; compare: () => Promise<InputTrial[]>; close: () => void }) {
  const m = status.metrics, d = status.detector, f = status.fog; const [trial, setTrial] = useState<InputTrial[] | "busy" | null>(null);
  const rows: [string, string][] = [
    ["Camera", hz(m.cameraFps)], ["Display", hz(m.displayFps)], ["Detection", s.detect ? hz(m.detectHz) : "Off"],
    ["Picture processing", m.engine === "gpu" ? ms(m.gpuMs) : ms(m.submitMs)], ["Detector", ms(m.inferMs)], ["Reading pixels back", ms(m.readMs)], ["Tracking", ms(m.trackMs)], ["Drawing boxes", ms(m.overlayMs)],
    ["Picture delay", ms(m.imageLatencyMs)], ["Box delay", ms(m.boxLatencyMs)],
    ["Picture size", m.frame || "Not running"], ["Detector input", `${m.detectorSize} px long side`],
    ["Picture engine", m.engine === "gpu" ? "WebGL2" : "Processor only"], ["Detector engine", d.state === "ready" ? `${d.model}, ${d.backend === "webgpu" ? "WebGPU" : `WebAssembly, ${d.threads} thread${d.threads === 1 ? "" : "s"}`}` : d.state === "failed" ? "Unavailable" : "Not loaded"],
  ];
  return (
    <section className="sheet" role="dialog" aria-label="Details and settings">
      <header><h2>Details</h2><button className="plain small" onClick={close}>Close</button></header>
      <h3>What the detector looks at</h3>
      {m.engine === "cpu" ? <p>Always the original picture on this device. Haze removal runs at reduced size here, which would cost the detector more than it gains.</p> : <>
      <div className="seg" role="radiogroup" aria-label="Detector input">{INPUTS.map((i) => <button key={i.id} role="radio" aria-checked={s.input === i.id} onClick={() => set({ input: i.id })}>{i.name}</button>)}</div>
      <p>Across 1,298 labelled fog and rain photos, removing haze first found 8% to 12% more of the objects, with one extra false box in every 7 to 9 photos. On 400 ordinary photos it made no measurable difference. The strength used here is automatic and does not follow the slider.</p>
      <button className="plain small" disabled={trial === "busy" || d.state !== "ready" || !f} onClick={async () => { setTrial("busy"); setTrial(await compare()); }}>{trial === "busy" ? "Testing this frame" : "Test all three on this frame"}</button>
      {Array.isArray(trial) && (trial.length ? <><dl>{trial.map((t) => <div key={t.input}><dt>{INPUTS.find((i) => i.id === t.input)!.name}</dt><dd>{t.objects} found{t.meanScore === null ? "" : `, ${Math.round(t.meanScore * 100)}% average confidence`}</dd></div>)}</dl><p>This counts what the model reports. It cannot tell which reports are right.</p></> : <p>The test did not finish. Try again while the picture is running.</p>)}
      </>}
      <h3>Scene</h3>
      <dl>
        <div><dt>Haze estimate</dt><dd>{f ? `${Math.round(f.fog * 100)}%` : "No picture"}</dd></div>
        <div><dt>Fog reduction in use</dt><dd>{Math.round(status.strength * 100)}%</dd></div>
        <div><dt>Brightness</dt><dd>{f ? `${Math.round(f.brightness * 100)}%${f.night > 0.5 ? ", treated as night" : ""}` : "No picture"}</dd></div>
        <div><dt>Local contrast</dt><dd>{f ? `${Math.round(f.contrast * 100)}%` : "No picture"}</dd></div>
        <div><dt>Variation across the picture</dt><dd>{f ? `${Math.round(f.variation * 100)}%` : "No picture"}</dd></div>
      </dl>
      <label className="check"><input type="checkbox" checked={s.ladder} onChange={(e) => set({ ladder: e.target.checked })} />Show visibility bars at the right edge</label>
      <p>Each bar estimates how much light from that height in the picture gets through the haze. Short bars mean little gets through. Pale or white areas can look like haze to it.</p>
      <h3>Measured on this device</h3>
      <dl>{rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
      {m.reduced && <p>Quality was reduced automatically because this device could not keep up.</p>}
      <p>Safari does not share temperature or memory figures with web pages, so they are not shown.</p>
      <h3>What it can and cannot identify</h3>
      <p>Cars, trucks, buses, trains, motorcycles, bicycles, people, common animals, traffic lights, stop signs and fire hydrants. Other traffic signs, debris and potholes are not identified. A clear picture with no boxes does not mean the road is clear.</p>
      <h3>Licences</h3>
      <p>YOLOX by Megvii, Apache 2.0. ONNX Runtime Web by Microsoft, MIT. React, MIT. Overpass typeface by Red Hat, SIL Open Font License.</p>
    </section>
  );
}
