import { useCallback, useEffect, useRef, useState } from "react";
import { Pipeline, type Settings, type Status } from "../pipeline";
import { Details } from "./Details";
import { Compare, Detect, Full, More, Stop } from "./icons";
import { Start } from "./Start";

const DEFAULTS: Settings = { enhance: true, auto: true, strength: 0.6, detect: true, input: "dehazed", compare: false, split: 0.5, ladder: true };
const saved = (): Settings => { try { return { ...DEFAULTS, ...JSON.parse(localStorage.getItem("cv.settings") ?? "{}"), compare: false, split: 0.5 }; } catch { return DEFAULTS; } };
export const WARNING = "Experimental visual-assistance technology. Not a certified driving safety system. Do not rely on enhanced images or AI detections for driving decisions.";

export function App() {
  const canvas = useRef<HTMLCanvasElement>(null), overlay = useRef<HTMLCanvasElement>(null), pipe = useRef<Pipeline | null>(null);
  const [s, setS] = useState(saved), [st, setSt] = useState<Status | null>(null), [sheet, setSheet] = useState(false), [bare, setBare] = useState(false), [tip, setTip] = useState<string | null>(null);

  useEffect(() => {
    const q = new URLSearchParams(location.search), b = q.get("backend");
    const p = (pipe.current = new Pipeline(canvas.current!, overlay.current!, s, setSt, { backend: b === "wasm" || b === "webgpu" ? b : null, cpu: q.has("cpu") }));
    return () => p.dispose();
  }, []);
  const set = useCallback((p: Partial<Settings>) => { setS((o) => { const n = { ...o, ...p }; try { localStorage.setItem("cv.settings", JSON.stringify(n)); } catch { /* private mode */ } return n; }); pipe.current?.set(p); }, []);
  useEffect(() => { if (!tip) return; const t = setTimeout(() => setTip(null), 6000); return () => clearTimeout(t); }, [tip]);

  const src = st?.source ?? "off", running = src === "live" || src === "file" || src === "interrupted", d = st?.detector, m = st?.metrics;
  // The picture and the visibility bars keep clear of the panels, whose size depends on text and orientation.
  useEffect(() => {
    if (!running) return;
    const top = document.querySelector<HTMLElement>(".top")!, bottom = document.querySelector<HTMLElement>(".bottom")!;
    const measure = () => { const a = top.getBoundingClientRect(), b = bottom.getBoundingClientRect(), side = b.height > innerHeight * 0.9; pipe.current?.setInsets({ top: a.bottom, right: side ? innerWidth - b.left : 0, bottom: side ? 0 : innerHeight - b.top }); };
    const o = new ResizeObserver(measure); o.observe(top); o.observe(bottom); o.observe(document.body); return () => o.disconnect();
  }, [running]);
  const full = async () => {
    const e = document.documentElement;
    if (document.fullscreenElement) { await document.exitFullscreen(); return; }
    if (e.requestFullscreen && document.fullscreenEnabled) try { await e.requestFullscreen(); return; } catch { /* fall through */ }
    setBare(true); if (!matchMedia("(display-mode: standalone)").matches) setTip("Safari keeps its bars here. For true full screen: Share, then Add to Home Screen. Tap the picture to bring the controls back.");
  };
  const camera = src === "live" ? "Camera live" : src === "file" ? "Playing a file" : src === "interrupted" ? "Camera paused" : src === "starting" ? "Camera starting" : "Camera off";
  const ai = !s.detect ? "Detection off" : !d || d.state === "idle" ? "Detection waiting" : d.state === "loading" ? `Loading detector ${Math.round(d.progress * 100)}%` : d.state === "failed" ? "Detection unavailable" : st!.objects ? `${st!.objects} in view` : "Nothing identified";
  const applied = Math.round((s.auto ? st?.strength ?? 0 : s.strength) * 100);
  const fogText = !s.enhance ? "Fog reduction off" : s.auto ? (applied < 2 ? "Little haze, picture unchanged" : `Fog reduction ${applied}%`) : `Fog reduction ${applied}%`;
  const showSplit = running && s.compare && st;

  return (
    <div className={`app${running ? " on" : ""}${bare ? " bare" : ""}`} onClick={() => bare && setBare(false)}>
      <canvas ref={canvas} className="feed" hidden={!running} />
      <canvas ref={overlay} className="overlay" aria-hidden="true" />
      {!running && <Start busy={src === "starting"} onCamera={() => pipe.current?.startCamera()} onFile={(f) => pipe.current?.startFile(f)} error={src === "error" ? { title: st?.title, detail: st?.detail } : undefined} />}

      {showSplit && <Split value={s.split} rect={st.rect} onChange={(v) => set({ split: v })} />}

      {running && <header className="top">
        <b className="brand">CLEARVISION AI</b>
        <span className={`stat ${src === "live" || src === "file" ? "ok" : "bad"}`}>{camera}</span>
        <span className={`stat ${d?.state === "failed" ? "bad" : s.detect && d?.state === "ready" ? "ok" : ""}`} aria-live="polite">{ai}</span>
        <span className="fps">{m?.displayFps ? <><b>{Math.round(m.displayFps)}</b> fps</> : "Measuring"}{m?.imageLatencyMs != null && <>, <b>{Math.round(m.imageLatencyMs)}</b> ms</>}</span>
      </header>}

      {src === "interrupted" && <div className="notice mid" role="alert"><b>Picture is not live</b><span>{st?.detail}</span></div>}
      {running && d?.state === "failed" && s.detect && <div className="notice low" role="alert"><b>No objects are being detected</b><span>The detector could not start ({d.message}). Fog reduction still works. Turn detection off and on to retry.</span></div>}
      {tip && <div className="notice low" role="status"><span>{tip}</span></div>}

      <footer className="bottom">
        <p className="warning">{WARNING}</p>
        {running && <div className="controls">
          <div className="fog">
            <button className="auto" aria-pressed={s.auto && s.enhance} onClick={() => set(s.auto && s.enhance ? { auto: false, strength: Math.max(0.05, st?.strength ?? 0.6) } : { auto: true, enhance: true })}>Auto</button>
            <label><span>{fogText}</span><input type="range" min="0" max="100" value={s.enhance ? applied : 0} aria-label="Fog reduction" onChange={(e) => set({ auto: false, enhance: +e.target.value > 0, strength: +e.target.value / 100 })} style={{ "--v": `${s.enhance ? applied : 0}%` } as React.CSSProperties} /></label>
          </div>
          <nav>
            <button aria-pressed={s.detect} onClick={() => set({ detect: !s.detect })}><Detect />Detect</button>
            <button aria-pressed={s.compare} onClick={() => set({ compare: !s.compare })}><Compare />Compare</button>
            <button className="stop" onClick={() => { setSheet(false); setBare(false); pipe.current?.stop(); }}><Stop />Stop</button>
            <button onClick={(e) => { e.stopPropagation(); void full(); }}><Full />Full screen</button>
            <button aria-expanded={sheet} onClick={() => setSheet(!sheet)}><More />Details</button>
          </nav>
        </div>}
      </footer>
      {sheet && st && <Details s={s} set={set} status={st} compare={() => pipe.current!.compareInputs()} close={() => setSheet(false)} />}
    </div>
  );
}

function Split({ value, rect, onChange }: { value: number; rect: { x: number; w: number }; onChange: (v: number) => void }) {
  const move = (e: React.PointerEvent) => { if (e.type === "pointerdown") e.currentTarget.setPointerCapture(e.pointerId); if (e.buttons || e.type === "pointerdown") onChange(Math.min(1, Math.max(0, (Math.min(innerWidth - 24, Math.max(24, e.clientX)) - rect.x) / rect.w))); };
  const key = (e: React.KeyboardEvent) => { const k = e.key === "ArrowLeft" ? -0.03 : e.key === "ArrowRight" ? 0.03 : 0; if (k) onChange(Math.min(1, Math.max(0, value + k))); };
  return (
    <div className="split" style={{ left: rect.x + value * rect.w }} role="slider" tabIndex={0} aria-label="Original on the left, enhanced on the right" aria-valuenow={Math.round(value * 100)} aria-valuemin={0} aria-valuemax={100} onPointerDown={move} onPointerMove={move} onKeyDown={key}>
      <span>Original</span><i /><span>Enhanced</span>
    </div>
  );
}
