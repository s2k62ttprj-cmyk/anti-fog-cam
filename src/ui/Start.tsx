import { useRef } from "react";

/** A road whose centre line fades with distance: the thing the app measures and works against. */
function Road() {
  const marks = Array.from({ length: 9 }, (_, i) => { const n = (k: number) => 1 / (1 + 0.42 * k), a = n(i), b = n(i + 0.45), y = (v: number) => 150 + 250 * v; return { d: `M${200 - 9 * a} ${y(a)}L${200 + 9 * a} ${y(a)}L${200 + 9 * b} ${y(b)}L${200 - 9 * b} ${y(b)}z`, o: Math.exp(-0.42 * i) }; });
  return (
    <svg className="road" viewBox="0 0 400 400" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
      <defs><linearGradient id="air" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#8f9a9c" /><stop offset=".4" stopColor="#b3bbbb" /><stop offset=".62" stopColor="#6c7679" /><stop offset="1" stopColor="#1b2124" /></linearGradient></defs>
      <rect width="400" height="400" fill="url(#air)" />
      <path d="M200 150L-150 400H550z" fill="#1b2124" opacity=".5" />
      {marks.map((m, i) => <path key={i} d={m.d} fill="#f2f5f4" opacity={m.o} />)}
      <g fill="#ffc62b"><circle cx="180" cy="196" r="5" /><circle cx="205" cy="196" r="5" /><circle cx="180" cy="196" r="15" opacity=".2" /><circle cx="205" cy="196" r="15" opacity=".2" /></g>
    </svg>
  );
}

export function Start({ onCamera, onFile, error, busy }: { onCamera: () => void; onFile: (f: File) => void; error?: { title?: string; detail?: string }; busy: boolean }) {
  const file = useRef<HTMLInputElement>(null);
  return (
    <main className="start">
      <Road />
      <div className="start-body">
        <h1>CLEARVISION AI</h1>
        <p className="lead">Reduces fog and haze in the live camera picture and marks vehicles, people and animals the model can identify.</p>
        {error ? <div className="notice" role="alert"><b>{error.title}</b><span>{error.detail}</span></div> : (
          <ul>
            <li>Mount the phone and set everything up while parked. Never touch it while driving.</li>
            <li>Video stays on this phone. Nothing is recorded or uploaded.</li>
            <li>It can bring out faint detail. It cannot see through fog that hides the scene completely.</li>
          </ul>
        )}
        <div className="go"><button className="primary" onClick={onCamera} disabled={busy}>{busy ? "Starting camera" : "Start camera"}</button>
        <button className="plain" onClick={() => file.current?.click()} disabled={busy}>Open a video or photo</button></div>
        <input ref={file} type="file" accept="video/*,image/jpeg,image/png,image/webp" hidden onChange={(e) => { const f = e.target.files?.[0]; if (f) onFile(f); e.target.value = ""; }} />
      </div>
    </main>
  );
}
