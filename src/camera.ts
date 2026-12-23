export class CameraError extends Error { constructor(public title: string, message: string) { super(message); } }

/** Rear camera, video only. The microphone is never requested. */
export async function openCamera(): Promise<MediaStream> {
  if (!window.isSecureContext) throw new CameraError("This page needs HTTPS", "Safari only allows camera access on a secure address. Open the https:// version of this page.");
  if (!navigator.mediaDevices?.getUserMedia) throw new CameraError("Camera not supported here", "Open this page in Safari itself, not inside another app.");
  try {
    return await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: { ideal: "environment" }, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30, max: 30 } } });
  } catch (e) {
    const n = (e as DOMException).name;
    if (n === "NotAllowedError" || n === "SecurityError") throw new CameraError("Camera access is off", "In Safari, open the page menu next to the address, choose Website Settings and set Camera to Allow. Then start again.");
    if (n === "NotFoundError" || n === "OverconstrainedError") throw new CameraError("No camera found", "This device did not offer a camera. You can open a video or photo instead.");
    if (n === "NotReadableError" || n === "AbortError") throw new CameraError("Camera is busy", "Another app or tab is using the camera. Close it, then start again.");
    throw new CameraError("Camera did not start", (e as Error).message || "Try again.");
  }
}
