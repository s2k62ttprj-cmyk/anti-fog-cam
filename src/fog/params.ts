/** What the enhancement shader is asked to do for one frame. All strengths are 0..1. */
export interface EnhanceParams {
  /** Share of the estimated haze to remove (DCP omega). 0 leaves the frame untouched. */
  dehaze: number;
  /** Blend towards the CLAHE tone curve. */
  clahe: number;
  /** Output gamma; below 1 lifts dark scenes. */
  gamma: number;
  /** Saturation multiplier; 1 is unchanged. */
  saturation: number;
  sharpen: number;
  denoise: number;
}

export const IDENTITY: EnhanceParams = { dehaze: 0, clahe: 0, gamma: 1, saturation: 1, sharpen: 0, denoise: 0 };

/** Lowest transmission the recovery divides by. Caps noise gain at 1/T_MIN; anything hazier is not recoverable. */
export const T_MIN = 0.22;

export interface FogStats {
  /** 0..1 estimate that the frame is hazy, scaled by how hazy. */
  fog: number;
  /** Mean luma 0..1. */
  brightness: number;
  /** Mean local contrast (tile standard deviation / tile mean). */
  contrast: number;
  /** Atmospheric light, linear 0..1 per channel in camera RGB. */
  airlight: [number, number, number];
  /** Share of light from the scene that got through, per image row band, top to bottom. */
  bands: number[];
  /** Spread of transmission across the frame. */
  variation: number;
  /** 0 = day, 1 = night. */
  night: number;
}

/**
 * Turn fog statistics and one user-facing strength into shader parameters.
 * `strength` is the slider in manual mode; in automatic mode use autoStrength().
 */
export function paramsFor(strength: number, s: Pick<FogStats, "brightness" | "night">): EnhanceParams {
  const k = Math.min(1, Math.max(0, strength));
  if (k === 0) return IDENTITY;
  return {
    // At night the dark channel mistakes darkness for clear air and lamps for airlight, so back off.
    dehaze: 0.95 * k * (1 - 0.35 * s.night),
    clahe: 0.55 * k * (1 - 0.4 * s.night),
    // Dehazing darkens; lift mid-tones a little, more if the scene is already dark.
    gamma: 1 - k * (0.12 + 0.18 * Math.max(0, 0.45 - s.brightness)),
    saturation: 1 + 0.18 * k * (1 - s.night),
    sharpen: 0.45 * k * (1 - 0.6 * s.night),
    denoise: 0.35 * k + 0.4 * s.night * k,
  };
}

/** Automatic strength: nothing on a clear scene, rising with the fog estimate. */
export function autoStrength(s: Pick<FogStats, "fog">): number {
  // Clear scenes score 0.32 at the median, real fog 0.67 to 0.80 (docs/TESTING.md).
  const x = (s.fog - 0.4) / 0.4;
  return Math.min(1, Math.max(0, x)) * 0.9;
}
