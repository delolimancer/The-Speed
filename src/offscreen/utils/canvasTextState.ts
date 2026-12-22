/**
 * Koharu surgery (speed): the text-related state of a 2D context. A layout measured on one canvas
 * hands this state to the canvas that renders, so the renderer starts exactly where it would
 * have started had the layout been measured on that canvas.
 */
const TEXT_STATE_KEYS = [
  'font', 'letterSpacing', 'wordSpacing', 'fontKerning', 'fontStretch', 'fontVariantCaps',
  'textRendering', 'direction', 'textAlign', 'textBaseline', 'lang',
] as const;

export type CanvasTextStateSnapshot = Partial<Record<(typeof TEXT_STATE_KEYS)[number], unknown>>;

/** Copies every text property the context supports. */
export function snapshotCanvasTextState(ctx: OffscreenCanvasRenderingContext2D): CanvasTextStateSnapshot {
  const source = ctx as unknown as Record<string, unknown>;
  const snapshot: CanvasTextStateSnapshot = {};
  for (const key of TEXT_STATE_KEYS) {
    if (key in ctx) snapshot[key] = source[key];
  }
  return snapshot;
}

/** Writes a snapshot back; properties the context does not support are skipped. */
export function applyCanvasTextState(ctx: OffscreenCanvasRenderingContext2D, snapshot: CanvasTextStateSnapshot): void {
  const target = ctx as unknown as Record<string, unknown>;
  for (const key of TEXT_STATE_KEYS) {
    if (key in snapshot && key in ctx && target[key] !== snapshot[key]) target[key] = snapshot[key];
  }
}
