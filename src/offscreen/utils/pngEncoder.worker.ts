/// <reference lib="webworker" />
/**
 * Koharu surgery (speed): encodes a canvas snapshot to PNG with the browser's own encoder.
 * See pngEncoder.ts for why this runs in a worker.
 */
declare const self: DedicatedWorkerGlobalScope;

self.onmessage = async (event: MessageEvent<{ id: number; bitmap: ImageBitmap; type?: string; quality?: number }>) => {
  const { id, bitmap, type = 'image/png', quality } = event.data;
  try {
    const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    const ctx = canvas.getContext('2d', { willReadFrequently: true }); // in memory: the encoder reads it back at once
    if (!ctx) throw new Error('no 2D context');
    // 'copy' writes the snapshot's pixels unchanged (no blending with the empty canvas).
    ctx.globalCompositeOperation = 'copy';
    ctx.drawImage(bitmap, 0, 0);
    bitmap.close();
    const blob = await canvas.convertToBlob({ type, quality });
    self.postMessage({ id, blob });
  } catch (error) {
    bitmap.close?.();
    self.postMessage({ id, error: String(error) });
  }
};
