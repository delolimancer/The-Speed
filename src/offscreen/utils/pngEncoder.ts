/**
 * Koharu surgery (speed): PNG encoding off the offscreen document's main thread.
 *
 * Chrome encodes `convertToBlob` PNGs in the thread's idle time and forces the encode only after
 * a 1 s timeout. The offscreen document draws no frames, so its main thread never has idle time
 * while the reader looks at another tab: every encode waited the full second (two per page). A
 * worker thread is idle whenever it waits, so the same encoder starts at once and produces the
 * same bytes. Any failure falls back to encoding on the canvas itself.
 */

interface Pending {
  resolve: (blob: Blob) => void;
  reject: (error: Error) => void;
}

let worker: Worker | null = null;
let workerFailed = false;
let nextId = 0;
const pending = new Map<number, Pending>();

function failAll(error: Error): void {
  for (const request of pending.values()) request.reject(error);
  pending.clear();
}

function encoderWorker(): Worker | null {
  if (workerFailed || typeof Worker === 'undefined' || typeof createImageBitmap !== 'function') return null;
  if (!worker) {
    try {
      worker = new Worker(new URL('./pngEncoder.worker.ts', import.meta.url), { type: 'module' });
    } catch (error) {
      workerFailed = true;
      console.warn('[PngEncoder] Worker unavailable; encoding on the main thread:', error);
      return null;
    }
    worker.onmessage = (event: MessageEvent<{ id: number; blob?: Blob; error?: string }>) => {
      const request = pending.get(event.data.id);
      if (!request) return;
      pending.delete(event.data.id);
      if (event.data.blob) request.resolve(event.data.blob);
      else request.reject(new Error(event.data.error ?? 'PNG encoding failed'));
    };
    worker.onerror = (event) => {
      event.preventDefault?.();
      workerFailed = true;
      worker?.terminate();
      worker = null;
      failAll(new Error(`PNG worker failed: ${event.message || 'unknown error'}`));
    };
  }
  return worker;
}

function encodeInWorker(bitmap: ImageBitmap, type = 'image/png', quality?: number): Promise<Blob> {
  const target = encoderWorker();
  if (!target) return Promise.reject(new Error('no encoder worker'));
  const id = nextId++;
  return new Promise<Blob>((resolve, reject) => {
    pending.set(id, { resolve, reject });
    target.postMessage({ id, bitmap, type, quality }, [bitmap]);
  });
}

function isOpaque(canvas: OffscreenCanvas): boolean {
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) return false;
  return isOpaqueImage(ctx.getImageData(0, 0, canvas.width, canvas.height));
}

/** Whether no pixel of an image is transparent. */
export function isOpaqueImage({ data }: ImageData): boolean {
  const px = new Uint32Array(data.buffer, data.byteOffset, data.length >> 2);
  for (let i = 0; i < px.length; i++) if (px[i] >>> 24 !== 255) return false;
  return true;
}

/**
 * Native variant (speed): encodes the page the reader sees as a JPEG (quality 0.95), or as a PNG when it has
 * transparent pixels.
 *
 * @param opaque - The page is known to have no transparent pixel (whatever is drawn over it, it stays so).
 */
export async function encodeCanvasFast(canvas: OffscreenCanvas, opaque: boolean): Promise<Blob> {
  if (encoderWorker() && (opaque || isOpaque(canvas))) {
    try {
      return await encodeInWorker(await createImageBitmap(canvas), 'image/jpeg', 0.95);
    } catch (error) {
      console.warn('[PngEncoder] JPEG encode failed; encoding a PNG:', error);
    }
  }
  return encodeCanvasPng(canvas);
}

/**
 * Encodes a canvas to a PNG blob, byte-identical to the canvas's own PNG encoding.
 *
 * @param canvas - Canvas to encode; it is left unchanged.
 * @returns The PNG blob.
 */
export async function encodeCanvasPng(canvas: OffscreenCanvas | HTMLCanvasElement): Promise<Blob> {
  if (encoderWorker()) {
    try {
      return await encodeInWorker(await createImageBitmap(canvas));
    } catch (error) {
      console.warn('[PngEncoder] Worker encode failed; encoding on the main thread:', error);
    }
  }
  if ('convertToBlob' in canvas) return canvas.convertToBlob({ type: 'image/png' });
  return new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error('PNG encoding failed'))), 'image/png');
  });
}
