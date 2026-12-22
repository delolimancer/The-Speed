/**
 * The pixels of the page being translated, read once.
 *
 * The pipeline, OneOCR, the layout model and the balloon step each decoded or copied the whole page for themselves
 * (3.6 MB a time for a small page, four or five times). The copies are read-only, so they can share one.
 */
const ofFile = new WeakMap<ArrayBuffer, () => ImageData>();
const ofCanvas = new WeakMap<object, () => ImageData>();

/** Announces a page that has been drawn on a canvas nobody draws on again. Its pixels are read at the first use. */
export function sharePagePixels(file: ArrayBuffer, canvas: OffscreenCanvas, ctx: OffscreenCanvasRenderingContext2D): () => ImageData {
  let image: ImageData | null = null;
  const read = () => (image ??= ctx.getImageData(0, 0, canvas.width, canvas.height));
  ofFile.set(file, read);
  ofCanvas.set(canvas, read);
  return read;
}

export const sharedPixelsOfFile = (file: ArrayBuffer): ImageData | undefined => ofFile.get(file)?.();
export const sharedPixelsOfCanvas = (canvas: object): ImageData | undefined => ofCanvas.get(canvas)?.();
