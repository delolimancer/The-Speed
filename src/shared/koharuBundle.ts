/**
 * Koharu surgery: model ids whose weights ship inside the extension package (`public/koharu`,
 * `public/oneocr`). They are always installed; download, status and delete requests for them
 * resolve without touching the network or the Cache API.
 *
 * - `bubble-yolo` / `neural`: the bubble tier, now backed by mayocream/koharu-layout-rfdetr-seg-2xl-1152.
 * - `oneocr`: OneOCR standalone (WebAssembly) text recognition.
 * - `lama-koharu`: mayocream/lama-manga (Big-LaMa) inpainting.
 */
export const KOHARU_BUNDLED_MODEL_IDS: ReadonlySet<string> = new Set(['bubble-yolo', 'neural', 'oneocr', 'lama-koharu']);
