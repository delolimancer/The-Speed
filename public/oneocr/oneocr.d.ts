// Types of oneocr.js, the browser API of OneOCR standalone (see the comments in oneocr.js).

/** A quadrilateral in image pixels: 4 [x, y] corners, clockwise from the top-left corner of the text. */
export type Quad = [[number, number], [number, number], [number, number], [number, number]];

export interface OcrWord {
  text: string;
  box: Quad | null;
  conf: number;
}

export interface OcrLine {
  text: string;
  box: Quad;
  words: OcrWord[];
  line_angle?: number;
  style?: string;
  style_conf?: number | null;
  script?: string;
  handwritten_score?: number;
  score?: number | null;
}

export interface OcrResult {
  /** Page angle in degrees. */
  angle: number;
  lines: OcrLine[];
  /** Code paths the C++ core does not have (0 in practice). */
  fallback?: number;
}

/** Improved modes, all off by default (default = oneocr.dll's results). */
export interface OcrModes {
  accents?: "0" | "1";
  sizefix?: string;        // "0" | "1" | "asis" | "scaleN" | "padN"
  crop?: "0" | "1";
  crop_fallback?: string;  // EXPERIMENTAL: a line confidence, e.g. "0.5"
  webgpu?: string;         // EXPERIMENTAL, engine "gpu" only: "0" | "all" | roles
}

export type ModelFile = File | { rel: string; data: ArrayBuffer | Blob };

export interface OneOCROptions {
  /** The model folder made from the user's own oneocr.onemodel (not shipped with OneOCR). */
  files: FileList | ModelFile[];
  /** "auto" (default): "cpu" when SharedArrayBuffer is available, else "st". "gpu" is EXPERIMENTAL. */
  engine?: "auto" | "cpu" | "st" | "gpu";
  /** Engine threads (0: hardwareConcurrency). "st" always uses 1. */
  threads?: number;
  modes?: OcrModes;
  /** Where worker.js is (default: next to oneocr.js). */
  workerUrl?: string | URL;
  /** Copy the model files into the worker instead of reading them from the File objects. */
  copyModel?: boolean;
  /** Engine environment variables (ONEOCR_*), set before it starts. */
  env?: Record<string, string>;
}

export declare class OneOCR {
  static create(options: OneOCROptions): Promise<OneOCR>;
  /** The build in use. */
  readonly engine: "cpu" | "st" | "gpu" | "";
  readonly version: string;
  readonly loadTimes: { module: number; files: number; create: number } | undefined;
  /** OCR one encoded image (PNG, JPEG, BMP, GIF, ...). Aborting rejects with an AbortError and restarts the worker. */
  run(image: ArrayBuffer | ArrayBufferView | Blob, options?: { signal?: AbortSignal }): Promise<OcrResult>;
  setModes(modes: OcrModes): Promise<void>;
  /** Stop the current worker now; the next run starts a new one. */
  cancel(): void;
  /** Free the engine; the object cannot be used afterwards. */
  terminate(): void;
}
