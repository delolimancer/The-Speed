import type { IOcrEngine, OcrResult } from './BaseOcrEngine';
import { checkWebGPUAvailability } from '../../utils/hardware';
import { CustomPaddleDetector } from './CustomPaddleDetector';
import { areKorean, isClear, isHangul, isUnread, linesToProbe, settle, squaresOf, type ReadLine } from './koreanReader';
import { KOREAN_READER, ocrRegistry, resolveOcrTier } from './ocrRegistry';
import { OcrCacheManager } from '../../services/OcrCacheManager';
import {
  generate1DTileRects,
  isTallStrip,
  mergeTileDetections,
  restoreTileBoxCoordinates,
  restoreTilePolygonCoordinates,
  type RawDetectedLine,
} from './tallStripTiling';

/**
 * Longest-side resize applied to the page before DBNet detection inference.
 *
 * DO NOT copy this from Cotrans. Cotrans's detection_size = 2048 is tuned for its own
 * detect.ckpt; this constant feeds PP-OCRv6 mobile, which is trained for a different
 * text-size distribution.
 *
 * Note that ppu-paddle-ocr's `calculateResizeDimensions` only ever DOWNSCALES — it leaves
 * ratio at 1 when the image already fits. Raising this past a page's long side therefore
 * disables resizing entirely and runs inference at native resolution, which changes blob
 * thickness and probability statistics and wrecks recognition accuracy. Measured: raising
 * this to 1536 dropped recognised-string agreement with the known-good baseline to 29/115.
 *
 * 960 is the empirically validated value. Any change must be re-measured with
 * src/test/ocrAccuracyProbe.ts against the baseline before being kept.
 */
/**
 * Longest side the detector sees before any downscale.
 *
 * PaddleOCR's own recommendation is 960, which is fine for a phone screenshot and quietly destructive
 * for a scan: a 1280x1808 page arrives at 0.53x, thin CJK columns land on ~10px strokes, and the
 * reader returns fragments ("了这了吧一" for "让我干等了这么久的学生小穴，也太舒服了吧"). Measured on
 * that page: 960 recovered 7/8 dialogue lines, 1920 and native recovered the same 7/8 with the broken
 * line read in full. Raising the cap also cut the local matrix's combined failure rate from 5/76 to
 * 5/76 at equal cost per page, so it buys accuracy without a translation-quality trade.
 *
 * 1920 rather than unbounded because a webtoon strip can be 20 000px tall: strips already tile (see
 * tallStripTiling.ts), and a 2400x3200 page measured 7s with every line read intact at this cap.
 */
const DETECTION_MAX_SIDE = 1920;

/**
 * Aspect ratio (crop height / crop width) at or above which a crop is treated as a vertical
 * text line and rotated 90 degrees counter-clockwise before recognition.
 *
 * Loosening this to 1.2 (commit d06f54c, for the since-removed CTD detector) rotated
 * near-square crops — short horizontal runs of two or three characters — that should have
 * been left alone, feeding the recogniser sideways glyphs.
 */
const VERTICAL_CROP_ASPECT = 1.5;

/**
 * Minimum number of ink bands a deskewed crop must contain before it is read band by band.
 * Two adjacent columns of one bubble arrive here as two stacked rows; anything less is one line.
 */
const CROP_BAND_MIN_COUNT = 2;

/** A gap of ink-free rows this tall separates two text bands inside one crop. */
export const CROP_BAND_GAP_MIN_PX = 3;

/** Bands thinner than this are glyph fragments or rule lines, not separate text columns. */
const CROP_BAND_MIN_HEIGHT_PX = 8;

/** Luminance (0-255) below which a pixel counts as ink when profiling a crop. */
const CROP_BAND_INK_MAX_LUMINANCE = 128;

/**
 * Minimum determinant value below which a quadrilateral is considered degenerate.
 * Prevents division by zero or numerical instability when solving the homography linear system.
 */
const HOMOGRAPHY_DET_EPSILON = 1e-7;

/**
 * Rewrites ppu-paddle-ocr's default `.ort` model URLs to their `.onnx` equivalents.
 *
 * WHY THIS EXISTS: ONNX Runtime Web's WebGPU EP CANNOT load `.ort` (ORT-format) models. The
 * ORT format bakes in a fixed kernel-type resolver at conversion time, and it has no entries
 * for the `com.ms.internal.nhwc` domain that the WebGPU EP requires when it transforms Conv
 * layers to channels-last. Session creation therefore fails with
 * `ResolveKernelTypeStr Failed to find op_id: com.ms.internal.nhwc:Conv:1`, and
 * ppu-paddle-ocr silently falls back to the `wasm` (CPU) provider.
 *
 * That fallback is catastrophic for performance in the browser, where WASM also runs
 * single-threaded: measured on image6.jpg with v6-medium, recognition took 218,995ms in the
 * offscreen document versus 4,177ms for the same image/model under Node's native
 * onnxruntime-node — a ~52x penalty. Serving the identical weights as `.onnx` lets the
 * WebGPU EP build the session normally.
 *
 * Verified empirically: `.onnx` creates a WebGPU session successfully at BOTH
 * graphOptimizationLevel 'basic' and 'all', while `.ort` fails at both — i.e. this is a model
 * FORMAT issue, not a graph-optimization one.
 *
 * The upstream repo publishes both formats side by side, with `.ort` files nested in an
 * `ort/` subdirectory and `.onnx` files at the category root, so the mapping is a
 * straightforward path rewrite:
 *   .../detection/ort/PP-OCRv6_medium_det.ort -> .../detection/PP-OCRv6_medium_det.onnx
 *
 * @param modelUrls - The preset's URL bundle from ppu-paddle-ocr's MODEL_PRESETS.
 * @returns A new bundle pointing at the `.onnx` weights, dictionary URL untouched.
 */
function toOnnxModelUrls(modelUrls: { detection: string; recognition: string; charactersDictionary: string }) {
  const toOnnx = (url: string) => url.replace('/ort/', '/').replace(/\.ort$/, '.onnx');
  return {
    ...modelUrls,
    detection: toOnnx(modelUrls.detection),
    recognition: toOnnx(modelUrls.recognition),
  };
}

/** A model that turns cut-out lines into text, with its alphabet. */
interface LineReader { recognitor: any; dictionary: any; isKorean: boolean }

/** When the Korean model could not be loaded (offline), it is not asked for again before this. */
const KOREAN_RETRY_MS = 60_000;

/** By how much of its thickness an empty line is widened on every side for another reading; negative: narrowed. */
const EMPTY_LINE_MARGINS = [0.15, -0.1];
const MIN_SQUARES_READ_AGAIN = 1.5;
const MAX_LINES_READ_AGAIN = 6;
const MIN_CONFIDENCE_READ_AGAIN = 0.6;

/** A line's outline moved outward by a share of its thickness. */
export function widened(polygon: { x: number; y: number }[], by: number): { x: number; y: number }[] {
  const [a, b, , d] = polygon;
  const along = { x: b.x - a.x, y: b.y - a.y };
  const down = { x: d.x - a.x, y: d.y - a.y };
  const [w, h] = [Math.hypot(along.x, along.y), Math.hypot(down.x, down.y)];
  if (polygon.length !== 4 || w === 0 || h === 0) return polygon;
  const step = by * Math.min(w, h);
  const move = (p: { x: number; y: number }, u: number, v: number) => ({ x: p.x + step * (u * along.x / w + v * down.x / h), y: p.y + step * (u * along.y / w + v * down.y / h) });
  return [move(polygon[0], -1, -1), move(polygon[1], 1, -1), move(polygon[2], 1, 1), move(polygon[3], -1, 1)];
}

export class PaddleOcrEngine implements IOcrEngine {
  private service: any = null;
  private customDetector: CustomPaddleDetector | null = null;
  private isInitialized = false;
  private isWebGpuActive = false;
  private modelPreset: string;
  private korean: Promise<LineReader | null> | null = null;
  private koreanFailedAt = -Infinity;
  /** The last page was Korean, so the next one probably is: it is read with that model first. */
  private expectsKorean = false;
  private sourceLang: string | undefined;

  constructor(modelPreset: string = 'v6-small') {
    this.modelPreset = resolveOcrTier(modelPreset);
  }

  /**
   * Initializes the PaddleOCR Engine, loading either Node or Browser native dependencies
   * and initializing the underlying OCR service.
   * 
   * @returns A promise that resolves when initialization is complete.
   */
  async init(): Promise<void> {
    if (this.isInitialized) return;

    try {
      const canonicalPreset = resolveOcrTier(this.modelPreset);
      console.log(`[PaddleOcrEngine] Initializing preset: ${canonicalPreset}...`);
      const isNode = typeof window === 'undefined';
      let PaddleOcrService: any;
      let MODEL_PRESETS: any;

      if (isNode) {
        // Node environment (Visual Unit Tests)
        console.log('[PaddleOcrEngine] Detected Node.js environment. Loading native backend...');
        // @ts-ignore - The module exists at runtime for Node
        const moduleName = 'ppu-paddle-ocr';
        const pkg = await import(/* @vite-ignore */ moduleName);
        PaddleOcrService = pkg.PaddleOcrService;
        MODEL_PRESETS = pkg.MODEL_PRESETS;
      } else {
        // Browser environment (Chrome Extension)
        console.log('[PaddleOcrEngine] Detected Browser environment. Loading web backend...');

        // Ensure ORT does not fallback to CDN under Manifest V3. Must dynamically import the
        // bare 'onnxruntime-web' specifier (not a separately-copied local .mjs file under a
        // different URL) so Vite's bundler resolves it to the exact same module instance that
        // ppu-paddle-ocr/web's own `platform.web.js` statically imports internally -- that file
        // sets `ort.env.wasm.wasmPaths` to jsdelivr's CDN only `if (!ort.env.wasm.wasmPaths)`,
        // so we must configure THAT instance before `ppu-paddle-ocr/web` is imported, or our
        // write lands on an unrelated ORT module object and the internal one still reaches out
        // to the CDN -- which Manifest V3's CSP (no remotely-hosted code) blocks outright.
        //
        // Dynamic + awaited here (not a module-level `import * as ort from 'onnxruntime-web'`):
        // a static top-level import forces the entire ORT bundle to be evaluated eagerly as
        // part of the static import graph (OcrManager -> PaddleOcrEngine -> onnxruntime-web) the
        // moment anything imports this file, instead of lazily on first init(). That eager
        // evaluation is what broke translation in production before: the offscreen document's
        // stricter CSP hits ORT's bundle-internal eval before PipelineOrchestrator's own code
        // ever runs, so nothing gets logged and the pipeline just stalls.
        const ort = await import('onnxruntime-web');
        ort.env.wasm.wasmPaths = chrome.runtime.getURL('/ort-wasm/');

        const pkg = await import('ppu-paddle-ocr/web');
        PaddleOcrService = pkg.PaddleOcrService;
        MODEL_PRESETS = pkg.MODEL_PRESETS;
      }

      let useWebGpu = await checkWebGPUAvailability();
      
      if (!isNode && typeof chrome !== 'undefined' && chrome.runtime && chrome.runtime.sendMessage) {
        const popupState = await new Promise<any>((resolve) => {
          chrome.runtime.sendMessage({ type: 'GET_POPUP_STATE' }, (response) => {
            resolve(response || {});
          });
        });
        const masterOn = popupState.webgpuMaster === true;
        const ocrOn = popupState.webgpuOverrides?.ocr !== false;
        if (!masterOn || !ocrOn) {
          useWebGpu = false;
        }
      }
      
      const startTime = performance.now();

      console.log(`[PaddleOcrEngine] WebGPU Available: ${useWebGpu}. Initializing service...`);

      // Explicitly declare execution providers. powerPreference is set per-provider here
      // (not via a global `ort.env.webgpu.powerPreference`, which would require importing
      // onnxruntime-web at module scope -- see the comment on the browser branch above for
      // why that eager-evaluation path is dangerous under this extension's CSP), matching the
      // pattern used by hardware.ts and WebLLMEngine.ts (navigator.gpu.requestAdapter({
      // powerPreference: 'high-performance' })).
      const executionProviders = useWebGpu
        ? [
            {
              name: 'webgpu',
              deviceType: 'gpu',
              // Koharu surgery: no powerPreference (Chrome ignores it on Windows and warns).
            },
            'wasm'
          ]
        : ['wasm'];

      let modelConfig: any;
      if (isNode) {
        // Node keeps the stock `.ort` weights: native onnxruntime-node loads them fine
        const presetUrls = MODEL_PRESETS[canonicalPreset] || MODEL_PRESETS['v6-small'] || MODEL_PRESETS['v6-medium'];
        modelConfig = presetUrls;
      } else {
        const entry = ocrRegistry[canonicalPreset] || ocrRegistry['v6-small'];
        try {
          // Pre-fetch model weights and dictionary via Cache API so inference runs 100% offline
          const [detBuffer, recBuffer, dictBuffer] = await Promise.all([
            OcrCacheManager.getModelBuffer(entry.detectionUrl),
            OcrCacheManager.getModelBuffer(entry.recognitionUrl),
            OcrCacheManager.getModelBuffer(entry.charactersDictionaryUrl)
          ]);
          modelConfig = {
            detection: detBuffer,
            recognition: recBuffer,
            charactersDictionary: dictBuffer
          };
        } catch (cacheErr) {
          console.warn(`[PaddleOcrEngine] Could not load from cache, falling back to URLs:`, cacheErr);
          const rawUrls = MODEL_PRESETS[canonicalPreset] || MODEL_PRESETS['v6-small'];
          modelConfig = toOnnxModelUrls(rawUrls);
        }
      }

      this.service = new PaddleOcrService({
        model: modelConfig,
        detection: {
          maxSideLength: DETECTION_MAX_SIDE,
        },
        // To maintain execution graph and arithmetic parity between native C++ CPU and browser WASM,
        // we override graphOptimizationLevel to 'basic' (prevents complex layer fusions that alter
        // FP32 associativity between EPs).
        //
        // Additionally, we inject C++ session options 'set_denormal_as_zero' and 'flush_to_zero'
        // into the extra config bag. This forces WebAssembly to immediately flush subnormal numbers
        // (floating-point values extremely close to zero) to 0, matching the hardware DAZ/FTZ optimization
        // behavior of native CPU backends.
        session: {
          executionProviders: isNode ? undefined : executionProviders,
          graphOptimizationLevel: 'basic',
          extra: {
            session: {
              set_denormal_as_zero: '1',
              flush_to_zero: '1'
            }
          }
        }
      });

      await this.service.initialize();

      const activeEPs = this.service.options?.session?.executionProviders;
      console.log(`[PaddleOcrEngine] Active ONNX Execution Providers:`, JSON.stringify(activeEPs));
      this.isWebGpuActive = Array.isArray(activeEPs) && activeEPs.some(
        (ep: any) => (typeof ep === 'string' ? ep : ep?.name) === 'webgpu'
      );

      if (useWebGpu && !this.isWebGpuActive) {
        console.warn('[PaddleOcrEngine] ⚠️ WARNING: WebGPU requested but ONNX Runtime fell back to WASM CPU!');
      }

      console.log(
        this.isWebGpuActive
          ? '[PaddleOcrEngine] Unified acceleration configured: Detection -> WebGPU, Recognition -> WebGPU'
          : '[PaddleOcrEngine] CPU execution configured: Detection -> WASM, Recognition -> WASM'
      );

      this.customDetector = new CustomPaddleDetector(this.service);
      this.isInitialized = true;
      console.log(`[PaddleOcrEngine] Initialization complete in ${(performance.now() - startTime).toFixed(2)}ms.`);
    } catch (e) {
      console.error('[PaddleOcrEngine] Failed to initialize:', e);
      throw e;
    }
  }

  /**
   * Executes full OCR pipeline (detection + CRNN recognition).
   * Automatically switches between standard single-pass and XianScan 1D vertical tiled OCR
   * based on the image's height and aspect ratio.
   * 
   * @param imageBuffer - Raw image ArrayBuffer.
   * @param sourceLang - The language the reader chose; undefined when it is to be found out.
   * @returns OCR result with texts, boxes, and polygons in full-image coordinates.
   */
  async recognize(imageBuffer: ArrayBuffer, sourceLang?: string): Promise<OcrResult> {
    this.sourceLang = sourceLang;
    if (!this.isInitialized || !this.service || !this.customDetector) {
      await this.init();
    }

    try {
      const rawCanvas = await this.service.platform.canvas.prepareCanvas(imageBuffer);
      const srcW = rawCanvas.width;
      const srcH = rawCanvas.height;

      // Normal manga images bypass tiling entirely and run the proven single pass
      if (!isTallStrip(srcW, srcH)) {
        return await this.recognizeSingle(imageBuffer);
      }

      // Tall webtoon strips run XianScan-style 1D vertical sliding window OCR
      return await this.recognizeTallStripTiled(rawCanvas, srcW, srcH);
    } catch (e: any) {
      console.error('[PaddleOcrEngine] Recognition failed:', e?.message || e?.name || e, e?.stack || e);
      throw e;
    }
  }

  /**
   * Standard single-pass recognition for normal-dimension manga pages.
   * 
   * @param imageBuffer - Raw image ArrayBuffer.
   * @returns OCR result with texts, boxes, and polygons.
   */
  private async recognizeSingle(imageBuffer: ArrayBuffer): Promise<OcrResult> {
    const startTime = (import.meta as any).env?.DEV ? performance.now() : 0;
    console.log('[PaddleOcrEngine] Starting single-pass recognition...');
    
    const { polygons, scores: detectionScores, maskRawCanvas } = await this.customDetector!.detectPolygons(imageBuffer);
    
    console.log(`[PaddleOcrEngine] Extracted ${polygons.length} text polygons. Running custom rotated recognition...`);

    const { texts, scores } = await this.recognizeCrops(imageBuffer, polygons);

    const boxes = polygons.map(poly => {
      let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      for (const p of poly) {
        if (p.x < minX) minX = p.x;
        if (p.x > maxX) maxX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.y > maxY) maxY = p.y;
      }
      return {
        x: Math.max(0, Math.round(minX)),
        y: Math.max(0, Math.round(minY)),
        w: Math.max(1, Math.round(maxX - minX)),
        h: Math.max(1, Math.round(maxY - minY))
      };
    });

    if ((import.meta as any).env?.DEV) {
      const totalDuration = (performance.now() - startTime).toFixed(2);
      console.log(`[PaddleOcrEngine] Recognition complete in ${totalDuration}ms. Found ${texts.length} text blocks.`);
    }
    
    return { texts, boxes, scores, detectionScores, polygons, maskRawCanvas };
  }

  /**
   * XianScan 1:1 port of sliding-window 1D vertical tiled OCR for extreme tall webtoon strips.
   * Slices the continuous canvas into overlapping tiles (1000px high, 300px overlap),
   * runs DBNet detection + CRNN recognition on each tile at native resolution, restores
   * full canvas coordinates, and deduplicates boundary overlaps where higher confidence wins.
   * 
   * @param rawCanvas - Prepared full-size canvas.
   * @param srcW - Full image width in native pixels.
   * @param srcH - Full image height in native pixels.
   * @returns Unified OCR result covering the entire tall strip in full-image coordinates.
   */
  private async recognizeTallStripTiled(rawCanvas: any, srcW: number, srcH: number): Promise<OcrResult> {
    const startTime = (import.meta as any).env?.DEV ? performance.now() : 0;
    const tileRects = generate1DTileRects(srcW, srcH);
    console.log(`[PaddleOcrEngine] Tall webtoon strip detected (${srcW}x${srcH}). Running XianScan 1D vertical tiled OCR across ${tileRects.length} tiles...`);

    // Copy to a new canvas to bypass the sticky GPU context
    const sourceCanvas = this.service.platform.createCanvas(srcW, srcH);
    const sourceCtx = sourceCanvas.getContext('2d', { willReadFrequently: true });
    if (sourceCtx) {
      sourceCtx.drawImage(rawCanvas, 0, 0);
    }

    let accumulatedLines: RawDetectedLine[] = [];

    for (let tileIdx = 0; tileIdx < tileRects.length; tileIdx++) {
      const rect = tileRects[tileIdx];
      const tileCanvas = this.service.platform.createCanvas(rect.width, rect.height);
      const tileCtx = tileCanvas.getContext('2d', { willReadFrequently: true });
      if (tileCtx) {
        tileCtx.drawImage(sourceCanvas, rect.x, rect.y, rect.width, rect.height, 0, 0, rect.width, rect.height);
      }

      const { polygons: tilePolygons, scores: tileDetScores } = await this.customDetector!.detectPolygons(tileCanvas);
      if (tilePolygons.length === 0) {
        continue;
      }

      const { texts: tileTexts, scores: tileScores } = await this.recognizeCropsFromCanvas(tileCanvas, tilePolygons);

      const tileLines: RawDetectedLine[] = [];
      for (let i = 0; i < tilePolygons.length; i++) {
        const poly = tilePolygons[i];
        const text = tileTexts[i];
        const score = tileScores[i];
        const detScore = tileDetScores ? tileDetScores[i] : 0.5;

        let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
        for (const p of poly) {
          if (p.x < minX) minX = p.x;
          if (p.x > maxX) maxX = p.x;
          if (p.y < minY) minY = p.y;
          if (p.y > maxY) maxY = p.y;
        }
        const localBox = {
          x: Math.max(0, Math.round(minX)),
          y: Math.max(0, Math.round(minY)),
          w: Math.max(1, Math.round(maxX - minX)),
          h: Math.max(1, Math.round(maxY - minY)),
        };

        tileLines.push({
          text,
          score,
          detectionScore: detScore,
          box: restoreTileBoxCoordinates(localBox, rect.x, rect.y),
          polygon: restoreTilePolygonCoordinates(poly, rect.x, rect.y),
        });
      }

      accumulatedLines = mergeTileDetections(accumulatedLines, tileLines);
    }

    const texts = accumulatedLines.map(l => l.text);
    const boxes = accumulatedLines.map(l => l.box);
    const scores = accumulatedLines.map(l => l.score);
    const detectionScores = accumulatedLines.map(l => l.detectionScore ?? 0.5);
    const polygons = accumulatedLines.map(l => l.polygon);

    if ((import.meta as any).env?.DEV) {
      const totalDuration = (performance.now() - startTime).toFixed(2);
      console.log(`[PaddleOcrEngine] Tiled OCR complete in ${totalDuration}ms. Found ${texts.length} unique text blocks across ${tileRects.length} tiles.`);
    }

    return { texts, boxes, scores, detectionScores, polygons };
  }

  /**
   * Recognizes one deskewed crop, reading it band by band when it holds several text columns.
   *
   * A bubble whose columns were fused into one detection box produces a crop with one ink band per
   * column. Recognizing the whole crop as a single line interleaves those columns, so each band is
   * read separately and concatenated in reading order (top band first after the CCW rotation).
   *
   * @param cropCanvas - Deskewed, rotation-normalized crop of one detected polygon.
   * @param recognitor - Active Paddle recognizer.
   * @param ctx - Recognizer context reused across crops.
   * @param dictionary - Active character dictionary.
   * @returns Concatenated text and the mean per-band confidence.
   */
  private async recognizeCropBands(
    cropCanvas: any,
    recognitor: any,
    ctx: any,
    dictionary: any,
    isKorean = false,
  ): Promise<{ text: string; confidence: number }> {
    const bands = findCropRowBands(cropCanvas);
    if (bands.length < CROP_BAND_MIN_COUNT) {
      return recognitor.recognizeTextViaContext(cropCanvas, ctx, dictionary);
    }
    if (isKorean) {
      // Hangul has room inside its letters (\uC73C), and it is written in rows: two bands are mostly one line.
      const whole = await recognitor.recognizeTextViaContext(cropCanvas, ctx, dictionary);
      if (isHangul(whole)) return whole;
    }

    let text = '';
    let confidenceSum = 0;
    for (const band of bands) {
      const bandCanvas = extractCropBand(this.service.platform, cropCanvas, band);
      const result = await recognitor.recognizeTextViaContext(bandCanvas, ctx, dictionary);
      text += result.text;
      confidenceSum += result.confidence;
    }
    return { text, confidence: confidenceSum / bands.length };
  }

  /** Loads the Korean model beside the usual one, once. @returns Null when it cannot be had now. */
  private koreanReader(): Promise<LineReader | null> {
    if (this.korean) return this.korean;
    if (typeof window === 'undefined' || performance.now() - this.koreanFailedAt < KOREAN_RETRY_MS) return Promise.resolve(null);
    const loading = (async (): Promise<LineReader | null> => {
      const start = performance.now();
      const service = this.service;
      const [{ RecognitionService }, model, dictionary] = await Promise.all([
        import('ppu-paddle-ocr/web'),
        OcrCacheManager.getModelBuffer(KOREAN_READER.recognitionUrl),
        OcrCacheManager.getModelBuffer(KOREAN_READER.charactersDictionaryUrl),
      ]);
      const session = await service._createSession(new Uint8Array(model));
      console.log(`[PaddleOcrEngine] Korean model ready in ${(performance.now() - start).toFixed(0)} ms.`);
      return {
        recognitor: new RecognitionService(session, service.options.recognition, service.options.debugging),
        dictionary: new TextDecoder().decode(dictionary).split(/\r?\n/),
        isKorean: true,
      };
    })().catch((error) => {
      console.warn('[PaddleOcrEngine] The Korean model could not be loaded:', error);
      this.korean = null;
      this.koreanFailedAt = performance.now();
      return null;
    });
    this.korean = loading;
    return loading;
  }

  /**
   * Reads the lines of a page, Korean ones with the Korean model (see koreanReader.ts).
   *
   * @param sourceCanvas - The page.
   * @param polygons - Its lines.
   */
  async recognizeCropsFromCanvas(sourceCanvas: any, polygons: { x: number; y: number }[][]): Promise<{ texts: string[]; scores: number[] }> {
    const usual: LineReader = {
      recognitor: this.service.recognitor, dictionary: this.service.options.recognition?.charactersDictionary, isKorean: false,
    };
    const asAnswer = (lines: ReadLine[]) => ({ texts: lines.map((line) => line.text), scores: lines.map((line) => line.confidence) });
    if (polygons.length === 0) return asAnswer([]);
    const squares = polygons.map(squaresOf);
    const isChosen = this.sourceLang?.toLowerCase().startsWith('ko') === true;
    const read = async (which: number[], reader: LineReader): Promise<Map<number, ReadLine>> => {
      const lines = which.length > 0 ? await this.readLines(sourceCanvas, which.map((i) => polygons[i]), reader) : [];
      return new Map(which.map((i, k) => [i, lines[k]]));
    };
    const every = polygons.map((_, i) => i);

    if (isChosen || (this.expectsKorean && !this.sourceLang)) {
      const model = await this.koreanReader();
      if (model) {
        const korean = await read(every, model);
        if (isChosen || every.some((i) => isHangul(korean.get(i)!))) {
          const usualOnes = await read(every.filter((i) => isUnread(korean.get(i)!, squares[i])), usual);
          return asAnswer(every.map((i) => settle(korean.get(i)!, usualOnes.get(i), squares[i])));
        }
        const lines = await this.readLines(sourceCanvas, polygons, usual);
        // Pictures without text, or with sound effects only, say nothing about the comic.
        this.expectsKorean = !lines.some(isClear);
        return asAnswer(await this.readEmptyLines(sourceCanvas, polygons, lines, usual));
      }
    }

    const lines = await this.readLines(sourceCanvas, polygons, usual);
    const probe = this.sourceLang ? [] : linesToProbe(lines, squares);
    const model = probe.length > 0 ? await this.koreanReader() : null;
    if (!model) return asAnswer(await this.readEmptyLines(sourceCanvas, polygons, lines, usual));
    const korean = await read(probe, model);
    if (!areKorean([...korean.values()])) return asAnswer(await this.readEmptyLines(sourceCanvas, polygons, lines, usual));
    console.log('[PaddleOcrEngine] This page is Korean.');
    this.expectsKorean = true;
    for (const [i, line] of await read(every.filter((n) => !korean.has(n)), model)) korean.set(i, line);
    return asAnswer(every.map((i) => settle(korean.get(i)!, lines[i], squares[i])));
  }

  /**
   * Reads the lines again that came back empty, cut out a little wider or narrower.
   *
   * About one line in a hundred, mostly short ones, gives nothing although it is plain to see: the reader is sensitive to
   * where exactly the cut runs. When most lines are empty the page is in a script this reader does not know.
   *
   * @returns The lines, with what the second reading found.
   */
  private async readEmptyLines(sourceCanvas: any, polygons: { x: number; y: number }[][], read: ReadLine[], reader: LineReader): Promise<ReadLine[]> {
    if (read.filter((line) => !line.text.trim()).length >= read.length / 2) return read;
    const lines = read.slice();
    for (const by of EMPTY_LINE_MARGINS) {
      const empty = lines.flatMap((line, i) => (line.text.trim() || squaresOf(polygons[i]) < MIN_SQUARES_READ_AGAIN ? [] : [i])).slice(0, MAX_LINES_READ_AGAIN);
      if (empty.length === 0) break;
      const again = await this.readLines(sourceCanvas, empty.map((i) => widened(polygons[i], by)), reader);
      again.forEach((line, k) => { if (line.text.trim() && line.confidence >= MIN_CONFIDENCE_READ_AGAIN) lines[empty[k]] = line; });
      console.log(`[PaddleOcrEngine] ${empty.length} line(s) came back empty; cut out again: ${again.map((line, k) => `"${line.text}" ${line.confidence.toFixed(2)} at ${Math.round(polygons[empty[k]][0].x)},${Math.round(polygons[empty[k]][0].y)}`).join(', ')}.`);
    }
    return lines;
  }

  /** Reads lines with one model. */
  private async readLines(sourceCanvas: any, polygons: { x: number; y: number }[][], reader: LineReader): Promise<ReadLine[]> {
    const srcW = sourceCanvas.width;
    const srcH = sourceCanvas.height;
    const sourceCtx = sourceCanvas.getContext('2d', { willReadFrequently: true });
    const sourcePixels = sourceCtx ? sourceCtx.getImageData(0, 0, srcW, srcH).data : new Uint8ClampedArray(0);

    const { recognitor, dictionary, isKorean } = reader;
    const ctx = recognitor.buildContext();

    // Track and dispose intermediate recognition output tensors
    const originalRunInference = ctx.runInference?.bind(recognitor);
    let activeOutputTensor: any = null;
    if (originalRunInference) {
      ctx.runInference = async (inputTensor: any) => {
        if (activeOutputTensor?.dispose) {
          try { activeOutputTensor.dispose(); } catch {}
          activeOutputTensor = null;
        }
        const out = await originalRunInference(inputTensor);
        activeOutputTensor = out;
        return out;
      };
    }

    try {
      if (this.isWebGpuActive) {
        const results: { text: string; confidence: number }[] = [];

        for (let idx = 0; idx < polygons.length; idx++) {
          try {
            const finalCropCanvas = cropAndWarp(this.service.platform, sourceCanvas, sourcePixels, srcW, srcH, polygons[idx]);
            const { text, confidence } = await this.recognizeCropBands(finalCropCanvas, recognitor, ctx, dictionary, isKorean);
            results.push({ text, confidence });
          } catch (err: any) {
            console.error(`[PaddleOcrEngine] WebGPU recognition failed on crop ${idx}:`, err?.message || err, err);
            throw err;
          }
        }

        return results;
      }

      const promises = polygons.map(async (poly, idx) => {
        try {
          const finalCropCanvas = cropAndWarp(this.service.platform, sourceCanvas, sourcePixels, srcW, srcH, poly);
          return await this.recognizeCropBands(finalCropCanvas, recognitor, ctx, dictionary, isKorean);
        } catch (err: any) {
          console.error(`[PaddleOcrEngine] WASM recognition failed on crop ${idx}:`, err?.message || err, err);
          throw err;
        }
      });

      return await Promise.all(promises);
    } finally {
      if (activeOutputTensor?.dispose) {
        try { activeOutputTensor.dispose(); } catch {}
        activeOutputTensor = null;
      }
    }
  }

  /**
   * Recognizes text for arbitrary polygon crops using the CRNN model.
   * Prepares the source Canvas from ArrayBuffer and delegates to recognizeCropsFromCanvas.
   *
   * @param imageBuffer - Raw image ArrayBuffer.
   * @param polygons - Array of 4-point quadrilaterals.
   * @returns Object containing recognized texts array and confidence scores array.
   */
  async recognizeCrops(imageBuffer: ArrayBuffer, polygons: { x: number; y: number }[][]): Promise<{ texts: string[]; scores: number[] }> {
    if (!this.isInitialized || !this.service) {
      await this.init();
    }

    const rawCanvas = await this.service.platform.canvas.prepareCanvas(imageBuffer);
    const srcW = rawCanvas.width;
    const srcH = rawCanvas.height;

    // Copy to a new canvas to bypass the sticky GPU context returned by prepareCanvas
    const sourceCanvas = this.service.platform.createCanvas(srcW, srcH);
    const sourceCtx = sourceCanvas.getContext('2d', { willReadFrequently: true });
    if (sourceCtx) {
      sourceCtx.drawImage(rawCanvas, 0, 0);
    }

    return await this.recognizeCropsFromCanvas(sourceCanvas, polygons);
  }

  /**
   * Frees memory and resources allocated by the underlying PaddleOcrService.
   * 
   * @returns A promise that resolves when the engine is destroyed.
   */
  async destroy(): Promise<void> {
    if (this.service) {
      await this.service.destroy();
      this.service = null;
    }
    const korean = this.korean;
    this.korean = null;
    await (await korean)?.recognitor.session?.release?.();
    this.isInitialized = false;
    this.isWebGpuActive = false;
    console.log('[PaddleOcrEngine] Destroyed and memory freed.');
  }

  /**
   * Checks whether the active execution provider matches current settings.
   *
   * @returns True if session provider matches requested settings, false if hardware settings changed.
   */
  async isProviderCurrent(): Promise<boolean> {
    if (!this.isInitialized) return true;
    const isNode = typeof window === 'undefined';
    let wantWebGpu = await checkWebGPUAvailability();
    if (!isNode && typeof chrome !== 'undefined' && chrome.runtime && chrome.runtime.sendMessage) {
      try {
        const popupState = await new Promise<any>((resolve) => {
          chrome.runtime.sendMessage({ type: 'GET_POPUP_STATE' }, (response) => {
            resolve(response || {});
          });
        });
        const masterOn = popupState?.webgpuMaster === true;
        const ocrOn = popupState?.webgpuOverrides?.ocr !== false;
        if (!masterOn || !ocrOn) {
          wantWebGpu = false;
        }
      } catch {
        return true;
      }
    }
    return this.isWebGpuActive === wantWebGpu;
  }
}

/**
 * Finds row bands of ink inside an already deskewed crop.
 *
 * `cropAndWarp` rotates a vertical text column 90 degrees counter-clockwise, so two adjacent columns
 * of one speech bubble arrive here stacked as two rows. Recognizing that crop as a single line reads
 * across both columns and returns interleaved garbage, so the crop is split on ink-free rows first.
 *
 * @param cropCanvas - Deskewed, rotation-normalized crop canvas.
 * @returns Contiguous row bands containing ink, in top-to-bottom order.
 */
function findCropRowBands(cropCanvas: any): { y: number; height: number }[] {
  const width = cropCanvas.width;
  const height = cropCanvas.height;
  const context = cropCanvas.getContext('2d', { willReadFrequently: true });
  if (!context || width < 4 || height < CROP_BAND_MIN_HEIGHT_PX * 2) return [{ y: 0, height }];
  const pixels = context.getImageData(0, 0, width, height).data;

  const rowHasInk: boolean[] = new Array(height).fill(false);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const offset = (y * width + x) * 4;
      const luminance = 0.299 * pixels[offset] + 0.587 * pixels[offset + 1] + 0.114 * pixels[offset + 2];
      if (luminance < CROP_BAND_INK_MAX_LUMINANCE) {
        rowHasInk[y] = true;
        break;
      }
    }
  }

  return groupInkRows(rowHasInk);
}

/**
 * Groups per-row ink flags into contiguous bands.
 *
 * Split from the pixel scan so the banding rule can be unit tested without a canvas: a gap shorter
 * than {@link CROP_BAND_GAP_MIN_PX} rows is treated as a gap between glyphs, not between columns.
 *
 * @param rowHasInk - Per-row flag, true when that row contains ink.
 * @returns Contiguous ink bands in order, with bands thinner than the minimum dropped.
 */
export function groupInkRows(rowHasInk: readonly boolean[]): { y: number; height: number }[] {
  const bands: { y: number; height: number }[] = [];
  let start = -1;
  let gap = 0;
  for (let y = 0; y < rowHasInk.length; y++) {
    if (rowHasInk[y]) {
      if (start === -1) start = y;
      gap = 0;
    } else if (start !== -1) {
      gap++;
      if (gap >= CROP_BAND_GAP_MIN_PX) {
        bands.push({ y: start, height: y - gap - start + 1 });
        start = -1;
        gap = 0;
      }
    }
  }
  if (start !== -1) bands.push({ y: start, height: rowHasInk.length - start });

  return bands.filter((band) => band.height >= CROP_BAND_MIN_HEIGHT_PX);
}

/**
 * Copies one row band of a crop into its own canvas.
 *
 * @param platform - Active OCR platform providing the canvas allocator.
 * @param cropCanvas - Full deskewed crop.
 * @param band - Row band to extract.
 * @returns A canvas containing only that band.
 */
function extractCropBand(platform: any, cropCanvas: any, band: { y: number; height: number }): any {
  const bandCanvas = platform.createCanvas(cropCanvas.width, band.height);
  const bandContext = bandCanvas.getContext('2d');
  bandContext.drawImage(cropCanvas, 0, band.y, cropCanvas.width, band.height, 0, 0, cropCanvas.width, band.height);
  return bandCanvas;
}

/**
 * Custom canvas crop helper that deskews rotated quadrilateral text regions
 * via 4-corner perspective homography with bilinear interpolation and border-replicate clamping.
 * Automatically rotates vertical text lines by 90 degrees counter-clockwise
 * to lay them flat horizontally before character recognition.
 * 
 * @param platform - The platform abstraction layer.
 * @param sourceCanvas - The source canvas containing the full image.
 * @param srcPixels - Source image RGBA pixels.
 * @param srcW - Source image width.
 * @param srcH - Source image height.
 * @param polygon - The coordinates of the quadrilateral bounding the text region.
 * @returns The cropped and straightened canvas containing the text line.
 */
function cropAndWarp(
  platform: any,
  sourceCanvas: any,
  srcPixels: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  polygon: { x: number; y: number }[]
): any {
  const p0 = polygon[0];
  const p1 = polygon[1];
  const p2 = polygon[2];
  const p3 = polygon[3];

  const dist = (a: { x: number; y: number }, b: { x: number; y: number }) =>
    Math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2);

  const width = Math.max(dist(p0, p1), dist(p2, p3));
  const height = Math.max(dist(p0, p3), dist(p1, p2));

  const cropW = Math.max(1, Math.round(width));
  const cropH = Math.max(1, Math.round(height));

  let warpSuccess = false;
  let destCanvas = platform.createCanvas(cropW, cropH);

  try {
    const destCtx = destCanvas.getContext('2d', { willReadFrequently: true });
    if (destCtx) {
      // Perspective Warp calculation
      const x0 = p0.x, y0 = p0.y;
      const x1 = p1.x, y1 = p1.y;
      const x2 = p2.x, y2 = p2.y;
      const x3 = p3.x, y3 = p3.y;

      const dx1 = x1 - x2;
      const dx2 = x3 - x2;
      const dy1 = y1 - y2;
      const dy2 = y3 - y2;

      const sx = x0 - x1 + x2 - x3;
      const sy = y0 - y1 + y2 - y3;

      const det = dx1 * dy2 - dx2 * dy1;

      // Guard degenerate quads
      if (Math.abs(det) >= HOMOGRAPHY_DET_EPSILON) {
        const g = (sx * dy2 - sy * dx2) / det;
        const h_coeff = (dx1 * sy - dy1 * sx) / det;

        const G = g / cropW;
        const H = h_coeff / cropH;

        const A = (g * x1 + x1 - x0) / cropW;
        const B = (h_coeff * x3 + x3 - x0) / cropH;
        const D = (g * y1 + y1 - y0) / cropW;
        const E = (h_coeff * y3 + y3 - y0) / cropH;
        const C = x0;
        const F = y0;

        const destImgData = destCtx.createImageData(cropW, cropH);
        const destPixels = destImgData.data;

        for (let v = 0; v < cropH; v++) {
          for (let u = 0; u < cropW; u++) {
            const u_c = u + 0.5;
            const v_c = v + 0.5;
            const denom = G * u_c + H * v_c + 1;
            // Guard singular mappings
            if (Math.abs(denom) < HOMOGRAPHY_DET_EPSILON) {
              continue;
            }
            const x_c = (A * u_c + B * v_c + C) / denom;
            const y_c = (D * u_c + E * v_c + F) / denom;

            // Align continuous coordinate back to pixel index space
            const x_idx = x_c - 0.5;
            const y_idx = y_c - 0.5;

            // Bicubic interpolation with BORDER_REPLICATE
            const clampedX = Math.max(0, Math.min(srcW - 1, x_idx));
            const clampedY = Math.max(0, Math.min(srcH - 1, y_idx));

            const x0_f = Math.floor(clampedX);
            const y0_f = Math.floor(clampedY);

            const px = [x0_f - 1, x0_f, x0_f + 1, x0_f + 2];
            const py = [y0_f - 1, y0_f, y0_f + 1, y0_f + 2];

            const wx = [
              cubicWeight(clampedX - px[0]),
              cubicWeight(clampedX - px[1]),
              cubicWeight(clampedX - px[2]),
              cubicWeight(clampedX - px[3])
            ];
            const wy = [
              cubicWeight(clampedY - py[0]),
              cubicWeight(clampedY - py[1]),
              cubicWeight(clampedY - py[2]),
              cubicWeight(clampedY - py[3])
            ];

            const cx = [
              Math.max(0, Math.min(srcW - 1, px[0])),
              Math.max(0, Math.min(srcW - 1, px[1])),
              Math.max(0, Math.min(srcW - 1, px[2])),
              Math.max(0, Math.min(srcW - 1, px[3]))
            ];
            const cy = [
              Math.max(0, Math.min(srcH - 1, py[0])),
              Math.max(0, Math.min(srcH - 1, py[1])),
              Math.max(0, Math.min(srcH - 1, py[2])),
              Math.max(0, Math.min(srcH - 1, py[3]))
            ];

            let r = 0, g = 0, b = 0, a = 0;
            let sumWeight = 0;

            for (let j = 0; j < 4; j++) {
              const wy_j = wy[j];
              const cy_j = cy[j];
              for (let i = 0; i < 4; i++) {
                const w = wx[i] * wy_j;
                const idx = (cy_j * srcW + cx[i]) * 4;
                r += srcPixels[idx] * w;
                g += srcPixels[idx + 1] * w;
                b += srcPixels[idx + 2] * w;
                a += srcPixels[idx + 3] * w;
                sumWeight += w;
              }
            }

            const destIdx = (v * cropW + u) * 4;
            if (Math.abs(sumWeight) > 1e-5) {
              destPixels[destIdx]     = Math.max(0, Math.min(255, Math.round(r / sumWeight)));
              destPixels[destIdx + 1] = Math.max(0, Math.min(255, Math.round(g / sumWeight)));
              destPixels[destIdx + 2] = Math.max(0, Math.min(255, Math.round(b / sumWeight)));
              destPixels[destIdx + 3] = Math.max(0, Math.min(255, Math.round(a / sumWeight)));
            } else {
              const baseIdx = (y0_f * srcW + x0_f) * 4;
              destPixels[destIdx]     = srcPixels[baseIdx];
              destPixels[destIdx + 1] = srcPixels[baseIdx + 1];
              destPixels[destIdx + 2] = srcPixels[baseIdx + 2];
              destPixels[destIdx + 3] = srcPixels[baseIdx + 3];
            }
          }
        }

        destCtx.putImageData(destImgData, 0, 0);
        warpSuccess = true;
      }
    }
  } catch (err) {
    console.error('[PaddleOcrEngine] Perspective warp failed, falling back to affine:', err);
  }

  // Fallback to affine rotation if perspective warp failed or was degenerate
  if (!warpSuccess) {
    destCanvas = platform.createCanvas(cropW, cropH);
    const destCtx = destCanvas.getContext('2d', { willReadFrequently: true });
    if (destCtx) {
      const theta = Math.atan2(p1.y - p0.y, p1.x - p0.x);
      destCtx.save();
      destCtx.translate(0, 0);
      destCtx.rotate(-theta);
      destCtx.drawImage(sourceCanvas, -p0.x, -p0.y);
      destCtx.restore();
    }
  }

  if (cropH / cropW >= VERTICAL_CROP_ASPECT) {
    const rotCanvas = platform.createCanvas(cropH, cropW);
    const rotCtx = rotCanvas.getContext('2d', { willReadFrequently: true });
    if (rotCtx) {
      rotCtx.save();
      rotCtx.translate(0, cropW);
      rotCtx.rotate(-Math.PI / 2);
      rotCtx.drawImage(destCanvas, 0, 0);
      rotCtx.restore();
      return rotCanvas;
    }
  }

  return destCanvas;
}

/**
 * Catmull-Rom cubic spline interpolation weight function.
 * Matches the OpenCV INTER_CUBIC convolution kernel (a = -0.5).
 * 
 * @param t - The distance from the interpolation center.
 * @returns The weight coefficient.
 */
function cubicWeight(t: number): number {
  const absT = Math.abs(t);
  if (absT <= 1) {
    return 1.5 * absT * absT * absT - 2.5 * absT * absT + 1;
  } else if (absT < 2) {
    return -0.5 * absT * absT * absT + 2.5 * absT * absT - 4 * absT + 2;
  }
  return 0;
}
