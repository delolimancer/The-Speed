import { db } from '../../db';
import { DEFAULT_OCR_TIER_ID } from '../../shared/ocrTiers';
import type { TypesetMode } from '../../shared/constants';
import { DEFAULT_SFX_POLICY, isPreservedArtwork, resolveSfxPolicyStrategy } from '../../shared/sfx/sfxPolicy';
import { isPipelineAuditEnabled, logPipelineAudit } from './pipelineAudit';
import type { PopupState, ModelInitializationStage } from '../../shared/types';
import { OcrManager, type InitializationLifecycleCallback, type OcrTier } from './OcrManager';
import { TranslationManager, translationManager as defaultTranslationManager } from './TranslationManager';
import { InpaintManager } from './InpaintManager';
import type { InpaintTier } from './InpaintManager';
import type { Point2D } from '../engines/inpaint/BaseInpaintEngine';
import { inpaintRegistry } from '../engines/inpaint/inpaintRegistry';
import { InpaintCacheManager } from './InpaintCacheManager';
import { renderTextBlocksBatch, measureBubbleLayoutFontSize, getRenderedBlockGeometry, LANGUAGE_ORIENTATION_PRESETS, type TextBlockItem, type RenderedBlockInfo } from '../utils/canvasTypesetting';
import { applyCanvasTextState, snapshotCanvasTextState, type CanvasTextStateSnapshot } from '../utils/canvasTextState';
import { encodeCanvasFast, isOpaqueImage } from '../utils/pngEncoder';
import { sharedPixelsOfCanvas, sharePagePixels } from '../utils/pagePixels';
import { takePage } from '../../shared/pageHandoff';
import type { StripPlace } from '../../shared/types';
import { blobToDataUrl } from '../../shared/utils/blobDataUrl';
import { settingsSignature } from '../../background/resultCache';
import { encodeBmp24 } from '../engines/ocr/OneOcrEngine';
import type { OcrBox } from '../engines/ocr/BaseOcrEngine';
import { changedPixels, edgeRow, goesOn, isPlain, NO_SEAM, reaches, reachesOut, SeamStore, type Seam, type Side } from './pageSeams';
import { isTallPicture, pictureSize, takeApart } from './tallPages';
import { useFastTextMetrics } from '../utils/fastTextMetrics';
import { applyPatches, nativeEngine } from '../engines/native/nativeEngine';
import { nextTranslationRequest, preconnectTranslation } from '../engines/translation/preconnect';
import { detectBlockTextColorsFromContext, type DetectedTextColor } from '../utils/textColorDetection';
import { resolveRenderFontFamily } from '../../shared/renderFontPresets';
import { isBubbleGpuAvailable, isColorGpuAvailable } from '../../shared/utils/hardwareUtils';
import { BubbleManager, bubbleManager as defaultBubbleManager } from './BubbleManager';
import { createPageBubbleOwnership } from './PageBubbleOwnership';
import { DEFAULT_BUBBLE_MODE } from '../../shared/bubbleTiers';
import { analyzePageText } from './PageTextAnalysis';
import { resolveBubbleLayoutsDetailed, type BubbleGeometry } from './BubbleLayoutService';
import { loadHyphenationLanguage } from '../utils/hyphenation';
import type { ColorTierId } from '../../shared/colorTiers';
import { shortenScreams } from '../../shared/utils/textCleaning';
import { ColorManager } from './ColorManager';
import { ColorCacheManager } from './ColorCacheManager';
import { colorRegistry } from '../engines/color/colorRegistry';
import type { ColorEngineOptions } from '../engines/color/BaseColorEngine';

/**
 * Writes a completed status only if the background has not already failed the job.
 *
 * The pipeline keeps running after the background abandons a wait it heard nothing about for 60s,
 * and it used to finish by writing `completed` over the `error` the background had stored — which is
 * why a failed translation showed no error in the UI. The background owns the terminal error state.
 *
 * @param jobId - Job whose completion is being recorded.
 * @param changes - Completion fields to write when the job is not already failed.
 * @returns Nothing.
 */
async function completeJobUnlessFailed(
  jobId: number,
  changes: Record<string, unknown>
): Promise<void> {
  const job = await db.translationJobs.get(jobId);
  if (job?.status === 'error') {
    console.warn(`[PipelineOrchestrator] Job ${jobId} was failed by the background; not marking it complete.`);
    return;
  }
  await db.translationJobs.update(jobId, { status: 'completed', ...changes });
}


export interface PipelineServices {
  ocrManager: OcrManager;
  inpaintManager: InpaintManager;
  translationManager: TranslationManager;
  bubbleManager: BubbleManager;
  colorManager: ColorManager;
}

/** A page announced as handed over is there within a few ms; after this the database is asked. */
const HANDOVER_WAIT_MS = 200;

/** The picture beside a page is needed only when something lies across the cut; after this both stay as drawn there. */
const NEIGHBOUR_WAIT_MS = 4000;

/** Pieces of a tall picture whose translation is waited for at the same time. */
const MAX_PIECES_AT_ONCE = 4;

/** A run over a part of the pictures instead of a page: nothing is stored or delivered. */
interface PartRun {
  picture: Blob;
  /** The joined ends of two pictures (pageSeams.ts): the row where the second one begins. Only speeches across it are taken. */
  cut?: number;
  /** Keep every line, as for a page on which the layout model finds nothing: a balloon it misses costs a speech. */
  everyLine?: boolean;
  /** Speeches of this part that are translated elsewhere. */
  handled?: OcrBox[];
  /** Told once the models are done with this part; only the translation and the drawing may be left. */
  modelsFree?: () => void;
  /** Told the speeches found and whether the native engine does the rest; the run ends here when the answer is false. */
  found: (boxes: OcrBox[], isNative: boolean) => boolean;
  drawn: (before: OffscreenCanvas, after: OffscreenCanvas) => void;
}

/** A tall picture is read in pieces: reading it whole first would be for nothing. */
function isTallFile(file: ArrayBuffer): boolean {
  const size = pictureSize(file);
  return size !== null && isTallPicture(size.width, size.height);
}

/** Asks the background for the picture above or below a page. */
async function pictureBeside(jobId: number, side: Side): Promise<Blob | null> {
  const picture = takePage(`${jobId}:${side}`, NEIGHBOUR_WAIT_MS);
  const refused = Promise.resolve(chrome.runtime.sendMessage({
    type: 'GET_NEIGHBOUR_PAGE', target: 'background', source: 'offscreen', request: true, payload: { jobId, side },
  })).then((reply) => (reply?.status === 'success' ? picture : null), () => null);
  return Promise.race([picture, refused]);
}

/** The image record of a job whose page is still being stored. */
async function imageIdOfJob(jobId: number): Promise<number> {
  for (let tries = 0; tries < 100; tries++) {
    const [id] = await db.images.where('jobId').equals(jobId).primaryKeys();
    if (id !== undefined) return id as number;
    await new Promise((resolve) => setTimeout(resolve, 50));
  }
  throw new Error(`The page of job ${jobId} was never stored`);
}

export class PipelineOrchestrator {
  private services: PipelineServices;
  private saving: Promise<void> = Promise.resolve();
  private readonly seams = new SeamStore();

  /** Resolves when the pages delivered so far are in the history: a page is shown first and stored afterwards. */
  stored(): Promise<void> {
    return this.saving;
  }

  constructor(services?: Partial<PipelineServices>) {
    this.services = {
      ocrManager: services?.ocrManager ?? new OcrManager(),
      inpaintManager: services?.inpaintManager ?? new InpaintManager(),
      translationManager: services?.translationManager ?? defaultTranslationManager,
      bubbleManager: services?.bubbleManager ?? defaultBubbleManager,
      colorManager: services?.colorManager ?? new ColorManager(),
    };
  }

  public get inpaintManager(): InpaintManager {
    return this.services.inpaintManager;
  }

  public get ocrManager(): OcrManager {
    return this.services.ocrManager;
  }

  public get colorManager(): ColorManager {
    return this.services.colorManager;
  }

  public get bubbleManager(): BubbleManager {
    return this.services.bubbleManager;
  }

  public getInpaintManager(): InpaintManager {
    return this.services.inpaintManager;
  }

  /** Returns the OCR lifecycle manager used by the pipeline. */
  public getOcrManager(): OcrManager {
    return this.services.ocrManager;
  }

  public getTranslationManager(): TranslationManager {
    return this.services.translationManager;
  }

  /** Returns the bubble lifecycle manager used by the pipeline. */
  public getBubbleManager(): BubbleManager {
    return this.services.bubbleManager;
  }

  /** Returns the color lifecycle manager used by the pipeline. */
  public getColorManager(): ColorManager {
    return this.services.colorManager;
  }

  /**
   * Uses Simple Fill when a selected advanced inpaint model is not fully cached.
   *
   * @param requestedTier - The persisted inpaint tier requested by the user.
   * @returns A built-in or fully installed inpaint tier that will not trigger an implicit download.
   */
  private async resolveInstalledInpaintTier(requestedTier: string): Promise<InpaintTier> {
    const canonicalTier = requestedTier === 'aot' ? 'aotgan' : requestedTier;
    const registryEntry = inpaintRegistry[canonicalTier];
    if (!registryEntry) return canonicalTier as InpaintTier;

    const assets = [registryEntry.onnxUrl, registryEntry.dataUrl].filter((url): url is string => Boolean(url));
    const cached = await Promise.all(assets.map((url) => InpaintCacheManager.isModelCached(url)));
    if (cached.every(Boolean)) return canonicalTier as InpaintTier;

    console.warn(`[PipelineOrchestrator] Selected inpaint model ${canonicalTier} is not installed; using Simple Fill.`);
    return 'simple';
  }

  /**
   * Resolves color tier, falling back to 'none' if model is not downloaded.
   *
   * @param requestedTier - Color tier ID requested in popup settings.
   * @returns Supported and cached color tier or 'none'.
   */
  private async resolveInstalledColorTier(requestedTier?: string): Promise<ColorTierId> {
    if (!requestedTier || requestedTier === 'none') return 'none';
    const entry = colorRegistry[requestedTier];
    if (!entry) return 'none';

    const isCached = await ColorCacheManager.isModelCached(entry.onnxUrl);
    if (isCached) return requestedTier as ColorTierId;

    console.warn(`[PipelineOrchestrator] Selected color model ${requestedTier} is not installed; disabling colorization.`);
    return 'none';
  }

  /**
   * Converts an image Blob into an ArrayBuffer for OCR and inpainting engines.
   *
   * @param blob - Source image data.
   * @returns The image bytes.
   */
  private async blobToArrayBuffer(blob: Blob): Promise<ArrayBuffer> {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result as ArrayBuffer);
      reader.onerror = reject;
      reader.readAsArrayBuffer(blob);
    });
  }

  /**
   * Translates the speeches across the cut between this page and the picture beside it, once for both.
   *
   * @param side - Where the other picture is.
   * @param page - This page.
   * @param run - Runs the pipeline over the joined picture.
   */
  private async workOutSeam(jobId: number, side: Side, page: { canvas: OffscreenCanvas; pixels: ImageData }, run: (part: PartRun) => Promise<unknown>): Promise<Seam> {
    const ownEdge = edgeRow(page.pixels, side);
    if (isPlain(ownEdge)) return NO_SEAM;
    const blob = await pictureBeside(jobId, side);
    if (!blob) throw new Error(`the picture ${side} did not arrive`);
    const beside = await createImageBitmap(blob);
    try {
      const { width } = page.canvas;
      if (beside.width !== width) return NO_SEAM;
      const [upper, lower] = side === 'above' ? [beside, page.canvas] : [page.canvas, beside];
      const strip = new OffscreenCanvas(width, 1).getContext('2d', { willReadFrequently: true })!;
      strip.drawImage(beside, 0, side === 'above' ? 1 - beside.height : 0);
      const otherEdge = edgeRow(strip.getImageData(0, 0, width, 1), 'above');
      if (isPlain(otherEdge) || !(side === 'above' ? goesOn(otherEdge, ownEdge) : goesOn(ownEdge, otherEdge))) return NO_SEAM;
      return await this.translateAcross(width, upper.height, lower.height, (joined, up, down) => {
        joined.drawImage(upper, 0, upper.height - up, width, up, 0, 0, width, up);
        joined.drawImage(lower, 0, 0, width, down, 0, up, width, down);
      }, run);
    } finally {
      beside.close();
    }
  }

  /**
   * Translates the speeches across a cut.
   *
   * @param width - Of both sides.
   * @param above - Rows there are above the cut.
   * @param below - Rows there are below it.
   * @param draw - Puts the last `up` rows above the cut and the first `down` rows below it together.
   * @param run - Runs the pipeline over them.
   */
  private async translateAcross(
    width: number, above: number, below: number,
    draw: (joined: OffscreenCanvasRenderingContext2D, up: number, down: number) => void,
    run: (part: PartRun) => Promise<unknown>,
  ): Promise<Seam> {
    for (const { up, down } of reaches(width, above, below)) {
      const height = up + down;
      const joined = new OffscreenCanvas(width, height).getContext('2d', { willReadFrequently: true })!;
      draw(joined, up, down);
      const picture = new Blob([encodeBmp24(joined.getImageData(0, 0, width, height))], { type: 'image/bmp' });
      let isLonger = false;
      let isBeside = false;
      let result: { canvas: OffscreenCanvas; cut: number } | null = null;
      let tell!: (boxes: OcrBox[]) => void;
      const found = new Promise<OcrBox[]>((resolve) => { tell = resolve; });
      const work = run({
        picture,
        cut: up,
        found: (boxes, isNative) => {
          isBeside = isNative;
          isLonger = boxes.some((box) => reachesOut(box, width, height, { up: up < above, down: down < below }));
          tell(isLonger ? [] : boxes.map((box) => ({ ...box, y: box.y - up })));
          return boxes.length > 0 && !isLonger;
        },
        drawn: (before, after) => {
          const pixels = (canvas: OffscreenCanvas) => canvas.getContext('2d', { willReadFrequently: true })!.getImageData(0, 0, width, height);
          const changed = changedPixels(pixels(before), pixels(after));
          if (!changed) return;
          const canvas = new OffscreenCanvas(width, changed.height);
          canvas.getContext('2d')!.putImageData(new ImageData(changed.data, width, changed.height), 0, 0);
          result = { canvas, cut: up - changed.top };
        },
      }).then(() => result, (error) => {
        console.warn('[PageSeams] A speech across a cut stays as it is drawn:', error);
        return null;
      });
      const boxes = await Promise.race([found, work.then(() => [])]);
      if (isLonger) continue;
      console.log(`[PageSeams] ${boxes.length} speech(es) across a cut (looked at ${up} + ${down} rows).`);
      // The in-browser models take one page at a time; the native engine keeps its own order.
      if (!isBeside) await work;
      return { boxes: Promise.resolve(boxes), picture: work };
    }
    return NO_SEAM; // longer than both sides
  }

  /**
   * Translates a very tall picture piece by piece (tallPages.ts).
   *
   * @param page - The picture.
   * @param seams - Speeches across its upper and lower end, translated with the pictures beside it.
   * @param run - Runs the pipeline over a piece.
   * @returns The picture with its translation, or null when there is no text.
   */
  private async translatePieces(
    page: { canvas: OffscreenCanvas; pixels: ImageData }, seams: { seam: Seam; at: number }[], isOneByOne: boolean, run: (part: PartRun) => Promise<unknown>,
  ): Promise<OffscreenCanvas | null> {
    const { width, height } = page.canvas;
    const { pieces, cuts } = takeApart(page.pixels);
    const all = seams.slice();
    for (const { at } of cuts) {
      const seam = await this.translateAcross(width, at, height - at, (joined, up) => joined.drawImage(page.canvas, 0, up - at), run).catch((error) => {
        console.warn('[TallPages] A cut stays as it is drawn:', error);
        return NO_SEAM;
      });
      all.push({ seam, at });
    }
    const handled = (await Promise.all(all.map(async ({ seam, at }) => (await seam.boxes).map((box) => ({ ...box, y: box.y + at }))))).flat();
    const result = new OffscreenCanvas(width, height);
    const ctx = result.getContext('2d', { willReadFrequently: true })!;
    ctx.drawImage(page.canvas, 0, 0);
    let drew = false;
    const running = new Set<Promise<void>>();
    for (const { top, height: rows } of pieces) {
      const pixels = page.canvas.getContext('2d', { willReadFrequently: true })!.getImageData(0, top, width, rows);
      await new Promise<void>((modelsFree) => {
        const work: Promise<void> = run({
          picture: new Blob([encodeBmp24(pixels)], { type: 'image/bmp' }),
          handled: handled.map((box) => ({ ...box, y: box.y - top })),
          modelsFree: isOneByOne ? undefined : modelsFree,
          found: (boxes) => boxes.length > 0,
          drawn: (_before, after) => { ctx.drawImage(after, 0, top); drew = true; },
        }).then(() => {}, (error) => {
          console.warn(`[TallPages] The piece at ${top} stays as it is drawn:`, error);
        }).finally(() => { running.delete(work); modelsFree(); });
        running.add(work);
      });
      if (running.size >= MAX_PIECES_AT_ONCE) await Promise.race(running);
    }
    await Promise.all(running);
    if (await this.drawSeams(ctx, all)) drew = true;
    console.log(`[TallPages] ${width}x${height} in ${pieces.length} piece(s), ${cuts.length} cut(s) through a drawing.`);
    return drew ? result : null;
  }

  /** Draws the finished speeches across the cuts over a page. @returns Whether there were any. */
  private async drawSeams(ctx: OffscreenCanvasRenderingContext2D, seams: { seam: Seam; at: number }[]): Promise<boolean> {
    let drew = false;
    for (const { seam, at } of seams) {
      const picture = await seam.picture;
      if (!picture) continue;
      ctx.save();
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.globalAlpha = 1;
      ctx.globalCompositeOperation = 'source-over';
      ctx.shadowColor = 'transparent';
      ctx.drawImage(picture.canvas, 0, at - picture.cut);
      ctx.restore();
      drew = true;
    }
    return drew;
  }

  /**
   * Reads the project from IndexedDB, extracts text using OCR, runs the TranslationManager Waterfall, 
   * cleans the image using InpaintManager, and saves the output back to the database.
   * 
   * Returns a base64 DataURL of the "baked" image (with translated text burned in) 
   * for the Content Script to immediately display without layout breakage.
   */
  async runPipeline(
    jobId: number,
    onInitialization?: (
      jobId: number,
      phase: 'started' | 'finished',
      stage?: ModelInitializationStage,
      modelName?: string
    ) => void,
    handedOver = false,
    strip?: StripPlace,
    part?: PartRun,
    /** Told once the models are done with the page; a page that needs them to the end does not tell. */
    onModelsFree: (() => void) | undefined = part?.modelsFree,
  ): Promise<string> {
    const activeInits = new Map<string, { stage?: ModelInitializationStage; modelName?: string }>();
    const makeLifecycle = (defaultStage: ModelInitializationStage, defaultModel?: string): InitializationLifecycleCallback => {
      return (phase, stage = defaultStage, modelName = defaultModel) => {
        const key = `${stage}:${modelName || 'default'}`;
        if (phase === 'started') {
          activeInits.set(key, { stage, modelName });
          onInitialization?.(jobId, 'started', stage, modelName);
        } else {
          activeInits.delete(key);
          onInitialization?.(jobId, 'finished', stage, modelName);
        }
      };
    };
    const finishInitializationLifecycle = (): void => {
      for (const [_, info] of activeInits) {
        onInitialization?.(jobId, 'finished', info.stage, info.modelName);
      }
      activeInits.clear();
    };

    let sourceBitmap: ImageBitmap | null = null;

    try {
      console.log(`[PipelineOrchestrator] Starting pipeline for Job ID: ${jobId}${part ? ' (a part)' : ''}`);
      const page = part ? Promise.resolve(part.picture) : takePage(jobId, handedOver ? HANDOVER_WAIT_MS : 0);
      if (!part) void Promise.resolve(db.translationJobs.update(jobId, { status: 'processing' })).catch((error) => {
        console.warn(`[PipelineOrchestrator] Could not mark job ${jobId} as processing:`, error);
      });

      const totalPipelineStart = performance.now();
      const marks: string[] = [];
      const mark = (name: string) => { marks.push(`${name} ${(performance.now() - totalPipelineStart).toFixed(0)}`); };

      // 1. Fetch user config
      const popupStatePromise = new Promise<PopupState | undefined>((resolve) => {
        chrome.runtime.sendMessage({ type: 'GET_POPUP_STATE' }, (response) => {
          resolve(response as PopupState | undefined);
        });
      });

      // 2. Fetch the image: handed over by the background, or from the database
      const handedPage = await page;
      const imageRecord = handedPage ? undefined : await db.images.where('jobId').equals(jobId).first();
      const rawImageBlob = handedPage ?? imageRecord?.rawImageBlob;
      if (!rawImageBlob) {
        throw new Error(`Could not find image record for project ${jobId}`);
      }
      // A handed-over page is stored by the background meanwhile; its record is needed only for the results.
      const storedImageId = async (): Promise<number> => imageRecord?.id ?? await imageIdOfJob(jobId);

      console.log(`[PipelineOrchestrator] Loaded image blob. Size: ${rawImageBlob.size} bytes`);
      const imageBuffer = await this.blobToArrayBuffer(rawImageBlob);
      const popupState = await popupStatePromise;
      if ((popupState?.activeOcrId || DEFAULT_OCR_TIER_ID) === 'oneocr' && !isTallFile(imageBuffer)) nativeEngine.begin(imageBuffer);
      preconnectTranslation(popupState);
      const requestedInpaintTier = popupState?.activeInpaintId || 'none';
      const inpaintTier = await this.resolveInstalledInpaintTier(requestedInpaintTier);
      const requestedColorTier = (popupState?.activeColorId as ColorTierId) || 'none';
      const colorTier = await this.resolveInstalledColorTier(requestedColorTier);
      const sourceLang = popupState?.sourceLang || 'auto';
      const targetLang = popupState?.targetLang || 'en';
      const hyphenationPromise = loadHyphenationLanguage(targetLang);
      const ocrTier: OcrTier = popupState?.activeOcrId || DEFAULT_OCR_TIER_ID;
      const resolvedFontFamily = resolveRenderFontFamily(popupState?.renderFontPresetId);
      const renderFontBold = popupState?.renderFontBold === true;

      // Decode page dimensions once for the OCR pre-filter battery (geometry rules)
      // and reuse the prepared decoded bitmap across pipeline stages (e.g. bubble carrier extraction).
      let pageWidth: number | undefined;
      let pageHeight: number | undefined;
      try {
        sourceBitmap = await createImageBitmap(rawImageBlob);
        pageWidth = sourceBitmap.width;
        pageHeight = sourceBitmap.height;
      } catch {
        // Geometry battery simply stays inactive when dimensions are unavailable.
      }

      // 2.5 Shared original-pixel raster. One full-page canvas feeds per-bubble text color
      // detection AND balloon ownership, which now resolves before merging (both must sample the
      // ORIGINAL pre-inpaint ink). It is built before OCR because ownership is decided inside the
      // OCR stage, on the prepared lines.
      let rawCanvas: OffscreenCanvas | null = null;
      let rawCtx: OffscreenCanvasRenderingContext2D | null = null;
      const rawWidth = sourceBitmap?.width ?? (pageWidth || 0);
      const rawHeight = sourceBitmap?.height ?? (pageHeight || 0);
      if (rawWidth > 0 && rawHeight > 0) {
        try {
          rawCanvas = new OffscreenCanvas(rawWidth, rawHeight);
          rawCtx = rawCanvas.getContext('2d', { willReadFrequently: true });
          if (rawCtx) {
            if (sourceBitmap) {
              rawCtx.drawImage(sourceBitmap, 0, 0);
            } else {
              const tempBitmap = await createImageBitmap(rawImageBlob);
              rawCtx.drawImage(tempBitmap, 0, 0);
              tempBitmap.close();
            }
          }
        } catch (err) {
          // Environments without OffscreenCanvas (or failed raster) degrade both
          // consumers to their null-color / raw-box fallbacks instead of failing the page.
          rawCanvas = null;
          rawCtx = null;
          console.warn('[PipelineOrchestrator] Original-pixel raster unavailable; using fallback colors and boxes:', err);
        }
      }

      const pagePixels = rawCanvas && rawCtx ? sharePagePixels(imageBuffer, rawCanvas, rawCtx) : undefined;

      // 2.6 Balloon ownership is resolved inside the OCR stage, per raw line, before any merging.
      // The disabled tier supplies no partitioner, so it keeps the legacy single-bucket merge.
      const bubbleMode = popupState?.bubbleMode ?? DEFAULT_BUBBLE_MODE;
      if (bubbleMode === 'off') {
        void this.services.bubbleManager.destroy();
      }
      // Legacy CJK/RTL rendering does not honor fixed bubble rectangles.
      const supportsBubbleLayout = (LANGUAGE_ORIENTATION_PRESETS[targetLang.toLowerCase().trim()] ?? 'h') === 'h';
      const ownership = bubbleMode !== 'off' && supportsBubbleLayout && rawCanvas && rawCtx
        ? createPageBubbleOwnership({
            acquireEngine: async () => {
              try {
                return await this.services.bubbleManager.acquireEngine(bubbleMode, popupState, makeLifecycle('bubble', bubbleMode));
              } catch (error) {
                if (bubbleMode !== 'neural') throw error;
                console.warn('[PipelineOrchestrator] YOLO unavailable; using off bubble mode for this run.', error);
                return { engine: null, release: () => {} };
              }
            },
            canvas: rawCanvas,
            // Supplied lazily: pages with at most one raw line never run the
            // bubble tier, and an eager copy retains a full-page ImageData for nothing.
            image: pagePixels!,
            pageWidth: rawWidth,
            pageHeight: rawHeight,
            bubbleMode,
            popupState,
            resolveOptions: (state) => ({ preferGpu: state ? isBubbleGpuAvailable(state) : false }),
            onUnavailable: async () => {
              await this.services.bubbleManager.resetNeural();
              try {
                chrome.runtime.sendMessage({
                  type: 'MODEL_DOWNLOAD_ERROR',
                  payload: { modelId: 'bubble-yolo', error: 'YOLO initialization failed; bubble detection disabled for this session.' },
                }).catch(() => {});
              } catch (error) {
                console.warn('[PipelineOrchestrator] Could not notify UI about YOLO initialization failure:', error);
              }
            },
          })
        : undefined;
      console.log(`[PipelineOrchestrator] Bubble check: mode=${bubbleMode}, supports=${supportsBubbleLayout}, ownership=${Boolean(ownership)}`);

      mark('decoded');
      // 2.7 Speeches across a cut between this picture of a strip and the next one belong to both. Colouring changes
      // every pixel, so there would be no telling what was drawn.
      const seams: { seam: Seam; at: number }[] = [];
      if (strip && !part && pagePixels && rawCanvas && colorTier === 'none') {
        const signature = settingsSignature(popupState, '');
        const own = { canvas: rawCanvas, pixels: pagePixels() };
        for (const side of ['above', 'below'] as const) {
          const other = strip[side];
          if (!other) continue;
          const key = [signature, ...(side === 'above' ? [other, strip.url] : [strip.url, other])].join('\n');
          seams.push({
            seam: await this.seams.get(key, () => this.workOutSeam(jobId, side, own, (half) => this.runPipeline(jobId, onInitialization, false, undefined, half))),
            at: side === 'above' ? 0 : rawHeight,
          });
        }
        mark('cuts');
      }
      if (!part && pagePixels && rawCanvas && colorTier === 'none' && isTallPicture(rawWidth, rawHeight)) {
        const isOneByOne = popupState?.activeEngineId === 'webllm'; // that translator runs on the graphics card as well
        const drawn = await this.translatePieces({ canvas: rawCanvas, pixels: pagePixels() }, seams, isOneByOne,
          (piece) => this.runPipeline(jobId, onInitialization, false, undefined, { ...piece, everyLine: true }));
        mark('pieces');
        const baked = drawn ? await encodeCanvasFast(drawn, rawImageBlob.type === 'image/jpeg' || isOpaqueImage(pagePixels())) : rawImageBlob;
        const answer = await blobToDataUrl(baked);
        const durationMs = Math.round(performance.now() - totalPipelineStart);
        mark('delivered');
        console.log(`[PipelineOrchestrator] Stage marks (ms): ${marks.join(', ')}`);
        this.saving = this.saving.then(async () => {
          await db.images.update(await storedImageId(), { bakedImageBlob: baked });
          await completeJobUnlessFailed(jobId, {
            completedAt: Date.now(), durationMs, ocrEngineId: ocrTier, inpaintTier, colorTier, bubbleMode: popupState?.bubbleMode ?? DEFAULT_BUBBLE_MODE,
            translationEngineId: popupState?.activeEngineId || 'gg-translate', renderFontPresetId: popupState?.renderFontPresetId || 'standard',
            renderFontBold, sourceLang, targetLang,
          });
          await chrome.runtime.sendMessage({ type: 'JOB_COMPLETED', payload: { jobId } });
        }).catch((error) => {
          console.warn(`[PipelineOrchestrator] Job ${jobId} was delivered but could not be stored:`, error);
        });
        return answer;
      }
      const handled = part?.handled ?? (await Promise.all(seams.map(async ({ seam, at }) => (await seam.boxes).map((box) => ({ ...box, y: box.y + at }))))).flat();
      // 3. OCR Detection. OcrManager owns lazy model initialization and cache lifecycle.
      const ocrStart = import.meta.env.DEV ? performance.now() : 0;
      console.log(`[PipelineOrchestrator] Running OCR with ${ocrTier}...`);
      // OCR (ownership-gated) then region geometry projection.
      const analysis = await analyzePageText({
        ocrManager: this.services.ocrManager,
        imageBuffer,
        ocrTier,
        ocrContext: {
          sourceLang: sourceLang !== 'auto' ? sourceLang : undefined,
          pageWidth,
          pageHeight,
          sfxPolicy: popupState?.sfxPolicy,
          ...(handled.length > 0 ? { handled } : {}),
          ...(part?.cut !== undefined ? { across: part.cut } : {}),
          ...(part?.everyLine ? { everyLine: true } : {}),
        },
        ownership,
        onOcrLifecycle: makeLifecycle('ocr', ocrTier),
      });
      const ocrResult = analysis.ocrResult;
      mark('text');
      if (import.meta.env.DEV) {
        const ocrDuration = (performance.now() - ocrStart).toFixed(2);
        console.log(`[PipelineOrchestrator] OCR stage complete in ${ocrDuration}ms.`);
      }
      
      if (part && !part.found(ocrResult.boxes, inpaintTier === 'lama-koharu' && nativeEngine.pageOf(imageBuffer) !== null)) return '';

      if (!ocrResult.texts || ocrResult.texts.length === 0) {
        console.log(`[PipelineOrchestrator] No text detected in image.`);
        const untouched = rawCanvas && rawCtx && await this.drawSeams(rawCtx, seams)
          ? await encodeCanvasFast(rawCanvas, rawImageBlob.type === 'image/jpeg')
          : rawImageBlob;
        // If no text, we just save the image as is for translated
        const imageId = await storedImageId();
        await db.images.update(imageId, {
          // Nothing was erased, so the delivered page is the source page. Persisting it keeps the
          // recovery path in the background able to hand this job's output to its tab.
          bakedImageBlob: untouched
        });
        // Clear stale blocks from a prior run on this image (same dedup rule as the main path).
        await db.textBlocks.where({ imageId }).delete();
        await completeJobUnlessFailed(jobId, {});

        // Convert to base64 to return
        return new Promise<string>((resolve) => {
          const reader = new FileReader();
          reader.onloadend = () => resolve(reader.result as string);
          reader.readAsDataURL(untouched);
        });
      }

      // Per-bubble text color detection from the ORIGINAL image (before any
      // inpainting erases the glyphs). Best-effort: nulls and failures fall back
      // to the render-time background-adaptive black/white picker.
      // Native variant (speed): sampled after the translation request has left, while the network answers.
      let detectedTextColors: (DetectedTextColor | null)[] = [];
      let sourceOpaque = rawImageBlob.type === 'image/jpeg';
      const detectColors = () => {
        if (!rawCtx || !ocrResult.boxes || ocrResult.boxes.length === 0) return;
        try {
          detectedTextColors = detectBlockTextColorsFromContext(rawCtx, ocrResult.boxes, rawWidth, rawHeight);
        } catch (err) {
          console.warn('[PipelineOrchestrator] Text color detection failed; using background-adaptive colors:', err);
        }
      }

      // 3.1 Region geometry projected from the per-line ownership resolved during OCR.
      const bubbleGeometry: BubbleGeometry | undefined = analysis.bubbleGeometry;
      // OCR-index-aligned flags for fragments absorbed into a dominant chamber (noise guard).
      let bubbleSkipped: boolean[] | undefined;
      if (ownership) {
        console.log(`[PipelineOrchestrator] Balloon ownership: ${ownership.balloonCount} balloon(s), ` +
          `${bubbleGeometry?.proposals.filter(Boolean).length ?? 0}/${ocrResult.boxes.length} region(s) framed`);
      }

      // 4. Colorization & Inpainting & Translation Stage
      const inpaintPolygons = (ocrResult.rawPolygons || ocrResult.polygons || []) as Point2D[][];
      const shouldInpaint = inpaintTier !== 'none' && inpaintPolygons.length > 0;
      const activeTranslationEngineId = popupState?.activeEngineId || 'gg-translate';
      const isLocalTranslation = activeTranslationEngineId === 'webllm';
      const stage2Start = import.meta.env.DEV ? performance.now() : 0;

      let translatedTexts: string[];
      let baseImageForInpaint: ArrayBuffer = imageBuffer;
      let cleanedImageBuffer: ArrayBuffer = imageBuffer;
      let cleanedPromise: Promise<ArrayBuffer>;
      let cleanedReady = false;

      // 'preserve' keeps sound effects as artwork; 'translate-plainly' erases and renders them.
      // Fragments are never language, so they are always left alone; sound effects and display
      // lettering follow the user's policy. Resolved before translation because those blocks are
      // never painted, so translating them spends tokens on text the renderer discards.
      const artworkStrategy = resolveSfxPolicyStrategy(popupState?.sfxPolicy ?? DEFAULT_SFX_POLICY);
      const preservedArtwork = new Set(
        (ocrResult.artwork ?? [])
          .filter((item) => isPreservedArtwork(item.kind, artworkStrategy))
          .map((item) => item.index),
      );

      const executeTranslation = () => {
        // Translate only the blocks that will be painted, then put the result back in OCR order so
        // every downstream index (masks, colours, persistence) keeps its meaning.
        const translatableIndices = ocrResult.texts
          .map((_text, index) => index)
          .filter((index) => !preservedArtwork.has(index));
        const translatableTexts = translatableIndices.map((index) => ocrResult.texts[index]);

        if (translatableTexts.length === 0) {
          return Promise.resolve([...ocrResult.texts]);
        }

        return this.services.translationManager
          .processTranslation(translatableTexts, sourceLang, targetLang, makeLifecycle('translation', activeTranslationEngineId), popupState)
          .then((r) => {
            if (import.meta.env.DEV) {
              console.log(`[PipelineOrchestrator] Translation branch finished in ${(performance.now() - stage2Start).toFixed(2)}ms.`);
            }
            const merged = [...ocrResult.texts];
            translatableIndices.forEach((index, position) => {
              merged[index] = r?.[position] ?? ocrResult.texts[index];
            });
            return merged;
          })
          .catch((err) => {
            console.warn(`[PipelineOrchestrator] Translation branch failed; preserving original source texts so pipeline does not stop:`, err);
            return ocrResult.texts;
          });
      };

      const executeColorization = async (): Promise<ArrayBuffer> => {
        if (colorTier === 'none') {
          void this.services.colorManager.destroy();
          return imageBuffer;
        }

        const colorStart = import.meta.env.DEV ? performance.now() : 0;
        console.log(`[PipelineOrchestrator] Running manga colorization with ${colorTier} before inpainting...`);
        try {
          const colorOptions: ColorEngineOptions = {
            preferGpu: popupState ? isColorGpuAvailable(popupState) : false,
          };
          const colorized = await this.services.colorManager.colorize(
            imageBuffer,
            undefined,
            colorTier,
            makeLifecycle('color', colorTier),
            colorOptions
          );
          if (import.meta.env.DEV) {
            const colorDuration = (performance.now() - colorStart).toFixed(2);
            console.log(`[PipelineOrchestrator] Colorization complete in ${colorDuration}ms.`);
          }
          return colorized;
        } catch (err) {
          console.warn('[PipelineOrchestrator] Colorization failed; continuing with uncolored image:', err);
          return imageBuffer;
        }
      };

      // Native variant: the engine that read the page erases its text and answers with the changed pixels only.
      let cleanedCanvas = null as OffscreenCanvas | null;
      const executeNativeInpainting = async (): Promise<boolean> => {
        const page = nativeEngine.pageOf(imageBuffer);
        if (!page || !rawCanvas || !shouldInpaint || inpaintTier !== 'lama-koharu' || colorTier !== 'none'
          || page.width !== rawWidth || page.height !== rawHeight) return false;
        const result = await nativeEngine.clean(page, inpaintPolygons);
        if (!result) return false;
        const target = new OffscreenCanvas(rawWidth, rawHeight);
        const targetCtx = target.getContext('2d', { willReadFrequently: true })!;
        targetCtx.drawImage(rawCanvas, 0, 0);
        applyPatches(targetCtx, result.patches);
        cleanedCanvas = target;
        console.log(`[NativeEngine] ${result.lines} line(s) erased: ${result.flat} flat bubble(s), ${result.tiles} tile(s), ${result.lama} on LaMa; ${JSON.stringify(result.ms)} [${result.perTile ?? ''}].`);
        return true;
      };

      const executeInpainting = (sourceImage: ArrayBuffer): Promise<ArrayBuffer> => {
        if (!shouldInpaint) {
          if (inpaintTier === 'none') {
            void this.services.inpaintManager.cleanup();
          }
          return Promise.resolve(sourceImage);
        }

        console.log(`[PipelineOrchestrator] Running inpainting on colorized/raw image (tier: ${inpaintTier})...`);
        return this.services.inpaintManager
          .eraseText(sourceImage, inpaintPolygons, inpaintTier as InpaintTier, ocrResult.maskRawCanvas, makeLifecycle('inpaint', inpaintTier))
          .then((r) => {
            if (import.meta.env.DEV) {
              console.log(`[PipelineOrchestrator] Inpaint branch (${inpaintTier}) finished in ${(performance.now() - stage2Start).toFixed(2)}ms.`);
            }
            return r;
          })
          .catch((err) => {
            console.warn(`[PipelineOrchestrator] Inpainting failed (likely WebGPU shape mismatch). Falling back to base image. Error:`, err);
            return sourceImage;
          });
      };

      if (isLocalTranslation) {
        // WebLLM runs heavy WebGPU inference on the offscreen thread. Running concurrent WebGPU
        // passes triggers device contention and VRAM spikes; serialize translation, colorization, and inpainting.
        console.log(`[PipelineOrchestrator] Running WebGPU stages sequentially to prevent device contention (translation: ${activeTranslationEngineId}, inpaint: ${inpaintTier}).`);
        translatedTexts = await executeTranslation();
        baseImageForInpaint = await executeColorization();
        cleanedImageBuffer = await executeInpainting(baseImageForInpaint);
        cleanedPromise = Promise.resolve(cleanedImageBuffer);
      } else {
        // External translation APIs (Google, Custom API) operate over network I/O;
        // run translation concurrently with local colorization and inpainting to maximize throughput.
        console.log(`[PipelineOrchestrator] Running network translation concurrently with local vision pipeline (tier: ${inpaintTier}).`);
        const requestSent = nextTranslationRequest();
        const translationPromise = executeTranslation();
        // Koharu surgery (speed): the cleaned image is awaited only where the renderer draws on
        // it; the page is laid out meanwhile, while the GPU erases text. Neither branch rejects.
        cleanedPromise = (async () => {
          if (await executeNativeInpainting()) {
            mark('erased');
            return imageBuffer;
          }
          baseImageForInpaint = await executeColorization();
          return executeInpainting(baseImageForInpaint);
        })();
        void cleanedPromise.then(() => { cleanedReady = true; onModelsFree?.(); });
        await Promise.race([requestSent, translationPromise, new Promise((resolve) => setTimeout(resolve, 60))]);
        mark('request');
        detectColors();
        sourceOpaque ||= Boolean(rawCanvas && sharedPixelsOfCanvas(rawCanvas) && isOpaqueImage(sharedPixelsOfCanvas(rawCanvas)!));
        await hyphenationPromise;
        mark('colours');
        translatedTexts = await translationPromise;
      }
      if (isLocalTranslation) detectColors();
      mark('translated');

      if (await isPipelineAuditEnabled()) {
        // One line per block, so "which stage dropped this bubble?" is answerable from a log: a
        // preserved block never reaches a model, an empty answer means the engine dropped it, and a
        // translation the renderer refuses shows up in the layout logs that follow.
        const artworkKinds = new Map((ocrResult.artwork ?? []).map((entry) => [entry.index, entry.kind]));
        logPipelineAudit(
          jobId,
          ocrResult.texts.map((text, index) => ({
            index,
            text,
            kind: artworkKinds.get(index),
            preserved: preservedArtwork.has(index),
            score: ocrResult.scores?.[index],
            width: ocrResult.boxes?.[index]?.w,
            height: ocrResult.boxes?.[index]?.h,
            direction: ocrResult.directions?.[index],
            sentText: preservedArtwork.has(index) ? undefined : text,
            translatedText: translatedTexts[index],
          }))
        );
      }

      if (import.meta.env.DEV) {
        console.log(`[PipelineOrchestrator] Translation pairs (source -> translated):`);
        for (let i = 0; i < ocrResult.texts.length; i++) {
          console.log(`  [${i}] "${ocrResult.texts[i]}" -> "${translatedTexts[i] ?? ''}"`);
        }
      }

      // A missing or blank block from the translator must never erase its source pixels without a
      // replacement. Substitute the recognized text, exactly like the waterfall's engine failure path.
      translatedTexts = translatedTexts.map((text, index) =>
        text && text.trim() ? shortenScreams(text) : (ocrResult.texts[index] ?? ''),
      );

      // 7. Bake the translated text into the image for the Live Web return
      console.log(`[PipelineOrchestrator] Baking translated text into Canvas for Live Web...`);

      // Ensure all custom @font-face rules are loaded before canvas text measurements.
      // fonts.ready only waits for faces already triggered to load, so explicitly
      // resolve the preset family — otherwise measurement can silently run with a
      // fallback font and collapse the fit (font metrics drive every line break).
      if (typeof document !== 'undefined' && document.fonts) {
        const families = resolvedFontFamily.split(',').map((f) => f.trim().replace(/^["']|["']$/g, ''));
        for (const family of families) {
          if (family && !['sans-serif', 'serif', 'monospace', 'cursive', 'fantasy'].includes(family.toLowerCase())) {
            await document.fonts.load(`16px "${family}"`).catch(() => {});
          }
        }
        await document.fonts.ready;
      }
      await hyphenationPromise;
      
      // Koharu surgery (speed): items and balloon frames depend on the translation and the page
      // size, not on the cleaned pixels (frames are only measured), so they are computed while the
      // GPU erases text, on a scratch canvas of the page's size.
      const typesetBoxesBeforeLayout = ocrResult.typesetBoxes;
      const contourPointsBeforeLayout = ocrResult.contourPoints;
      const layOutPage = (ctx: OffscreenCanvasRenderingContext2D, pageWidth: number, pageHeight: number) => {
      
        // Draw all translated text blocks with the Cotrans default region renderer. Track the
        // original OCR index of every item so render results can be mapped back for DB persistence.
        const textBlockItems: TextBlockItem[] = [];
        const itemOcrIndices: number[] = [];
        for (let i = 0; i < translatedTexts.length; i++) {
          // Sound effects stay as drawn under the default 'preserve' policy: no inpaint (OcrManager
          // already dropped their masks) and no overlay, because erasing brush lettering is
          // irreversible and a plain-font translation of it is worse than the original art.
          if (preservedArtwork.has(i)) continue;
          const text = translatedTexts[i];
          const poly = ocrResult.polygons ? ocrResult.polygons[i] : null;
          const dir = (ocrResult.directions && ocrResult.directions[i]) ? ocrResult.directions[i] : 'h';
          const typesetBox = (ocrResult.typesetBoxes && ocrResult.typesetBoxes[i]) ? ocrResult.typesetBoxes[i] : undefined;
          if (text && poly) {
            const detectedColor = detectedTextColors[i] ?? undefined;
            textBlockItems.push({
              text,
              polygon: poly as any,
              direction: dir,
              typesetBox,
              // Per-bubble ink color detected on the ORIGINAL artwork (snap-to-pure-
              // black/white; colored text preserved). Blocks without a detection result
              // keep the render-time background-adaptive fallback (XianScan color.ts port).
              textColor: detectedColor?.textColor,
              strokeColor: popupState?.renderFontStrokeDisabled ? 'transparent' : detectedColor?.strokeColor,
              fontSize: ocrResult.fontSizes
                ? Math.max(popupState?.renderFontMinSize ?? 6, ocrResult.fontSizes[i])
                : undefined,
              angle: ocrResult.angles ? ocrResult.angles[i] : undefined,
              // Default renderer inputs: original source text (length-ratio expansion) and merged
              // source line count (Cotrans used_rows). ocrResult.texts holds the pre-translation text.
              originalText: ocrResult.texts[i],
              sourceLineCount: ocrResult.lineCounts ? ocrResult.lineCounts[i] : undefined,
              alignment:
                popupState?.renderFontAlignment && popupState.renderFontAlignment !== 'auto'
                  ? popupState.renderFontAlignment
                  : undefined,
            });
            itemOcrIndices.push(i);
          }
        }
        if (bubbleGeometry) {
          const blockByOcrIndex = new Map(itemOcrIndices.map((index, position) => [index, textBlockItems[position]]));
          const detailed = resolveBubbleLayoutsDetailed({
            ...bubbleGeometry,
            boxes: ocrResult.boxes,
            directions: ocrResult.directions,
            angles: ocrResult.angles,
            pageWidth,
            pageHeight,
            accept: (index, proposed, _minimumFontRatio, proposedContour) => {
              const block = blockByOcrIndex.get(index);
              if (!block) return false;
              // Measure with the exact polygon this region will keep: a partition cell or
              // sub-chamber contour, not the whole shared chamber, whose wide chords reject
              // valid partitioned layouts at the explicit frame.
              const contourPoints = proposedContour
                ?? bubbleGeometry?.contours?.[index]?.map((p) => ({ x: p.x - proposed.x, y: p.y - proposed.y }));
              const hasContour = Boolean(contourPoints && contourPoints.length >= 3);
              const curv = bubbleGeometry?.curvatures?.[index];
              const isContour = hasContour || Boolean(curv?.isRounded);
              const blockWithCurvature = isContour
                ? {
                    ...block,
                    isRounded: true,
                    borderRadius: curv?.borderRadius || Math.round(Math.min(proposed.w, proposed.h) / 2),
                    typesetMode: 'contour' as const,
                    contourPoints,
                  }
                : { ...block, isRounded: false, borderRadius: 0, typesetMode: 'simple' as const };
              const fitted = popupState?.renderFontMinSize !== undefined
                ? measureBubbleLayoutFontSize(
                    ctx,
                    blockWithCurvature,
                    proposed,
                    resolvedFontFamily,
                    renderFontBold,
                    targetLang,
                    popupState.renderFontMinSize,
                    { width: proposed.w, height: proposed.h }
                  )
                : measureBubbleLayoutFontSize(
                    ctx,
                    blockWithCurvature,
                    proposed,
                    resolvedFontFamily,
                    renderFontBold,
                    targetLang,
                    undefined,
                    { width: proposed.w, height: proposed.h }
                  );
              const ok = fitted > 0;
              console.log(`[PipelineOrchestrator accept #${index}] ok=${ok} fitted=${fitted} text="${block.text}" proposed=${JSON.stringify(proposed)}`);
              return ok;
            },
            onDiagnostics: (counts) => console.log('[PipelineOrchestrator] Bubble layouts:', counts)
          });
          ocrResult.typesetBoxes = detailed.typesetBoxes;
          ocrResult.contourPoints = detailed.contourPoints;
          bubbleSkipped = detailed.skipped;
          itemOcrIndices.forEach((index, position) => {
            const typesetBox = ocrResult.typesetBoxes?.[index];
            const contour = detailed.contourPoints?.[index];
            const hasContour = Boolean(contour && contour.length >= 3);
            textBlockItems[position].typesetBox = typesetBox;
            textBlockItems[position].contourPoints = contour;
            // Fragments absorbed into a dominant chamber by the noise guard must not
            // render standalone (they would double-paint over the expanded dominant).
            // Only flagged when true so ordinary blocks keep their exact object shape.
            if (detailed.skipped?.[index]) textBlockItems[position].isSkipped = true;
            // All active bubble tiers (heuristic, neural): if a bubble contour exists or curvature is rounded,
            // route through Koharu contour typesetting. Only true rectangular boxes without contours use simple wrap.
            if (typesetBox) {
              const curv = bubbleGeometry?.curvatures?.[index];
              const isContour = hasContour || Boolean(curv?.isRounded);
              textBlockItems[position].isRounded = isContour;
              textBlockItems[position].borderRadius = isContour ? (curv?.borderRadius || Math.round(Math.min(typesetBox.w, typesetBox.h) / 2)) : 0;
              textBlockItems[position].typesetMode = isContour ? 'contour' : 'simple';
            }
          });
        }
        return { textBlockItems, itemOcrIndices };
      };

      let earlyLayout: ReturnType<typeof layOutPage> | null = null;
      let earlyTextState: CanvasTextStateSnapshot | null = null;
      if (rawWidth > 0 && rawHeight > 0) {
        try {
          const measureCtx = useFastTextMetrics(new OffscreenCanvas(rawWidth, rawHeight)
            .getContext('2d', { willReadFrequently: true }) as OffscreenCanvasRenderingContext2D);
          earlyLayout = layOutPage(measureCtx, rawWidth, rawHeight);
          earlyTextState = snapshotCanvasTextState(measureCtx);
          if (!isLocalTranslation && !cleanedReady) {
            // A rehearsal on the scratch canvas fills the layout memo, so the real render below
            // repeats none of the font searches (its drawing and colours are thrown away).
            try {
              renderTextBlocksBatch(measureCtx, structuredClone(earlyLayout.textBlockItems), targetLang,
                { width: rawWidth, height: rawHeight }, resolvedFontFamily, renderFontBold);
            } catch (error) {
              console.warn('[PipelineOrchestrator] Layout rehearsal failed; the render measures everything itself:', error);
            }
          }
        } catch (error) {
          console.warn('[PipelineOrchestrator] Early layout failed; laying out after inpainting:', error);
          earlyLayout = null;
          ocrResult.typesetBoxes = typesetBoxesBeforeLayout;
          ocrResult.contourPoints = contourPointsBeforeLayout;
          bubbleSkipped = undefined;
        }
      }

      mark('laid out');
      cleanedImageBuffer = await cleanedPromise;
      mark('clean page');
      if (import.meta.env.DEV) {
        const stage2Duration = (performance.now() - stage2Start).toFixed(2);
        console.log(`[PipelineOrchestrator] Stage 2 Colorization, Inpainting & Translation complete in ${stage2Duration}ms.`);
      }

      let cleanedBlob: Blob | null = null;
      let canvas: OffscreenCanvas;
      let ctx: OffscreenCanvasRenderingContext2D;
      if (cleanedCanvas) {
        canvas = cleanedCanvas;
        ctx = canvas.getContext('2d', { willReadFrequently: true }) as OffscreenCanvasRenderingContext2D;
        pageWidth = canvas.width;
        pageHeight = canvas.height;
      } else {
        cleanedBlob = new Blob([cleanedImageBuffer], { type: 'image/png' });
        const bitmap = await createImageBitmap(cleanedBlob);
        pageWidth = bitmap.width;
        pageHeight = bitmap.height;
        try {
          canvas = new OffscreenCanvas(pageWidth, pageHeight);
          ctx = canvas.getContext('2d', { willReadFrequently: true }) as OffscreenCanvasRenderingContext2D;
          // Draw the clean inpainted image
          ctx.drawImage(bitmap, 0, 0);
        } finally {
          // Explicitly release backing GPU texture / compositor buffer to prevent RAM spikes.
          if (typeof bitmap.close === 'function') {
            bitmap.close();
          }
        }
      }
      useFastTextMetrics(ctx);

      let textBlockItems: TextBlockItem[];
      let itemOcrIndices: number[];
      if (earlyLayout && earlyTextState && pageWidth === rawWidth && pageHeight === rawHeight) {
        ({ textBlockItems, itemOcrIndices } = earlyLayout);
        // The renderer starts from the canvas state the frame measurement left, as before.
        applyCanvasTextState(ctx, earlyTextState);
      } else {
        ocrResult.typesetBoxes = typesetBoxesBeforeLayout;
        ocrResult.contourPoints = contourPointsBeforeLayout;
        bubbleSkipped = undefined;
        ({ textBlockItems, itemOcrIndices } = layOutPage(ctx, pageWidth, pageHeight));
      }
      const renderInfos = renderTextBlocksBatch(
        ctx,
        textBlockItems,
        targetLang,
        {
          width: pageWidth,
          height: pageHeight
        },
        resolvedFontFamily,
        renderFontBold
      );

      // Map render results (final font size actually drawn) back to OCR indices
      const renderInfoByOcrIndex = new Map<number, RenderedBlockInfo>();
      for (let k = 0; k < renderInfos.length; k++) {
        const info = renderInfos[k];
        if (info) renderInfoByOcrIndex.set(itemOcrIndices[k], info);
      }
      
      if (part) {
        if (rawCanvas) part.drawn(rawCanvas, canvas);
        return '';
      }
      await this.drawSeams(ctx, seams);
      mark('drawn');
      // Native variant (speed): a JPEG of quality 0.95 is encoded in a fraction of a PNG's time; a page with
      // transparency stays a PNG.
      const bakedBlob = await encodeCanvasFast(canvas, sourceOpaque);
      mark('encoded');
      
      // Convert baked image to Data URL (base64) to return to Content Script
      const bakedBase64 = await new Promise<string>((resolve) => {
        const reader = new FileReader();
        reader.onloadend = () => resolve(reader.result as string);
        reader.readAsDataURL(bakedBlob);
      });

      const deliveredAt = performance.now();
      mark('delivered');
      console.log(`[PipelineOrchestrator] Stage marks (ms): ${marks.join(', ')}`);

      // Native variant (speed): the page goes to the tab now; everything below only feeds the history.
      const save = async (): Promise<void> => {
      const imageId = await storedImageId();
      await db.images.update(imageId, {
        // What the content script receives: a job whose response is lost can still be delivered, and the
        // history shows this page.
        bakedImageBlob: bakedBlob
      });

      // Map OCR results back to DB text blocks
      const textBlocksToSave = ocrResult.texts.map((text, i) => {
        const box = ocrResult.boxes[i];
        const renderInfo = renderInfoByOcrIndex.get(i);
        // Renderer owns expansion, collision resolution and fitting. Persist its final
        // layout, not the earlier OCR/typeset proposal; skipped blocks retain that fallback.
        const activeBox = (renderInfo && getRenderedBlockGeometry(renderInfo.dstPoints))
          || ocrResult.typesetBoxes?.[i]
          || box;
        const translatedText = translatedTexts[i] || 'Error';
        const dir = (ocrResult.directions && ocrResult.directions[i]) ? ocrResult.directions[i] : 'h';

        // Persist the font size the renderer actually used (Cotrans block font size after
        // downscaling); fall back to the OCR-detected block font size if the block was skipped.
        const fontSize = renderInfo?.fontSize
          ?? (ocrResult.fontSizes ? ocrResult.fontSizes[i] : undefined)
          ?? Math.max(9, Math.floor(Math.min(activeBox.w, activeBox.h)));
        // Persist the render-time colors (background-sampled) so a later reader of the record
        // matches the baked image instead of assuming black-on-white.
        const renderColors = renderInfo;
        const curvature = bubbleGeometry?.curvatures?.[i];
        const contour = ocrResult.contourPoints?.[i]
          ?? (bubbleGeometry?.contours?.[i]
            ? bubbleGeometry.contours[i].map((p) => ({ x: p.x - activeBox.x, y: p.y - activeBox.y }))
            : undefined);
        const hasContour = Boolean(contour && contour.length >= 3);
        const hasBubble = Boolean(bubbleGeometry && (ocrResult.typesetBoxes?.[i] || bubbleGeometry.proposals?.[i] || bubbleGeometry.carriers?.[i]));
        const isContour = hasContour || Boolean(curvature?.isRounded);
        // Active bubble tiers (heuristic, neural): text inside a bubble is 'contour',
        // captions/narration panels outside bubbles are 'simple'.
        // Disabled tier ('off') uses 'balloon' (Auto Balloon) on OCR bounds.
        const typesetMode: TypesetMode = hasBubble
          ? (isContour ? 'contour' : 'simple')
          : 'balloon';
        const borderRadius = hasBubble ? (curvature?.borderRadius ?? (isContour ? Math.min(activeBox.w, activeBox.h) / 2 : 0)) : 0;
        const isRounded = hasBubble && isContour;

        return {
          imageId,
          originalText: text,
          translatedText,
          posX: activeBox.x,
          posY: activeBox.y,
          width: activeBox.w,
          height: activeBox.h,
          fontSize,
          fontFamily: resolvedFontFamily,
          bold: renderFontBold,
          italic: popupState?.renderFontItalic ?? false,
          align:
            popupState?.renderFontAlignment && popupState.renderFontAlignment !== 'auto'
              ? popupState.renderFontAlignment
              : 'center',
          color: renderColors?.textColor ?? '#000000',
          strokeColor: popupState?.renderFontStrokeDisabled ? 'transparent' : (renderColors?.strokeColor ?? '#FFFFFF'),
          direction: renderInfo?.direction ?? dir,
          lines: renderInfo?.lines,
          lineSpacing: renderInfo?.lineSpacing,
          positionedLines: renderInfo?.positionedLines,
          typesetMode,
          borderRadius,
          isRounded,
          // Box-relative organic contour for the typeset box, so contour mode
          // restores the real bubble shape instead of a synthetic oval fallback.
          contourPoints: contour,
          // Noise-guard absorbed fragments stay in the DB (editable) but flag the
          // suppressed standalone render.
          isSkipped: Boolean(bubbleSkipped?.[i]),
          // Preserved artwork is never erased and never drawn. Persist that so the record keeps the
          // same pair instead of painting a translation over untouched ink.
          isArtwork: preservedArtwork.has(i),
          angle: renderInfo?.angle ?? ((ocrResult.angles && ocrResult.angles[i] !== undefined)
            ? Math.round(ocrResult.angles[i])
            : undefined),
        };
      });

      // Clear stale text blocks from any prior run on this image to prevent duplicate rows.
      await db.textBlocks.where({ imageId }).delete();
      if (textBlocksToSave.length > 0) {
        await db.textBlocks.bulkAdd(textBlocksToSave);
      }

      const durationMs = Math.round(deliveredAt - totalPipelineStart);
      await completeJobUnlessFailed(jobId, {
        completedAt: Date.now(),
        durationMs,
        ocrEngineId: ocrTier,
        inpaintTier,
        colorTier,
        translationEngineId: popupState?.activeEngineId || 'gg-translate',
        bubbleMode,
        renderFontPresetId: popupState?.renderFontPresetId || 'standard',
        renderFontBold,
        sourceLang,
        targetLang,
      });
      
      // Tell an open popup that this job is complete
      try {
        chrome.runtime.sendMessage({
          type: 'JOB_COMPLETED',
          payload: { jobId }
        }).catch(() => {});
      } catch {
        // Ignored if runtime is unavailable
      }
      
      const totalDuration = (deliveredAt - totalPipelineStart).toFixed(2);
      console.log(`[PipelineOrchestrator] Full Pipeline finished in ${totalDuration}ms.`);

      console.log(`[PipelineOrchestrator] Pipeline complete for job ${jobId}`);

      };
      // Saves run one after another, in page order, without holding the next page up.
      this.saving = this.saving.then(save).catch((error) => {
        console.warn(`[PipelineOrchestrator] Job ${jobId} was delivered but could not be stored:`, error);
      });

      return bakedBase64;

    } catch (error) {
      if (part) throw error; // the page itself goes on
      console.error(`[PipelineOrchestrator] Pipeline failed for job ${jobId}:`, error);
      await db.translationJobs.update(jobId, { status: 'error' });
      try {
        chrome.runtime.sendMessage({
          type: 'JOB_ERROR',
          payload: { jobId, error: error instanceof Error ? error.message : String(error) }
        }).catch(() => {});
      } catch {
        // Ignored if runtime is unavailable
      }
      throw error; // Rethrow to let the caller know
    } finally {
      if (sourceBitmap && typeof sourceBitmap.close === 'function') {
        sourceBitmap.close();
      }
      finishInitializationLifecycle();
    }
  }
}

export const pipelineOrchestrator = new PipelineOrchestrator();
