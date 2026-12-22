import type { BoxRect } from '../../utils/bubbleExpansion';
import type {
  BubbleDetectionResult,
  BubbleEngineOptions,
  BubbleGeometry,
  IBubbleEngine,
  PrecomputedBubbleDetection,
} from './BaseBubbleEngine';
import { finalizeBubbleGeometry } from './bubbleGeometry';
import { NeuralBubbleDetector } from './NeuralBubbleDetector';
import type { BubbleShapeEvidence, ImagePatchData } from './HeuristicBubbleExtractor';
import { nativeEngine } from '../native/nativeEngine';
import { balloonPatch } from '../koharu/balloonShapes';
import { canvasImageData, koharuLayout } from '../koharu/KoharuLayout';
import { requestedKoharuProvider } from '../koharu/koharuOrt';

/**
 * Production and visual harness intentionally share the same neural association threshold:
 * minimum IoU coverage between an OCR box and a YOLO proposal for the box to be assigned
 * to that bubble instance.
 */
export const BUBBLE_MATCH_COVERAGE = 0.50;

/**
 * Neural Speech Bubble Engine (Tier 2: YOLO / RT-DETR WebGPU & WASM).
 * Implements IBubbleEngine interface wrapping the neural ONNX runtime model.
 *
 * Tier isolation contract: all neural-specific rules (proposal matching, prototype-mask
 * severing, free-text null carriers) live in this class. Heuristic code never executes
 * them, and `BubbleLayoutService` contains no neural branches.
 */
export class NeuralBubbleEngine implements IBubbleEngine {
  /**
   * Initializes the neural engine runtime and session.
   *
   * @param options - Execution options (preferGpu).
   */
  async init(options?: BubbleEngineOptions): Promise<void> {
    // Koharu surgery: the bundled layout model replaces the downloadable YOLO detector.
    void options;
    // With the native engine the layout comes from it; the in-browser model is loaded only if a page needs it.
    if (nativeEngine.available) return;
    await koharuLayout.ensure(await requestedKoharuProvider('bubble'));
  }

  /**
   * Detects speech bubbles on the source canvas using the neural vision model.
   * Decodes prototype masks and severs narrow pointing tails on AI contours.
   *
   * @param canvas - Source image canvas.
   * @param textBoxes - Optional array of detected OCR text boxes.
   * @param options - Runtime detection options (preferGpu).
   * @returns Detection result with bubble proposals and optional severed chamber shapes.
   */
  async detect(
    canvas: OffscreenCanvas | HTMLCanvasElement,
    textBoxes?: BoxRect[],
    options?: BubbleEngineOptions
  ): Promise<BubbleDetectionResult | null> {
    return NeuralBubbleEngine.runDetection(canvas, textBoxes, options);
  }

  /**
   * Koharu surgery: bubble proposals and shapes come from the Koharu layout model
   * (RF-DETR Seg 2XL, class "bubble", Koharu thresholds) instead of the YOLO detector.
   * Each OCR box matched to a bubble gets that bubble's instance mask as shape evidence; the
   * mask then goes through the same tail severing the YOLO prototype masks used.
   *
   * @param canvas - Source image canvas.
   * @param textBoxes - OCR text boxes to align the masks against.
   * @param options - Runtime detection options (preferGpu).
   * @returns Detection result with bubble proposals and optional severed chamber shapes.
   */
  private static async runDetection(
    canvas: OffscreenCanvas | HTMLCanvasElement,
    textBoxes?: BoxRect[],
    options?: BubbleEngineOptions
  ): Promise<BubbleDetectionResult | null> {
    void options;
    const layout = await koharuLayout.detect(canvasImageData(canvas), await requestedKoharuProvider('bubble'));
    const bubbleDets = layout.detections.filter((d) => d.label === 'bubble');
    const bubbles: BoxRect[] = bubbleDets.map((d) => ({ x: d.box.x, y: d.box.y, w: d.box.w, h: d.box.h }));
    const scores = bubbleDets.map((d) => d.score);
    if (!textBoxes || textBoxes.length === 0 || bubbles.length === 0) {
      return { bubbles, scores };
    }

    const shapes: (BubbleShapeEvidence | undefined)[] = new Array(textBoxes.length).fill(undefined);
    for (let i = 0; i < textBoxes.length; i++) {
      const textBox = textBoxes[i];
      const matchedIdx = NeuralBubbleDetector.matchBubbleIndex(textBox, bubbles);
      if (matchedIdx === -1) continue;

      const patch = balloonPatch(layout, bubbleDets[matchedIdx]);
      if (!patch) continue;
      const { mask, pw, ph, minX, minY, scaleX, scaleY } = patch;
      const avgScale = (scaleX + scaleY) / 2;
      const severed = patch.severAt(textBox.x + textBox.w / 2, textBox.y + textBox.h / 2);
      shapes[i] = {
        x: minX,
        y: minY,
        scale: avgScale,
        scaleX,
        scaleY,
        width: pw,
        height: ph,
        interior: mask,
        observedInterior: mask,
        eroded: severed ? severed.eroded : mask,
        carrierBox: severed ? severed.carrier : bubbles[matchedIdx],
        isSeveredCarrier: Boolean(severed),
      };
    }
    return { bubbles, scores, shapes };
  }

  /**
   * Builds the full neural geometry: per-box proposal matching, prototype-mask shapes,
   * carrier alignment, and the shared curvature/contour finalization.
   *
   * Free-text contract: a box not covered by any YOLO proposal (IoU coverage below
   * {@link BUBBLE_MATCH_COVERAGE}) carries null proposal and null carrier so the
   * tier-blind resolver locks it to its original OCR bounding box.
   *
   * @param canvas - Source image canvas for ONNX inference (ignored when precomputed is supplied).
   * @param _image - Original image pixel buffer (unused by neural inference; kept for contract symmetry).
   * @param textBoxes - OCR text boxes to align geometry against.
   * @param options - Runtime detection options (preferGpu).
   * @param precomputed - Pre-decoded detection output from visual harnesses.
   * @returns Neural-tier geometry, or null when inference fails and nothing was precomputed.
   */
  static async buildGeometry(
    canvas: OffscreenCanvas | HTMLCanvasElement | null,
    _image: ImagePatchData,
    textBoxes: BoxRect[],
    options?: BubbleEngineOptions,
    precomputed?: PrecomputedBubbleDetection,
  ): Promise<BubbleGeometry | null> {
    let bubbles: BoxRect[];
    let detectionShapes: (BubbleShapeEvidence | undefined)[] | undefined;

    if (precomputed) {
      bubbles = precomputed.bubbles;
      detectionShapes = precomputed.shapes;
    } else {
      if (!canvas) return null;
      const detection = await NeuralBubbleEngine.runDetection(canvas, textBoxes, options);
      if (!detection) return null;
      bubbles = detection.bubbles;
      detectionShapes = detection.shapes;
    }

    const carriers: (BoxRect | null)[] = [];
    const proposals: (BoxRect | null)[] = [];
    const shapes: (BubbleShapeEvidence | undefined)[] = [];

    textBoxes.forEach((box, index) => {
      const proposal = NeuralBubbleDetector.matchBubble(box, bubbles, BUBBLE_MATCH_COVERAGE);
      proposals[index] = proposal;
      if (proposal) {
        shapes[index] = detectionShapes?.[index];
        carriers[index] = shapes[index]?.carrierBox ?? proposal;
      } else {
        // Free Text: Not inside any neural bubble proposal. Lock to original OCR bounding box.
        shapes[index] = undefined;
        carriers[index] = null;
      }
    });

    const { curvatures, contours } = finalizeBubbleGeometry(textBoxes, carriers, shapes);

    return {
      tier: 'neural',
      pageWidth: _image.width,
      carriers,
      proposals,
      shapes,
      curvatures,
      contours,
    };
  }

  /**
   * Acquires the neural tier geometry for the pipeline.
   *
   * @param canvas - Source image canvas for ONNX inference (ignored when precomputed is supplied).
   * @param image - Original image pixel buffer.
   * @param textBoxes - OCR text boxes to align geometry against.
   * @param options - Runtime detection options (preferGpu).
   * @param precomputed - Pre-decoded detection output from visual harnesses.
   * @returns Neural-tier geometry, or null when inference fails and nothing was precomputed.
   */
  async acquireGeometry(
    canvas: OffscreenCanvas | HTMLCanvasElement | null,
    image: ImagePatchData,
    textBoxes: BoxRect[],
    options?: BubbleEngineOptions,
    precomputed?: PrecomputedBubbleDetection,
  ): Promise<BubbleGeometry | null> {
    return NeuralBubbleEngine.buildGeometry(canvas, image, textBoxes, options, precomputed);
  }

  /**
   * Frees GPU VRAM and disposes the ONNX inference session.
   */
  async destroy(): Promise<void> {
    // The Koharu layout session is shared with the OCR and inpaint stages; it is kept.
  }

  /**
   * Checks whether the active bubble detector provider remains aligned with current options.
   *
   * @param options - Execution options.
   */
  async isProviderCurrent(_options?: BubbleEngineOptions): Promise<boolean> {
    // The shared Koharu layout session follows the WebGPU toggles by itself on every detect().
    return true;
  }
}
