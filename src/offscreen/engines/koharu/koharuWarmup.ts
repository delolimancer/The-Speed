import { koharuLayout } from './KoharuLayout';
import { nativeEngine } from '../native/nativeEngine';
import { requestedKoharuProvider } from './koharuOrt';
import { prefetchKoharuLama, warmKoharuLama } from '../inpaint/KoharuLamaInpaintEngine';
import { warmOneOcr } from '../ocr/OneOcrEngine';

/** The engines the page pipeline will use, from the popup settings. */
export interface WarmPipelineTiers {
  ocr?: string;
  inpaint?: string;
  bubble?: string;
}

let warming: Promise<void> | null = null;

/**
 * Loads the Koharu pipeline's models before the first page arrives (Koharu surgery, speed):
 * OneOCR in its worker, and the layout and LaMa sessions on the GPU one after the other, each run
 * once so its shaders are compiled. A page that arrives meanwhile shares the same sessions (the
 * GPU runtime serializes the calls). Models still unload after the idle timeout.
 *
 * @param tiers - Engines selected in the popup; only the Koharu ones are warmed.
 */
export function warmKoharuPipeline(tiers: WarmPipelineTiers): Promise<void> {
  if (warming) return warming;
  warming = (async () => {
    const t = performance.now();
    // Native variant: the engine warms its own models when it starts; nothing is loaded in the browser then.
    if (await nativeEngine.check()) {
      console.log(`[KoharuWarmup] Pipeline models ready in ${(performance.now() - t).toFixed(0)} ms (native engine).`);
      return;
    }
    const ocr = tiers.ocr === 'oneocr' ? warmOneOcr() : Promise.resolve();
    if (tiers.inpaint === 'lama-koharu') prefetchKoharuLama();
    if (tiers.ocr === 'oneocr' || tiers.bubble === 'neural') {
      await koharuLayout.warm(await requestedKoharuProvider('bubble'));
    }
    if (tiers.inpaint === 'lama-koharu') {
      // A page that arrived meanwhile runs its layout first; LaMa is needed only later.
      await koharuLayout.idle();
      await warmKoharuLama(await requestedKoharuProvider('inpaint'));
    }
    await ocr;
    console.log(`[KoharuWarmup] Pipeline models ready in ${(performance.now() - t).toFixed(0)} ms.`);
  })()
    .catch((error) => console.warn('[KoharuWarmup] Warm-up failed; pages load their models on demand:', error))
    .finally(() => {
      warming = null;
    });
  return warming;
}
