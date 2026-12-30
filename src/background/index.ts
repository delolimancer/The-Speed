import { nativeEngine } from '../offscreen/engines/native/nativeEngine';
import { db, cleanupOldJobs, type TranslationJob } from '../db';
import { respectsFinishedJob } from './finishedJobRecovery';
import { buildJobWaitBudget } from './jobWaitBudget';
import type { ProcessJobMessage, PopupState, PreloadActiveEngineMessage, BubbleDetectionMode, HistoryRetentionPeriod } from '../shared/types';
import { DEFAULT_POPUP_STATE } from '../shared/types';
import { BUBBLE_MODE_IDS, DEFAULT_BUBBLE_MODE } from '../shared/bubbleTiers';
import { STORAGE_KEYS } from '../shared/constants';
import modelsRegistryData from '../shared/models-registry.json';
import { normalizeCustomApiConfig } from '../shared/customApi';
import { blobToDataUrl } from '../shared/utils/blobDataUrl';
import { DEFAULT_OCR_TIER_ID } from '../shared/ocrTiers';
import { SUPPORTED_INPAINT_IDS } from '../shared/inpaintTiers';
import { SUPPORTED_COLOR_IDS } from '../shared/colorTiers';
import { resolveOcrTier } from '../offscreen/engines/ocr/ocrRegistry';
import { normalizeRenderFontPresetId } from '../shared/renderFontPresets';
import { normalizeGlossaryEntries } from '../shared/glossary';
import { DEFAULT_SFX_POLICY, isSfxPolicyId, type SfxPolicyId } from '../shared/sfx/sfxPolicy';
import { normalizeDisabledDomains, normalizeSiteRules, isDomainDisabled } from '../shared/siteRules';
import { registerReadingCommands } from './readingCommands';
import {
  classifyQueueAdmission,
  countCompeting,
  pickNextQueuedJob,
  pickPutOffJobs,
  resolveQueueCapacity,
  runBatchQueue,
  toTranslationAck,
  type QueueAdmission,
} from './queueAdmission';
import { buildNoRefererRule, buildRefererRule } from './dnrRefererRule';
import { askUntilGiven, frameOf, rememberFrame } from './pictureRequest';
import { findFinishedPage, pageKey, settingsSignature } from './resultCache';
import { PictureStore } from './pictures';
import { isGalleryPicture, otherServers, pictureKey } from '../shared/gallery';
import { ENGINE_DOWN_ERROR, isEngineGone } from '../shared/translationErrors';
import { RESULT_CACHE } from '../shared/variant';
import { handPageOver } from '../shared/pageHandoff';

registerReadingCommands();

// Magic Number: Limit concurrency to avoid network/CPU throttling
// We now dynamically load this from user's PopupState (fallback to 3)
// const MAX_CONCURRENT_TRANSLATIONS = 3; //pass the param from UI here

/**
 * How long a job may stay in an in-flight status ('processing'/'downloading') before the
 * queue assumes its owning offscreen document died and reclaims the concurrency slot.
 *
 * Sized at 2 minutes (twice JOB_STALL_TIMEOUT_MS of 60s) to guard against dead slots
 * when an offscreen task is terminated or crashes.
 */
const STALE_JOB_TIMEOUT_MS = 2 * 60 * 1000;

/**
 * Interval in milliseconds between retries when waiting for the offscreen document
 * to finish booting its bundle and registering message listeners.
 */
const OFFSCREEN_RETRY_INTERVAL_MS = 150;

/**
 * Probe window used to decide whether an offscreen document that just timed out is
 * still alive. A live document answers a lightweight ping immediately; a hung or
 * crashed one does not, which is the signal to tear it down and recreate it.
 */
const OFFSCREEN_HEALTH_CHECK_TIMEOUT_MS = 3 * 1000;

/**
 * Pause between closing an unresponsive offscreen document and recreating it, so
 * Chrome has settled the teardown before the replacement document is created.
 */
const OFFSCREEN_RECREATE_DELAY_MS = 500;

/**
 * Silence tolerated while waiting for a job before the wait is abandoned.
 *
 * A first-run job spends minutes fetching model weights, so "the job is taking a while" and
 * "the job is dead" cannot be told apart by elapsed time alone. The offscreen document already
 * broadcasts download and initialization progress; as long as those keep arriving, the job is
 * alive and its wait is extended. This window bounds how long the extension will believe that.
 */
export const JOB_STALL_TIMEOUT_MS = 60 * 1000;

/**
 * Absolute ceiling for a single job wait, no matter how much progress it reports.
 *
 * Bounded on purpose: a wedged download that keeps emitting progress events still cannot hold a
 * queue slot forever.
 */
export const MAX_JOB_WAIT_MS = 15 * 60 * 1000;

/**
 * Length of one progress check while waiting on a job.
 */
const JOB_PROGRESS_SLICE_MS = 5000;

/**
 * Timestamp of the last progress event received from the offscreen document.
 *
 * Kept in memory rather than in the database: it is read on every wait slice and its only job is
 * to answer "is this document still doing something?".
 */
let lastOffscreenActivityAt = Date.now();

/**
 * Records that the offscreen document reported observable progress.
 *
 * @param at - Timestamp of the event; defaults to now.
 */
export function noteOffscreenActivity(at: number = Date.now()): void {
  lastOffscreenActivityAt = at;
}

/**
 * Reads when the offscreen document last reported progress.
 *
 * @returns The timestamp recorded by the most recent progress event.
 */
export function offscreenActivityAt(): number {
  return lastOffscreenActivityAt;
}

/**
 * Per-job progress timestamps, so one job's chatter cannot keep another job's wait alive.
 *
 * The global stamp still exists for messages that carry no job id (model downloads, popup state),
 * but a job wait must be governed by evidence about that job.
 */
const jobActivityAt = new Map<number, number>();

/**
 * Records that one job reported progress.
 *
 * @param jobId - Job the progress belongs to.
 * @param at - Timestamp of the report; defaults to now.
 */
export function noteJobActivity(jobId: number, at: number = Date.now()): void {
  jobActivityAt.set(jobId, at);
}

/**
 * Reads when one job last reported progress.
 *
 * Jobs that have not reported yet return 0, which the wait treats as "no signal since the job
 * started". Deliberately not the global stamp: falling back to it lets another job's chatter keep
 * this one alive, which is the mirror of the false stall this whole path exists to prevent.
 *
 * @param jobId - Job being waited on.
 * @returns Timestamp of that job's last progress, or 0 when it has never reported.
 */
export function jobActivityAtFor(jobId: number): number {
  return jobActivityAt.get(jobId) ?? 0;
}

/**
 * Drops a finished job's progress timestamp so the map does not grow with the session.
 *
 * @param jobId - Job that is no longer being waited on.
 */
export function forgetJobActivity(jobId: number): void {
  jobActivityAt.delete(jobId);
}

/**
 * Describes how long a job wait may be extended by reported progress.
 *
 * @property stallTimeoutMs - Silence tolerated before the wait is abandoned.
 * @property maxTotalMs - Absolute ceiling for the whole wait.
 * @property readActivityAt - Returns the timestamp of the last observed progress.
 */
export interface JobProgressBudget {
  stallTimeoutMs: number;
  maxTotalMs: number;
  readActivityAt: () => number;
}

/**
 * Removes translation engines that are no longer supported from stored popup settings
 * and normalizes render font presets and history retention to allowlisted values.
 *
 * @param popupState - The persisted popup state to validate.
 * @returns The normalized popup state and whether it needs to be saved.
 */
export function normalizePopupState(popupState: Partial<PopupState> | undefined): { state: PopupState; changed: boolean } {
  // WORKAROUND: Legacy popupState objects may omit later GPU fields. The popup starts
  // from defaults and can visually show GPU ON, while offscreen reads the sparse object
  // and treats `webgpuMaster === true` as false. Complete and deep-merge state here so
  // every extension context receives identical values. See devlog 015.
  const completedState: PopupState = {
    ...DEFAULT_POPUP_STATE,
    ...(popupState ?? {}),
    webgpuOverrides: {
      ...DEFAULT_POPUP_STATE.webgpuOverrides,
      ...(popupState?.webgpuOverrides ?? {}),
    },
  };
  const customApis = Array.isArray(completedState.customApis)
    ? completedState.customApis.map(normalizeCustomApiConfig).filter((api): api is NonNullable<typeof api> => Boolean(api))
    : [];
  const uniqueCustomApis = customApis.filter((api, index, apis) => apis.findIndex((candidate) => candidate.id === api.id) === index);
  const webLlmIds = new Set(modelsRegistryData
    .filter((model) => model.engine === 'webllm')
    .map((model) => model.id));
  const customApiIds = new Set(uniqueCustomApis.map((api) => api.id));
  const isSupportedEngine = (engineId: string): boolean =>
    engineId === 'gg-translate' ||
    webLlmIds.has(engineId) ||
    customApiIds.has(engineId);

  const activeEngineId = isSupportedEngine(completedState.activeEngineId)
    ? completedState.activeEngineId
    : DEFAULT_POPUP_STATE.activeEngineId;
  const fallbackSource = Array.isArray(completedState.fallbackChain) ? completedState.fallbackChain : [];
  const fallbackChain = fallbackSource.filter((engineId, index, chain) =>
    engineId !== activeEngineId && isSupportedEngine(engineId) && chain.indexOf(engineId) === index
  );
  const rawInpaintId = (completedState.activeInpaintId === 'lama-base' || completedState.activeInpaintId === 'lama-manga-fast')
    ? 'lama-manga'
    : (completedState.activeInpaintId === 'aot' ? 'aotgan' : completedState.activeInpaintId);
  const activeInpaintId = SUPPORTED_INPAINT_IDS.has(rawInpaintId)
    ? rawInpaintId
    : DEFAULT_POPUP_STATE.activeInpaintId;
  const rawColorId = completedState.activeColorId;
  const activeColorId = rawColorId && SUPPORTED_COLOR_IDS.has(rawColorId)
    ? rawColorId
    : DEFAULT_POPUP_STATE.activeColorId;
  const activeOcrId = resolveOcrTier(completedState.activeOcrId);
  const renderFontPresetId = normalizeRenderFontPresetId(completedState.renderFontPresetId);
  const bubbleMode: BubbleDetectionMode =
    BUBBLE_MODE_IDS.has(completedState.bubbleMode)
      ? completedState.bubbleMode
      : (completedState.bubbleMode as string) === 'neural-mask'
        ? 'neural'
        : DEFAULT_BUBBLE_MODE;
  const sfxPolicy: SfxPolicyId = isSfxPolicyId(completedState.sfxPolicy)
    ? completedState.sfxPolicy
    : DEFAULT_SFX_POLICY;
  const historyRetention: HistoryRetentionPeriod =
    completedState.historyRetention === '1day' ||
    completedState.historyRetention === '1month' ||
    completedState.historyRetention === 'never'
      ? completedState.historyRetention
      : DEFAULT_POPUP_STATE.historyRetention;
  const state: PopupState = {
    ...completedState,
    webgpuSupported: completedState.webgpuSupported === true ? true : null,
    customApis: uniqueCustomApis,
    activeEngineId,
    activeInpaintId,
    activeColorId,
    activeOcrId,
    renderFontPresetId,
    renderFontBold: completedState.renderFontBold === true,
    renderFontItalic: completedState.renderFontItalic === true,
    renderFontStrokeDisabled: completedState.renderFontStrokeDisabled === true,
    renderFontAlignment:
      completedState.renderFontAlignment === 'left' ||
      completedState.renderFontAlignment === 'center' ||
      completedState.renderFontAlignment === 'right'
        ? completedState.renderFontAlignment
        : 'auto',
    renderFontMinSize:
      typeof completedState.renderFontMinSize === 'number' && completedState.renderFontMinSize >= 4 && completedState.renderFontMinSize <= 24
        ? completedState.renderFontMinSize
        : 6,
    bubbleMode,
    sfxPolicy,
    historyRetention,
    customPrompt: typeof completedState.customPrompt === 'string'
      ? completedState.customPrompt.slice(0, 250)
      : '',
    glossaryEnabled: completedState.glossaryEnabled === true,
    glossaryEntries: normalizeGlossaryEntries(completedState.glossaryEntries),
    disabledDomains: normalizeDisabledDomains(completedState.disabledDomains),
    siteRules: normalizeSiteRules(completedState.siteRules),
    fallbackChain,
  };
  const changed = JSON.stringify(state) !== JSON.stringify(popupState ?? {});

  return { state, changed };
}

/**
 * Safely creates context menu items, avoiding duplicate ID runtime errors.
 */
function setupContextMenu(): void {
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create(
      {
        id: 'translate-image',
        title: 'Translate this picture',
        contexts: ['image'],
      },
      () => {
        if (chrome.runtime.lastError) {
          console.warn('[Background] Context menu setup warning:', chrome.runtime.lastError.message);
        }
      }
    );
    chrome.contextMenus.create(
      {
        id: 'translate-area',
        title: 'Select an area to translate',
        contexts: ['page', 'frame', 'selection', 'image', 'video'],
      },
      () => {
        if (chrome.runtime.lastError) {
          console.warn('[Background] Context menu setup warning:', chrome.runtime.lastError.message);
        }
      }
    );
  });
}

chrome.contextMenus.onClicked.addListener(async (info: chrome.contextMenus.OnClickData, _tab?: chrome.tabs.Tab) => {
  if (info.menuItemId === 'translate-image' && info.srcUrl) {
    const data = await chrome.storage.local.get(STORAGE_KEYS.POPUP_STATE);
    const popupState = data[STORAGE_KEYS.POPUP_STATE] as PopupState | undefined;
    if (popupState && (popupState.isExtensionEnabled === false || isDomainDisabled(_tab?.url || '', popupState.disabledDomains))) {
      console.log('[Background] Context menu ignored: Lat extension is disabled on this domain.');
      return;
    }
    console.log('[Background] Context menu clicked. Target URL:', info.srcUrl);
    try {
      await queueTranslation(info.srcUrl, _tab?.id);
    } catch (error) {
      console.error('[Background] Context menu translation failed:', error);
    }
  } else if (info.menuItemId === 'translate-area' && _tab?.id) {
    const data = await chrome.storage.local.get(STORAGE_KEYS.POPUP_STATE);
    const popupState = data[STORAGE_KEYS.POPUP_STATE] as PopupState | undefined;
    if (popupState && (popupState.isExtensionEnabled === false || isDomainDisabled(_tab?.url || '', popupState.disabledDomains))) {
      console.log('[Background] Context menu ignored: Lat extension is disabled on this domain.');
      return;
    }
    console.log('[Background] Context menu Crop & Translate Area clicked for tab:', _tab.id);
    chrome.tabs.sendMessage(_tab.id, { type: 'START_AREA_SELECTION' }).catch((err) => {
      console.warn('[Background] Failed to send START_AREA_SELECTION to tab:', err);
    });
  }
});

// Keyboard command shortcuts declared in manifest.json are routed exclusively by
// registerReadingCommands() (src/background/readingCommands.ts) so every command is
// delivered once, to the top frame. The legacy inline listener that also fired here
// duplicated delivery into every frame (manifest injects with all_frames: true).

// Forward messages from content script or offscreen to popup
chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  // The offscreen pipeline announces its terminal state on the runtime channel. Relay it into
  // the one event the popup listens to; announceJobStatus dedupes the duplicate
  // report the background makes when it also writes the terminal row.
  if (message?.type === 'JOB_COMPLETED' || message?.type === 'JOB_ERROR') {
    const finishedJobId = message.payload?.jobId;
    if (typeof finishedJobId === 'number') {
      announceJobStatus(finishedJobId, message.type === 'JOB_COMPLETED' ? 'completed' : 'error');
    }
    return false;
  }

  // Model download and initialization events are the only liveness signal a first-run job has:
  // they keep its wait alive instead of failing it for taking longer than a normal page.
  if (message?.source === 'offscreen') {
    noteOffscreenActivity();
    const reportedJobId = message.payload?.jobId;
    if (Number.isInteger(reportedJobId)) noteJobActivity(reportedJobId);
    if (message.type === 'JOB_MODELS_FREE') {
      const run = runs.get(reportedJobId);
      if (run) {
        run.isModelsFree = true;
        processQueue();
      }
      return false;
    }
  }

  if (
    message.type === 'MODEL_INITIALIZATION' &&
    message.target === 'background' &&
    message.source === 'offscreen' &&
    message.event === true &&
    Number.isInteger(message.payload?.jobId) &&
    (message.payload?.phase === 'started' || message.payload?.phase === 'finished')
  ) {
    const jobId = message.payload.jobId as number;
    db.translationJobs.get(jobId).then((job) => {
      if (!job?.tabId || !job.srcUrl) return;

      // Heartbeat: a first-run job can spend minutes downloading model weights before its
      // pipeline finishes. Refresh the staleness timestamp so stale-job reclamation only
      // reclaims jobs that show no observable progress for the whole window.
      db.translationJobs.update(jobId, { timestamp: Date.now() }).catch(() => {});

      const isCapture = job.srcUrl.startsWith('lat-capture:');
      const identity = isCapture
        ? { requestId: job.srcUrl.replace('lat-capture:', '') }
        : { originalUrl: job.srcUrl };
      chrome.tabs.sendMessage(job.tabId, {
        type: 'MODEL_INITIALIZATION',
        target: 'content',
        source: 'background',
        event: true,
        payload: {
          jobId,
          phase: message.payload.phase,
          stage: message.payload.stage,
          modelName: message.payload.modelName,
          ...identity,
        },
      }).catch((error) => {
        console.error(`[Background] Failed to forward model initialization for job ${jobId}:`, error);
      });
    }).catch((error) => {
      console.error(`[Background] Failed to resolve model initialization job ${jobId}:`, error);
    });
    return false;
  }

  if (message.type === 'GET_POPUP_STATE') {
    chrome.storage.local.get(STORAGE_KEYS.POPUP_STATE).then(async (data) => {
      const storedState = data[STORAGE_KEYS.POPUP_STATE] as PopupState | undefined;
      const { state, changed } = normalizePopupState(storedState);
      if (changed) {
        console.log('[Background] Removed archived translation engines from popup settings.');
        await chrome.storage.local.set({ [STORAGE_KEYS.POPUP_STATE]: state });
      }
      sendResponse(state);
    }).catch((error) => {
      console.error('[Background] Failed to load popup state:', error);
      sendResponse(DEFAULT_POPUP_STATE);
    });
    return true; // Keep channel open
  }

  if (message.type === 'GET_JOB_IMAGE' && Number.isInteger(message.payload?.jobId)) {
    db.images.where('jobId').equals(message.payload.jobId).first().then(async (img) => {
      if (!img) {
        sendResponse({ status: 'error', error: 'Image not found' });
        return;
      }
      const blob = img.bakedImageBlob || img.rawImageBlob;
      if (!blob) {
        sendResponse({ status: 'error', error: 'No image data available' });
        return;
      }
      // Native FileReader encoding instead of a per-byte string loop: chapter reader
      // startup resolves every history page through this handler in parallel, and the
      // manual loop built megabyte-scale intermediate strings on the worker thread.
      const dataUrl = await blobToDataUrl(blob);
      sendResponse({ status: 'success', dataUrl });
    }).catch((err) => {
      sendResponse({ status: 'error', error: String(err) });
    });
    return true;
  }

  // The picture as it was before translation, for a page whose own address of it no longer opens.
  if (message.type === 'GET_ORIGINAL_IMAGE' && typeof message.payload?.url === 'string') {
    db.translationJobs.where('srcUrl').equals(message.payload.url).last()
      .then((job) => (job?.id === undefined ? undefined : db.images.where('jobId').equals(job.id).first()))
      .then(async (img) => sendResponse(img?.rawImageBlob ? { status: 'success', dataUrl: await blobToDataUrl(img.rawImageBlob) } : { status: 'error', error: 'Image not found' }))
      .catch((err) => sendResponse({ status: 'error', error: String(err) }));
    return true;
  }

  if (message.type === 'PRIORITIZE_IMAGES' && Array.isArray(message.urls)) {
    // What is on screen, then the pages after it: run in this order, before pages left over from elsewhere.
    // The page names the priorities: the same numbers go with requests that are still on their way here.
    const now = Date.now();
    const order = new Map<string, number>((message.urls as string[]).map((url, index) => [pictureKey(url), Number(message.priorities?.[index]) || now - index]));
    db.translationJobs.where('status').equals('queued').filter((job) => order.has(pictureKey(job.srcUrl ?? '')))
      .modify((job) => { job.priority = order.get(pictureKey(job.srcUrl!)); })
      .catch((error) => console.warn('[Background] Could not order the queue:', error));
    sendResponse({ status: 'success' });
    return false;
  }

  if (message.type === 'NATIVE_WAKE') {
    nativeEngine.wake();
    sendResponse({ status: 'success' });
    return false;
  }
  if (message.type === 'WARM_PIPELINE') {
    // Koharu surgery: a page opened with Auto-Translate on loads the models before its first image.
    chrome.storage.local.get(STORAGE_KEYS.POPUP_STATE).then((data) => {
      const popupState = data[STORAGE_KEYS.POPUP_STATE] as PopupState | undefined;
      if (popupState && (popupState.isExtensionEnabled === false || isDomainDisabled(_sender.tab?.url || '', popupState.disabledDomains))) return;
      const payload = {
        ocr: popupState?.activeOcrId || DEFAULT_OCR_TIER_ID,
        inpaint: popupState?.activeInpaintId || 'lama-koharu',
        bubble: popupState?.bubbleMode || DEFAULT_BUBBLE_MODE,
      };
      sendMessageToOffscreen({ type: 'WARM_PIPELINE', payload }, 180000)
        .catch((error) => console.warn('[Background] Model warm-up request failed:', error));
    }).catch(() => undefined);
    sendResponse({ status: 'success' });
    return false;
  }

  if (message.type === 'TRANSLATE_IMAGE') {
    const srcUrl = message.payload?.srcUrl || message.url || message.srcUrl;
    if (srcUrl) {
      chrome.storage.local.get(STORAGE_KEYS.POPUP_STATE).then((data) => {
        const popupState = data[STORAGE_KEYS.POPUP_STATE] as PopupState | undefined;
        const tabUrl = _sender.tab?.url;
        if (popupState && (popupState.isExtensionEnabled === false || isDomainDisabled(tabUrl || '', popupState.disabledDomains))) {
          console.warn('[Background] Rejected TRANSLATE_IMAGE: Lat extension or domain is disabled.');
          sendResponse({ status: 'error', error: 'Extension is disabled on this domain' });
          return;
        }
        console.log('[Background] Received TRANSLATE_IMAGE from content script. URL:', srcUrl);
        rememberFrame(srcUrl, _sender);
        queueTranslation(srcUrl, _sender.tab?.id, false, Number(message.priority) || undefined, message.onScreen === true, message.strip)
          .then((admission) => sendResponse(toTranslationAck(admission)))
          .catch((err) => sendResponse({ status: 'error', error: err instanceof Error ? err.message : String(err) }));
      }).catch((err) => {
        sendResponse({ status: 'error', error: err instanceof Error ? err.message : String(err) });
      });
      return true; // Keep message channel open for async response
    }
  }

  if (message.type === 'BATCH_QUEUE_TRANSLATIONS') {
    const urls: string[] = message.payload?.urls || message.urls || [];
    const targetTabId: number | undefined = message.tabId || _sender.tab?.id;
    if (urls.length > 0) {
      chrome.storage.local.get(STORAGE_KEYS.POPUP_STATE).then(async (data) => {
        const popupState = data[STORAGE_KEYS.POPUP_STATE] as PopupState | undefined;
        let tabUrl = _sender.tab?.url;
        if (!tabUrl && targetTabId) {
          try {
            const tab = await chrome.tabs.get(targetTabId);
            tabUrl = tab?.url;
          } catch {}
        }
        if (popupState && (popupState.isExtensionEnabled === false || isDomainDisabled(tabUrl || '', popupState.disabledDomains))) {
          sendResponse({ status: 'error', error: 'Extension is disabled on this domain' });
          return;
        }

        console.log(`[Background] Received BATCH_QUEUE_TRANSLATIONS for ${urls.length} images.`);
        const strips = await neighboursInTab(urls, targetTabId);
        const outcome = await runBatchQueue(
          urls,
          (url) => queueTranslation(url, targetTabId, true, undefined, false, strips[url])
        );
        sendResponse({
          status: 'success',
          queuedCount: outcome.queuedUrls.length,
          total: urls.length,
          queuedUrls: outcome.queuedUrls,
          rejected: outcome.rejected,
        });
      }).catch((err) => {
        sendResponse({ status: 'error', error: err instanceof Error ? err.message : String(err) });
      });
      return true; // Keep message channel open for async response
    } else {
      sendResponse({ status: 'error', error: 'No URLs provided' });
      return false;
    }
  }

  // The pipeline looks at a picture of a strip together with the ones that go on above and below it.
  if (message.type === 'GET_NEIGHBOUR_PAGE' && message.target === 'background' && message.source === 'offscreen') {
    const { jobId, side } = message.payload ?? {};
    (async () => {
      const job = await db.translationJobs.get(Number(jobId));
      const url = side === 'above' ? job?.above : side === 'below' ? job?.below : undefined;
      if (!url) throw new Error('this page has no neighbour there');
      if (!handPageOver(`${jobId}:${side}`, await pictures.beside(url, job!.tabId))) throw new Error('no channel to hand it over');
    })().then(() => sendResponse({ status: 'success' }), (error) => {
      console.warn(`[Background] Could not get the picture ${side} of job ${jobId}:`, error);
      sendResponse({ status: 'error', error: error instanceof Error ? error.message : String(error) });
    });
    return true;
  }

  if (message.type === 'GET_QUEUE_STATUS') {
    (async () => {
      try {
        const jobs = await db.translationJobs.toArray();
        sendResponse({ status: 'success', jobs });
      } catch (err) {
        sendResponse({ status: 'error', error: String(err) });
      }
    })();
    return true;
  }

  if (message.type === 'CAPTURE_VISIBLE_TAB') {
    const windowId = _sender.tab?.windowId ?? chrome.windows.WINDOW_ID_CURRENT;
    chrome.tabs.captureVisibleTab(windowId, { format: 'png' }, (dataUrl) => {
      if (chrome.runtime.lastError || !dataUrl) {
        sendResponse({
          status: 'error',
          error: chrome.runtime.lastError?.message || 'Failed to capture visible tab'
        });
      } else {
        sendResponse({
          status: 'success',
          dataUrl
        });
      }
    });
    return true;
  }

  if (message.type === 'TRANSLATE_CAPTURED_IMAGE') {
    const { requestId, dataUrl } = message.payload || {};
    if (!requestId || !dataUrl) {
      sendResponse({ status: 'error', error: 'Missing requestId or dataUrl' });
      return false;
    }
    chrome.storage.local.get(STORAGE_KEYS.POPUP_STATE).then(async (data) => {
      const popupState = data[STORAGE_KEYS.POPUP_STATE] as PopupState | undefined;
      const tabUrl = _sender.tab?.url;
      if (popupState && (popupState.isExtensionEnabled === false || isDomainDisabled(tabUrl || '', popupState.disabledDomains))) {
        console.warn('[Background] Rejected TRANSLATE_CAPTURED_IMAGE: Lat extension or domain is disabled.');
        sendResponse({ status: 'error', error: 'Extension is disabled on this domain' });
        return;
      }
      console.log('[Background] Received TRANSLATE_CAPTURED_IMAGE from content script. Request ID:', requestId);
      queueCapturedTranslation(requestId, dataUrl, _sender.tab?.id)
        .then((admission) => sendResponse(toTranslationAck(admission)))
        .catch((err) => sendResponse({ status: 'error', error: err instanceof Error ? err.message : String(err) }));
    }).catch((err) => {
      sendResponse({ status: 'error', error: err instanceof Error ? err.message : String(err) });
    });
    return true;
  }

  if (message.type === 'ENSURE_OFFSCREEN') {
    setupOffscreenDocument('src/offscreen/offscreen.html')
      .then(() => sendResponse({ status: 'ready' }))
      .catch((err) => {
        console.error('[Background] Failed to setup offscreen document:', err);
        sendResponse({ status: 'error', error: err instanceof Error ? err.message : String(err) });
      });
    return true;
  }

  // WORKAROUND: runtime.sendMessage broadcasts to extension contexts. Without explicit
  // ownership, background and offscreen both handled the popup request and competed to
  // answer, producing closed message ports and silent model downloads. Do not remove
  // these route guards or forward the original unaddressed message. See devlog 015.
  if (message.target === 'background' && message.request === true && (message.type === 'PROCESS_JOB' || message.type === 'START_MODEL_DOWNLOAD' || message.type === 'DELETE_MODEL' || message.type === 'CHECK_MODEL_STATUS' || message.type === 'GET_MODEL_STATUSES' || message.type === 'CHECK_WEBGPU_SUPPORT' || message.type === 'PRELOAD_ACTIVE_ENGINE' || message.type === 'GET_ACTIVE_DOWNLOADS' || message.type === 'VALIDATE_CUSTOM_API')) {
    console.log(`[Background] Received ${message.type}. Forwarding to Offscreen...`);
    sendMessageToOffscreen(message)
      .then((res) => sendResponse(res))
      .catch((err) => {
        console.error(`[Background] Failed to send ${message.type} to offscreen:`, err);
        sendResponse({ status: 'error', error: err instanceof Error ? err.message : String(err) });
      });
    return true; // Keep message channel open for async response
  }
});

/**
 * Fails any jobs left in-flight ('processing'/'downloading') from a previous
 * browser session, extension reload, or service worker restart.
 *
 * When the service worker boots fresh, no previous in-memory offscreen processing
 * promise exists, so any job marked in-flight is guaranteed orphaned.
 */
export async function resetOrphanedInFlightJobs(): Promise<void> {
  if (typeof indexedDB === 'undefined') return;
  try {
    const inFlight = await db.translationJobs
      .where('status')
      .anyOf(['processing', 'downloading'])
      .toArray();
    for (const job of inFlight) {
      console.warn(
        `[Background] Failing orphaned in-flight job ${job.id} (was '${job.status}') from previous session.`
      );
      await db.translationJobs.update(job.id!, { status: 'error' });
      notifyTabJobFailed(job, 'Translation was interrupted because the extension restarted.');
      announceJobStatus(job.id!, 'error');
    }
  } catch (err) {
    console.error('[Background] Failed to reset orphaned in-flight jobs:', err);
  }
}

// Clean up any orphaned in-flight jobs immediately when service worker starts
resetOrphanedInFlightJobs().catch(() => {});

// Trigger preload and auto-download on extension boot
chrome.runtime.onStartup.addListener(async () => {
  console.log('[Background] Extension startup. Preloading active engine & default OCR...');
  await resetOrphanedInFlightJobs();
  await cleanupOldJobs();
  try {
      await Promise.all([
        sendMessageToOffscreen({ type: 'START_MODEL_DOWNLOAD', payload: { modelId: DEFAULT_OCR_TIER_ID, category: 'ocr' } }),
        sendMessageToOffscreen({ type: 'START_MODEL_DOWNLOAD', payload: { modelId: 'bubble-yolo', category: 'bubble' } }),
      ]);
      await sendMessageToOffscreen({ type: 'PRELOAD_ACTIVE_ENGINE' } as PreloadActiveEngineMessage);
  } catch (error) {
    console.warn('[Background] Startup preload/download warning:', error);
  }
});

chrome.runtime.onInstalled.addListener(async () => {
  console.log('[Background] Extension installed/updated. Preloading active engine & default OCR...');
  setupContextMenu();
  await resetOrphanedInFlightJobs();
  await cleanupOldJobs();
  try {
      await Promise.all([
        sendMessageToOffscreen({ type: 'START_MODEL_DOWNLOAD', payload: { modelId: DEFAULT_OCR_TIER_ID, category: 'ocr' } }),
        sendMessageToOffscreen({ type: 'START_MODEL_DOWNLOAD', payload: { modelId: 'bubble-yolo', category: 'bubble' } }),
      ]);
      await sendMessageToOffscreen({ type: 'PRELOAD_ACTIVE_ENGINE' } as PreloadActiveEngineMessage);
  } catch (error) {
    console.warn('[Background] Install preload/download warning:', error);
  }
});

// Atomic locks
let creatingOffscreenPromise: Promise<void> | null = null;
let isProcessingQueue = false;
/** The queue was asked to go on while it was looking: something may have changed since. */
let isQueueAskedAgain = false;
/** Failed pages that are being dealt with; until then nobody knows whether the offscreen document lives on. */
let recoveries = 0;

/**
 * Pages in the pipeline at the same time. One of them has the models; the others wait for the translator, which takes
 * longer than the models where the native engine does their work.
 */
const MAX_PAGES_AT_ONCE = 3;

/** A page in the pipeline. */
interface PageRun {
  /** Only the translator, and the drawing after it, are still at work on it. */
  isModelsFree: boolean;
  /** The offscreen document it was given to (documentNumber). */
  document: number;
}
const runs = new Map<number, PageRun>();
/** Pages that were put back into the queue once because the document they were in is gone. */
const putBackJobs = new Set<number>();

let documentNumber = 0;
let replacement: Promise<void> | null = null;

/** Replaces the offscreen document, once for all pages that were in it. */
function replaceDocument(number: number): Promise<void> {
  if (number !== documentNumber) return replacement ?? Promise.resolve();
  documentNumber++;
  const work = recreateOffscreenDocument().finally(() => { if (replacement === work) replacement = null; });
  replacement = work;
  return work;
}

/**
 * Ensures the offscreen document is booted up and ready to receive messages.
 * 
 * @param {string} path - The relative path to the offscreen HTML file (e.g., 'src/offscreen/offscreen.html').
 * @returns {Promise<void>} Resolves when the offscreen document is successfully created or if it already exists.
 */
async function setupOffscreenDocument(path: string) {
  if (await chrome.offscreen.hasDocument()) {
    return;
  }
  if (creatingOffscreenPromise) {
    await creatingOffscreenPromise;
    return;
  }
  
  creatingOffscreenPromise = chrome.offscreen.createDocument({
    url: path,
    reasons: [chrome.offscreen.Reason.WORKERS],
    justification: 'Heavy ONNX image processing (OCR/Translation) and database writes'
  });

  try {
    await creatingOffscreenPromise;
    console.log('[Background] Offscreen document created successfully.');
  } finally {
    creatingOffscreenPromise = null;
  }
}

/**
 * Races a pending operation against a real timer that always settles.
 *
 * WORKAROUND: [chrome.runtime sendMessage await can hang forever] -> The sendResponse
 * callback of chrome.runtime.sendMessage only fires when the receiving context answers
 * (or when the receiving end is demonstrably gone). An offscreen document that wedged
 * mid-job never answers and never rejects, so an elapsed-time check *between* attempts
 * cannot fire either -- the await inside the attempt blocks indefinitely. Racing the
 * message against a setTimeout guarantees the timeout is honored.
 *
 * @param promise - Pending operation to bound.
 * @param timeoutMs - Maximum wait in milliseconds.
 * @param label - Label used in the timeout error message.
 * @returns The settled value of the wrapped promise.
 * @throws Error when the timer fires before the promise settles.
 */
function withHardTimeout<T>(promise: Promise<T>, timeoutMs: number, label: string): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | null = null;
  return Promise.race([
    promise,
    new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new Error(`${label} timed out after ${timeoutMs}ms`)), timeoutMs);
    }),
  ]).finally(() => {
    if (timer !== null) clearTimeout(timer);
  });
}

/**
 * Probes whether the offscreen document still responds to messages.
 *
 * @returns Whether a lightweight ping was answered within OFFSCREEN_HEALTH_CHECK_TIMEOUT_MS.
 */
async function isOffscreenResponsive(): Promise<boolean> {
  try {
    await withHardTimeout(
      new Promise<any>((resolve, reject) => {
        chrome.runtime.sendMessage(
          { type: 'OFFSCREEN_PING', target: 'offscreen', source: 'background', request: true },
          (res) => {
            if (chrome.runtime.lastError) {
              reject(new Error(chrome.runtime.lastError.message));
            } else {
              resolve(res);
            }
          }
        );
      }),
      OFFSCREEN_HEALTH_CHECK_TIMEOUT_MS,
      'Offscreen health check'
    );
    return true;
  } catch {
    return false;
  }
}

/**
 * Tears down and recreates the offscreen document after a detected hang.
 *
 * Chrome keeps reporting chrome.offscreen.hasDocument() === true for a renderer that
 * already died or wedged ("zombie offscreen", devlog 017), so a plain setup call would
 * never repair it. Closing the document first forces the next setup call to create a
 * fresh one.
 *
 * @returns A promise that resolves once a fresh offscreen document is ready.
 */
export async function recreateOffscreenDocument(): Promise<void> {
  try {
    if (await chrome.offscreen.hasDocument()) {
      console.warn('[Background] Offscreen document is unresponsive; closing it for a clean restart.');
      await chrome.offscreen.closeDocument();
    }
  } catch (err) {
    console.warn('[Background] Failed to close the unresponsive offscreen document:', err);
  }
  await new Promise((resolve) => setTimeout(resolve, OFFSCREEN_RECREATE_DELAY_MS));
  await setupOffscreenDocument('src/offscreen/offscreen.html');
  console.log('[Background] Offscreen document recreated after unresponsive state.');
}

/** Outcome of one `chrome.runtime.sendMessage` call, safe to await more than once. */
type SendOutcome = { status: 'ok'; value: any } | { status: 'error'; error: Error };

/**
 * Sends one message to the offscreen document, resolving to its outcome.
 *
 * Never rejects: the caller decides whether an error is retryable, and awaiting the same promise
 * from several wait slices must not produce unhandled rejections.
 *
 * @param message - The message object to send to the offscreen document.
 * @returns The response, or the error that prevented one.
 */
function sendOffscreenOnce(message: any): Promise<SendOutcome> {
  return new Promise<SendOutcome>((resolve) => {
    chrome.runtime.sendMessage({ ...message, target: 'offscreen', source: 'background', request: true }, (res) => {
      if (chrome.runtime.lastError) {
        resolve({ status: 'error', error: new Error(chrome.runtime.lastError.message) });
      } else if (res === undefined) {
        resolve({ status: 'error', error: new Error(`Offscreen returned no response for ${message.type}`) });
      } else {
        resolve({ status: 'ok', value: res });
      }
    });
  });
}

/**
 * Waits for an offscreen job response for as long as the job keeps reporting progress.
 *
 * Elapsed time alone cannot separate "a first-run job is fetching model weights" from "the job is
 * dead", so the wait is extended while progress events keep arriving, abandoned after
 * `stallTimeoutMs` of silence, and capped at `maxTotalMs` regardless.
 *
 * @param message - The job message to send to the offscreen document.
 * @param budget - Progress and ceiling rules for this wait.
 * @returns The offscreen response.
 * @throws Error when the job stalls, exceeds the ceiling, or fails.
 */
async function awaitJobResponse(message: any, budget: JobProgressBudget): Promise<any> {
  const startedAt = Date.now();
  let pending = sendOffscreenOnce(message);

  for (;;) {
    const outcome = await Promise.race<SendOutcome | null>([
      pending,
      new Promise<null>((resolve) => setTimeout(() => resolve(null), JOB_PROGRESS_SLICE_MS)),
    ]);

    if (outcome) {
      if (outcome.status === 'ok') return outcome.value;
      // The document may still be evaluating its bundle; give it the boot window like the
      // non-progress path does rather than failing the job on a cold start.
      if (outcome.error.message.includes('Receiving end does not exist')) {
        await new Promise((resolve) => setTimeout(resolve, OFFSCREEN_RETRY_INTERVAL_MS));
        pending = sendOffscreenOnce(message);
        continue;
      }
      throw outcome.error;
    }

    // A wait cannot be stalled by time that passed before it started. The activity stamp is shared,
    // so a job enqueued after a quiet period used to measure that silence as its own and abort on
    // the first slice: the browser log showed "no progress for 67s/231s" for jobs seconds old.
    const idleMs = Date.now() - Math.max(budget.readActivityAt(), startedAt);
    if (idleMs > budget.stallTimeoutMs) {
      throw new Error(
        `${message.type} made no progress for ${Math.round(idleMs / 1000)}s (stall limit ${Math.round(budget.stallTimeoutMs / 1000)}s)`
      );
    }
    if (Date.now() - startedAt > budget.maxTotalMs) {
      throw new Error(
        `${message.type} exceeded the ${Math.round(budget.maxTotalMs / 60000)} minute wait ceiling despite reporting progress`
      );
    }
  }
}

/**
 * Sends a message to the offscreen document, ensuring the document exists and retrying
 * if the offscreen document is still booting and evaluating its module bundle.
 *
 * Each attempt is bounded by a hard timer so a hung offscreen response cannot block
 * forever. When the overall budget expires, the document is probed: a genuinely dead
 * document is torn down and recreated so later jobs get a clean context instead of
 * failing against the same zombie forever.
 *
 * @param message - The message object to send to the offscreen document.
 * @param timeoutMs - Maximum milliseconds to wait for the message to be received. Not used when
 *   `progressBudget` is supplied: that wait is bounded by the budget instead.
 * @param progressBudget - When given, the wait follows reported job progress instead of elapsed
 *   time, so a first-run model download is not mistaken for a hung document.
 * @returns A promise resolving to the response from the offscreen document.
 */
export async function sendMessageToOffscreen(
  message: any,
  timeoutMs: number = 30000,
  progressBudget?: JobProgressBudget
): Promise<any> {
  await setupOffscreenDocument('src/offscreen/offscreen.html');

  if (progressBudget) {
    return awaitJobResponse(message, progressBudget);
  }

  const startTime = performance.now();

  while (performance.now() - startTime < timeoutMs) {
    const remainingMs = timeoutMs - (performance.now() - startTime);
    try {
      const response = await withHardTimeout(new Promise<any>((resolve, reject) => {
        chrome.runtime.sendMessage({ ...message, target: 'offscreen', source: 'background', request: true }, (res) => {
          if (chrome.runtime.lastError) {
            reject(new Error(chrome.runtime.lastError.message));
          } else if (res === undefined) {
            reject(new Error(`Offscreen returned no response for ${message.type}`));
          } else {
            resolve(res);
          }
        });
      }), remainingMs, `Message ${message.type} to offscreen`);
      return response;
    } catch (err: any) {
      // If the receiving end does not exist yet, the offscreen document is still evaluating scripts
      if (err?.message?.includes('Receiving end does not exist')) {
        await new Promise((resolve) => setTimeout(resolve, OFFSCREEN_RETRY_INTERVAL_MS));
        continue;
      }
      if (err?.message?.includes('timed out')) {
        // The document never answered within the budget: it either hung mid-job or died
        // while chrome.offscreen still reports it as alive. Probe it; only tear it down
        // when it is truly unresponsive, so a legitimately busy document is left alone
        // to finish its current work.
        if (!(await isOffscreenResponsive())) {
          await recreateOffscreenDocument();
        }
        throw err;
      }
      throw err;
    }
  }

  throw new Error(`Message ${message.type} to offscreen timed out after ${timeoutMs}ms`);
}

/**
 * Inserts the image URL into the Dexie queue as "queued" and triggers the queue loop.
 * 
 * @param {string} srcUrl - The URL of the image to queue.
 * @param {number} [tabId] - The ID of the tab that requested the translation (for returning result).
 * @param {boolean} [isBatch=false] - Whether this is a batch queue from the chapter scanner.
 * @param {number} [priority] - Higher runs first among queued jobs.
 * @param {boolean} [onScreen=false] - Whether the reader is looking at it.
 * @param {object} [strip] - The pictures that directly go on above and below it.
 * @returns {Promise<QueueAdmission>} Whether the request was queued, already in flight, or rejected.
 */
export async function queueTranslation(srcUrl: string, tabId?: number, isBatch = false, priority?: number, onScreen = false, strip?: { above?: unknown; below?: unknown }): Promise<QueueAdmission> {
  // Guard against duplicate queueing if a job for this URL is currently in flight.
  // Only actively-running jobs may be treated as stale, and only after the same
  // no-progress window reclaimStaleJobs uses: a 'queued' job can legitimately wait
  // minutes behind an active job (e.g. a first-run model download), so bypassing it
  // re-queued duplicates that each ran the full pipeline. Orphaned queued jobs are
  // recovered by resetOrphanedInFlightJobs() at service-worker startup instead.
  const inFlightJob = isGalleryPicture(srcUrl)
    ? await db.translationJobs.where('status').anyOf('queued', 'downloading', 'processing')
        .filter((job) => job.tabId === tabId && pictureKey(job.srcUrl ?? '') === pictureKey(srcUrl)).first()
    : srcUrl
    ? await db.translationJobs
        .where('srcUrl')
        .equals(srcUrl)
        .and((job) => ['queued', 'downloading', 'processing'].includes(job.status as string))
        .first()
    : null;
  const isStale = Boolean(inFlightJob)
    && inFlightJob!.status !== 'queued'
    && (Date.now() - inFlightJob!.timestamp > STALE_JOB_TIMEOUT_MS);

  // Queue capacity guard: interactive requests use the configured concurrency, the batch
  // panel gets its own larger cap. Both rules live in queueAdmission so callers can be told
  // what actually happened instead of assuming every request joined the queue.
  const stateData = await chrome.storage.local.get(STORAGE_KEYS.POPUP_STATE);
  const popupState = stateData[STORAGE_KEYS.POPUP_STATE] as PopupState | undefined;
  const maxQueueCapacity = resolveQueueCapacity(popupState?.concurrency, isBatch, isGalleryPicture(srcUrl), onScreen);
  const waiting = await db.translationJobs.where('status').equals('queued').toArray();
  const queuedCount = countCompeting(waiting, priority);
  const admission = classifyQueueAdmission({
    inFlight: Boolean(inFlightJob),
    inFlightIsStale: isStale,
    queuedCount,
    capacity: maxQueueCapacity,
  });

  if (admission.status === 'duplicate') {
    console.log('[Background] URL already in active processing. Skipping duplicate:', srcUrl);
    return admission;
  }
  if (admission.status === 'rejected') {
    console.warn(`[Background] Translation queue is at maximum capacity (${queuedCount}/${maxQueueCapacity}). Rejecting request:`, srcUrl);
    if (tabId) {
      chrome.tabs.sendMessage(tabId, {
        type: 'TRANSLATION_ERROR',
        payload: { originalUrl: srcUrl, error: admission.reason }
      }).catch(() => {});
    }
    return admission;
  }

  console.log('[Background] Queuing image URL:', srcUrl);
  const jobId = await db.translationJobs.add({
    timestamp: Date.now(),
    status: 'queued',
    srcUrl: srcUrl,
    tabId: tabId,
    ...(priority ? { priority } : {}),
    ...(isPictureAddress(strip?.above) ? { above: strip.above } : {}),
    ...(isPictureAddress(strip?.below) ? { below: strip.below } : {}),
  });
  await putOff(pickPutOffJobs(waiting, { priority, tabId }, maxQueueCapacity).map((job) => job.id!), tabId);
  // A page translated before is shown at once, without waiting for the pages in front of it.
  if ((RESULT_CACHE || isGalleryPicture(srcUrl)) && jobId !== undefined) prepareJobImage(jobId, srcUrl, tabId).catch(() => {});
  
  // The pictures of a strip are looked at together with their neighbours: a slow site is asked for them in time.
  if (!isBatch) for (const url of [strip?.above, strip?.below]) if (isPictureAddress(url)) pictures.beside(url, tabId).catch(() => {});

  // Kick off the queue processor
  processQueue();
  return admission;
}

/**
 * Takes pages out of the queue that the reader has left behind, and tells the page, which asks again when they are read.
 *
 * @param jobIds - Waiting jobs; one that has started meanwhile goes on.
 * @param tabId - Tab they belong to.
 */
async function putOff(jobIds: number[], tabId?: number): Promise<void> {
  if (jobIds.length === 0) return;
  const jobs = await db.transaction('rw', db.translationJobs, async () => {
    const waiting = (await db.translationJobs.bulkGet(jobIds)).filter((job) => job?.status === 'queued');
    await db.translationJobs.bulkDelete(waiting.map((job) => job!.id!));
    return waiting;
  });
  if (tabId !== undefined && jobs.length > 0) chrome.tabs.sendMessage(tabId, { type: 'PAGES_PUT_OFF', urls: jobs.map((job) => job!.srcUrl) }).catch(() => {});
}

/**
 * Queues a captured image (crop or screenshot) by saving its Blob to IndexedDB
 * and scheduling it in the background queue.
 * 
 * @param {string} requestId - Unique identifier for the capture session.
 * @param {string} dataUrl - Base64 data URL of the cropped screen area.
 * @param {number} [tabId] - ID of the tab that requested translation.
 * @returns {Promise<QueueAdmission>} Whether the capture was queued or rejected for capacity.
 */
async function queueCapturedTranslation(requestId: string, dataUrl: string, tabId?: number): Promise<QueueAdmission> {
  const response = await fetch(dataUrl);
  const blob = await response.blob();
  const srcUrl = `lat-capture:${requestId}`;

  const stateData = await chrome.storage.local.get(STORAGE_KEYS.POPUP_STATE);
  const popupState = stateData[STORAGE_KEYS.POPUP_STATE] as PopupState | undefined;
  const maxQueueCapacity = resolveQueueCapacity(popupState?.concurrency, false);
  const queuedCount = await db.translationJobs.where('status').equals('queued').count();
  const admission = classifyQueueAdmission({
    inFlight: false,
    inFlightIsStale: false,
    queuedCount,
    capacity: maxQueueCapacity,
  });
  if (admission.status === 'rejected') {
    console.warn(`[Background] Translation queue is at maximum capacity (${queuedCount}/${maxQueueCapacity}). Rejecting capture request:`, srcUrl);
    if (tabId) {
      chrome.tabs.sendMessage(tabId, {
        type: 'CAPTURE_TRANSLATION_ERROR',
        payload: { requestId, error: admission.reason }
      }).catch(() => {});
    }
    return admission;
  }

  console.log('[Background] Queuing captured screen area:', srcUrl);
  const jobId = (await db.translationJobs.add({
    timestamp: Date.now(),
    status: 'queued',
    srcUrl,
    tabId,
  })) as number;

  await db.images.add({
    jobId,
    rawImageBlob: blob,
  });

  processQueue();
  return admission;
}

/**
 * Checks the queue in Dexie and pulls the next image if under the concurrency limit.
 * 
 * @returns {Promise<void>}
 */
/**
 * Reports an involuntary job failure to the tab that requested it so its content script
 * can reset any pending translation UI (spinner, pinned overlay). Used when a job is
 * failed without a pipeline response: stale-slot reclamation and orphaned in-flight
 * resets. Delivery failures are swallowed because the tab may be gone or navigated away
 * by the time the job is reclaimed.
 *
 * @param job - The failed job carrying the requesting tab and the original image URL.
 * @param error - Human-readable failure reason surfaced to the user.
 * @returns Nothing.
 */
function notifyTabJobFailed(job: TranslationJob, error: string): void {
  if (!job.tabId || !job.srcUrl) return;
  if (job.srcUrl.startsWith('lat-capture:')) {
    const requestId = job.srcUrl.replace('lat-capture:', '');
    chrome.tabs.sendMessage(job.tabId, {
      type: 'CAPTURE_TRANSLATION_ERROR',
      payload: { requestId, error },
    }).catch(() => {});
    return;
  }
  chrome.tabs.sendMessage(job.tabId, {
    type: 'TRANSLATION_ERROR',
    payload: { originalUrl: job.srcUrl, error },
  }).catch(() => {});
}

/**
 * Announces a job's terminal status to every extension page.
 *
 * `chrome.tabs.sendMessage` only reaches content scripts in one tab, so it cannot keep an open
 * popup in sync with a job that finished elsewhere. The popup listens on the runtime channel; the
 * offscreen pipeline announces its completions on the same channel as `JOB_COMPLETED`/
 * `JOB_ERROR`, while the background owns the writes it makes itself (restart reset, stale-slot
 * reclamation, and a failed pipeline response).
 *
 * @param jobId - Translation job whose status changed.
 * @param status - New terminal status.
 * @returns Nothing.
 */
/** Terminal statuses already announced, so one job transition emits one event. */
const announcedJobStatuses = new Map<number, 'completed' | 'error'>();

/** Upper bound for the dedupe map; terminal statuses are never revisited. */
const MAX_ANNOUNCED_JOB_STATUSES = 64;

/**
 * Liveness signal while a job is fetching its source image, before the offscreen heartbeat exists.
 *
 * Sized like the offscreen `JOB_PROGRESS` interval (20s): comfortably inside the 2-minute reclaim
 * window, and it stops as soon as the offscreen document takes ownership of the job.
 */
const JOB_FETCH_HEARTBEAT_MS = 20_000;

/**
 * Announces a job's terminal status once, on the runtime channel every extension page receives.
 *
 * The offscreen pipeline already emits `JOB_COMPLETED`/`JOB_ERROR`, and the background relays
 * those into this event; its own terminal writes call it directly. Offscreen and background can
 * report the same transition back-to-back, so the map keeps the popup's refresh to one per job.
 *
 * @param jobId - Translation job whose status changed.
 * @param status - New terminal status.
 * @returns Nothing.
 */
function announceJobStatus(jobId: number, status: 'completed' | 'error'): void {
  if (announcedJobStatuses.get(jobId) === status) return;
  announcedJobStatuses.set(jobId, status);
  if (announcedJobStatuses.size > MAX_ANNOUNCED_JOB_STATUSES) {
    const oldest = announcedJobStatuses.keys().next().value;
    if (oldest !== undefined) announcedJobStatuses.delete(oldest);
  }
  try {
    chrome.runtime.sendMessage({
      type: 'JOB_STATUS_CHANGED',
      payload: { jobId, status },
    }).catch(() => {});
  } catch {
    // Extension contexts may be gone during teardown; the database already has the status.
  }
}

/**
 * Fails any job that has been sitting in an in-flight status ('processing'/'downloading')
 * longer than STALE_JOB_TIMEOUT_MS, so its concurrency slot is released.
 *
 * Such a job cannot genuinely still be tracked: the offscreen document that owned it is
 * gone (crash, GPU process reset, extension reload), and nothing will ever report its
 * result. The timeout is deliberately generous so a legitimately slow job -- a first run
 * that has to download OCR/LLM weights over a slow connection -- is never killed while it
 * is still making progress; job timestamps are refreshed on every status transition and
 * model-initialization event, so "stale" means no observable progress for the full window.
 * Reclaimed jobs also notify their requesting tab so the pending UI does not spin forever.
 *
 * @returns A promise that resolves once any stale jobs have been marked as errored.
 */
export async function reclaimStaleJobs(): Promise<void> {
  try {
    const cutoff = Date.now() - STALE_JOB_TIMEOUT_MS;
    const inFlight = await db.translationJobs
      .where('status')
      .anyOf(['processing', 'downloading'])
      .toArray();

    const dead = inFlight.filter((job) => {
      // A JOB_PROGRESS heartbeat is liveness evidence the row does not carry: only the in-memory
      // activity map sees it, while `timestamp` moves on status transitions and model-init events.
      // Without this, a healthy pipeline past the 2-minute window was reclaimed by the next
      // enqueue, and processQueue then dispatched a second pipeline while the first still ran.
      const lastSeenAt = Math.max(job.timestamp, jobActivityAtFor(job.id!));
      return lastSeenAt < cutoff;
    });
    for (const job of dead) {
      console.warn(
        `[Background] Reclaiming stale job ${job.id} (status '${job.status}', last touched ` +
        `${Math.round((Date.now() - Math.max(job.timestamp, jobActivityAtFor(job.id!))) / 1000)}s ago). ` +
        `Its owner is gone; freeing the slot.`
      );
      await db.translationJobs.update(job.id!, { status: 'error' });
      notifyTabJobFailed(job, 'Translation was interrupted because the processing context was lost.');
      announceJobStatus(job.id!, 'error');
    }
  } catch (err) {
    // Never let queue maintenance block actual work.
    console.error('[Background] Failed to reclaim stale jobs:', err);
  }
}

export async function processQueue() {
  if (isProcessingQueue) {
    isQueueAskedAgain = true;
    return;
  }
  isProcessingQueue = true;
  
  try {
    do {
      isQueueAskedAgain = false;
      await startNextPage();
    } while (isQueueAskedAgain);
  } catch (error) {
    console.error('[Background] Error inside processQueue loop:', error);
  } finally {
    isProcessingQueue = false;
  }
}

/** Gives the most urgent waiting page to the pipeline if the models are free. */
async function startNextPage(): Promise<void> {
  if (recoveries > 0) return; // the queue is asked again afterwards
  // Reclaim slots held by dead jobs before counting capacity.
  await reclaimStaleJobs();

  // Check how many are currently active
  const active = await db.translationJobs.where('status').anyOf(['downloading', 'processing']).primaryKeys() as number[];
  const withModels = active.filter((id) => !runs.get(id)?.isModelsFree).length;
  
  // Sequential Execution Guard:
  // WebGPU and ONNX Runtime Web JSEP strictly require serialized execution on the Offscreen thread.
  // Dispatching multiple tasks in parallel causes recursive WebGPU kernel invocation errors
  // (e.g. kernel "[Transpose] Transpose" is not allowed to be called recursively).
  // Therefore, exactly ONE page has the models at a time. Pages that only wait for the translator do not count.
  if (withModels >= 1 || active.length >= MAX_PAGES_AT_ONCE) {
    console.log(`[Background] Offscreen pipeline is busy (${active.length} running, ${withModels} with the models). Waiting...`);
    return;
  }
  
  // Pull the queued job the reader is looking at (Koharu surgery: images queued ahead of the
  // reader wait behind the visible one), otherwise the oldest.
  const queued = await db.translationJobs.where('status').equals('queued').toArray();
  const queuedJob = pickNextQueuedJob(queued);
  if (!queuedJob || !queuedJob.id || !queuedJob.srcUrl) return;
  
  // Update status to prevent other queue loops from grabbing it. The timestamp is
  // refreshed here so stale-job reclamation measures "last touched", not enqueue time.
  await db.translationJobs.update(queuedJob.id, { status: 'downloading', timestamp: Date.now() });
  
  processImageTranslation(queuedJob.id, queuedJob.srcUrl, queuedJob.tabId).catch(e => {
    console.error(`[Background] Unhandled error processing job ${queuedJob.id}:`, e);
  });
}

/** Pages in a row that brought the in-browser engine down (no memory for its models). */
let engineDownsInARow = 0;
/** After this many the waiting pages are given up as well; the reader's next click tries again. */
const MAX_ENGINE_DOWNS_IN_A_ROW = 2;

/** Tells the tab that asked for a page that it failed, in the shape its listener expects. */
function notifyJobFailed(tabId: number | undefined, srcUrl: string, error: string): void {
  if (!tabId) return;
  chrome.tabs.sendMessage(tabId, srcUrl.startsWith('lat-capture:')
    ? { type: 'CAPTURE_TRANSLATION_ERROR', payload: { requestId: srcUrl.replace('lat-capture:', ''), error } }
    : { type: 'TRANSLATION_ERROR', payload: { originalUrl: srcUrl, error } }).catch(() => {});
}

/** Gives up every page that still waits. */
async function failQueuedJobs(error: string): Promise<void> {
  for (const job of await db.translationJobs.where('status').equals('queued').toArray()) {
    if (!job.id) continue;
    await db.translationJobs.update(job.id, { status: 'error' });
    announceJobStatus(job.id, 'error');
    notifyJobFailed(job.tabId, job.srcUrl ?? '', error);
  }
}

/**
 * Hands a recovered job's page to the tab that asked for it, in the same shape as a normal reply.
 *
 * The capture overlay listens for `CAPTURE_TRANSLATED` and the page listener for `IMAGE_TRANSLATED`,
 * so the message type has to match the request the job came from.
 *
 * @param tabId - Tab waiting for the result, if the job had one.
 * @param jobId - Job that finished.
 * @param srcUrl - Source URL the job was queued for.
 */
async function deliverRecoveredJob(
  tabId: number | undefined,
  jobId: number,
  srcUrl: string
): Promise<void> {
  // Nothing to deliver and nobody to deliver to: skip reading a multi-megabyte page for nothing.
  if (!tabId) return;
  const baked = await readBakedImageDataUrl(jobId);
  const isCapture = srcUrl.startsWith('lat-capture:');
  if (!baked) {
    // Without the delivered page there is nothing to hand over; say so instead of leaving the tab
    // spinning or showing a plate with the text erased.
    const message = {
      type: isCapture ? 'CAPTURE_TRANSLATION_ERROR' : 'TRANSLATION_ERROR',
      payload: isCapture
        ? { requestId: srcUrl.replace('lat-capture:', ''), error: MISSING_BAKED_PAGE_ERROR }
        : { originalUrl: srcUrl, error: MISSING_BAKED_PAGE_ERROR },
    };
    await chrome.tabs.sendMessage(tabId, message).catch(() => {});
    return;
  }
  const message = isCapture
    ? {
        type: 'CAPTURE_TRANSLATED',
        payload: { requestId: srcUrl.replace('lat-capture:', ''), jobId, bakedBase64: baked },
      }
    : {
        type: 'IMAGE_TRANSLATED',
        payload: { jobId, originalUrl: srcUrl, bakedBase64: baked },
      };
  await chrome.tabs.sendMessage(tabId, message).catch(() => {});
}

/**
 * Reads a finished job's translated image out of the database as a data URL.
 *
 * The offscreen document normally returns this base64 in its response. When that response is lost,
 * the image is already stored, so re-reading it is what makes the recovery visible to the user rather
 * than merely stopping the failure. Service workers have no `FileReader`, hence the manual encoding.
 *
 * @param jobId - Job whose translated image should be read.
 * @returns Data URL, or null when the job has no stored image yet.
 */
async function readBakedImageDataUrl(jobId: number): Promise<string | null> {
  try {
    const image = await db.images.where({ jobId }).first();
    // `translatedImageBlob` is the inpainted plate with the text removed; handing that to the page
    // would clear its spinner and show erased bubbles. Only the baked page is a delivery.
    const blob = image?.bakedImageBlob;
    if (!blob) return null;
    const bytes = new Uint8Array(await blob.arrayBuffer());
    let binary = '';
    // Chunked so the argument list cannot overflow the stack on a large scan.
    const CHUNK = 0x8000;
    for (let index = 0; index < bytes.length; index += CHUNK) {
      binary += String.fromCharCode(...bytes.subarray(index, index + CHUNK));
    }
    return `data:${blob.type || 'image/png'};base64,${btoa(binary)}`;
  } catch (error) {
    console.warn(`[Background] Could not read the translated page for job ${jobId}:`, error);
    return null;
  }
}

/** Reported when a job finished but the page it produced was not stored. */
const MISSING_BAKED_PAGE_ERROR = 'Translation finished but its page could not be recovered.';

let corsRuleCounter = 20000;

/** Longest wait for a tab to hand over one of its page blob: images. */
const PAGE_IMAGE_READ_TIMEOUT_MS = 20_000;

/** A blob: URL made by a web page (not by this extension): only that page can read it. */
function isPageBlobUrl(url: string): boolean {
  return url.startsWith('blob:') && !url.startsWith('blob:chrome-extension:');
}

/**
 * Gets a page blob: image from the tab that shows it. The service worker cannot fetch another
 * origin's blob: URLs, so the content script of the frame that owns the URL reads it.
 *
 * @param url - The page's blob: URL.
 * @param tabId - Tab that requested the translation.
 * @returns The image as a fetch Response.
 */
async function fetchPageBlobImage(url: string, tabId?: number): Promise<Response> {
  if (tabId == null) throw new Error('This page image (blob: URL) can only be read from its own tab.');
  const reply = await withHardTimeout(
    chrome.tabs.sendMessage(tabId, { type: 'READ_PAGE_IMAGE', target: 'content', source: 'background', request: true, payload: { url } }),
    PAGE_IMAGE_READ_TIMEOUT_MS,
    'Reading the page image from its tab'
  ) as { status?: string; dataUrl?: string; error?: string } | undefined;
  if (reply?.status !== 'success' || typeof reply.dataUrl !== 'string') {
    throw new Error(`Could not read the page image from its tab: ${reply?.error ?? 'no frame answered'}`);
  }
  return fetch(reply.dataUrl);
}

/**
 * Fetches a cross-origin image with dynamic Referer/Origin session rules
 * to bypass CDN anti-hotlinking protections (e.g. MangaDex, Kakao, Webtoon, Pixiv).
 */
async function fetchImageWithReferer(url: string, pageUrl?: string): Promise<Response> {
  if (!chrome.declarativeNetRequest?.updateSessionRules || !pageUrl || !/^https?:/.test(url)) {
    return fetch(url);
  }

  const ask = (referer: string, credentials?: RequestCredentials) => () => {
    const rule = buildRefererRule({ ruleId: ++corsRuleCounter, requestUrl: url, pageUrl: referer });
    // Without a parseable host there is no safe domain scope; fetch normally instead of
    // installing a catch-all rule that would rewrite unrelated requests.
    return rule ? fetchUnderRule(url, rule, credentials) : fetch(url);
  };
  const frame = frameOf(url);
  return askUntilGiven(url, [
    { name: 'page', ask: ask(pageUrl) },
    ...(frame ? [{ name: 'frame', ask: ask(frame, 'include') }] : []),
    { name: 'cookies', ask: ask(pageUrl, 'include') },
    { name: 'no referer', ask: () => fetchUnderRule(url, buildNoRefererRule(++corsRuleCounter, url), 'include') },
  ]);
}

/** Fetches a picture while a temporary rule sets what its request says about the page. */
async function fetchUnderRule(url: string, rule: chrome.declarativeNetRequest.Rule, credentials?: RequestCredentials): Promise<Response> {
  const ruleId = rule.id;
  const request = (): Promise<Response> => (credentials ? fetch(url, { credentials }) : fetch(url));

  try {
    // Clear any stale session rule left under this ID by an earlier service-worker
    // lifetime before registering: the module-level counter restarts at 20000 on every
    // SW respawn, and a rule whose cleanup missed (SW died between add and remove)
    // survives the restart, making addRules fail with a duplicate-ID error that would
    // break every subsequent CDN fetch until browser restart.
    await chrome.declarativeNetRequest.updateSessionRules({
      removeRuleIds: [ruleId],
      addRules: [rule],
    });
    return await request();
  } catch (error) {
    // A rejected rule must not take the image down with it: the fetch proceeds without
    // the Referer override and the failure stays in the log.
    console.warn('[Background] Failed to register the Referer rule; fetching without it:', error);
    return request();
  } finally {
    chrome.declarativeNetRequest.updateSessionRules({
      removeRuleIds: [ruleId],
    }).catch(() => {});
  }
}

/** Downloads a page; a gallery page that one host does not deliver is asked for at the others. */
async function fetchFromAnyServer(url: string, pageUrl?: string): Promise<Response> {
  const others = otherServers(url);
  for (const address of [url, ...others]) {
    try {
      const response = await fetchImageWithReferer(address, pageUrl);
      if (response.ok || address === others[others.length - 1] || others.length === 0) return response;
      console.warn(`[Background] ${address}: HTTP ${response.status}; trying another host.`);
    } catch (error) {
      if (others.length === 0 || address === others[others.length - 1]) throw error;
      console.warn(`[Background] ${address} did not answer; trying another host:`, error);
    }
  }
  throw new Error(`No host delivered ${url}`);
}

const isPictureAddress = (url: unknown): url is string => typeof url === 'string' && /^(https?|blob):/.test(url);

/** Asks the tab which of these pictures directly follow each other. Pages without strips do not answer. */
async function neighboursInTab(urls: string[], tabId?: number): Promise<Record<string, { above?: string; below?: string }>> {
  if (tabId === undefined) return {};
  const answer = Promise.resolve(chrome.tabs.sendMessage(tabId, { type: 'PAGE_NEIGHBOURS', target: 'content', source: 'background', request: true, payload: { urls } }))
    .then((reply) => reply?.neighbours ?? {}, () => ({}));
  return Promise.race([answer, new Promise<Record<string, never>>((resolve) => setTimeout(() => resolve({}), 1000))]);
}

/** Downloads a picture of a tab. */
async function downloadPicture(url: string, tabId?: number): Promise<Blob> {
  let pageUrl: string | undefined;
  if (tabId) {
    try {
      pageUrl = (await chrome.tabs.get(tabId)).url;
    } catch {
      pageUrl = undefined;
    }
  }
  const response = isPageBlobUrl(url)
    ? await fetchPageBlobImage(url, tabId)
    : await fetchFromAnyServer(url, pageUrl);
  if (!response.ok) {
    throw new Error(`HTTP error! status: ${response.status}`);
  }
  return response.blob();
}

const pictures = new PictureStore(downloadPicture);

/** Pictures of jobs, downloaded once however often they are asked for ('shown': a finished page was delivered instead). */
const jobImages = new Map<number, Promise<'ready' | 'shown'>>();
const MAX_JOB_IMAGES = 200;

function prepareJobImage(jobId: number, srcUrl: string, tabId?: number): Promise<'ready' | 'shown'> {
  let work = jobImages.get(jobId);
  if (!work) {
    work = loadJobImage(jobId, srcUrl, tabId);
    jobImages.set(jobId, work);
    work.catch(() => jobImages.delete(jobId)); // the job's own turn tries again
    if (jobImages.size > MAX_JOB_IMAGES) jobImages.delete(jobImages.keys().next().value!);
  }
  return work;
}

/**
 * Delivers the page from the history if the same picture was translated with the same settings, and drops the job.
 *
 * @param picture - What identifies the page: its bytes, or its address where that never changes.
 * @returns Whether it was delivered.
 */
async function showFinishedPage(jobId: number, srcUrl: string, picture: Blob, tabId?: number): Promise<boolean> {
  const data = await chrome.storage.local.get(STORAGE_KEYS.POPUP_STATE);
  const signature = settingsSignature(data[STORAGE_KEYS.POPUP_STATE] as PopupState | undefined, chrome.runtime.getManifest().version);
  const contentKey = await pageKey(picture, signature);
  const finished = tabId ? await findFinishedPage(contentKey, jobId) : null;
  if (!finished) {
    await db.translationJobs.update(jobId, { contentKey });
    return false;
  }
  await chrome.tabs.sendMessage(tabId!, {
    type: 'IMAGE_TRANSLATED',
    payload: { jobId: finished.jobId, originalUrl: srcUrl, bakedBase64: await blobToDataUrl(finished.picture) },
  }).catch(() => {});
  await db.translationJobs.delete(jobId);
  console.log(`[Background] Page of job ${jobId} was translated before (job ${finished.jobId}).`);
  return true;
}

/** Pages fetched for jobs that have not started yet; a restarted background finds them in the database instead. */
const fetchedPages = new Map<number, Blob>();

async function loadJobImage(jobId: number, srcUrl: string, tabId?: number): Promise<'ready' | 'shown'> {
  const existingImage = await db.images.where('jobId').equals(jobId).first();
  if (!existingImage) {
    // The history only saves time: when it cannot be read, the page is translated like any other.
    const isShownFromHistory = (picture: Blob): Promise<boolean> => showFinishedPage(jobId, srcUrl, picture, tabId).catch((error) => {
      console.warn(`[Background] Could not look up job ${jobId} in the history:`, error);
      return false;
    });
    // The address of a gallery page always stands for the same picture: a finished one need not be downloaded again.
    if (isGalleryPicture(srcUrl) && await isShownFromHistory(new Blob([pictureKey(srcUrl)]))) return 'shown';
    console.log(`[Background] Fetching image for job ${jobId} from URL: ${srcUrl}`);
    const blob = await pictures.own(srcUrl, tabId);
    if (RESULT_CACHE && !isGalleryPicture(srcUrl) && await isShownFromHistory(blob)) return 'shown';
    
    console.log(`[Background] Saving blob for job ${jobId} to IndexedDB...`);
    const stored = db.images.add({
      jobId: jobId,
      rawImageBlob: blob
    });
    // The page goes to the pipeline directly (pageHandoff.ts); storing it goes on meanwhile.
    fetchedPages.set(jobId, blob);
    while (fetchedPages.size > 40) fetchedPages.delete(fetchedPages.keys().next().value!); // jobs taken off the queue
    void Promise.resolve(stored).catch((error) => console.warn(`[Background] Could not store the page of job ${jobId}:`, error));
  }
  return 'ready';
}

/**
 * Handles fetching, storing, and triggering processing for an image translation job.
 * 
 * @param {number} jobId - The ID of the queued translation job.
 * @param {string} srcUrl - The URL of the image to fetch and process.
 * @param {number} tabId - The ID of the tab that requested the translation.
 * @returns {Promise<void>} Resolves when the image is successfully saved to the database and the processing task is queued.
 * @throws {Error} Throws an error if the image fetch fails or database write fails.
 */
async function processImageTranslation(jobId: number, srcUrl: string, tabId?: number) {
  let fetchHeartbeat: ReturnType<typeof setInterval> | undefined;
  /** The 'processing' mark, written while the page is already on its way; the final status is written after it. */
  let marked: Promise<unknown> = Promise.resolve();
  const run: PageRun = { isModelsFree: false, document: documentNumber };
  runs.set(jobId, run);
  try {
    // The offscreen JOB_PROGRESS heartbeat only starts when PROCESS_JOB arrives. Until then a
    // slow CDN fetch is invisible to reclaim, which would mark a healthy `downloading` job error
    // and let processQueue dispatch a second pipeline. Keep this job's activity current here.
    noteJobActivity(jobId);
    fetchHeartbeat = setInterval(() => noteJobActivity(jobId), JOB_FETCH_HEARTBEAT_MS);
    // The offscreen document has no `chrome.storage` (measured: undefined there), so a debug flag
    // has to travel with the job instead of being read on the other side.
    const auditSettingPromise = chrome.storage.local
      .get(STORAGE_KEYS.DEBUG_PIPELINE_AUDIT)
      .catch(() => ({}) as Record<string, unknown>);
    const place = db.translationJobs.get(jobId).then((job) => {
      for (const url of [job?.above, job?.below]) if (url) pictures.beside(url, tabId).catch(() => {}); // asked for soon
      return { above: job?.above, below: job?.below };
    });
    if (await prepareJobImage(jobId, srcUrl, tabId) === 'shown') {
      forgetJobActivity(jobId);
      processQueue();
      return;
    }

    // Mark 'processing' and refresh the staleness heartbeat before handing the job to the
    // offscreen document, so reclamation measures from the moment work actually starts. Not waited for: it queues
    // behind the page being stored (40 to 140 ms), and until then the job counts as downloading, which is just as busy.
    marked = Promise.resolve(db.translationJobs.update(jobId, { status: 'processing', timestamp: Date.now() }))
      .catch((error) => console.warn(`[Background] Could not mark job ${jobId} as processing:`, error));

    const { above, below } = await place;

    // Route the Job ID to the Offscreen Document to begin processing with a timeout guard
    const auditSetting = await auditSettingPromise;
    const page = fetchedPages.get(jobId);
    fetchedPages.delete(jobId);
    const message: ProcessJobMessage = {
      type: 'PROCESS_JOB',
      payload: {
        jobId: jobId,
        debugPipelineAudit: auditSetting[STORAGE_KEYS.DEBUG_PIPELINE_AUDIT] === true,
        ...(page && handPageOver(jobId, page) ? { handedOver: true } : {}),
        ...(above || below ? { strip: { url: srcUrl, above, below } } : {}),
      }
    };
    
    // The offscreen document's own heartbeat owns liveness from here.
    if (fetchHeartbeat) {
      clearInterval(fetchHeartbeat);
      fetchHeartbeat = undefined;
    }

    console.log(`[Background] Routing task ${jobId} to Offscreen Document...`);
    const offscreenResponse = await sendMessageToOffscreen(
      message,
      JOB_STALL_TIMEOUT_MS,
      buildJobWaitBudget(jobId, JOB_STALL_TIMEOUT_MS, MAX_JOB_WAIT_MS, jobActivityAtFor)
    ).finally(() => forgetJobActivity(jobId));
    
    console.log(`[Background] Offscreen completed job ${jobId} with status:`, offscreenResponse?.status);
    
    if (offscreenResponse?.status === 'success' && offscreenResponse?.bakedBase64) {
      // The page goes to its tab first; the bookkeeping follows.
      if (tabId) {
        if (srcUrl.startsWith('lat-capture:')) {
          const requestId = srcUrl.replace('lat-capture:', '');
          console.log(`[Background] Sending CAPTURE_TRANSLATED to tab ${tabId} for request ${requestId}...`);
          chrome.tabs.sendMessage(tabId, {
            type: 'CAPTURE_TRANSLATED',
            payload: {
              requestId,
              jobId,
              bakedBase64: offscreenResponse.bakedBase64
            }
          }).catch(() => {});
        } else {
          console.log(`[Background] Sending IMAGE_TRANSLATED back to tab ${tabId}...`);
          chrome.tabs.sendMessage(tabId, {
            type: 'IMAGE_TRANSLATED',
            payload: {
              jobId,
              originalUrl: srcUrl,
              bakedBase64: offscreenResponse.bakedBase64
            }
          }).catch(() => {});
        }
      }
      await marked; // or a job that is done could stay 'processing' and hold up the queue
      await db.translationJobs.update(jobId, { status: 'completed' });
      announceJobStatus(jobId, 'completed');
      engineDownsInARow = 0;
    } else if (offscreenResponse?.status === 'error') {
      throw new Error(offscreenResponse.error || 'Offscreen translation pipeline failed');
    }
    
    // Trigger the queue to pull the next available image!
    processQueue();
    
  } catch (error) {
    recoveries++;
    let isSettled = false;
    try {
      isSettled = await recoverFrom(error, run, marked, jobId, srcUrl, tabId);
    } finally {
      recoveries--;
      // Trigger queue again so the next queued image can be processed immediately
      processQueue();
    }
    if (!isSettled) throw error;
  } finally {
    if (fetchHeartbeat) clearInterval(fetchHeartbeat);
    if (runs.get(jobId) === run) {
      runs.delete(jobId);
      // Covers a failure before the offscreen wait (its own finally normally clears this).
      forgetJobActivity(jobId);
    }
  }
}

/**
 * Deals with a page whose run ended in an error.
 *
 * @param error - What ended it.
 * @param run - The run.
 * @param marked - Settles once the job is marked as processing; its final status is written after that.
 * @returns Whether nothing is lost: the page was finished after all, or it is translated anew.
 */
async function recoverFrom(error: unknown, run: PageRun, marked: Promise<unknown>, jobId: number, srcUrl: string, tabId?: number): Promise<boolean> {
  const errorStr = error instanceof Error ? error.message : String(error);

  // The document went down while this page only waited for the translator: another page, or the lack of memory, is to
  // blame. It gets one more turn in a new document.
  if (run.isModelsFree && /message channel closed/i.test(errorStr) && !putBackJobs.has(jobId)) {
    putBackJobs.add(jobId);
    console.warn(`[Background] Job ${jobId} lost its document while it waited for the translator; it is translated anew.`);
    await marked;
    await replaceDocument(run.document).catch((recErr) => console.error('[Background] Failed to recreate Offscreen document:', recErr));
    await db.translationJobs.update(jobId, { status: 'queued', timestamp: Date.now() });
    return true;
  }

  // A wait that ended in "no progress" is not proof the job failed: the offscreen pipeline can
  // finish after the response channel is gone, and it writes its own terminal status. Asking the
  // database before overwriting turns a lost response into "already done" instead of an error the
  // UI then has to show and the user has to redo.
  if (/made no progress/i.test(errorStr)) {
    const finished = await db.translationJobs.get(jobId).catch(() => undefined);
    if (respectsFinishedJob(errorStr, finished?.status)) {
      console.warn(`[Background] Job ${jobId} finished in the offscreen document after its response was lost; delivering its page.`);
      await deliverRecoveredJob(tabId, jobId, srcUrl);
      return true;
    }
  }

  console.error(`[Background] Failed to process image for job ${jobId}:`, error);
  await marked;
  await db.translationJobs.update(jobId, { status: 'error' });
  announceJobStatus(jobId, 'error');

  // A timeout is not corruption: a first-run weight download legitimately outlives the job
  // budget, and recreating the document there would discard the partially loaded model and
  // restart the download from zero. Rebuild only when the document is also unresponsive.
  const isTimeout = /timed out|made no progress/i.test(errorStr);
  const isUnresponsive = isTimeout ? !(await isOffscreenResponsive()) : false;

  // Notify tab immediately so the user interface spinner unfreezes without delay
  const engineGone = isUnresponsive || isEngineGone(errorStr);
  notifyJobFailed(tabId, srcUrl, engineGone ? ENGINE_DOWN_ERROR : errorStr);
  // Every page loads the models anew and brings the engine down again: that only makes the shortage worse.
  if (engineGone && ++engineDownsInARow >= MAX_ENGINE_DOWNS_IN_A_ROW) await failQueuedJobs(ENGINE_DOWN_ERROR);

  // Defensive Recovery: Detect if failure was a WebGPU / GPU device or critical pipeline corruption.
  // When WebGPU crashes or gets wedged mid-kernel, the Offscreen Document's WebGPU device state is
  // permanently corrupted. Automatically recreate the Offscreen Document so subsequent queued jobs
  // run against a clean, fresh GPU context rather than freezing or wedging the entire extension!
  // "message channel closed" means the job's response callback is gone while the job never
  // answered: the document crashed, or the pipeline was stuck on a promise that can never settle
  // (onnxruntime after a GPU out-of-memory) and Chrome garbage-collected it. That document still
  // holds the wedged GPU state and the dead job's heartbeat timer, so it is rebuilt as well.
  const isGpuOrPipelineCorruption = /recursively|MaxPool|ceil|device lost|Context Lost|OperationError|destroyed|pipeline failed|message channel closed/i.test(errorStr);
  if (isGpuOrPipelineCorruption || isUnresponsive) {
    console.warn(`[Background] Detected critical WebGPU/Offscreen corruption ("${errorStr}"). Recreating Offscreen document for clean recovery...`);
    try {
      await replaceDocument(run.document);
    } catch (recErr) {
      console.error('[Background] Failed to recreate Offscreen document during crash recovery:', recErr);
    }
  }
  return false;
}
