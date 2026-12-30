/**
 * Shared message types between Content, Background, and Offscreen contexts.
 */
import { DEFAULT_OCR_TIER_ID } from './ocrTiers';
import { COMIC_FONT_PRESET_ID } from './renderFontPresets';
import { DEFAULT_BUBBLE_MODE } from './bubbleTiers';
import { DEFAULT_SFX_POLICY, type SfxPolicyId } from './sfx/sfxPolicy';
export type MessageType = 
  | 'TRANSLATE_IMAGE'    // Content -> Background
  | 'PROCESS_JOB'        // Background -> Offscreen (job queue dispatch)
  | 'JOB_COMPLETED'      // Offscreen -> Background/App (job queue completion)
  | 'JOB_ERROR'          // Offscreen -> Background/App (job queue failure)
  | 'IMAGE_TRANSLATED'   // Background -> Content (finished page bitmap)
  | 'PROCESS_PROJECT'    // Background -> Offscreen
  | 'PROCESS_COMPLETE'   // Offscreen -> Background
  | 'PROCESS_ERROR'      // Offscreen -> Background
  | 'START_MODEL_DOWNLOAD' // Popup -> Background -> Offscreen
  | 'DELETE_MODEL'         // Popup -> Background -> Offscreen
  | 'MODEL_DELETED'        // Offscreen -> (Popup & Background)
  | 'MODEL_DOWNLOAD_PROGRESS' // Offscreen -> (Popup & Background)
  | 'MODEL_DOWNLOAD_ERROR' // Offscreen -> (Popup & Background)
  | 'GET_ACTIVE_DOWNLOADS' // Popup -> Background -> Offscreen
  | 'CHECK_MODEL_STATUS'   // Popup -> Background -> Offscreen
  | 'GET_MODEL_STATUSES'   // Popup -> Background -> Offscreen
  | 'CHECK_WEBGPU_SUPPORT' // Popup -> Background -> Offscreen
  | 'PRELOAD_ACTIVE_ENGINE' // Background -> Offscreen
  | 'JOB_MODELS_FREE' // Offscreen -> Background: only the translator still works on this page, the next one may start
  | 'PRIORITIZE_IMAGES' // Content -> Background: pages in the order in which the reader will need them
  | 'PAGES_PUT_OFF' // Background -> Content: pages left behind that lost their place in the queue to more urgent ones
  | 'NATIVE_WAKE' // Content -> Background (native variant: a page is about to be needed)
  | 'WARM_PIPELINE' // Content -> Background -> Offscreen (Koharu surgery: load models before the first page)
  | 'START_AREA_SELECTION' // Popup/Background -> Content
  | 'CAPTURE_VISIBLE_TAB' // Content -> Background
  | 'TRANSLATE_CAPTURED_IMAGE' // Content -> Background
  | 'CAPTURE_TRANSLATED' // Background -> Content
  | 'CAPTURE_TRANSLATION_ERROR'; // Background -> Content

export interface TranslateImageMessage {
  type: 'TRANSLATE_IMAGE';
  url: string;
}

/** A picture of a strip and the ones that directly go on above and below it. */
export interface StripPlace { url: string; above?: string; below?: string }

export interface ProcessJobMessage {
  type: 'PROCESS_JOB';
  payload: {
    jobId: number;
    /** Set when the pipeline stage audit is enabled; the offscreen document cannot read storage. */
    debugPipelineAudit?: boolean;
    /** The page is on its way through the page channel (pageHandoff.ts); without it, it is in the database. */
    handedOver?: boolean;
    /** Set for a picture of a strip (pageSeams.ts). */
    strip?: StripPlace;
  };
}

export type ModelInitializationPhase = 'started' | 'finished';
export type ModelInitializationStage = 'ocr' | 'inpaint' | 'translation' | 'bubble' | 'color';

export interface ModelInitializationMessage {
  type: 'MODEL_INITIALIZATION';
  target: 'background' | 'content';
  source: 'offscreen' | 'background';
  event: true;
  payload: {
    jobId?: number;
    requestId?: string;
    originalUrl?: string;
    phase: ModelInitializationPhase;
    stage?: ModelInitializationStage;
    modelName?: string;
  };
}

export interface ImageTranslatedMessage {
  type: 'IMAGE_TRANSLATED';
  payload: {
    jobId?: number;
    originalUrl: string;
    bakedBase64: string;
  };
}
export type RuntimeMessageTarget = 'background' | 'offscreen';
export type RuntimeMessageSource = 'popup' | 'background' | 'offscreen' | 'content';

export type ModelCategory = 'translation' | 'inpaint' | 'ocr' | 'bubble' | 'color';

export interface ViewportSelection {
  left: number;
  top: number;
  width: number;
  height: number;
}

export type CropStatus = 'draft' | 'capturing' | 'translating' | 'completed' | 'failed';

/**
 * A manual crop window rendered by the content overlay.
 *
 * `left`/`top` are viewport CSS pixels (screen-pinned, Xnip-style): the window
 * stays at the exact on-screen location when the page scrolls and only moves
 * when the user drags it. They are never derived from document scroll offsets.
 */
export interface CropOverlayItem {
  id: string;
  sourceKey: string;
  left: number;
  top: number;
  width: number;
  height: number;
  originalDataUrl: string;
  translatedDataUrl?: string;
  jobId?: number;
  status: CropStatus;
  showOriginal: boolean;
  error?: string;
}

export interface RuntimeMessageRoute {
  target?: RuntimeMessageTarget;
  source?: RuntimeMessageSource;
  request?: true;
}

export interface StartModelDownloadMessage extends RuntimeMessageRoute {
  type: 'START_MODEL_DOWNLOAD';
  payload: {
    modelId: string;
    category: ModelCategory;
  };
}

export interface ModelDownloadProgressMessage {
  type: 'MODEL_DOWNLOAD_PROGRESS';
  payload: {
    modelId: string;
    progress: number; // 0 to 1
    status?: string; // Optional text like "Downloading weights..."
  };
}

export interface ModelDownloadErrorMessage {
  type: 'MODEL_DOWNLOAD_ERROR';
  payload: {
    modelId: string;
    error: string;
  };
}

export interface CheckModelStatusMessage {
  type: 'CHECK_MODEL_STATUS';
  payload: {
    modelId: string;
  };
}

/** Popup request to delete one downloaded local model. */
export interface DeleteModelMessage {
  /** Message discriminator. */
  type: 'DELETE_MODEL';
  /** Deletion target. */
  payload: {
    /** Registry id of the model to delete. */
    modelId: string;
    /** Model family selecting its cache and lifecycle manager. */
    category?: ModelCategory;
  };
}

/** Offscreen broadcast reporting a completed deletion and its shared-file casualties. */
export interface ModelDeletedMessage {
  /** Message discriminator. */
  type: 'MODEL_DELETED';
  /** Deletion outcome. */
  payload: {
    /** Registry id of the model that was deleted. */
    modelId: string;
    /** Registry ids that shared the deleted model's files and are therefore gone too. */
    alsoRemoved: string[];
  };
}

export interface GetActiveDownloadsMessage {
  type: 'GET_ACTIVE_DOWNLOADS';
}

export interface PreloadActiveEngineMessage {
  type: 'PRELOAD_ACTIVE_ENGINE';
}

export interface CustomApiConfig {
  id: string;
  provider: 'openai' | 'openai-compatible' | 'gemini' | 'claude' | 'deepl';
  modelName: string;
  apiKey: string;
  baseUrl?: string; // Optional for openAI-compatible
  customPrompt?: string; // Optional per-API system prompt override (max 4,000 chars)
  /**
   * Requested structured-output tier. Absent means "detect from the provider host"
   * (`detectStructuredOutputMode`), so configurations saved before this field existed
   * keep working without a migration.
   */
  outputMode?: StructuredOutputModeId;
}

import type { StructuredOutputModeId } from './customApi';
import type { RenderFontPresetId } from './renderFontPresets';
import type { GlossaryEntry } from './glossary';
import type { ColorTierId } from './colorTiers';

export type BubbleDetectionMode = 'off' | 'heuristic' | 'neural';
export type HistoryRetentionPeriod = '1day' | '1week' | '1month' | 'never';

/** Custom CSS image selector rule for tricky or non-standard manga reader sites. */
export interface SiteSelectorRule {
  domain: string;
  selector: string;
  enabled: boolean;
}

export interface PopupState {
  isExtensionEnabled: boolean;
  isAuto: boolean;
  manualMode: 'hover' | 'persistent';
  concurrency: number;
  isDark: boolean;
  sourceLang: string;
  targetLang: string;
  activeEngineId: string;
  activeInpaintId: string;
  activeColorId?: ColorTierId | string;
  activeOcrId: string;
  renderFontPresetId: RenderFontPresetId;
  renderFontBold: boolean;
  renderFontItalic?: boolean;
  renderFontStrokeDisabled?: boolean;
  renderFontAlignment?: 'auto' | 'left' | 'center' | 'right';
  renderFontMinSize?: number;
  bubbleMode: BubbleDetectionMode;
  /** How sound-effect lettering is handled; see `SFX_POLICIES`. */
  sfxPolicy: SfxPolicyId;
  historyRetention: HistoryRetentionPeriod;
  customPrompt?: string; // Optional global prompt for translation tone (max 250 chars)
  glossaryEnabled: boolean;
  glossaryEntries: GlossaryEntry[];
  disabledDomains: string[];
  siteRules: SiteSelectorRule[];
  fallbackChain: string[];
  customApis: CustomApiConfig[];
  webgpuSupported: boolean | null;
  webgpuMaster: boolean;
  webgpuOverrides: {
    llm: boolean;
    inpaint: boolean;
    ocr: boolean;
    bubble: boolean;
    color: boolean;
  };
}

export const DEFAULT_POPUP_STATE: PopupState = {
  isExtensionEnabled: true,
  isAuto: false,
  manualMode: 'hover',
  concurrency: 1,
  isDark: false,
  sourceLang: 'auto',
  targetLang: 'en',
  activeEngineId: 'gg-translate',
  activeInpaintId: 'lama-koharu', // Koharu surgery
  activeColorId: 'none',
  activeOcrId: DEFAULT_OCR_TIER_ID,
  renderFontPresetId: COMIC_FONT_PRESET_ID,
  renderFontBold: false,
  renderFontItalic: false,
  renderFontStrokeDisabled: false,
  renderFontAlignment: 'auto',
  renderFontMinSize: 6,
  bubbleMode: DEFAULT_BUBBLE_MODE,
  sfxPolicy: DEFAULT_SFX_POLICY,
  historyRetention: '1week',
  customPrompt: '',
  glossaryEnabled: false,
  glossaryEntries: [],
  disabledDomains: [],
  siteRules: [],
  fallbackChain: [],
  customApis: [],
  webgpuSupported: null,
  webgpuMaster: true,
  webgpuOverrides: {
    llm: true,
    inpaint: true,
    ocr: true,
    bubble: true,
    color: true,
  }
};
