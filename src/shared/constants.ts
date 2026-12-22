/**
 * Centralized constants for Lat extension.
 */

/**
 * Single Source of Truth for chrome.storage.local keys across all extension contexts
 * (Background Service Worker, Popup, Offscreen Document, Content Scripts).
 */
export const STORAGE_KEYS = {
  POPUP_STATE: 'popupState',
  WEBGPU_SUPPORTED: 'hardware_webgpu_supported',
  ACTIVE_COLOR_ID: 'activeColorId',
  /** Set to true to log one line per OCR block in the pipeline stage audit (debugging aid). */
  DEBUG_PIPELINE_AUDIT: 'lat_debug_pipeline_audit',
} as const;

export type StorageKey = (typeof STORAGE_KEYS)[keyof typeof STORAGE_KEYS];

/**
 * CacheStorage cache names WebLLM writes model artifacts into.
 *
 * The scope string is used verbatim as the cache name by WebLLM's `createScopedArtifactCache`.
 * Single source of truth for deletion; the names are part of the library's on-disk contract.
 */
export const WEBLLM_CACHE_SCOPES = ['webllm/model', 'webllm/config', 'webllm/wasm'] as const;

/** One of the CacheStorage cache names WebLLM owns. */
export type WebLlmCacheScope = (typeof WEBLLM_CACHE_SCOPES)[number];

/**
 * Canonical Typesetting Modes of the pipeline.
 * Derived from Single Source of Truth as per AGENTS.md rules.
 */
export const TYPESET_MODES = ['contour', 'balloon', 'simple'] as const;
export type TypesetMode = (typeof TYPESET_MODES)[number];
export const DEFAULT_TYPESET_MODE: TypesetMode = 'contour';

/**
 * Modes that cannot fit anything without a detected bubble chamber polygon. Region text that
 * never had a bubble contour (captions, narration, free text) must not be offered these.
 */
export const CONTOUR_REQUIRED_TYPESET_MODES = ['contour'] as const satisfies readonly TypesetMode[];

/**
 * Lists the typeset modes an object may use, derived from the canonical {@link TYPESET_MODES}
 * catalog so the UI, the editing fallback and any future consumer cannot drift apart.
 *
 * @param hasBubbleContour - Whether the object carries detected bubble contour evidence.
 * @returns Canonical modes this object can actually fit with.
 */
export function availableTypesetModes(hasBubbleContour: boolean): TypesetMode[] {
  if (hasBubbleContour) return [...TYPESET_MODES];
  return TYPESET_MODES.filter(
    (mode) => !(CONTOUR_REQUIRED_TYPESET_MODES as readonly TypesetMode[]).includes(mode)
  );
}
