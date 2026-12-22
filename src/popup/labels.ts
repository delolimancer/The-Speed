/** Names for what the shared catalogs list, and for the errors other parts of the extension report. */
import { LANGUAGES } from '../shared/utils/LanguageRegistry';
import { APP_NAME } from '../shared/brand';
import { isQueueFullError } from '../shared/translationErrors';
import type { SfxPolicyId } from '../shared/sfx/sfxPolicy';
import type { BubbleDetectionMode, CustomApiConfig } from '../shared/types';

const NAMED: Record<string, string> = { auto: 'Auto-detect', 'zh-CN': 'Chinese (Simplified)', 'zh-TW': 'Chinese (Traditional)' };
const regional = typeof Intl.DisplayNames === 'function' ? new Intl.DisplayNames(['en'], { type: 'language' }) : null;

/** @param id - Language code of the registry. @returns Its English name. */
export function languageName(id: string): string {
  return NAMED[id] ?? regional?.of(id) ?? LANGUAGES.find((l) => l.id === id)?.name ?? id;
}

const COMMON_SOURCES = ['auto', 'ja', 'ko', 'zh-CN', 'zh-TW', 'en'];
const COMMON_TARGETS = ['vi', 'en'];

/** @param side - Which end of the translation. @returns The usual languages, and the rest in alphabetical order. */
export function languageChoices(side: 'source' | 'target'): { common: string[]; rest: string[] } {
  const common = side === 'source' ? COMMON_SOURCES : COMMON_TARGETS;
  const rest = LANGUAGES.map((l) => l.id).filter((id) => id !== 'auto' && !common.includes(id))
    .sort((a, b) => languageName(a).localeCompare(languageName(b), 'en'));
  return { common, rest };
}

/** Name and note per model id; a model without an entry keeps the name of its catalog. */
export const MODEL_LABELS: Record<string, { name: string; note?: string }> = {
  'gg-translate': { name: 'Google Translate', note: 'Free, no key needed' },
  oneocr: { name: 'OneOCR', note: 'Built in, most accurate' },
  'v5-en-mobile': { name: 'PaddleOCR v5 for English' },
  'v3-japanese-mobile': { name: 'PaddleOCR v3 for Japanese' },
  none: { name: 'None' },
  simple: { name: 'Fill with background color', note: 'Fast, suits white bubbles' },
  'stroke-fill': { name: 'Fill the letters only', note: 'Covers just the strokes' },
  telea: { name: 'Blend in from the edges', note: 'Fast, suits gradients' },
  'lama-koharu': { name: 'LaMa Manga', note: 'Built in, redraws artwork best' },
  'lama-manga': { name: 'LaMa Manga Light' },
  aotgan: { name: 'AOT-GAN' },
  'manga-colorization-v2': { name: 'AI coloring', note: 'For black-and-white comics' },
};

export const BUBBLE_LABELS: Record<BubbleDetectionMode, { name: string; note: string }> = {
  neural: { name: 'AI model', note: 'Built in, follows the shape of each bubble' },
  heuristic: { name: 'White space', note: 'Fast, less reliable on busy artwork' },
  off: { name: 'Off', note: 'The translation stays within the original text box' },
};

export const SFX_LABELS: Record<SfxPolicyId, string> = { preserve: 'Keep', 'translate-plainly': 'Translate' };

const PROVIDERS: Record<CustomApiConfig['provider'], string> = { deepl: 'DeepL', openai: 'OpenAI', 'openai-compatible': 'OpenAI-compatible', gemini: 'Gemini', claude: 'Claude' };

/** @param api - A saved service. @returns What to call it. */
export function apiName(api: Pick<CustomApiConfig, 'provider' | 'modelName'>): string {
  return api.provider === 'deepl' ? api.modelName : `${api.modelName} (${PROVIDERS[api.provider]})`;
}
export const PROVIDER_CHOICES = (Object.keys(PROVIDERS) as CustomApiConfig['provider'][]).map((id) => ({ id, label: PROVIDERS[id] }));

/** @param error - Reason given by another part of the extension. @returns What happened and what to do. */
export function explain(error?: string | null): string {
  if (isQueueFullError(error)) return 'The queue is full. Wait for a few pages to finish, then try again.';
  if (/disabled/i.test(error ?? '')) return `${APP_NAME} is off on this site.`;
  if (/establish connection|receiving end/i.test(error ?? '')) return `${APP_NAME} cannot reach this page yet. Reload it, then try again.`;
  return error ? `Something went wrong: ${error}` : 'Something went wrong. Try again later.';
}
