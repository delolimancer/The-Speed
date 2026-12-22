/**
 * Koharu surgery: DeepL API translation (same request shape as Koharu's koharu-translator
 * remote/deepl.rs): POST {root}/v2/translate with repeated `text` form fields, `target_lang`,
 * optional `source_lang`, header `Authorization: DeepL-Auth-Key <key>`. Free-plan keys (suffix
 * ":fx") go to api-free.deepl.com, paid keys to api.deepl.com.
 *
 * The key is the one the user saved in the popup's Custom API manager (provider "DeepL"); it lives
 * in extension storage only and is sent to DeepL alone.
 */
import type { ITranslationEngine, TranslationOptions } from './BaseEngine';
import { translationRequestSent } from './preconnect';

const REQUEST_TIMEOUT_MS = 20_000;
/** DeepL accepts up to 50 texts per request. */
const MAX_TEXTS_PER_REQUEST = 50;
/** Request bodies are capped at 128 KiB; stay well below. */
const MAX_CHARS_PER_REQUEST = 60_000;

/** Lat language id -> DeepL target_lang. */
function deeplTargetLang(lang: string): string {
  const l = lang.toLowerCase();
  if (l === 'zh-cn' || l === 'zh' || l === 'zh-hans') return 'ZH-HANS';
  if (l === 'zh-tw' || l === 'zh-hant') return 'ZH-HANT';
  if (l === 'en' || l === 'en-us') return 'EN-US';
  if (l === 'en-gb') return 'EN-GB';
  if (l === 'pt' || l === 'pt-br') return 'PT-BR';
  if (l === 'pt-pt') return 'PT-PT';
  if (l === 'no' || l === 'nb') return 'NB';
  if (l === 'es-419') return 'ES-419';
  return l.split('-')[0].toUpperCase();
}

/** Lat language id -> DeepL source_lang (no regional variants), undefined for auto-detect. */
function deeplSourceLang(lang?: string): string | undefined {
  if (!lang || lang === 'auto') return undefined;
  const l = lang.toLowerCase();
  if (l === 'no' || l === 'nb') return 'NB';
  return l.split('-')[0].toUpperCase();
}

export function deeplApiRoot(apiKey: string): string {
  return apiKey.trim().endsWith(':fx') ? 'https://api-free.deepl.com' : 'https://api.deepl.com';
}

export class DeepLEngine implements ITranslationEngine {
  private readonly apiKey: string;

  constructor(apiKey: string) {
    this.apiKey = apiKey;
  }

  async init(): Promise<void> {
    if (!this.apiKey?.trim()) throw new Error('DeepL API key is missing.');
  }

  async translate(texts: string[], sourceLang?: string, targetLang: string = 'en', _options?: TranslationOptions): Promise<string[]> {
    if (!texts || texts.length === 0) return [];
    const results: string[] = new Array(texts.length);
    let batch: number[] = [];
    let chars = 0;
    const flush = async () => {
      if (batch.length === 0) return;
      const indices = batch;
      batch = [];
      chars = 0;
      const translated = await this.request(indices.map((i) => texts[i]), sourceLang, targetLang);
      indices.forEach((index, k) => {
        results[index] = translated[k] ?? texts[index];
      });
    };
    for (let i = 0; i < texts.length; i++) {
      const length = texts[i].length;
      if (batch.length > 0 && (batch.length >= MAX_TEXTS_PER_REQUEST || chars + length > MAX_CHARS_PER_REQUEST)) await flush();
      batch.push(i);
      chars += length;
    }
    await flush();
    return results;
  }

  private async request(texts: string[], sourceLang: string | undefined, targetLang: string): Promise<string[]> {
    const body = new URLSearchParams();
    for (const text of texts) body.append('text', text);
    body.append('target_lang', deeplTargetLang(targetLang));
    const source = deeplSourceLang(sourceLang);
    if (source) body.append('source_lang', source);
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    try {
      const request = fetch(`${deeplApiRoot(this.apiKey)}/v2/translate`, {
        method: 'POST',
        headers: {
          Authorization: `DeepL-Auth-Key ${this.apiKey.trim()}`,
          'Content-Type': 'application/x-www-form-urlencoded',
        },
        body,
        credentials: 'omit',
        signal: controller.signal,
      });
      translationRequestSent();
      const response = await request;
      if (!response.ok) {
        const detail = (await response.text().catch(() => '')).slice(0, 300);
        const reason =
          response.status === 403 ? 'the API key was rejected' :
          response.status === 456 ? 'the monthly character quota is used up' :
          response.status === 429 ? 'too many requests' : `HTTP ${response.status}`;
        throw new Error(`DeepL request failed: ${reason}${detail ? ` (${detail})` : ''}`);
      }
      const json = (await response.json()) as { translations?: { text: string }[] };
      const translations = json.translations ?? [];
      if (translations.length !== texts.length) {
        throw new Error(`DeepL returned ${translations.length} translation(s) for ${texts.length} text(s).`);
      }
      return translations.map((t) => t.text);
    } finally {
      clearTimeout(timeout);
    }
  }
}
