import { db } from '../db';
import type { PopupState } from '../shared/types';

/**
 * Finds a page that was already translated with the same settings.
 *
 * The key is made from the picture's bytes, not its address: MANGA Plus and others give the same page a new blob:
 * address on every visit. Finished pages live in the history database, so they last as long as the history is kept.
 */
export function settingsSignature(state: PopupState | undefined, version: string): string {
  if (!state) return version;
  return JSON.stringify([
    version, state.sourceLang, state.targetLang, state.activeEngineId, state.activeInpaintId, state.activeColorId,
    state.activeOcrId, state.renderFontPresetId, state.renderFontBold, state.renderFontItalic, state.renderFontStrokeDisabled,
    state.renderFontAlignment, state.renderFontMinSize, state.bubbleMode, state.sfxPolicy, state.customPrompt,
    state.glossaryEnabled ? state.glossaryEntries : [], state.fallbackChain,
    (state.customApis ?? []).map(({ id, provider, modelName, baseUrl, customPrompt }) => [id, provider, modelName, baseUrl, customPrompt]),
  ]);
}

/** @returns Hex SHA-256 of the settings and the picture's bytes. */
export async function pageKey(picture: Blob, signature: string): Promise<string> {
  const head = new TextEncoder().encode(`${signature}\n`);
  const bytes = new Uint8Array(await picture.arrayBuffer());
  const all = new Uint8Array(head.length + bytes.length);
  all.set(head); all.set(bytes, head.length);
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', all));
  return Array.from(digest, (b) => b.toString(16).padStart(2, '0')).join('');
}

/** @returns The newest finished job with this key and its picture, or null. */
export async function findFinishedPage(key: string, exceptJobId: number): Promise<{ jobId: number; picture: Blob } | null> {
  const jobs = await db.translationJobs.where('contentKey').equals(key)
    .filter((job) => job.status === 'completed' && job.id !== exceptJobId).toArray();
  for (const job of jobs.reverse()) {
    const picture = (await db.images.where('jobId').equals(job.id!).first())?.bakedImageBlob;
    if (picture) return { jobId: job.id!, picture };
  }
  return null;
}
