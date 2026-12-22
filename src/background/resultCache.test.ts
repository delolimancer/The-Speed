import { describe, expect, it } from 'vitest';
import { DEFAULT_POPUP_STATE, type PopupState } from '../shared/types';
import { pageKey, settingsSignature } from './resultCache';

const state = (change: Partial<PopupState>): PopupState => ({ ...DEFAULT_POPUP_STATE, ...change });
const api = { id: 'a', provider: 'deepl', modelName: 'deepl', apiKey: 'SECRET-1' } as PopupState['customApis'][number];

describe('result cache key', () => {
  it('changes with everything that changes the picture, not with interface settings or keys', () => {
    const base = settingsSignature(state({ customApis: [api] }), '1');
    expect(settingsSignature(state({ customApis: [api], targetLang: 'fr' }), '1')).not.toBe(base);
    expect(settingsSignature(state({ customApis: [api], activeEngineId: 'a' }), '1')).not.toBe(base);
    expect(settingsSignature(state({ customApis: [api] }), '2')).not.toBe(base);
    expect(settingsSignature(state({ customApis: [{ ...api, apiKey: 'SECRET-2' }], isDark: false, isAuto: true }), '1')).toBe(base);
    expect(base).not.toContain('SECRET');
  });

  it('depends on the bytes of the picture', async () => {
    const blob = (text: string) => ({ arrayBuffer: async () => new TextEncoder().encode(text).buffer }) as unknown as Blob;
    expect(await pageKey(blob('x'), 's')).toMatch(/^[0-9a-f]{64}$/);
    expect(await pageKey(blob('x'), 's')).toBe(await pageKey(blob('x'), 's'));
    expect(await pageKey(blob('y'), 's')).not.toBe(await pageKey(blob('x'), 's'));
  });
});
