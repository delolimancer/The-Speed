import { useState } from 'react';
import type { CustomApiConfig } from '../../shared/types';
import { detectStructuredOutputMode, supportsStructuredOutputSelection, validateCompatibleBaseUrl, type StructuredOutputModeId } from '../../shared/customApi';
import { PROVIDER_CHOICES } from '../labels';

const MAX_PROMPT = 4000;
const MODES: Record<StructuredOutputModeId, string> = { 'json-schema': 'JSON with a schema', 'json-object': 'Plain JSON', 'prompt-only': 'Instructions only' };
const MODEL_HINT: Partial<Record<CustomApiConfig['provider'], string>> = { openai: 'gpt-…', gemini: 'gemini-…', claude: 'claude-…', 'openai-compatible': 'model name from your provider' };

/** @param message - Why the service refused. @returns What the user can do about it. */
function explainRefusal(message: string): string {
  if (/\b(401|403)\b|unauthor|forbidden|invalid.*key/i.test(message)) return 'The service rejected this key. Check it and try again.';
  if (/\b456\b|quota/i.test(message)) return 'This key has used up its quota.';
  if (/response_format|json_schema|json_object|structured output/i.test(message)) return 'The service does not accept this response format. Choose "Plain JSON" or "Instructions only".';
  return `Could not connect: ${message}`;
}

/**
 * Adds a translation service, or changes a saved one, after trying it. The saved key is never put on the page.
 *
 * @param props - The service to change (none: a new one), and what to do at the end.
 * @returns The form.
 */
export default function ApiForm({ saved, onSave, onCancel }: { saved?: CustomApiConfig; onSave: (api: CustomApiConfig) => void; onCancel: () => void }) {
  const [provider, setProvider] = useState<CustomApiConfig['provider']>(saved?.provider ?? 'deepl');
  const [model, setModel] = useState(saved?.modelName ?? '');
  const [key, setKey] = useState('');
  const [baseUrl, setBaseUrl] = useState(saved?.baseUrl ?? '');
  const [prompt, setPrompt] = useState(saved?.customPrompt ?? '');
  const [mode, setMode] = useState<StructuredOutputModeId | ''>(saved?.outputMode ?? '');
  const [error, setError] = useState('');
  const [testing, setTesting] = useState(false);
  const deepl = provider === 'deepl';
  const hasModes = supportsStructuredOutputSelection(provider);
  const detected = detectStructuredOutputMode(provider, baseUrl);

  const save = async () => {
    const apiKey = key.trim() || saved?.apiKey;
    // DeepL has no models; its entry is named after the plan, which the key tells.
    const modelName = deepl ? (apiKey?.endsWith(':fx') ? 'DeepL Free' : 'DeepL Pro') : model.trim();
    if (!apiKey) return setError('Enter an API key.');
    if (!modelName) return setError('Enter a model name.');
    const address = provider === 'openai-compatible' ? validateCompatibleBaseUrl(baseUrl) : undefined;
    if (address?.error) return setError('The address must start with https:// (or http://localhost) and must not contain a password.');
    const customPrompt = prompt.trim().slice(0, MAX_PROMPT);
    const api: CustomApiConfig = {
      id: saved?.id ?? `api_${crypto.randomUUID()}`, provider, modelName, apiKey,
      ...(address?.normalized ? { baseUrl: address.normalized } : {}),
      ...(customPrompt && !deepl ? { customPrompt } : {}),
      ...(hasModes ? { outputMode: mode || detected } : {}),
    };
    setTesting(true); setError('');
    const r = await chrome.runtime.sendMessage({ type: 'VALIDATE_CUSTOM_API', target: 'background', source: 'popup', request: true, payload: { config: api } })
      .catch((e) => ({ status: 'error', error: e instanceof Error ? e.message : String(e) }));
    setTesting(false);
    if (r?.status === 'success') onSave(api);
    else setError(explainRefusal(r?.error || 'no answer'));
  };

  return (
    <form className="pad" onSubmit={(e) => { e.preventDefault(); void save(); }}>
      <label className="field"><span>Service</span>
        <select value={provider} disabled={testing} onChange={(e) => { setProvider(e.target.value as CustomApiConfig['provider']); setError(''); }}>
          {PROVIDER_CHOICES.map((p) => <option key={p.id} value={p.id}>{p.label}</option>)}
        </select>
      </label>
      {provider === 'openai-compatible' ? (
        <label className="field"><span>Address</span><input type="text" value={baseUrl} disabled={testing} placeholder="https://openrouter.ai/api/v1" onChange={(e) => setBaseUrl(e.target.value)} /></label>
      ) : null}
      {deepl ? null : <label className="field"><span>Model name</span><input type="text" value={model} disabled={testing} placeholder={MODEL_HINT[provider]} onChange={(e) => setModel(e.target.value)} /></label>}
      <label className="field"><span>API key</span>
        <input type="password" autoComplete="new-password" value={key} disabled={testing} placeholder={saved ? 'Leave empty to keep the saved key' : deepl ? 'Free keys end in :fx' : ''} onChange={(e) => setKey(e.target.value)} />
      </label>
      {hasModes ? (
        <label className="field"><span>Response format</span>
          <select value={mode} disabled={testing} onChange={(e) => { setMode(e.target.value as StructuredOutputModeId | ''); setError(''); }}>
            <option value="">Automatic ({MODES[detected]})</option>
            {(Object.keys(MODES) as StructuredOutputModeId[]).map((m) => <option key={m} value={m}>{MODES[m]}</option>)}
          </select>
        </label>
      ) : null}
      {deepl ? null : (
        <label className="field"><span>Extra instructions for this service (optional)</span>
          <textarea rows={3} value={prompt} maxLength={MAX_PROMPT} disabled={testing} onChange={(e) => setPrompt(e.target.value)} />
        </label>
      )}
      {error ? <p className="bad" role="alert">{error}</p> : null}
      <div className="pair">
        <button type="submit" className="btn main" disabled={testing}>{testing ? 'Testing…' : 'Test and save'}</button>
        <button type="button" className="btn" disabled={testing} onClick={onCancel}>Cancel</button>
      </div>
    </form>
  );
}
