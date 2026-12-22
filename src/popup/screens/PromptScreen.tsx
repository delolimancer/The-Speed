import type { PopupState } from '../../shared/types';
import { Screen } from '../ui';

export const MAX_GLOBAL_CUSTOM_PROMPT_LENGTH = 250;
const SUGGESTIONS = [
  { label: 'Casual tone', text: 'Use natural, casual forms of address that fit how close the characters are.' },
  { label: 'Keep -san, -kun', text: 'Keep -san/-kun honorifics.' },
  { label: 'Literal translation', text: 'Prioritize literal accuracy over localization.' },
];

/** What every AI translator is told about tone and wording. */
export default function PromptScreen({ state, update, onBack }: { state: PopupState; update: (p: Partial<PopupState>) => void; onBack: () => void }) {
  const text = state.customPrompt ?? '';
  const set = (t: string) => update({ customPrompt: t.slice(0, MAX_GLOBAL_CUSTOM_PROMPT_LENGTH) });
  return (
    <Screen title="Instructions for AI" onBack={onBack}>
      <div className="pad">
        <p className="quiet">Tone, forms of address, words to keep. Google Translate and DeepL ignore these.</p>
        <label className="field"><span className="sr">Instructions</span><textarea rows={5} value={text} maxLength={MAX_GLOBAL_CUSTOM_PROMPT_LENGTH} onChange={(e) => set(e.target.value)} /></label>
        <div className="line"><span className="quiet grow">{text.length}/{MAX_GLOBAL_CUSTOM_PROMPT_LENGTH} characters</span>{text ? <button type="button" className="link" onClick={() => set('')}>Clear</button> : null}</div>
        <div style={{ display: 'grid', gap: 8 }}>
          {SUGGESTIONS.map((s) => <button key={s.label} type="button" className="btn small" disabled={text.includes(s.text)} onClick={() => set(text ? `${text.trim()} ${s.text}` : s.text)}>Add: {s.label}</button>)}
        </div>
      </div>
    </Screen>
  );
}
