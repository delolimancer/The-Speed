import { useState } from 'react';
import type { PopupState } from '../../shared/types';
import { Row, Screen, Switch } from '../ui';

const PARTS: { id: keyof PopupState['webgpuOverrides']; title: string }[] = [
  { id: 'bubble', title: 'Speech bubbles' }, { id: 'ocr', title: 'Text recognition' }, { id: 'inpaint', title: 'Text removal' },
  { id: 'llm', title: 'Translation on this computer' }, { id: 'color', title: 'Coloring' },
];

/** Whether the browser's own engines may use the graphics card, and for what. */
export default function GpuScreen({ state, update, probe, onBack }: { state: PopupState; update: (p: Partial<PopupState>) => void; probe: () => Promise<boolean>; onBack: () => void }) {
  const [testing, setTesting] = useState(false);
  const can = state.webgpuSupported === true;
  const on = can && state.webgpuMaster;
  const test = async () => { setTesting(true); update({ webgpuSupported: await probe() }); setTesting(false); };
  return (
    <Screen title="Graphics card" onBack={onBack}>
      <div className="pad" style={{ paddingBottom: 6 }}><p className="quiet">For the parts that run in the browser. The fast engine (start-engine.cmd) uses the card by itself and ignores these settings.</p></div>
      <Row title="Use the graphics card" note={testing ? 'Testing…' : can ? 'The browser can use it' : 'The browser cannot use it'}>
        <button type="button" className="link" disabled={testing} onClick={() => void test()}>Test again</button>
        <Switch checked={on} disabled={!can} label="Use the graphics card" onChange={(webgpuMaster) => update({ webgpuMaster })} />
      </Row>
      <div className={on ? 'group' : 'group off'} style={{ borderTop: '1px solid var(--line)' }}>
        <h2>Turn off parts when memory runs short</h2>
        {PARTS.map((p) => <Row key={p.id} title={p.title}><Switch checked={state.webgpuOverrides[p.id]} disabled={!on} label={`Use the card for: ${p.title}`} onChange={(v) => update({ webgpuOverrides: { ...state.webgpuOverrides, [p.id]: v } })} /></Row>)}
      </div>
    </Screen>
  );
}
