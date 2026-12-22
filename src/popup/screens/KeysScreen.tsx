import { Screen } from '../ui';

const PAGE_KEYS = [
  ['Alt+Shift+Z', 'Translate the picture under the pointer. Once translated, switch to the original and back.'],
  ['Alt+Shift+X', 'Select an area of the screen to translate.'],
  ['Alt+Shift+C', 'Translate the same area again.'],
  ['Alt+Shift+M', 'Open the chapter reader.'],
  ['F', 'Press to switch between original and translation, hold to peek at the original.'],
];
const READER_KEYS = [
  ['Left, right arrows', 'Turn the page, in single or double view.'],
  ['W', 'Change the width, in scroll view.'],
  ['F', 'Switch between original and translation.'],
  ['Esc', 'Close.'],
];
const Keys = ({ list }: { list: string[][] }) => <div className="keys">{list.map(([k, text]) => <div key={k}><kbd>{k}</kbd><span>{text}</span></div>)}</div>;

export default function KeysScreen({ onBack }: { onBack: () => void }) {
  return (
    <Screen title="Keyboard shortcuts" onBack={onBack}>
      <div className="pad">
        <h3><b>On a site</b></h3>
        <Keys list={PAGE_KEYS} />
        <p className="quiet">Ctrl+Shift works in place of Alt+Shift too.</p>
        <h3><b>In the chapter reader</b></h3>
        <Keys list={READER_KEYS} />
        <button type="button" className="btn" onClick={() => void chrome.tabs.create({ url: 'chrome://extensions/shortcuts' })}>Change shortcuts in Chrome</button>
      </div>
    </Screen>
  );
}
