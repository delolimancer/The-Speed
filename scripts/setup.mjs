// Puts the files that are not in the source where the build expects them. `npm run build` runs it by itself.
//
//   node scripts/setup.mjs                    ONNX Runtime from node_modules, the LaMa model from its parts
//   node scripts/setup.mjs --model <folder>   also the OneOCR model you extracted (see README)
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const at = (...p) => path.join(root, ...p);
const fail = (why) => { console.error(`setup: ${why}`); process.exit(1); };
/** A new file in place of the old one: the old one may share its data with another copy (hard link). */
const put = (to, write) => { fs.mkdirSync(path.dirname(to), { recursive: true }); fs.rmSync(to, { force: true }); write(to); };
const same = (a, b) => fs.existsSync(b) && fs.statSync(a).size === fs.statSync(b).size;

const ort = at('node_modules/onnxruntime-web/dist');
if (!fs.existsSync(ort)) fail('run "npm ci" first');
for (const name of fs.readdirSync(ort).filter((n) => /^ort.*\.(mjs|wasm)$/.test(n))) {
  const from = path.join(ort, name);
  const to = at('public/ort-wasm', name);
  if (!same(from, to)) put(to, (f) => fs.copyFileSync(from, f));
}

// GitHub takes no file over 100 MB, so this one comes in parts.
const LAMA_SHA256 = '661d29dc12d3c8636de37e7e96f02d40a46b9a4ff94dc5a8740657959d6a9a9b';
const lama = at('public/koharu/lama-manga.onnx');
if (!fs.existsSync(lama)) {
  const parts = fs.existsSync(at('models')) ? fs.readdirSync(at('models')).filter((n) => n.startsWith('lama-manga.onnx.')).sort() : [];
  const whole = Buffer.concat(parts.map((n) => fs.readFileSync(at('models', n))));
  if (createHash('sha256').update(whole).digest('hex') !== LAMA_SHA256) fail('models/lama-manga.onnx.* are incomplete; clone the repository again');
  put(lama, (f) => fs.writeFileSync(f, whole));
}

const given = process.argv.indexOf('--model');
const model = at('public/oneocr/model');
if (given > 0) {
  const from = path.resolve(process.argv[given + 1] ?? '');
  const list = path.join(from, 'manifest.json');
  if (!fs.existsSync(list)) fail(`${from} holds no manifest.json: give the folder that oneocr_extract.py wrote`);
  const files = ['manifest.json', 'config.pb', ...JSON.parse(fs.readFileSync(list, 'utf8')).resources.map((r) => `resources/${r.file}`)];
  const missing = files.filter((f) => !fs.existsSync(path.join(from, f)));
  if (missing.length) fail(`the model is incomplete, ${missing.length} file(s) missing, first ${missing[0]}`);
  if (from !== model) for (const f of files) put(path.join(model, f), (to) => fs.copyFileSync(path.join(from, f), to));
}
console.log(fs.existsSync(path.join(model, 'manifest.json'))
  ? 'setup: ready, with OneOCR'
  : 'setup: ready, without the OneOCR model (PaddleOCR reads the pages; see README)');
