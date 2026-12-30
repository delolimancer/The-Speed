# The;Speed

**A Chrome extension that translates comics on the page you are reading, built to be fast.**

It reads the text in the picture, erases it, and draws the translation into the same bubble. All of that runs on your
own computer. Only the sentences go out, to the translator you pick: Google Translate, DeepL, any API that speaks the
OpenAI format, or a model that runs in the browser.

![A comic page, the same page translated into French, and the settings](docs/overview.png)

## How fast

Measured on an RTX 3070 (8 GB) and a Core i5-12400F, models loaded, no caching or translating ahead:

| Step | Median |
|---|---:|
| Reading the text and finding the bubbles, English page | 109 ms |
| The same, Japanese page | 139 ms |
| Whole page, from request to picture on screen, with a translator that answers in 140 ms | 0.40 s |
| Whole page without the native engine, in the browser alone | about 1.3 s |

On a real site the translator is what you wait for. Google took 0.5 to 0.9 s to answer in our tests, so a page took
0.6 to 1.8 s. These numbers use the native engine and the OneOCR model, which you add yourself (below).

## Install

**Ready-made.** Download the ZIP from [Releases](https://github.com/delolimancer/The-Speed/releases/latest) and unzip it
somewhere it can stay. Open `chrome://extensions`, turn on **Developer mode**, press **Load unpacked** and choose the unzipped
folder. Then open a comic, point at a page and press **Translate**.

**From source.** You need [Node.js](https://nodejs.org) 22.12 or newer, and Chrome.

```
git clone https://github.com/delolimancer/The-Speed.git
cd The-Speed
npm ci
npm run build
```

Then load the `dist` folder the same way.

Both work as they are: PaddleOCR reads the text, and its model (about 31 MB) downloads once, right after installing. It reads
Japanese, Chinese and languages in Latin letters; Korean needs another model (13 MB), which is fetched when the first Korean
page is met. The first page takes several seconds longer while the models load. Two steps make it better and faster.
Both need the source.

### 1. Add OneOCR

OneOCR, the reader in Windows Snipping Tool, is the most accurate one here. Its model belongs to Microsoft, so it is not in
this repository. If you have Windows 11, extract it from your own copy with the tool in
[OneOCR Standalone](https://github.com/delolimancer/OneOCR-standalone), then:

```
npm run setup -- --model path/to/extracted/model
npm run build
```

Reload the extension. It is now the default reader; if you had already opened the settings, pick it under
**Settings → Text recognition**. Keep the model to yourself: do not commit or upload it.

### 2. Run the native engine

A Windows program that does the heavy work on an NVIDIA card instead of in the browser. It needs the OneOCR model and
has to be built once:

- Visual Studio 2022 with the C++ tools
- a Python with `onnxruntime-gpu==1.19.2` and `torch` 2.6 for CUDA 12.4 (its CUDA libraries are used)
- another Python with `onnxruntime==1.27.0`, `onnx` and `numpy`

```
python native/build.py --setup --gpu-python path/to/first/python.exe --ocr-python path/to/second/python.exe
start-engine.cmd
```

Run the first line with the second Python. Keep the window of `start-engine.cmd` open; after about 10 seconds it says
`ready` and the extension uses it by itself. It listens on `127.0.0.1:8766` only and does not answer web pages.

If the engine stops, for example because the PC ran out of memory, its window says so and starts it again after 10 seconds.
If the window says `ready` but pages still take seconds, an antivirus may be holding the program you just built: allow
`native/engine/thespeed_engine.exe` there. Without the engine, the models run in Chrome and need about 3.5 GB of free memory.

## Use

| Key | What it does |
|---|---|
| Alt+Shift+Z | Translate the picture under the pointer, then switch between original and translation |
| Alt+Shift+X | Select an area to translate |
| Alt+Shift+C | Translate the same area again |
| Alt+Shift+M | Read the whole chapter, with ZIP download |

Everything else is in the popup: automatic translation, languages, fonts, glossary, instructions for AI translators, backups
for when a translator fails, and sites to stay off. API keys are stored in your browser only.

**Fonts.** Translations are drawn in Patrick Hand SC. To use a font you own, such as one made for comics, go to
**Settings → Font → Use a font from this computer**.

## Development

```
npm run typecheck
npm test
npm run build
```

| Folder | Contents |
|---|---|
| `src/content` | What appears on web pages: buttons, area selection, chapter reader |
| `src/popup` | The popup |
| `src/background` | The queue |
| `src/offscreen` | Reading, translating, erasing, drawing |
| `native/src` | The C++ engine |

The files in `public/koharu` and `models` are ONNX conversions of the models listed below. `npm run build` first runs
`scripts/setup.mjs`, which copies ONNX Runtime from `node_modules` and joins the LaMa model (GitHub takes no file over 100 MB).

## Credits and licence

The;Speed is a changed version of [Kites 1.5.6](https://github.com/Unheat/Kites) by the Kites contributors, with other
models, a native engine and a new interface. Like Kites it is under the
[GNU General Public License v3.0 or later](LICENSE).

- Text removal: [LaMa Manga](https://huggingface.co/mayocream/lama-manga) and
  [AOT](https://huggingface.co/mayocream/aot-inpainting), from the work of [LaMa](https://github.com/advimman/lama) and
  [manga-image-translator](https://github.com/zyddnys/manga-image-translator)
- Bubbles: [Comic Layout YOLO26s](https://huggingface.co/mayocream/comic-layout-yolo26s)
- Text recognition: [OneOCR Standalone](https://github.com/delolimancer/OneOCR-standalone) and
  [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)

The full list is in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). This project is not affiliated with Microsoft, Google,
DeepL or the makers of any comic. Translate only what you may read, and respect the rights of its authors.
