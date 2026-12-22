// oneocr.js: the browser API of OneOCR standalone (ES module). The engine runs in a module Worker (worker.js, next to
// this file) so the page never blocks; this class turns the worker's messages into promises and adds cancellation and
// recovery. Types: oneocr.d.ts. Release notes: README.md of the web package (docs/release/WEB.md).
//
//   import { OneOCR } from "./oneocr.js";
//   const ocr = await OneOCR.create({ files: input.files });        // the model folder the user picked
//   const result = await ocr.run(await file.arrayBuffer());          // PNG / JPEG / BMP / ... bytes
//   for (const line of result.lines) console.log(line.text);
//   ocr.terminate();
//
// Engines: "cpu" (WebAssembly, threads: needs a cross-origin isolated page, i.e. SharedArrayBuffer), "st" (the
// single-thread build: any page, about 3x slower, same results as "cpu" with 1 thread), "gpu" (WebAssembly + WebGPU:
// EXPERIMENTAL, Chrome / Edge only). "auto" (default) = "cpu" when SharedArrayBuffer is available, else "st".
//
// One run at a time per object (runs are queued): the engine already uses every thread it was given.
// Cancellation: a run cannot be stopped inside WebAssembly, so aborting a run (options.signal) terminates the worker,
// rejects the run (and the queued ones) with an AbortError, and the next run starts a new worker with the same model
// files and options (a model load: about a second). A worker that dies (out of memory, a browser error) is replaced
// the same way on the next run; the run that was going rejects with the worker's error.
//
// Models are not part of OneOCR: pass the folder made from the user's own oneocr.onemodel (Microsoft's models must
// not be redistributed).

function abortError() {
  try {
    return new DOMException("The OCR run was aborted", "AbortError");
  } catch {
    const e = new Error("The OCR run was aborted");
    e.name = "AbortError";
    return e;
  }
}

export class OneOCR {
  // options: {files, engine = "auto", threads = 0, modes = {}, workerUrl, copyModel = false, env = {}}
  //   files: a FileList / File[] from <input type="file" webkitdirectory> (paths "<folder>/manifest.json", ...), or
  //          [{rel: "manifest.json", data: ArrayBuffer | Blob}, ...]
  //   threads: the engine's threads (0: the browser's hardwareConcurrency); "st" always uses 1
  //   modes: improved modes, all off by default (default = oneocr.dll's results):
  //          {accents: "1", sizefix: "1" | "asis" | "scaleN" | "padN", crop: "1", crop_fallback: "0.5"}
  static async create(options) {
    const o = new OneOCR(options);
    await o.#start();
    return o;
  }

  #opt;
  #worker = null;
  #ready = null;          // promise of the current worker's "loaded" reply
  #pending = new Map();   // id -> {resolve, reject}
  #nextId = 1;
  #queue = Promise.resolve();
  #info = { engine: "", version: "" };
  #closed = false;

  constructor(options) {
    if (!options || !options.files) throw new TypeError("OneOCR: options.files (the model folder) is required");
    this.#opt = { engine: "auto", threads: 0, modes: {}, copyModel: false, env: {}, ...options,
                  files: Array.from(options.files) };
  }

  /** The build in use: "cpu", "st" or "gpu". */
  get engine() { return this.#info.engine; }
  /** The engine's version string. */
  get version() { return this.#info.version; }
  /** Load times of the current worker (ms: module, files, create). */
  get loadTimes() { return this.#info.ms; }

  #start() {
    if (this.#closed) return Promise.reject(new Error("OneOCR: terminated"));
    const url = this.#opt.workerUrl || new URL("./worker.js", import.meta.url);
    const w = new Worker(url, { type: "module" });
    this.#worker = w;
    this.#ready = new Promise((resolve, reject) => {
      const fail = (e) => { if (this.#worker === w) this.#drop(e); reject(e); };
      w.onmessage = (ev) => {
        const m = ev.data;
        if (m.type === "loaded") {
          this.#info = { engine: m.engine, version: m.version, ms: m.ms };
          resolve();
        } else if (m.type === "error" && m.id === undefined) {
          fail(new Error(m.message));
        } else {
          const p = this.#pending.get(m.id);
          if (!p) return;
          this.#pending.delete(m.id);
          if (m.type === "error") {
            p.reject(new Error(m.message));
            // a WebAssembly abort (a trap) leaves the module unusable, and after running out of memory its heap stays
            // at its largest (WebAssembly memory cannot shrink): the next call starts a new worker
            if (/Aborted\(|RuntimeError|unreachable|out of bounds|out of memory|bad_alloc|bad allocation/i.test(m.message) &&
                this.#worker === w) {
              this.#drop(new Error("OneOCR worker restarted after: " + m.message));
            }
          } else {
            p.resolve(m);
          }
        }
      };
      w.onerror = (ev) => {
        ev.preventDefault();
        fail(new Error("OneOCR worker failed: " + (ev.message || "unknown error")));
      };
      w.onmessageerror = () => fail(new Error("OneOCR worker: a message could not be read"));
    });
    const { engine, threads, modes, copyModel, env, files } = this.#opt;
    w.postMessage({ type: "load", files, threads, modes, copyModel, env,
                    engine: engine === "auto" ? undefined : engine === "cpu" ? undefined : engine });
    return this.#ready.then(() => {
      if (engine === "cpu" && this.#info.engine !== "cpu") {
        throw new Error("OneOCR: the threaded build needs a cross-origin isolated page (SharedArrayBuffer); " +
                        "use engine \"auto\" or \"st\"");
      }
    });
  }

  // The worker is gone (terminated, crashed): every pending call fails with `err`; the next call starts a new one.
  #drop(err) {
    if (this.#worker) this.#worker.terminate();
    this.#worker = null;
    this.#ready = null;
    for (const p of this.#pending.values()) p.reject(err);
    this.#pending.clear();
  }

  #call(msg, transfer, signal) {
    const run = async () => {
      if (signal && signal.aborted) throw abortError();
      if (!this.#worker) await this.#start();  // recovery after a cancel or a crash
      await this.#ready;
      const id = this.#nextId++;
      const w = this.#worker;
      return new Promise((resolve, reject) => {
        let onAbort = null;
        const done = (f) => (v) => {
          if (signal && onAbort) signal.removeEventListener("abort", onAbort);
          f(v);
        };
        this.#pending.set(id, { resolve: done(resolve), reject: done(reject) });
        if (signal) {
          onAbort = () => { if (this.#worker === w) this.#drop(abortError()); };
          signal.addEventListener("abort", onAbort, { once: true });
        }
        w.postMessage({ ...msg, id }, transfer || []);
      });
    };
    const p = this.#queue.then(run, run);
    this.#queue = p.catch(() => {});
    return p;
  }

  /** OCR one encoded image (PNG, JPEG, BMP, GIF, ...: decoded inside the engine). Resolves to the result object
   *  ({angle, lines: [{text, box, words: [{text, box, conf}], ...}]}, see oneocr_core.h). options.signal: AbortSignal. */
  async run(image, options = {}) {
    if (this.#closed) throw new Error("OneOCR: terminated");
    let bytes;
    if (image instanceof Blob) bytes = await image.arrayBuffer();
    else if (image instanceof ArrayBuffer) bytes = image.slice(0);  // (a copy: the caller keeps its buffer)
    else if (ArrayBuffer.isView(image)) bytes = image.buffer.slice(image.byteOffset, image.byteOffset + image.byteLength);
    else throw new TypeError("OneOCR.run: an ArrayBuffer, a typed array or a Blob is expected");
    const m = await this.#call({ type: "run", bytes }, [bytes], options.signal);
    return m.result;
  }

  /** Change the improved modes (they also apply to a worker started after a cancel). */
  async setModes(modes) {
    this.#opt.modes = { ...this.#opt.modes, ...modes };
    await this.#call({ type: "modes", modes });
  }

  /** Stop the current worker now (pending runs reject with an AbortError); the next run starts a new one. */
  cancel() {
    if (this.#worker) this.#drop(abortError());
  }

  /** Free the engine (the worker and its memory). The object cannot be used afterwards. */
  terminate() {
    this.#closed = true;
    this.#drop(new Error("OneOCR: terminated"));
  }
}
