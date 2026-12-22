// OCR worker for the demo page: loads build/wasm/oneocr.mjs, writes the model folder the user picked into the
// module's in-memory file system, then OCRs image bytes (decoded inside the module as cv2.imdecode does).
// load {engine: "gpu"} takes the WebAssembly + WebGPU build instead (build/wasm_gpu/oneocr_gpu.mjs, port M4): its
// oc_create / ow_run_image return Promises (JSPI), hence the awaits (a plain number passes through await unchanged).
// Without SharedArrayBuffer (a page that is not cross-origin isolated) the pthreads build cannot start: the CPU engine
// is then the single-thread build (oneocr_st.mjs, build_wasm.py --single; port M5), one thread, same results;
// {engine: "st"} asks for it explicitly.

let M = null, h = 0, engine = "";
const fsStats = { reads: 0, bytes: 0, ms: 0 };  // WORKERFS reads (diagnostics: how the engine reads a mounted model)

function cstr(s) {
  const n = M.lengthBytesUTF8(s) + 1, p = M._malloc(n);
  M.stringToUTF8(s, p, n);
  return p;
}

// improved modes (off by default, not the DLL's behaviour): {accents: "0"|"1", sizefix: "0"|"1"|"asis"|"scaleN"|"padN",
// crop: "0"|"1", crop_fallback: "<confidence>"} -> oc_set_mode
function setModes(modes) {
  for (const [name, value] of Object.entries(modes || {})) {
    const pn = cstr(name), pv = cstr(String(value));
    const r = M._oc_set_mode(h, pn, pv);
    M._free(pn), M._free(pv);
    if (r !== 0) throw new Error(M.UTF8ToString(M._oc_error(h)));
  }
}

onmessage = async (ev) => {
  const msg = ev.data;
  try {
    if (msg.type === "load") {
      const t0 = performance.now();
      const shared = typeof SharedArrayBuffer === "function" && globalThis.crossOriginIsolated !== false;
      const want = msg.engine === "gpu" ? "gpu" : msg.engine === "st" || !shared ? "st" : "cpu";
      if (M && engine !== want) throw new Error("this worker has the " + engine + " build loaded");
      if (!M) {
        const js = want === "gpu" ? "./oneocr_gpu.mjs" : want === "st" ? "./oneocr_st.mjs" : "./oneocr.mjs";
        try {
          const { default: OneOCRModule } = await import(js);
          // pthread Workers started up front: the engine uses at most 2 * threads - 1 (ONNX Runtime's pool and the
          // line helpers, threads - 1 each, plus one), so with a thread count given the pool is sized to it instead
          // of the build's default (hardwareConcurrency * 3, at most 48); builds before that ignore oneocrPool
          const t = msg.threads | 0, pool = msg.pool | 0 || (t > 0 ? 2 * t + 2 : 0);
          // msg.env: the engine's environment variables (ONEOCR_*), set before it starts
          const env = msg.env || {};
          M = await OneOCRModule({ ...(pool > 0 ? { oneocrPool: pool } : {}),
                                   preRun: [(m) => { if (m.ENV) Object.assign(m.ENV, env); }] });
          engine = want;
        } catch (e) {
          throw new Error("loading " + js + " / .wasm: " + (e && e.message || e));
        }
      }
      const tMod = performance.now();
      let bytes = 0;
      // a picked File (webkitRelativePath "<picked folder>/manifest.json", ".../x.onnx") or {rel, data} (dev mode;
      // data an ArrayBuffer, or a File / Blob)
      const list = [];
      for (const f of msg.files) {
        const rel = f.rel !== undefined ? f.rel : f.webkitRelativePath.split("/").slice(1).join("/");
        if (rel) list.push({ rel, src: f.rel !== undefined ? f.data : f });
      }
      try { M.FS.unmount("/model"); } catch { /* not mounted */ }
      const WORKERFS = M.FS.filesystems && M.FS.filesystems.WORKERFS;
      if (WORKERFS && !msg.copyModel && list.length && list.every((x) => x.src instanceof Blob)) {
        // Files / Blobs (a picked folder, OPFS): mounted as they are and read from them when the engine opens a
        // model (FileReaderSync), instead of a copy of the whole folder in this worker's memory
        M.FS.mkdirTree("/model");
        M.FS.mount(WORKERFS, { blobs: list.map((x) => ({ name: x.rel, data: x.src })) }, "/model");
        if (!WORKERFS.__counted) {
          const read = WORKERFS.stream_ops.read;
          WORKERFS.stream_ops.read = function (...a) {
            const t0 = performance.now(), n = read.apply(this, a);
            fsStats.reads++, fsStats.bytes += n, fsStats.ms += performance.now() - t0;
            return n;
          };
          WORKERFS.__counted = true;
        }
        for (const x of list) bytes += x.src.size;
      } else {
        for (const x of list) {
          const dst = "/model/" + x.rel;
          M.FS.mkdirTree(dst.slice(0, dst.lastIndexOf("/")));
          const data = x.src instanceof Blob ? new Uint8Array(await x.src.arrayBuffer()) : new Uint8Array(x.src);
          M.FS.writeFile(dst, data);
          bytes += data.length;
        }
      }
      const tFs = performance.now();
      if (h) M._oc_destroy(h);
      const p = cstr("/model");
      h = await M._oc_create(p, 0, engine === "st" ? 1 : msg.threads | 0);
      M._free(p);
      if (!h) throw new Error(M.UTF8ToString(M._oc_last_error()));
      setModes(msg.modes);
      postMessage({ type: "loaded", engine, version: M.UTF8ToString(M._ow_version()), mb: bytes / 1048576,
                    ms: { module: tMod - t0, files: tFs - tMod, create: performance.now() - tFs } });
    } else if (msg.type === "modes") {
      setModes(msg.modes);
      postMessage({ type: "modes", id: msg.id });
    } else if (msg.type === "run") {
      const data = new Uint8Array(msg.bytes);
      const p = M._malloc(data.length);
      M.HEAPU8.set(data, p);
      const t0 = performance.now();
      const r = await M._ow_run_image(h, p, data.length);
      const ms = performance.now() - t0;
      M._free(p);
      if (!r) throw new Error(M.UTF8ToString(M._oc_error(h)));
      const json = JSON.parse(M.UTF8ToString(r));
      M._oc_free(r);
      postMessage({ type: "result", id: msg.id, result: json, ms, heap_mb: M.HEAPU8.length / 1048576, fs: { ...fsStats } });
    }
  } catch (e) {
    // Emscripten file system errors carry an errno and no message
    const text = e && (e.message || (e.errno !== undefined ? `file system error, errno ${e.errno}` : "")) || String(e);
    postMessage({ type: "error", id: msg.id, message: text });
  }
};
