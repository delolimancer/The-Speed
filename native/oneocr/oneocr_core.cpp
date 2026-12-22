// oneocr_core: the whole OneOCR engine in C++ (no Python, numpy or OpenCV), for every platform the port targets
// (research/port/PLAN.md, M2_CORE.md). One translation unit with oneocr_native.cpp, whose crop / classify / read /
// result stages it drives; the rest of oneocr_onnx.OneOCR.run (model folder, detector decoding, page orchestration,
// page finishing, JSON) is in core/*.inc, ported so that on Windows x64 the result is identical to the Python engine.
//
// C API (UTF-8 strings):
//   void* oc_create(const char* model_dir, const char* ort_library, int threads)   null on error (oc_last_error)
//   char* oc_run(void* h, const uint8_t* rgb, int width, int height, int stride)    JSON, or null (oc_error(h))
//   void  oc_free(char* s)
//   const char* oc_error(void* h);  const char* oc_last_error();
//   void  oc_destroy(void* h)
//   int   oc_set_mode(void* h, const char* name, const char* value)   improved modes (all off by default; not the
//         DLL's behaviour): "accents" 0/1, "sizefix" 0/1/asis/scaleN/padN, "crop" 0/1, "crop_fallback" <confidence>
//         (EXPERIMENTAL), as the ONEOCR_ACCENTS / ONEOCR_SIZEFIX / ONEOCR_CROP / ONEOCR_CROP_FALLBACK variables, which
//         oc_create reads (research/port/M2B_MODES.md). 0, or -1 (oc_error(h)). Also "webgpu" (ONEOCR_WEBGPU):
//         the model roles run on ONNX Runtime's WebGPU EP in the WebAssembly + WebGPU build (research/port/
//         M4_WEBGPU.md; an error elsewhere unless "0"), set before the first run.

#include "oneocr_native.cpp"

#include <array>
#include <cstdio>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <tuple>

#include "core/tables.inc"
#include "core/util.inc"
#include "core/icu.inc"
#include "core/numeric.inc"
#include "core/model.inc"
#include "core/cvx.inc"
#include "core/pystr.inc"

static std::string g_last_err;
static std::mutex g_last_mx;
static void set_last_error(const std::string& e) {
    std::lock_guard<std::mutex> lk(g_last_mx);
    g_last_err = e;
}

struct NativeProf {
    int idx = -1;  // index in the native engine, -1: the profile cannot run natively
    Vocab v;
};

struct AccentMap;

struct Modes {  // improved modes, all off by default (core/modes.inc, core/accents.inc)
    bool accents = false;
    std::string size_fix;      // "": off; asis | scaleN | padN
    bool crop = false;
    double crop_fallback = 0;  // EXPERIMENTAL
};

struct Core {
    Model M;
    int threads = 1;      // native_threads: lines processed at once
    int det_threads = 0;  // the detector's intra-op threads
    int eng = -1;
    int det_sid = -2;  // -2: not made yet
    std::vector<std::string> det_names;
    std::mutex mx;
    std::map<std::string, std::unique_ptr<NativeProf>> profs;
    std::string err;
    Modes mode;
    std::shared_ptr<AccentMap> amap;  // accent mode: the Latin profile's map (core/accents.inc)
    bool amap_sent = false;
    // oc_destroy (and an oc_create that fails half way): the engine and every ONNX Runtime session of this handle
    ~Core() {
        if (eng >= 0) on_eng_free(eng);
        if (det_sid >= 0) on_ort_session_free(det_sid);
    }
};

#include "core/detect.inc"

static std::basic_string<ortchar> opath(const std::string* p) { return p ? ort_path_of(*p) : std::basic_string<ortchar>(); }

static int env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    if (!v || !*v) return dflt;
    return std::atoi(v);
}

// _make_native_engine
static int make_engine(Core& C) {
    const Model& M = C.M;
    const std::string* cls = M.find({"AuxMltCls"});
    if (!cls) return -1;
    const std::string* lay = M.find({"LineLayout"});
    double thr = M.has_cls ? M.cls_thr : 4.1, nontext = M.has_cls ? M.nontext_thr : 5.0;
    double f[10] = {thr, nontext, M.layout_lo, M.layout_hi, M.hw_min, M.hw_max, M.hw_frames, M.flip, M.upright, 1};
    std::vector<int> runs;
    int nruns = 0;
    for (const char* n : FRAME_RULE_ORDER)
        for (auto& r : M.runs)
            if (r.first == n && script_index(n) >= 0) {
                runs.push_back(script_index(n));
                runs.push_back((int)r.second);
                nruns++;
            }
    if (runs.empty()) runs = {0, 0};
    std::vector<float> calib;
    for (auto& kv : M.hw_calib) calib.push_back(kv.first);
    for (auto& kv : M.hw_calib) calib.push_back(kv.second);
    calib.push_back(0);
    u8 scjk[K_SCRIPTS], srtl[K_SCRIPTS];
    for (int k = 0; k < K_SCRIPTS; k++) scjk[k] = k == 1, srtl[k] = script_rtl(k);
    std::basic_string<ortchar> pc = opath(cls), pl = opath(lay);
    return on_eng_new(pc.c_str(), lay ? pl.c_str() : nullptr, f, runs.data(), nruns, calib.data(),
                      (int)M.hw_calib.size(), K_SCRIPTS, scjk, srtl);
}

// The profile's native arrays (_make_native_prof): iv, dv; false when the profile cannot run natively.
static bool prof_args(const Core& C, const std::string& prof, const Vocab& v, i64 iv[12], double dv[4],
                      const std::string** rej, const std::string** conf) {
    const Model& M = C.M;
    const ProfCfg* p = M.profile(prof);
    ProfCfg dflt;
    double stride = p ? p->stride : 4;
    bool sint = p ? p->stride_int : true;
    if (v.space < 0 || !sint || stride <= 0) return false;
    std::string name = prof + "Dummy";
    *rej = M.rej(name) ? M.find({"Rejection", name}) : nullptr;
    *conf = M.find({"Confidence", name});
    double raw = p ? p->raw : dflt.raw, bl = p ? p->blank : dflt.blank, arc = p ? p->arc : dflt.arc;
    double span[4] = {4, 12, -8, 23};
    if (p)
        for (int k = 0; k < 4; k++) span[k] = p->span[k];
    iv[0] = (i64)v.alphabet.size(), iv[1] = v.blank, iv[2] = v.space, iv[3] = v.trash, iv[4] = v.gB;
    iv[5] = (i64)stride;
    for (int k = 0; k < 4; k++) iv[6 + k] = (i64)span[k];
    iv[10] = *rej != nullptr, iv[11] = v.ngroups;
    dv[0] = dll_logf((float)raw), dv[1] = dll_logf((float)bl), dv[2] = dll_logf((float)arc);
    dv[3] = *rej ? M.rej(name)->first : 0.5;
    return true;
}

// _native_prof: the profile's native index (made on first use), -1 when it cannot run natively
static NativeProf* native_prof(Core& C, const std::string& prof) {
    std::lock_guard<std::mutex> lk(C.mx);
    auto it = C.profs.find(prof);
    if (it != C.profs.end()) return it->second.get();
    std::unique_ptr<NativeProf> P(new NativeProf());
    const std::string* chr = C.M.find({"Character", prof});
    if (chr) load_vocab(C.M, prof, P->v);
    i64 iv[12];
    double dv[4];
    const std::string *rej = nullptr, *conf = nullptr;
    if (chr && P->v.ok && C.eng >= 0 && prof_args(C, prof, P->v, iv, dv, &rej, &conf)) {
        const Vocab& v = P->v;
        std::vector<u8> tokbuf(v.tokbuf.begin(), v.tokbuf.end());
        tokbuf.push_back(0);
        std::basic_string<ortchar> pc = opath(chr), pr = opath(rej), pf = opath(conf);
        P->idx = on_eng_profile(C.eng, pc.c_str(), rej ? pr.c_str() : nullptr, conf ? pf.c_str() : nullptr, iv, dv,
                                v.fold.data(), v.gcol.data(), v.rep.data(), v.gfirst.data(), v.gsep.data(),
                                v.ctype.data(), v.cjk.data(), v.thai.data(), v.nonws.data(), tokbuf.data(),
                                v.tokoff.data());
        if (P->idx < 0) P->idx = -1;
    }
    NativeProf* r = P.get();
    C.profs[prof] = std::move(P);
    return r;
}

#include "core/page.inc"
#include "core/accents.inc"
#include "core/modes.inc"

// The ONNX Runtime library: the argument, ONEOCR_ORT_LIB, else the platform's name next to this library / on the
// loader's path.
static std::string default_ort_lib() {
    if (const char* e = std::getenv("ONEOCR_ORT_LIB")) return e;
#if defined(_WIN32)
    return "onnxruntime.dll";
#elif defined(__APPLE__)
    return "libonnxruntime.dylib";
#else
    return "libonnxruntime.so";
#endif
}

API void* oc_create(const char* model_dir, const char* ort_library, int threads) {
    try {
        static std::once_flag tables;
        std::call_once(tables, [] { on_init(CT_LOG_R, CT_LOG_HI, CT_LOG_LO, CT_EXP_T, CT_EXP_INV, CT_EXP_LN2); });
        std::unique_ptr<Core> C(new Core());
        if (!model_dir) return set_last_error("no model folder"), nullptr;
        if (!load_model(C->M, model_dir)) return set_last_error(C->M.err), nullptr;
        int cpus = (int)std::thread::hardware_concurrency();
        if (cpus < 1) cpus = 1;
        C->threads = threads > 0 ? threads : cpus;
        C->det_threads = threads > 0 ? threads : cpus;
        std::string lib = ort_library && *ort_library ? std::string(ort_library) : default_ort_lib();
        std::basic_string<ortchar> lp = ort_path_of(lib);
#if defined(__EMSCRIPTEN_PTHREADS__)
        on_ort_global_threads(C->det_threads);  // one intra-op pool for every session (see on_ort_init)
#endif
        if (on_ort_init(lp.c_str()) != 0) return set_last_error(std::string("ONNX Runtime: ") + on_ort_error()), nullptr;
        // _ort_cache: oneocr_native's caching allocator for every session (ONEOCR_ORT_CACHE_MB, _PATTERN, _ARENA)
        int mb = env_int("ONEOCR_ORT_CACHE_MB", 128);
        int flags = (env_int("ONEOCR_ORT_PATTERN", 0) != 0 ? 1 : 0) | (env_int("ONEOCR_ORT_ARENA", 0) != 0 ? 2 : 0);
        if (mb > 0) on_ort_cache((i64)mb << 20, flags);
        C->eng = make_engine(*C);
        if (C->eng < 0) return set_last_error("no AuxMltCls model"), nullptr;
        // the improved modes' variables, read as OneOCR.__init__ reads them
        for (const char* v : {"ONEOCR_ACCENTS", "ONEOCR_CROP", "ONEOCR_CROP_FALLBACK", "ONEOCR_SIZEFIX", "ONEOCR_WEBGPU"})
            if (const char* e = std::getenv(v))
                if (!set_mode(*C, v, e)) return set_last_error(C->err), nullptr;
        return C.release();
    } catch (const std::exception& e) {
        set_last_error(e.what());
        return nullptr;
    }
}

// Lines processed at once and the detector's intra-op threads (0: one per logical CPU); before the first oc_run
API int oc_set_threads(void* h, int threads, int det_threads) {
    if (!h) return -1;
    Core& C = *(Core*)h;
    int cpus = std::max(1, (int)std::thread::hardware_concurrency());
    C.threads = threads > 0 ? threads : cpus;
    C.det_threads = det_threads > 0 ? det_threads : cpus;
    return 0;
}

#ifdef ONEOCR_ICU_STATIC
// ICU data for the linked ICU (WebAssembly): an ICU common data package (icudt72l.dat) kept alive by the caller;
// before the first oc_create.
API void oc_icu_data(const void* data) { g_icu_data = data; }
#endif

API const char* oc_last_error() {
    std::lock_guard<std::mutex> lk(g_last_mx);
    return g_last_err.c_str();
}

API const char* oc_error(void* h) { return h ? ((Core*)h)->err.c_str() : oc_last_error(); }

static char* dup_str(const std::string& s) {
    char* p = (char*)std::malloc(s.size() + 1);
    if (p) std::memcpy(p, s.c_str(), s.size() + 1);
    return p;
}

API void oc_free(char* s) { std::free(s); }

// OCR one RGB image (3 bytes per pixel, `stride` bytes per row): OneOCR.run's result as JSON, null on an error
API char* oc_run(void* h, const u8* rgb, int W, int H, int stride) {
    if (!h) return nullptr;
    Core& C = *(Core*)h;
    try {
        std::vector<u8> img;
        if (!rgb || W <= 0 || H <= 0 || stride < 3 * W) return C.err = "bad image", nullptr;
        if (stride != W * 3) {
            img.resize((size_t)W * H * 3);
            for (int y = 0; y < H; y++) std::memcpy(&img[(size_t)y * W * 3], rgb + (i64)y * stride, (size_t)W * 3);
            rgb = img.data();
        }
        PageOut P;
        if (!run_modes(C, rgb, W, H, P)) return nullptr;
        std::string js;
        page_json(P, js);
        return dup_str(js);
    } catch (const std::exception& e) {
        C.err = e.what();
        return nullptr;
    }
}

// ------------------------------------------------------------------ test hooks (compared with the Python engine)
// The model settings and one profile's vocabulary as JSON (research/port/core_check.py)
API char* oc_debug_config(void* h) {
    Core& C = *(Core*)h;
    const Model& M = C.M;
    JW w;
    w.raw("{");
    w.key("det");
    w.raw("[");
    for (double v : {M.det_score, M.det_link, M.det_nms, M.line_iou, M.line_cover, (double)M.det_split}) w.num(v), w.raw(",");
    w.s.back() = ']';
    w.raw(",");
    w.key("line_thr");
    w.raw("{");
    for (auto& t : M.line_thr) {
        w.key(std::to_string(t.first).c_str());
        w.num(t.second);
        w.raw(",");
    }
    if (w.s.back() == ',') w.s.pop_back();
    w.raw("},");
    w.key("cls");
    w.raw("[");
    for (double v : {M.cls_thr, M.nontext_thr, M.flip, M.upright, M.hw_min, M.hw_max, M.hw_frames, M.layout_lo, M.layout_hi})
        w.num(v), w.raw(",");
    w.s.back() = ']';
    w.raw(",");
    w.key("runs");
    w.raw("{");
    for (auto& r : M.runs) w.key(r.first.c_str()), w.inum(r.second), w.raw(",");
    if (w.s.back() == ',') w.s.pop_back();
    w.raw("},");
    w.key("calib");
    w.raw("[");
    for (auto& kv : M.hw_calib) w.raw("["), w.num(kv.first), w.raw(","), w.num(kv.second), w.raw("],");
    if (w.s.back() == ',') w.s.pop_back();
    w.raw("],");
    w.key("profiles");
    w.raw("{");
    for (auto& p : M.profiles) {
        w.key(p.first.c_str());
        w.raw("[");
        const ProfCfg& P = p.second;
        for (double v : {P.stride, (double)P.stride_int, P.raw, P.max_classes, P.blank, P.arc, P.span[0], P.span[1],
                         P.span[2], P.span[3]})
            w.num(v), w.raw(",");
        w.s.back() = ']';
        w.raw(",");
    }
    if (w.s.back() == ',') w.s.pop_back();
    w.raw("},");
    w.key("rejection");
    w.raw("{");
    for (auto& r : M.rejection) w.key(r.first.c_str()), w.raw("["), w.num(r.second.first), w.raw(","), w.num(r.second.second), w.raw("],");
    if (w.s.back() == ',') w.s.pop_back();
    w.raw("},");
    w.key("script_profile");
    w.raw("{");
    for (int k = 0; k < K_SCRIPTS; k++)
        if (!M.script_profile[k].empty()) w.key(CLS_SCRIPTS[k]), w.str(M.script_profile[k]), w.raw(",");
    if (w.s.back() == ',') w.s.pop_back();
    w.raw("},");
    w.key("res");
    w.raw("[");
    for (auto& kv : M.res) {
        w.raw("[");
        for (auto& part : kv.first) w.str(part), w.raw(",");
        w.str(kv.second);
        w.raw("],");
    }
    if (w.s.back() == ',') w.s.pop_back();
    w.raw("]}");
    return dup_str(w.s);
}

API char* oc_debug_vocab(void* h, const char* profile) {
    Core& C = *(Core*)h;
    NativeProf* P = native_prof(C, profile);
    const Vocab& v = P->v;
    JW w;
    w.raw("{");
    w.key("ok"), w.inum(v.ok), w.raw(",");
    w.key("idx"), w.inum(P->idx), w.raw(",");
    auto strs = [&](const char* k, const std::vector<std::string>& a) {
        w.key(k), w.raw("[");
        for (auto& s : a) w.str(s), w.raw(",");
        if (w.s.back() == ',') w.s.pop_back();
        w.raw("],");
    };
    auto ints = [&](const char* k, const std::vector<i64>& a) {
        w.key(k), w.raw("[");
        for (i64 x : a) w.inum(x), w.raw(",");
        if (w.s.back() == ',') w.s.pop_back();
        w.raw("],");
    };
    auto bytes = [&](const char* k, const std::vector<u8>& a) {
        w.key(k), w.raw("[");
        for (u8 x : a) w.inum(x), w.raw(",");
        if (w.s.back() == ',') w.s.pop_back();
        w.raw("],");
    };
    strs("alphabet", v.alphabet);
    strs("disp", v.disp);
    ints("fold", v.fold);
    ints("gcol", v.gcol);
    ints("rep", v.rep);
    ints("gfirst", v.gfirst);
    bytes("gsep", v.gsep);
    bytes("ctype", v.ctype);
    bytes("cjk", v.cjk);
    bytes("thai", v.thai);
    bytes("nonws", v.nonws);
    ints("tokoff", v.tokoff);
    w.key("tokbuf_hex"), w.raw("\"");
    static const char* hx = "0123456789abcdef";
    for (unsigned char c : v.tokbuf) w.s += hx[c >> 4], w.s += hx[c & 15];
    w.raw("\",");
    i64 iv[12] = {0};
    double dv[4] = {0};
    const std::string *rej = nullptr, *conf = nullptr;
    bool ok = v.ok && prof_args(C, profile, v, iv, dv, &rej, &conf);
    w.key("args_ok"), w.inum(ok), w.raw(",");
    w.key("iv"), w.raw("[");
    for (i64 x : iv) w.inum(x), w.raw(",");
    w.s.back() = ']';
    w.raw(",");
    w.key("dv"), w.raw("[");
    for (double x : dv) w.num(x), w.raw(",");
    w.s.back() = ']';
    w.raw(",");
    w.key("rej"), rej ? w.str(*rej) : w.raw("null"), w.raw(",");
    w.key("conf"), conf ? w.str(*conf) : w.raw("null");
    w.raw("}");
    return dup_str(w.s);
}

static void json_line(JW& w, const Line& L) {
    w.raw("{");
    w.key("n"), w.inum(L.n), w.raw(",");
    w.key("hor"), w.inum(L.hor), w.raw(",");
    w.key("level"), w.inum(L.level), w.raw(",");
    w.key("score"), w.num(L.score), w.raw(",");
    w.key("box"), w.raw("["), w.inum(L.x0), w.raw(","), w.inum(L.y0), w.raw(","), w.inum(L.x1), w.raw(","),
        w.inum(L.y1), w.raw("],");
    w.key("bbarea"), w.num(L.bbarea), w.raw(",");
    w.key("area"), w.num(L.area), w.raw(",");
    w.key("cx"), w.num(L.cx), w.raw(",");
    w.key("cy"), w.num(L.cy), w.raw(",");
    w.key("h"), w.num(L.h), w.raw(",");
    w.key("merged"), w.inum(L.merged), w.raw(",");
    w.key("up"), w.raw("[");
    for (float v : L.up) w.num(v), w.raw(",");
    if (w.s.back() == ',') w.s.pop_back();
    w.raw("],");
    w.key("lo"), w.raw("[");
    for (float v : L.lo) w.num(v), w.raw(",");
    if (w.s.back() == ',') w.s.pop_back();
    w.raw("],");
    w.key("ctr"), w.raw("[");
    for (double v : L.ctr) w.num(v), w.raw(",");
    if (w.s.back() == ',') w.s.pop_back();
    w.raw("]}");
}

// The detector stage's line regions of an RGB image (stride: bytes per row)
API char* oc_debug_regions(void* h, const u8* rgb, int W, int H, int stride) {
    Core& C = *(Core*)h;
    std::vector<u8> img;
    if (stride != W * 3) {
        img.resize((size_t)W * H * 3);
        for (int y = 0; y < H; y++) std::memcpy(&img[(size_t)y * W * 3], rgb + (i64)y * stride, (size_t)W * 3);
        rgb = img.data();
    }
    std::vector<std::unique_ptr<Line>> pool;
    std::vector<Line*> lines;
    DetStats st;
    if (!detect_lines(C, rgb, W, H, pool, lines, st)) return nullptr;
    JW w;
    w.raw("{");
    w.key("fallback"), w.inum(st.fallback), w.raw(",");
    w.key("lines"), w.raw("[");
    for (Line* l : lines) json_line(w, *l), w.raw(",");
    if (w.s.back() == ',') w.s.pop_back();
    w.raw("]}");
    return dup_str(w.s);
}

// Test hooks for the numpy / Python / OpenCV semantics (research/port/core_unit.py). fn 0: np_expf of n float32
// values; 1: np_sumf of n float32 values (out[0]); 2: py_round over n (x, nd) pairs; 3: cv_point_polygon of a contour
// of n points (in: x, y pairs then the point).
API int oc_debug_math(int fn, const double* in, int n, double* out) {
    if (fn == 0) {
        for (int i = 0; i < n; i++) out[i] = np_expf((float)in[i]);
    } else if (fn == 1) {
        std::vector<float> v((size_t)n);
        for (int i = 0; i < n; i++) v[i] = (float)in[i];
        out[0] = np_sumf(v.data(), n);
    } else if (fn == 2) {
        for (int i = 0; i < n; i++) out[i] = py_round(in[2 * i], (int)in[2 * i + 1]);
    } else if (fn == 3) {
        std::vector<float> c((size_t)2 * n);
        for (int i = 0; i < 2 * n; i++) c[i] = (float)in[i];
        out[0] = cv_point_polygon(c, (float)in[2 * n], (float)in[2 * n + 1]);
    } else {
        return -1;
    }
    return 0;
}

API int oc_debug_area(const u8* rgb, int W, int H, int dw, int dh, float* out) {
    return cv_resize_area_planar(rgb, W, H, dw, dh, out) ? 0 : -1;
}

// OpenCV 8-bit operations of the improved modes (research/port/core_unit.py): interp 1 INTER_LINEAR, 2 INTER_CUBIC,
// 3 INTER_AREA on RGB; Otsu's threshold of n gray values (returned).
API int oc_debug_resize(const u8* rgb, int W, int H, int dw, int dh, int interp, u8* out) {
    return cv_resize_rgb(rgb, W, H, out, dw, dh, interp) ? 0 : -1;
}
API int oc_debug_otsu(const u8* g, int n) { return cv_otsu_u8(g, (size_t)n); }

API int oc_set_mode(void* h, const char* name, const char* value) {
    if (!h || !name || !value) return -1;
    Core& C = *(Core*)h;
    try {
        return set_mode(C, name, value) ? 0 : -1;
    } catch (const std::exception& e) {
        C.err = e.what();
        return -1;
    }
}

API void oc_destroy(void* h) { delete (Core*)h; }
