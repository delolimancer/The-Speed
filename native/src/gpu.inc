// ONNX Runtime with CUDA (its own onnxruntime.dll, apart from the CPU build OneOCR reads lines with): the OneOCR
// detector, the YOLO26s layout and the AOT / LaMa inpainting graphs. Part of engine.cpp.
#define ORT_API_MANUAL_INIT
#include "../third_party/ort/include/onnxruntime_cxx_api.h"
#undef ORT_API_MANUAL_INIT

struct Gpu {
    std::unique_ptr<Ort::Env> env;
    std::unique_ptr<Ort::Session> det, layout, aot, lama;
    std::vector<std::string> det_out;
    bool cuda = false;
    std::string why;  // why CUDA is off
};
static Gpu G;

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// LAT_PROF: what ran on the card during a page, "name start+length" in ms
static const bool g_prof_gpu = std::getenv("LAT_PROF") != nullptr;
static std::mutex g_span_mx;
static std::string g_spans;
static double g_span_t0 = 0;
struct Span {
    std::string name;
    double t = now_ms();
    explicit Span(std::string n) : name(std::move(n)) {}
    ~Span() {
        if (!g_prof_gpu) return;
        char b[96];
        std::snprintf(b, sizeof b, " %s %.0f+%.1f", name.c_str(), t - g_span_t0, now_ms() - t);
        std::lock_guard<std::mutex> lk(g_span_mx);
        g_spans += b;
    }
};

static bool gpu_init(const std::wstring& dir) {
    // Full float32 in the convolutions. By default an RTX 30 rounds their inputs to 10 bits (TF32), an error of up to
    // 0.4 % in OneOCR's line features; without it 0.0004 %, and no slower at these sizes.
    SetEnvironmentVariableW(L"NVIDIA_TF32_OVERRIDE", L"0");
    HMODULE m = LoadLibraryExW((dir + L"\\onnxruntime.dll").c_str(), nullptr,
                               LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!m) return G.why = "onnxruntime.dll not found", false;
    auto base = (const OrtApiBase*(ORT_API_CALL*)())GetProcAddress(m, "OrtGetApiBase");
    const OrtApi* api = base ? base()->GetApi(19) : nullptr;
    if (!api) return G.why = "onnxruntime.dll is older than 1.19", false;
    Ort::InitApi(api);
    G.env.reset(new Ort::Env(ORT_LOGGING_LEVEL_ERROR, "lat"));
    return true;
}

static std::unique_ptr<Ort::Session> gpu_session(const std::wstring& path, bool cuda) {
    Ort::SessionOptions so;
    so.SetLogSeverityLevel(3);
    so.SetIntraOpNumThreads(cuda ? 1 : 6);
    if (cuda) {
        OrtCUDAProviderOptionsV2* o = nullptr;
        Ort::ThrowOnError(Ort::GetApi().CreateCUDAProviderOptions(&o));
        std::unique_ptr<OrtCUDAProviderOptionsV2, void (*)(OrtCUDAProviderOptionsV2*)> hold(
            o, [](OrtCUDAProviderOptionsV2* p) { Ort::GetApi().ReleaseCUDAProviderOptions(p); });
        const char* k[] = {"cudnn_conv_algo_search", "arena_extend_strategy", "cudnn_conv_use_max_workspace"};
        const char* v[] = {"HEURISTIC", "kSameAsRequested", "1"};
        Ort::ThrowOnError(Ort::GetApi().UpdateCUDAProviderOptions(o, k, v, 3));
        // For tests: at most this many MB for each network, as on a card that is nearly full. (Every call
        // puts the options it does not name back to their defaults, hence all four.)
        if (const char* mb = std::getenv("LAT_GPU_MB")) {
            const char *k2[] = {k[0], k[1], k[2], "gpu_mem_limit"};
            const std::string lim = std::to_string((size_t)std::atoi(mb) << 20);
            const char *v2[] = {v[0], v[1], v[2], lim.c_str()};
            Ort::ThrowOnError(Ort::GetApi().UpdateCUDAProviderOptions(o, k2, v2, 4));
        }
        so.AppendExecutionProvider_CUDA_V2(*o);
    }
    return std::unique_ptr<Ort::Session>(new Ort::Session(*G.env, path.c_str(), so));
}

// Each session keeps the memory of its largest run so far. `release`: give back what this run did not leave in use.
static bool g_shrink = false;
static Ort::RunOptions& run_options(bool release = false) {
    static Ort::RunOptions plain, shrink;
    static std::once_flag once;
    std::call_once(once, [] { shrink.AddConfigEntry("memory.enable_memory_arena_shrinkage", "gpu:0"); });
    return g_shrink || release ? shrink : plain;
}
static Ort::MemoryInfo cpu_mem() { return Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault); }

// ------------------------------------------------------------------------------------------- the card's clock
// An idle card lowers its clock: on the RTX 3070 the first job after 8 s of reading took 300 ms instead of 18 (tools/
// gpu_ramp.py), and small regular jobs lower it further (tools/gpu_awake.py). So the card is woken by a short burst of
// real work just before it is needed (POST /v1/wake, sent while the reader scrolls or points at a page) and kept busy
// between a page and its clean call. The burst stops as soon as a page's own work reaches the card.
static std::atomic<int> g_gpu_busy{0};
static std::atomic<double> g_gpu_last{0}, g_awake_until{0}, g_awake_since{0};
struct GpuUse {
    GpuUse() { g_gpu_busy++; }
    ~GpuUse() { g_gpu_last = now_ms(), g_gpu_busy--; }
};
static std::mutex g_awake_mx;
static std::condition_variable g_awake_cv;
static void gpu_awake_loop() {
    const int n = 320;
    std::vector<float> img(3 * n * n, 0.8f), msk(n * n, 0.f);
    std::fill(msk.begin() + n * n / 2, msk.begin() + n * n / 2 + 4000, 1.f);
    int64_t s1[4] = {1, 3, n, n}, s2[4] = {1, 1, n, n};
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(g_awake_mx);
            g_awake_cv.wait(lk, [] { return now_ms() < g_awake_until; });
        }
        g_awake_since = now_ms();
        while (now_ms() < g_awake_until) {
            if (g_gpu_busy) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                continue;
            }
            try {
                auto mi = cpu_mem();
                Ort::Value in[2] = {Ort::Value::CreateTensor<float>(mi, img.data(), img.size(), s1, 4), Ort::Value::CreateTensor<float>(mi, msk.data(), msk.size(), s2, 4)};
                const char *inn[] = {"image", "mask"}, *on[] = {"output"};
                G.aot->Run(run_options(), inn, in, 2, on, 1);
            } catch (const std::exception&) {
                g_awake_until = 0;
            }
        }
        g_awake_since = 0, g_gpu_last = now_ms();
    }
}
// Whether the clock is still down. The card needs about 0.3 s of work to raise it, however short the work is.
static bool gpu_asleep() {
    if (g_gpu_busy || now_ms() - g_gpu_last < 1500) return false;
    double since = g_awake_since;
    return !since || now_ms() - since < 200;
}
static void gpu_awake(double ms) {
    if (!G.cuda) return;
    static std::once_flag once;
    std::call_once(once, [] { std::thread(gpu_awake_loop).detach(); });
    {
        std::lock_guard<std::mutex> lk(g_awake_mx);
        g_awake_until = std::max(g_awake_until.load(), now_ms() + ms);
    }
    g_awake_cv.notify_one();
}
// The reader is about to need a page. Nothing to do while the clock is still up from the last job.
static void gpu_wake() {
    if (!g_gpu_busy && now_ms() - g_gpu_last > 900) gpu_awake(350);
}

static void note_memory(const char* step);
static bool gpu_detector(const float* x, int H, int W, std::map<std::string, DetOut>& outs);
// Set when the page's detector has left the GPU: the layout waits for it. (Not a polling sleep: Windows rounds a sleep
// of 0.2 ms up to its timer, 1 to 15 ms.)
struct Gate {
    std::mutex m;
    std::condition_variable cv;
    bool open = false;
    void shut() { std::lock_guard<std::mutex> lk(m); open = false; }
    void pass() { { std::lock_guard<std::mutex> lk(m); open = true; } cv.notify_all(); }
    void wait(int ms) { std::unique_lock<std::mutex> lk(m); cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return open; }); }
};
static Gate g_det_done;

static bool gpu_load(const std::wstring& models) {
    // CUDA first; without it (no NVIDIA GPU, missing DLL) OneOCR's own INT8 detector and CPU sessions are used.
    for (int pass = 0; pass < 2; pass++) {
        bool cuda = pass == 0;
        try {
            if (cuda) G.det = gpu_session(models + L"\\ocr_detector_gpu.onnx", true);
            G.layout = gpu_session(models + L"\\layout-yolo26s.onnx", cuda);
            G.aot = gpu_session(models + (cuda ? L"\\aot-inpainting-fp16.onnx" : L"\\aot-inpainting.onnx"), cuda);
            G.lama = gpu_session(models + L"\\lama-manga.onnx", cuda);
            G.cuda = cuda;
            break;
        } catch (const std::exception& e) {
            G.det.reset(), G.layout.reset(), G.aot.reset(), G.lama.reset();
            G.why = e.what();
            if (!cuda) return false;
            std::fprintf(stderr, "CUDA unavailable, using the CPU: %s\n", e.what());
        }
    }
    if (G.det) {
        Ort::AllocatorWithDefaultOptions al;
        for (size_t i = 0; i < G.det->GetOutputCount(); i++) G.det_out.push_back(G.det->GetOutputNameAllocated(i, al).get());
        g_detector_hook = gpu_detector;
    }
    return true;
}

static bool gpu_detector(const float* x, int H, int W, std::map<std::string, DetOut>& outs) {
    // On a card that is still asleep the detector takes about 190 ms instead of 30. The processor needs less for the
    // same numbers (OneOCR's own INT8 graph); the layout and the wake burst raise the clock meanwhile.
    static int calls = 0;
    static const char* alt = std::getenv("LAT_COLD_ALT");  // tools/cold_bench.py
    if (gpu_asleep() && !(alt && calls++ % 2)) {
        g_det_done.pass();
        return false;
    }
    try {
        int64_t sh[4] = {1, 3, H, W};
        Ort::Value in = Ort::Value::CreateTensor<float>(cpu_mem(), const_cast<float*>(x), (size_t)3 * H * W, sh, 4);
        const char* inn[] = {"data"};
        std::vector<const char*> on;
        for (auto& s : G.det_out) on.push_back(s.c_str());
        GpuUse use;
        Span sp("det");
        auto r = G.det->Run(run_options(), inn, &in, 1, on.data(), on.size());
        for (size_t i = 0; i < r.size(); i++) {
            DetOut& o = outs[G.det_out[i]];
            auto info = r[i].GetTensorTypeAndShapeInfo();
            for (int64_t d : info.GetShape()) o.shape.push_back(d);
            const float* p = r[i].GetTensorMutableData<float>();
            o.v.assign(p, p + info.GetElementCount());
        }
        g_det_done.pass();
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "GPU detector failed, using the CPU one: %s\n", e.what());
        g_det_done.pass();
        return false;
    }
}

// ------------------------------------------------------------------------------------------- layout (KoharuLayout.ts)
struct LayoutDet {
    int label = 0;  // 0 text, 1 onomatopoeia, 2 bubble, 3 panel
    float score = 0;
    double x = 0, y = 0, w = 0, h = 0;
    int cb[4] = {0, 0, 0, 0};  // the mask's crop box [x1, y1, x2, y2)
};
struct Layout {
    int W = 0, H = 0, mw = 0, mh = 0;
    std::vector<LayoutDet> dets;
    std::vector<float> raw_scores, raw_boxes, masks;  // as the model returned them (n, n x 4, n x mh x mw)
    std::vector<int64_t> raw_labels;
    bool ok = false;
    std::string err;
};

static double py_round(double v) {
    double f = std::floor(v), frac = v - f;
    if (std::fabs(frac - 0.5) < 1e-12) return std::fmod(f, 2.0) == 0 ? f : f + 1;
    return std::floor(v + 0.5);
}

static void yolo_letterbox(int h, int w, int size, int64_t lb[10]) {
    double g = std::min((double)size / h, (double)size / w);
    int rw = (int)std::min(std::max(py_round(w * g), 1.0), (double)size);
    int rh = (int)std::min(std::max(py_round(h * g), 1.0), (double)size);
    int ow = rw + (size - rw) % 32, oh = rh + (size - rh) % 32;
    double px = py_round((ow - rw) / 2.0 - 0.1), py = py_round((oh - rh) / 2.0 - 0.1);
    double mh = oh / 4.0, mw = ow / 4.0;
    double mg = std::min(mh / h, mw / w);
    double pw = (mw - py_round(w * mg)) / 2, ph = (mh - py_round(h * mg)) / 2;
    auto clampd = [](double v, double lo, double hi) { return std::min(std::max(v, lo), hi); };
    double mt = clampd(py_round(ph - 0.1), 0, mh), ml = clampd(py_round(pw - 0.1), 0, mw);
    double mb = clampd(mh - py_round(ph + 0.1), mt + 1, mh), mr = clampd(mw - py_round(pw + 0.1), ml + 1, mw);
    double v[10] = {(double)rh, (double)rw, (double)oh, (double)ow, py, px, mt, mb, ml, mr};
    for (int i = 0; i < 10; i++) lb[i] = (int64_t)v[i];
}

// `wait`: called when only the run itself is left
static void run_layout(const u8* rgb, int W, int H, Layout& L, const std::function<void()>& wait) {
    try {
        std::vector<u8> rgba((size_t)W * H * 4);
        for (size_t i = 0, n = (size_t)W * H; i < n; i++)
            rgba[4 * i] = rgb[3 * i], rgba[4 * i + 1] = rgb[3 * i + 1], rgba[4 * i + 2] = rgb[3 * i + 2], rgba[4 * i + 3] = 255;
        float thr[5] = {0.25f, 0.25f, 0.25f, 0.25f, INFINITY};
        int64_t lb[10], s1[3] = {H, W, 4}, s2[1] = {5}, s3[1] = {10};
        yolo_letterbox(H, W, 1024, lb);
        auto mi = cpu_mem();
        std::vector<Ort::Value> in;
        in.push_back(Ort::Value::CreateTensor<uint8_t>(mi, rgba.data(), rgba.size(), s1, 3));
        in.push_back(Ort::Value::CreateTensor<float>(mi, thr, 5, s2, 1));
        in.push_back(Ort::Value::CreateTensor<int64_t>(mi, lb, 10, s3, 1));
        const char* inn[] = {"rgba", "thresholds", "lb"};
        const char* on[] = {"scores", "labels", "boxes", "masks"};
        wait();
        GpuUse use;
        Span sp("layout");
        auto r = G.layout->Run(run_options(), inn, in.data(), 3, on, 4);
        size_t n = (size_t)r[0].GetTensorTypeAndShapeInfo().GetShape()[0];
        auto ms = r[3].GetTensorTypeAndShapeInfo().GetShape();
        L.W = W, L.H = H, L.mh = (int)ms[1], L.mw = (int)ms[2];
        const float *sc = r[0].GetTensorMutableData<float>(), *bx = r[2].GetTensorMutableData<float>(), *mk = r[3].GetTensorMutableData<float>();
        const int64_t* la = r[1].GetTensorMutableData<int64_t>();
        L.raw_scores.assign(sc, sc + n), L.raw_boxes.assign(bx, bx + 4 * n), L.raw_labels.assign(la, la + n);
        L.masks.assign(mk, mk + n * L.mh * L.mw);
        for (size_t i = 0; i < n; i++) {
            LayoutDet d;
            d.label = (int)la[i], d.score = sc[i];
            double cx = (double)bx[4 * i] * W, cy = (double)bx[4 * i + 1] * H, bw = (double)bx[4 * i + 2] * W, bh = (double)bx[4 * i + 3] * H;
            d.x = cx - bw / 2, d.y = cy - bh / 2, d.w = bw, d.h = bh;
            d.cb[0] = (int)std::min((double)W, std::max(0.0, py_round(cx - bw / 2)));
            d.cb[1] = (int)std::min((double)H, std::max(0.0, py_round(cy - bh / 2)));
            d.cb[2] = (int)std::min((double)W, std::max(0.0, py_round(cx + bw / 2)));
            d.cb[3] = (int)std::min((double)H, std::max(0.0, py_round(cy + bh / 2)));
            L.dets.push_back(d);
        }
        L.ok = true;
    } catch (const std::exception& e) {
        L.err = e.what();
    }
}

// The detection's mask over a page window, thresholded at zero (rasterizeMask / sampleMaskLogit)
static void raster_mask(const Layout& L, int k, int x0, int y0, int w, int h, std::vector<u8>& out) {
    out.assign((size_t)w * h, 0);
    const LayoutDet& d = L.dets[k];
    const float* m = &L.masks[(size_t)k * L.mw * L.mh];
    std::vector<int> xa(w), xb(w);
    std::vector<double> lx(w);
    for (int x = 0; x < w; x++) {
        double sx = std::max(0.0, ((x0 + x + 0.5) * L.mw) / L.W - 0.5);
        xa[x] = std::min((int)std::floor(sx), L.mw - 1), xb[x] = std::min(xa[x] + 1, L.mw - 1), lx[x] = sx - xa[x];
    }
    for (int y = std::max(0, d.cb[1] - y0); y < std::min(h, d.cb[3] - y0); y++) {
        double sy = std::max(0.0, ((y0 + y + 0.5) * L.mh) / L.H - 0.5);
        int ya = std::min((int)std::floor(sy), L.mh - 1), yb = std::min(ya + 1, L.mh - 1);
        double ly = sy - ya;
        const float *a = m + (size_t)ya * L.mw, *b = m + (size_t)yb * L.mw;
        for (int x = std::max(0, d.cb[0] - x0); x < std::min(w, d.cb[2] - x0); x++) {
            double t = a[xa[x]] * (1 - lx[x]) + a[xb[x]] * lx[x], u = b[xa[x]] * (1 - lx[x]) + b[xb[x]] * lx[x];
            if (t * (1 - ly) + u * ly > 0) out[(size_t)y * w + x] = 1;
        }
    }
}
