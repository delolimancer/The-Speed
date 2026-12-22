// thespeed_engine: the native backend of The;Speed. One process on 127.0.0.1 that does the heavy part of a page:
//   POST /v1/page    body: the image file (PNG / JPEG / GIF / BMP), or raw RGBA with "X-Raw: <w>x<h>"
//                 X-Stream: 1: the answer in parts, the layout first (see PageOptions); X-Ocr-Only: 1: the text alone
//                    -> [u32 n][JSON, n bytes, padded to 4][mask logits, float32]: OneOCR lines + YOLO26s layout + page id
//   POST /v1/clean   body: [u32 page][u32 count] then per line [u32 k][k x (f32 x, f32 y)]
//                    -> [u32 n][JSON padded to 4][patches RGBA]: the page with those lines erased (alpha 0: unchanged)
//   POST /v1/wake    -> 204; the reader is about to need a page: raises the card's clock (gpu.inc)
//   GET  /v1/health  -> JSON
// OneOCR runs as in the standalone engine (oneocr/, CPU build of ONNX Runtime) except for its detector network, which
// runs on CUDA with the same integer arithmetic. Layout and inpainting run on CUDA (src/gpu.inc, src/clean.inc).
// Only extension pages may call it: a web page's Origin is refused, and the Host must be the loopback address.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <psapi.h>
#include <ws2tcpip.h>
#undef small
#undef near
#undef far
#undef FAR
#undef NEAR
#undef IN
#undef OUT
#undef ERROR
#undef DELETE
#undef DIFFERENCE
#undef interface
#undef ABSOLUTE
#undef RELATIVE
#undef OPTIONAL
#define LAT_ENGINE
#include "../oneocr/oneocr_core.cpp"
#include "../oneocr/core/image.inc"
#include "gpu.inc"
#include "clean.inc"
#include "lines.inc"
#include <deque>
#include <future>
#include <fcntl.h>
#include <io.h>
#pragma comment(lib, "ws2_32.lib")

static const char* VERSION = "1.1.0";
static void* g_ocr = nullptr;
static std::mutex g_ocr_mx, g_pages_mx, g_clean_mx;
static bool g_log = false;
static const char* g_stage = "start";

struct Page {
    uint32_t id = 0;
    int W = 0, H = 0;
    std::vector<u8> rgb;
    Layout L;
};
static std::deque<std::shared_ptr<Page>> g_pages;
static std::atomic<uint32_t> g_next{1};

static void put_u32(std::string& s, uint32_t v) { s.append((const char*)&v, 4); }
static std::string framed(std::string js) {
    while (js.size() % 4) js.push_back(' ');
    std::string o;
    put_u32(o, (uint32_t)js.size());
    return o + js;
}
static std::string err_json(const std::string& e) {
    JW w;
    w.raw("{"), w.key("error"), w.str(e), w.raw("}");
    return w.s;
}

// The part of a mask the extension samples: balloons only (nothing else reads masks with this model), the cells its
// bilinear projection touches inside the detection's box
struct MaskCrop { int x = 0, y = 0, w = 0, h = 0; };
static MaskCrop mask_crop(const Layout& L, size_t i) {
    const LayoutDet& d = L.dets[i];
    MaskCrop c;
    if (d.label != 2 || d.cb[2] <= d.cb[0] || d.cb[3] <= d.cb[1]) return c;
    auto cell = [](int p, int n, int page) { return std::min((int)std::floor(std::max(0.0, ((p + 0.5) * n) / page - 0.5)), n - 1); };
    c.x = cell(d.cb[0], L.mw, L.W), c.y = cell(d.cb[1], L.mh, L.H);
    c.w = std::min(cell(d.cb[2] - 1, L.mw, L.W) + 1, L.mw - 1) - c.x + 1;
    c.h = std::min(cell(d.cb[3] - 1, L.mh, L.H) + 1, L.mh - 1) - c.y + 1;
    return c;
}

// How a caller wants a page read. `emit` (X-Stream: 1): the layout is sent as soon as it is known, about 70 ms before
// OneOCR has read the last line, so that the extension can work out the balloons' shapes meanwhile. The answer is then
// a row of parts [u32 json bytes][u32 mask bytes][json][masks]: first the layout, last the text.
struct PageOptions {
    std::string raw;        // "<w>x<h>": the body is RGBA
    bool ocr_only = false;  // a part of a page read again: no layout, not kept for a clean call
    std::function<bool(const std::string&)> emit;
};
static std::string part(const std::string& json, const std::string& blob) {
    uint32_t n[2] = {(uint32_t)json.size(), (uint32_t)blob.size()};
    return std::string((const char*)n, 8) + json + blob;
}

static bool do_page(const std::string& body, const PageOptions& opt, std::string& out, std::string& err) {
    double t0 = now_ms();
    const std::string& raw = opt.raw;
    auto P = std::make_shared<Page>();
    int rw = 0, rh = 0;
    if (!raw.empty()) {
        if (std::sscanf(raw.c_str(), "%dx%d", &rw, &rh) != 2 || rw <= 0 || rh <= 0 || body.size() != (size_t)rw * rh * 4)
            return err = "bad raw size", false;
        P->W = rw, P->H = rh, P->rgb.resize((size_t)rw * rh * 3);
        const u8* s = (const u8*)body.data();
        for (size_t i = 0, n = (size_t)rw * rh; i < n; i++) std::memcpy(&P->rgb[3 * i], s + 4 * i, 3);
    } else if (!decode_image(body, P->rgb, P->W, P->H, err)) {
        return false;
    }
    double t1 = now_ms(), t_ocr = 0, t_lay = 0, t_det = 0;
    std::lock_guard<std::mutex> lk(g_ocr_mx);
    double t2 = now_ms();
    g_det_done.shut();
    g_span_t0 = t2, g_spans.clear();
    P->id = g_next++;
    const Layout& L = P->L;
    // the layout as JSON (without the opening comma) and the balloons' masks
    auto layout_json = [&](std::string& s, std::string& masks) {
        if (!L.ok) return (void)(s += "\"layoutError\":" + err_json(L.err));
        char b[256];
        s += "\"layout\":{\"maskW\":" + std::to_string(L.mw) + ",\"maskH\":" + std::to_string(L.mh) + ",\"dets\":[";
        for (size_t i = 0; i < L.raw_scores.size(); i++) {
            const float* x = &L.raw_boxes[4 * i];
            MaskCrop c = mask_crop(L, i);
            std::snprintf(b, sizeof b, "%s[%d,%.9g,%.9g,%.9g,%.9g,%.9g,%d,%d,%d,%d]", i ? "," : "", (int)L.raw_labels[i], L.raw_scores[i], x[0], x[1], x[2], x[3], c.x, c.y, c.w, c.h);
            s += b;
        }
        s += "]}";
        for (size_t i = 0; i < L.dets.size(); i++) {
            MaskCrop c = mask_crop(L, i);
            for (int y = 0; y < c.h; y++) masks.append((const char*)&L.masks[(i * L.mh + c.y + y) * L.mw + c.x], (size_t)c.w * 4);
        }
    };
    std::string head = "{\"page\":" + std::to_string(P->id) + ",\"width\":" + std::to_string(P->W) + ",\"height\":" + std::to_string(P->H) + ",";
    bool sent = true;
    std::thread lay;
    if (!opt.ocr_only) lay = std::thread([&] {
        // the detector goes to the GPU first: OCR is the longer branch
        run_layout(P->rgb.data(), P->W, P->H, P->L, [&] {
            if (g_detector_hook) g_det_done.wait(80);
            t_det = now_ms() - t2;
        });
        t_lay = now_ms() - t2;
        if (opt.emit) {
            std::string s = head, masks;
            layout_json(s, masks);
            char b[64];
            std::snprintf(b, sizeof b, ",\"ms\":{\"layout\":%.1f}}", t_lay);
            sent = opt.emit(part(s + b, masks));
        }
    });
    static const bool prof = std::getenv("LAT_PROF") != nullptr;  // where the reading's time goes, to stderr
    if (prof) on_prof(1, nullptr);
    char* js = oc_run(g_ocr, P->rgb.data(), P->W, P->H, P->W * 3);
    if (prof && js) {
        i64 v[16];
        on_prof(0, v);
        std::fprintf(stderr, "prof lines found %.1f, read1 %.1f, read2 %.1f, end %.1f | threads: rectify %.0f cls %.0f layout %.0f recognize %.0f decode %.0f feat %.0f rej %.0f feat2 %.0f conf %.0f boxes %.0f | again: %d read, %d classified\n", g_stage_ms[0] - t2,
                     g_stage_ms[1] - t2, g_stage_ms[2] - t2, now_ms() - t2, v[0] / 1e6, v[1] / 1e6, v[2] / 1e6, v[3] / 1e6, v[4] / 1e6, v[5] / 1e6, v[6] / 1e6, v[7] / 1e6, v[8] / 1e6, v[9] / 1e6, g_reread.exchange(0), g_reclass.exchange(0));
    }
    if (!js) err = oc_error(g_ocr);
    t_ocr = now_ms() - t2;
    if (lay.joinable()) lay.join();
    if (prof) std::fprintf(stderr, "card:%s\n", g_spans.c_str());
    if (!js) return false;
    if (!sent) return oc_free(js), err = "the caller is gone", false;
    if (!opt.ocr_only) gpu_awake(250);  // the clean call follows within this time
    std::string s = head + "\"ocr\":" + js, masks;
    oc_free(js);
    char b[256];
    if (!opt.emit && !opt.ocr_only) s += ",", layout_json(s, masks);
    std::snprintf(b, sizeof b, ",\"ms\":{\"decode\":%.1f,\"wait\":%.1f,\"det\":%.1f,\"ocr\":%.1f,\"layout\":%.1f,\"total\":%.1f}}", t1 - t0, t2 - t1, t_det, t_ocr, t_lay, now_ms() - t0);
    s += b;
    if (g_log) std::printf("page %u %dx%d%s\n", P->id, P->W, P->H, b), std::fflush(stdout);
    out = opt.emit ? part(s, "") : framed(s) + masks;
    if (opt.ocr_only) return true;
    std::lock_guard<std::mutex> lp(g_pages_mx);
    g_pages.push_back(P);
    while (g_pages.size() > 4) g_pages.pop_front();
    return true;
}

static bool do_clean(const std::string& body, std::string& out, std::string& err) {
    double t0 = now_ms();
    size_t at = 0;
    auto u32 = [&](uint32_t& v) { if (at + 4 > body.size()) return false; std::memcpy(&v, &body[at], 4); at += 4; return true; };
    uint32_t id, n;
    if (!u32(id) || !u32(n) || n > 100000) return err = "bad request", false;
    std::vector<Poly> polys(n);
    for (auto& p : polys) {
        uint32_t k;
        if (!u32(k) || k > 10000 || at + 8 * (size_t)k > body.size()) return err = "bad polygon", false;
        for (uint32_t i = 0; i < k; i++, at += 8) {
            float xy[2];
            std::memcpy(xy, &body[at], 8);
            p.push_back({xy[0], xy[1]});
        }
    }
    std::shared_ptr<Page> P;
    {
        std::lock_guard<std::mutex> lk(g_pages_mx);
        for (auto& q : g_pages) if (q->id == id) P = q;
    }
    if (!P) return err = "unknown page", false;
    std::vector<u8> rgb = P->rgb, text;
    std::vector<Box> groups;
    CleanStats S;
    {
        std::lock_guard<std::mutex> lk(g_clean_mx);
        clean_page(rgb, P->W, P->H, P->L, polys, text, groups, S);
    }
    std::string s = "{\"patches\":[", px;
    char b[1400];
    for (size_t i = 0; i < groups.size(); i++) {
        const Box& g = groups[i];
        std::snprintf(b, sizeof b, "%s[%d,%d,%d,%d]", i ? "," : "", g.l, g.t, g.r - g.l, g.b - g.t);
        s += b;
        size_t o = px.size();
        px.resize(o + (size_t)area(g) * 4);
        u8* d = (u8*)&px[o];
        for (int y = g.t; y < g.b; y++)
            for (int x = g.l; x < g.r; x++, d += 4) {
                size_t pi = (size_t)y * P->W + x;
                if (text[pi]) std::memcpy(d, &rgb[pi * 3], 3), d[3] = 255;
            }
    }
    std::snprintf(b, sizeof b, "],\"perTile\":\"%s\",\"lines\":%d,\"flat\":%d,\"tiles\":%d,\"lama\":%d,\"ms\":{\"mask\":%.1f,\"model\":%.1f,\"total\":%.1f}}",
                  S.per_tile.substr(0, 900).c_str(), S.lines, S.flat, S.tiles, S.lama, S.mask_ms, S.model_ms, now_ms() - t0);
    s += b;
    if (g_log) std::printf("clean %u%s\n", id, b), std::fflush(stdout);
    out = framed(s) + px;
    return true;
}

// ------------------------------------------------------------------------------------------------------------- HTTP
static bool send_all(SOCKET s, const char* p, size_t n) {
    while (n) {
        int k = send(s, p, (int)std::min<size_t>(n, 1 << 20), 0);
        if (k <= 0) return false;
        p += k, n -= k;
    }
    return true;
}

static std::string lower(std::string s) { for (auto& c : s) c = (char)std::tolower((unsigned char)c); return s; }

static void serve(SOCKET s) {
    BOOL one = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (char*)&one, sizeof one);
    int big = 4 << 20;
    setsockopt(s, SOL_SOCKET, SO_SNDBUF, (char*)&big, sizeof big);
    setsockopt(s, SOL_SOCKET, SO_RCVBUF, (char*)&big, sizeof big);
    std::string buf;
    std::vector<char> tmp(1 << 20);
    for (;;) {
        size_t he;
        while ((he = buf.find("\r\n\r\n")) == std::string::npos) {
            int k = recv(s, tmp.data(), (int)tmp.size(), 0);
            if (k <= 0 || buf.size() > (1 << 16)) return (void)closesocket(s);
            buf.append(tmp.data(), k);
        }
        std::string head = buf.substr(0, he);
        std::map<std::string, std::string> hd;
        size_t eol = head.find("\r\n");
        std::string line = head.substr(0, eol);
        for (size_t p = eol; p != std::string::npos && p + 2 < head.size();) {
            size_t q = head.find("\r\n", p + 2);
            std::string l = head.substr(p + 2, q == std::string::npos ? std::string::npos : q - p - 2);
            size_t c = l.find(':');
            if (c != std::string::npos) {
                size_t v = l.find_first_not_of(' ', c + 1);
                hd[lower(l.substr(0, c))] = v == std::string::npos ? "" : l.substr(v);
            }
            p = q;
        }
        size_t len = (size_t)std::strtoull(hd["content-length"].c_str(), nullptr, 10);
        if (len > ((size_t)400 << 20)) return (void)closesocket(s);
        std::string body = buf.substr(he + 4, len);
        size_t had = body.size();
        body.resize(len);
        while (had < len) {
            int k = recv(s, &body[had], (int)std::min<size_t>(len - had, 1 << 24), 0);
            if (k <= 0) return (void)closesocket(s);
            had += k;
        }
        buf.erase(0, std::min(buf.size(), he + 4 + len));
        std::string method = line.substr(0, line.find(' ')), path = line.substr(method.size() + 1);
        path = path.substr(0, path.find(' '));
        const std::string origin = hd["origin"], host = hd["host"];
        bool local = host.rfind("127.0.0.1", 0) == 0 || host.rfind("localhost", 0) == 0;
        bool allowed = local && (origin.empty() || origin.rfind("chrome-extension://", 0) == 0);
        std::string out, err, type = "application/octet-stream";
        int code = 200;
        bool streaming = false;
        std::string common = "Cache-Control: no-store\r\nConnection: keep-alive\r\n";
        if (allowed && !origin.empty())
            common += "Access-Control-Allow-Origin: " + origin + "\r\nAccess-Control-Allow-Headers: X-Lat, X-Raw, X-Stream, X-Ocr-Only, Content-Type\r\n"
                      "Access-Control-Allow-Methods: GET, POST\r\nAccess-Control-Allow-Private-Network: true\r\nAccess-Control-Max-Age: 86400\r\n";
        if (!allowed) {
            code = 403, type = "application/json", out = err_json("not allowed");
        } else if (method == "OPTIONS") {
            code = 204;
        } else if (path == "/v1/health") {
            type = "application/json";
            JW w;
            w.raw("{"), w.key("engine"), w.str("lat-engine"), w.raw(","), w.key("version"), w.str(VERSION), w.raw(",");
            w.key("cuda"), w.raw(G.cuda ? "true" : "false"), w.raw("}");
            out = w.s;
        } else if (method == "POST" && hd["x-lat"].empty()) {
            code = 403, type = "application/json", out = err_json("X-Lat header missing");
        } else if (method == "POST" && path == "/v1/wake") {
            code = 204, gpu_wake();
        } else if (method == "POST" && (path == "/v1/page" || path == "/v1/clean")) {
            bool ok = false;
            PageOptions opt;
            opt.raw = hd["x-raw"], opt.ocr_only = !hd["x-ocr-only"].empty();
            if (path == "/v1/page" && !hd["x-stream"].empty() && !opt.ocr_only) opt.emit = [&](const std::string& p) {
                std::string h = streaming ? "" : "HTTP/1.1 200 OK\r\nContent-Type: " + type + "\r\nTransfer-Encoding: chunked\r\n" + common + "\r\n";
                streaming = true;
                char n[32];
                std::snprintf(n, sizeof n, "%zx\r\n", p.size());
                h += n + p + "\r\n";
                return send_all(s, h.data(), h.size());
            };
            try {
                ok = path == "/v1/page" ? do_page(body, opt, out, err) : do_clean(body, out, err);
            } catch (const std::exception& e) {
                err = e.what();
            }
            if (!ok) {
                code = path == "/v1/clean" && err == "unknown page" ? 404 : 422, type = "application/json", out = err_json(err);
                std::fprintf(stderr, "%s: %s\n", path.c_str(), err.c_str());
            }
            if (streaming) {  // the last part: the text, or the error (the status line has left already)
                if (!opt.emit(ok ? out : part(out, "")) || !send_all(s, "0\r\n\r\n", 5)) return (void)closesocket(s);
                continue;
            }
        } else {
            code = 404, type = "application/json", out = err_json("no such path");
        }
        std::string h = "HTTP/1.1 " + std::to_string(code) + (code == 200 ? " OK" : code == 204 ? " No Content" : " Error") + "\r\nContent-Type: " + type +
                        "\r\nContent-Length: " + std::to_string(out.size()) + "\r\n" + common + "\r\n";
        if (out.size() < 65536) h += out;
        if (!send_all(s, h.data(), h.size()) || (out.size() >= 65536 && !send_all(s, out.data(), out.size()))) return (void)closesocket(s);
    }
}

static std::wstring exe_dir() {
    wchar_t p[4096];
    DWORD n = GetModuleFileNameW(nullptr, p, 4096);
    std::wstring s(p, n);
    return s.substr(0, s.find_last_of(L"\\/"));
}
static std::string utf8(const std::wstring& w) {
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, 0);
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), &s[0], n, nullptr, nullptr);
    return s;
}

// --log: what a step cost. Windows backs the card's memory with its own commit, so both add up in "private".
static void note_memory(const char* step) {
    if (!g_log) return;
    PROCESS_MEMORY_COUNTERS_EX m{};
    K32GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS*)&m, sizeof m);
    // The whole card: ours is the difference from "start" (other programs move it too)
    typedef int(__cdecl * Info)(size_t*, size_t*);
    static Info info = (Info)GetProcAddress(LoadLibraryExW((exe_dir() + L"\\cudart64_12.dll").c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS), "cudaMemGetInfo");
    size_t f = 0, a = 0;
    if (info) info(&f, &a);
    std::fprintf(stderr, "memory after %-12s private %5.0f MB, working set %5.0f MB, card in use %5.0f MB\n", step, m.PrivateUsage / 1048576.0, m.WorkingSetSize / 1048576.0, (a - f) / 1048576.0);
}

// Runs every graph on typical page shapes, so the first page finds its kernels and buffers ready
static void warm() {
    auto page = [](int w, int h) {
        std::string body((size_t)w * h * 4, (char)255), out, err;
        PageOptions o;
        o.raw = std::to_string(w) + "x" + std::to_string(h);
        do_page(body, o, out, err);
    };
    std::vector<u8> rgb((size_t)1024 * 1024 * 3, 200), pend((size_t)1024 * 1024, 0);
    std::vector<int> lab((size_t)1024 * 1024, 0);
    pend[512 * 1024 + 512] = 1, lab[512 * 1024 + 512] = 1;
    auto go = [&](int w, int h, bool lama) {
        Tile t{{1}, {512, 512, 513, 513}, {512 - w / 2, 512 - h / 2, 512 - w / 2 + w, 512 - h / 2 + h}};
        try {
            run_tile(rgb, pend, lab, 1024, t, lama);
        } catch (const std::exception& e) {  // other programs hold the card's memory: that shape waits for a page that needs it
            std::fprintf(stderr, "no room on the card for %s %dx%d: %.160s\n", lama ? "LaMa" : "AOT", w, h, e.what());
        }
    };
    if (!G.cuda) return page(784, 1145), go(512, 512, false);  // the shapes below are for the card
    // Large shapes first: the memory pools then hold what the small ones need. The other way round every shape added
    // blocks of its own (3 GB on the card and as much commit).
    lines_warm();
    note_memory("lines");
    page(1155, 1620), page(784, 1145), page(1145, 784);
    note_memory("pages");
    go(768, 768, true), go(512, 512, true);
    note_memory("lama");
    for (int h = 768; h >= 320; h -= 64)
        for (int w = 768; w >= 320; w -= 64) go(w, h, false);
    note_memory("aot");
    // The kernels stay compiled; the memory only the largest shapes needed goes back (a later page of that size takes
    // it again, 5 to 15 ms once).
    g_shrink = true;
    page(784, 1145), go(512, 512, false), lines_run(STRIP_ROWS);
    g_shrink = false;
    page(784, 1145), go(512, 512, false);
}

// --stdio: the same two calls over pipes, no network port (tests: tools/engine_bench.py). In: [u32 kind 1 page / 2 clean / 3 wake]
// [u32 n][body]; out: [u32 ok][u32 n][answer, or the error as JSON].
static int stdio_loop() {
    _setmode(_fileno(stdin), _O_BINARY), _setmode(_fileno(stdout), _O_BINARY);
    uint32_t h[2];
    while (std::fread(h, 4, 2, stdin) == 2) {
        std::string body(h[1], 0), out, err;
        if (h[1] && std::fread(&body[0], 1, h[1], stdin) != h[1]) break;
        bool ok = false;
        if (h[0] == 3) {
            gpu_wake();
            uint32_t r[2] = {1, 0};
            std::fwrite(r, 4, 2, stdout), std::fflush(stdout);
            continue;
        }
        try {
            ok = h[0] == 1 ? do_page(body, {}, out, err) : do_clean(body, out, err);
        } catch (const std::exception& e) {
            err = e.what();
        }
        if (!ok) out = err_json(err);
        uint32_t r[2] = {ok, (uint32_t)out.size()};
        std::fwrite(r, 4, 2, stdout), std::fwrite(out.data(), 1, out.size(), stdout), std::fflush(stdout);
    }
    return 0;
}

int wmain(int argc, wchar_t** argv) {
    int port = 8766;
    bool stdio = false;
    for (int i = 1; i < argc; i++) {
        if (!wcscmp(argv[i], L"--port") && i + 1 < argc) port = _wtoi(argv[++i]);
        if (!wcscmp(argv[i], L"--log")) g_log = true;
        if (!wcscmp(argv[i], L"--stdio")) stdio = true;
    }
    SetConsoleOutputCP(CP_UTF8);
    HANDLE mx = CreateMutexW(nullptr, TRUE, (L"Local\\lat_engine_" + std::to_wstring(port)).c_str());
    if (!stdio && mx && GetLastError() == ERROR_ALREADY_EXISTS) return std::printf("thespeed_engine is already running on port %d\n", port), 0;
    double t0 = now_ms();
    std::wstring dir = exe_dir();
    SetUnhandledExceptionFilter([](EXCEPTION_POINTERS* x) -> LONG { HMODULE m = nullptr; wchar_t n[512] = L"?"; GetModuleHandleExW(6, (LPCWSTR)x->ExceptionRecord->ExceptionAddress, &m); GetModuleFileNameW(m, n, 512); std::fprintf(stderr, "crash %08lx in %ls +%llx (stage %s)", x->ExceptionRecord->ExceptionCode, n, (unsigned long long)((char*)x->ExceptionRecord->ExceptionAddress - (char*)m), g_stage); for (int i = 0, k = 0; i < 4000 && k < 12; i++) { char* v = ((char**)x->ContextRecord->Rsp)[i], *e = (char*)GetModuleHandleW(nullptr); if (v > e + 0x1000 && v < e + 0xfd000) std::fprintf(stderr, " %llx", (unsigned long long)(v - e)), k++; } std::fflush(stderr); return EXCEPTION_EXECUTE_HANDLER; });
    g_stage = "gpu";
    if (!gpu_init(dir) || !gpu_load(dir + L"\\models")) return std::fprintf(stderr, "models: %s\n", G.why.c_str()), 1;
    note_memory("pictures' nets");
    if (G.cuda && !std::getenv("LAT_CPU_LINES")) lines_load(dir + L"\\models"), note_memory("line nets");
    g_stage = "oneocr";
    g_ocr = oc_create(utf8(dir + L"\\models\\ocr").c_str(), utf8(dir + L"\\onnxruntime_ocr.dll").c_str(), 0);
    if (!g_ocr) return std::fprintf(stderr, "OneOCR: %s\n", oc_last_error()), 1;
    double t1 = now_ms();
    g_stage = "warm";
    note_memory("loading");
    bool lg = g_log;
    warm();
    note_memory("warm-up");
    if (stdio) {
        stdio_loop();
        std::fflush(stdout);
        std::_Exit(0);  // the threads that keep the card awake may still be running
    }
    g_stage = "serve";
    WSADATA wd;
    WSAStartup(MAKEWORD(2, 2), &wd);
    SOCKET ls = socket(AF_INET, SOCK_STREAM, 0);
    BOOL ex = 1;
    setsockopt(ls, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (char*)&ex, sizeof ex);
    sockaddr_in a{};
    a.sin_family = AF_INET, a.sin_port = htons((u_short)port), a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(ls, (sockaddr*)&a, sizeof a) || listen(ls, 16)) return std::fprintf(stderr, "port %d is taken\n", port), 1;
    std::printf("thespeed_engine %s ready on 127.0.0.1:%d (%s); load %.1f s, warm-up %.1f s\n", VERSION, port, G.cuda ? "CUDA" : "CPU", (t1 - t0) / 1000, (now_ms() - t1) / 1000);
    std::fflush(stdout);
    for (;;) {
        SOCKET s = accept(ls, nullptr, nullptr);
        if (s != INVALID_SOCKET) std::thread(serve, s).detach();
    }
}
