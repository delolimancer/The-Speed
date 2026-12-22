// The parts of OneOCR's line networks that run on the card (tools/make_line_models.py): the CNN of the classifier and
// of the Latin recognizer, and the output layer of the CJK recognizer. A page's lines are laid out side by side on strips
// of a fixed width, and a run reads a whole block of strips: 60 lines take 5 to 9 ms, where the processor needs 200 to
// 500 ms of its cores' time. The recurrent halves stay on the processor (INT8, exactly the original). Part of engine.cpp.
struct LineNet {
    std::unique_ptr<Ort::Session> s, head;
    std::vector<int> levels;      // the masks it takes: 1 / 2, 1 / 4, ... of the strip's width
    std::vector<std::string> in;  // px, m1, m2, ...
    std::string out;              // feat<stride>
    int stride = 1, align = 1;    // columns per feature; where a line may start
};
static const char* const LINE_NET_FILE[] = {"001", "008", "003"};
static const int LINE_NETS = 3;
static LineNet g_line_net[LINE_NETS];
static std::wstring g_line_dir;
static const int STRIP_W = 2048, STRIP_ROWS = 4;  // (8 rows a run: 2 ms less on a full page, 240 MB more on the card)

static int line_net(const std::wstring& model, LineFiles& o) {
    size_t p = model.find_last_of(L"\\/");
    std::wstring f = p == std::wstring::npos ? model : model.substr(p + 1);
    for (int k = 0; k < LINE_NETS; k++) {
        std::wstring n(LINE_NET_FILE[k], LINE_NET_FILE[k] + 3);
        if (f.compare(0, 4, n + L"_") != 0 || (!g_line_net[k].s && !g_line_net[k].head)) continue;
        if (g_line_net[k].s) o.tail = g_line_dir + n + L"_tail.onnx";
        else o.front = g_line_dir + n + L"_front.onnx";
        return k;
    }
    return -1;
}

// Runs strips [b, 60, w, 3]; `at`: per line its strip and first column
static void run_strips(LineNet& N, int b, int w, const std::vector<LineImg>& in, const std::vector<LineFeat*>& out, const std::vector<std::array<int, 3>>& at) {
    std::vector<u8> px((size_t)b * 60 * w * 3, 0);
    std::vector<std::vector<float>> m(N.levels.size());
    for (size_t l = 0; l < m.size(); l++) m[l].assign((size_t)b * (w >> N.levels[l]), 0.f);
    for (auto& a : at) {
        const LineImg& L = in[a[0]];
        for (int y = 0; y < 60; y++) std::memcpy(&px[(((size_t)a[1] * 60 + y) * w + a[2]) * 3], L.px + (size_t)y * L.w * 3, (size_t)L.w * 3);
        for (size_t l = 0; l < m.size(); l++) {
            float* r = &m[l][(size_t)a[1] * (w >> N.levels[l]) + (a[2] >> N.levels[l])];
            std::fill(r, r + (L.w >> N.levels[l]), 1.f);
        }
    }
    auto mi = cpu_mem();
    std::vector<Ort::Value> iv;
    std::vector<const char*> inn;
    int64_t s[4] = {b, 60, w, 3};
    iv.push_back(Ort::Value::CreateTensor<uint8_t>(mi, px.data(), px.size(), s, 4));
    for (size_t l = 0; l < m.size(); l++) {
        int64_t q[4] = {b, 1, 1, w >> N.levels[l]};
        iv.push_back(Ort::Value::CreateTensor<float>(mi, m[l].data(), m[l].size(), q, 4));
    }
    for (auto& n : N.in) inn.push_back(n.c_str());
    const char* on[] = {N.out.c_str()};
    GpuUse use;
    Span sp(N.out + "x" + std::to_string(b));
    auto r = N.s->Run(run_options(), inn.data(), iv.data(), iv.size(), on, 1);
    auto sh = r[0].GetTensorTypeAndShapeInfo().GetShape();
    const float* p = r[0].GetTensorMutableData<float>();
    const int C = (int)sh[1], H = (int)sh[2], T = (int)sh[3];
    for (auto& a : at) {
        LineFeat& F = *out[a[0]];
        F.C = C, F.H = H, F.T = in[a[0]].w / N.stride;
        F.v.resize((size_t)C * H * F.T);
        const float* q = p + (size_t)a[1] * C * H * T + a[2] / N.stride;
        for (int k = 0; k < C * H; k++) std::memcpy(&F.v[(size_t)k * F.T], q + (size_t)k * T, (size_t)F.T * 4);
    }
}

// Every line's features; a line without (too long for a strip) is read whole on the processor
static bool line_cnn(int net, const std::vector<LineImg>& in, const std::vector<LineFeat*>& out) {
    LineNet& N = g_line_net[net];
    std::vector<int> ord(in.size());
    for (size_t i = 0; i < ord.size(); i++) ord[i] = (int)i;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return in[a].w > in[b].w; });
    try {
        std::vector<std::pair<int, std::vector<std::array<int, 3>>>> rows;  // first free column, its lines
        for (int i : ord) {
            int w = in[i].w;
            if (w > STRIP_W) continue;
            size_t r = 0;
            while (r < rows.size() && rows[r].first + w > STRIP_W) r++;
            if (r == rows.size()) rows.push_back({0, {}});
            rows[r].second.push_back({i, 0, rows[r].first});
            rows[r].first += (w / N.align + 1) * N.align;  // at least one column of zeros at every resolution
        }
        for (size_t r = 0; r < rows.size(); r += STRIP_ROWS) {
            int n = (int)std::min<size_t>(STRIP_ROWS, rows.size() - r);
            std::vector<std::array<int, 3>> at;
            for (int k = 0; k < n; k++)
                for (auto a : rows[r + k].second) a[1] = k, at.push_back(a);
            run_strips(N, (n + 1) / 2 * 2, STRIP_W, in, out, at);  // few distinct shapes: the first run of each is slower
        }
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "lines on the GPU failed, using the CPU: %s\n", e.what());
        for (auto* f : out) f->v.clear();
        return false;
    }
}

// The CJK output layer, HEAD_ROWS columns of text at a time: the processor would need 4 ms a line for its 32632 classes
static const int HEAD_ROWS = 128;
static bool line_head(int net, int width, int classes, float floor, const std::vector<HeadRows>& rows) {
    struct Piece { const HeadRows* r; int from, n, at; };
    std::vector<Piece> ps;
    std::vector<u8> q((size_t)HEAD_ROWS * width);
    int used = 0;
    auto run = [&] {
        if (!used) return;
        std::memset(&q[(size_t)used * width], 128, (size_t)(HEAD_ROWS - used) * width);
        auto mi = cpu_mem();
        int64_t s[2] = {HEAD_ROWS, width}, one = 1;
        Ort::Value in[2] = {Ort::Value::CreateTensor<uint8_t>(mi, q.data(), q.size(), s, 2), Ort::Value::CreateTensor<float>(mi, &floor, 1, &one, 1)};
        const char *inn[] = {"q", "floor"}, *on[] = {"v", "id"};
        GpuUse use;
        Span sp("head");
        auto r = g_line_net[net].head->Run(run_options(), inn, in, 2, on, 2);
        const float* v = r[0].GetTensorMutableData<float>();
        const int64_t* id = r[1].GetTensorMutableData<int64_t>();
        const size_t n = r[1].GetTensorTypeAndShapeInfo().GetElementCount();
        size_t k = 0;
        for (auto& p : ps) {  // (the pieces follow each other, and so do the ids)
            Likely& o = *p.r->out;
            for (int t = 0; t < p.n; t++) {
                const int64_t base = (int64_t)(p.at + t) * classes;
                for (; k < n && id[k] < base + classes; k++) o.id.push_back((int)(id[k] - base)), o.v.push_back(v[k]);
                o.at.push_back((int)o.id.size());
            }
        }
        ps.clear(), used = 0;
    };
    try {
        for (auto& r : rows) {
            r.out->clear(), r.out->at.push_back(0);
            for (int from = 0; from < r.n;) {
                int n = std::min(r.n - from, HEAD_ROWS - used);
                std::memcpy(&q[(size_t)used * width], r.q + (size_t)from * width, (size_t)n * width);
                ps.push_back({&r, from, n, used});
                used += n, from += n;
                if (used == HEAD_ROWS) run();
            }
        }
        run();
        return true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "output layer on the GPU failed, using the CPU: %s\n", e.what());
        return false;
    }
}

static void lines_load(const std::wstring& models) {
    g_line_dir = models + L"\\lines\\";
    Ort::AllocatorWithDefaultOptions al;
    for (int k = 0; k < LINE_NETS; k++) {
        LineNet& N = g_line_net[k];
        const std::wstring f = g_line_dir + std::wstring(LINE_NET_FILE[k], LINE_NET_FILE[k] + 3);
        auto there = [](const std::wstring& p) { return GetFileAttributesW(p.c_str()) != INVALID_FILE_ATTRIBUTES; };
        if (there(f + L"_head.onnx")) N.head = gpu_session(f + L"_head.onnx", true);
        if (N.head || !there(f + L"_cnn.onnx")) continue;
        N.s = gpu_session(f + L"_cnn.onnx", true);
        for (size_t i = 0; i < N.s->GetInputCount(); i++) {
            N.in.push_back(N.s->GetInputNameAllocated(i, al).get());
            if (i) N.levels.push_back(std::atoi(N.in[i].c_str() + 1));
        }
        N.out = N.s->GetOutputNameAllocated(0, al).get();
        N.stride = std::atoi(N.out.c_str() + 4);
        N.align = std::max(N.stride, 1 << N.levels.back());
    }
    g_line_net_hook = line_net, g_lines_hook = line_cnn, g_head_hook = line_head;
}

// One run of every line network, `rows` strips
static void lines_run(int rows) {
    std::vector<u8> px((size_t)60 * 2000 * 3, 200);
    for (int k = 0; k < LINE_NETS; k++) {
        if (!g_line_net[k].s) continue;
        std::vector<LineFeat> f(rows);
        std::vector<LineFeat*> o;
        for (auto& x : f) o.push_back(&x);
        line_cnn(k, std::vector<LineImg>(rows, LineImg{px.data(), 2000}), o);
    }
}
static void lines_warm() {
    for (int rows = STRIP_ROWS; rows >= 2; rows -= 2) lines_run(rows);
    for (int k = 0; k < LINE_NETS; k++)
        if (g_line_net[k].head) {
            std::vector<u8> q((size_t)HEAD_ROWS * 256, 128);
            Likely o;
            line_head(k, 256, 32632, -9.f, {{q.data(), HEAD_ROWS, &o}});
        }
}
