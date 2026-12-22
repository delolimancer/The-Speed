// oneocr_core: the page around oneocr_native's line stages (OneOCR._run with the native pipeline: _lines_native,
// _lines_native_run, flip_decisions, fallback_script, _text_from_ids, _native_results, filter_xy_lines,
// line_confidence, page_angle, reading_order) and the result as JSON. Part of oneocr_core.cpp.

struct OWord {
    std::string text;
    float box[8];
    float conf;
};

struct Item {  // a line that is kept (the Python item dict)
    int i = 0;           // native line index
    Line* r = nullptr;   // its region
    int script = -1;     // after fallback_script
    float hw = 0, flip = 0;
    int cat = 0, style = 0;
    bool has_sconf = false;
    float sconf = 0;
    std::string prof;
    NativeProf* P = nullptr;
    std::string text, visual;
    bool has_bidi = false;
    std::vector<BidiWord> bidi;
    std::vector<std::vector<i64>> w0;
    int layout = 0;
    // results (pre)
    bool has_res = false;
    float q[8];
    float angle = 0;
    std::vector<OWord> words;
    std::vector<int> wgt;
    std::vector<float> wconf;
    bool has_wconf = false;
    bool has_conf = false;
    float conf = 0;  // line confidence (filter_xy_lines)
    bool flipped = false;
    bool has_old = false;  // accent mode: the text was changed; old: the text as read ("accent_old")
    std::string old;
};

struct PageStats {
    int fallback = 0;  // lines the Python code would have taken over (expected never, M2_CORE.md section 2)
};

// A page result (OneOCR.run's dict). Boxes are doubles: the size fix and crop modes map them back to the image.
struct OutWord {
    std::string text;
    bool has_box = true;
    double box[8];
    double conf;
};
struct OutLine {
    std::string text;
    double box[8];
    std::vector<OutWord> words;
    double line_angle;
    int style;
    bool has_sconf;
    double sconf;
    int script;
    double hw_score;
    bool has_score = true;
    double score;
};
struct PageOut {
    double angle = 0;
    int fallback = 0;
    std::vector<OutLine> lines;
};

// accent mode (core/accents.inc)
static bool accent_send(Core& C);
static bool accent_passes(Core& C, void* page, std::vector<Item*>& items, PageStats& pst);

// split_punct
static std::vector<std::vector<i64>> split_punct(const std::vector<std::vector<i64>>& words, const Vocab& v) {
    std::vector<std::vector<i64>> out;
    for (const auto& w : words) {
        size_t n = w.size();
        if (n < 2) {
            out.push_back(w);
            continue;
        }
        std::vector<i64> cur;
        int run = 0;
        for (size_t k = 0; k < n; k++) {
            int tk = v.ctype[(size_t)w[k]];
            if (tk == 7) {
                run++;
                if (run == 1 && 0 < k && k < n - 1 && v.ctype[(size_t)w[k - 1]] != 7 && v.ctype[(size_t)w[k + 1]] == 7) {
                    out.push_back(cur);
                    cur.clear();
                }
            } else {
                if (run > 1) {
                    out.push_back(cur);
                    cur.clear();
                }
                run = 0;
            }
            cur.push_back(w[k]);
        }
        if (!cur.empty()) out.push_back(cur);
    }
    return out;
}

// _text_from_ids
static bool text_from_ids(const std::vector<i64>& ids, const Vocab& v, std::string& out) {
    std::vector<std::vector<i64>> words;
    std::vector<i64> cur;
    for (i64 i : ids) {
        if (i < 0 || i >= (i64)v.alphabet.size()) return false;
        if (v.alphabet[(size_t)i] == " ") {
            if (!cur.empty()) words.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(i);
        }
    }
    if (!cur.empty()) words.push_back(cur);
    words = split_punct(words, v);
    std::string text;
    for (size_t k = 0; k < words.size(); k++) {
        if (k) text += ' ';
        for (i64 i : words[k]) text += v.alphabet[(size_t)i];
    }
    return nfc(py_norm_spaces(text), out);
}

// fallback_script
static int fallback_script(const float* sc, const int* counts) {
    float mx = sc[0];
    for (int k = 1; k < K_SCRIPTS; k++) mx = (sc[k] > mx || mx != mx) ? sc[k] : mx;  // np.max (NaN propagates)
    float e[K_SCRIPTS], sm[K_SCRIPTS];
    for (int k = 0; k < K_SCRIPTS; k++) e[k] = np_expf(sc[k] - mx);
    float s = np_sumf(e, K_SCRIPTS);
    for (int k = 0; k < K_SCRIPTS; k++) sm[k] = e[k] / s;
    sm[0] = 0;
    i64 tot = 0;
    for (int k = 1; k < K_SCRIPTS; k++) tot += counts[k];  // counts of the decided scripts (not Unknown / NonText)
    float den = (float)tot > 1.0f ? (float)tot : 1.0f;      // max(F32(1), F32(tot))
    for (int k = 1; k < K_SCRIPTS; k++) sm[k] = sm[k] + ((float)counts[k] / den) * 2.0f;
    int best = 0;  // np.argmax: the first maximum (a NaN wins)
    for (int k = 1; k < K_SCRIPTS; k++)
        if (sm[best] == sm[best] && (sm[k] > sm[best] || sm[k] != sm[k])) best = k;
    return best;
}

// line_confidence with the native word confidences
static float line_confidence(const Item& it) {
    if (!it.has_wconf) return 0.0f;
    std::vector<std::string> words = py_split_space(it.text);
    bool use = words.size() == it.wgt.size();
    float acc = 0, tot = 0;
    size_t n = std::min(it.wgt.size(), it.wconf.size());
    for (size_t k = 0; k < n; k++) {
        float b = use ? (float)words[k].size() : (float)it.wgt[k];
        acc = acc + it.wconf[k] * b;
        tot = tot + b;
    }
    return tot != 0 ? acc / tot : 0.0f;
}

static std::string strip_spaces(const std::string& s) {
    std::string o;
    for (char c : s)
        if (c != ' ') o += c;
    return o;
}

// filter_xy_lines
static std::vector<Item*> filter_xy_lines(const std::vector<Item*>& items) {
    int n = (int)items.size();
    std::vector<int> H, V;
    for (int i = 0; i < n; i++) (items[i]->r->hor ? H : V).push_back(i);
    if (H.empty() || V.empty()) return items;
    std::vector<std::string> txt(n);
    std::vector<std::vector<uint32_t>> tcp(n);
    std::vector<int> nup(n);
    for (int i = 0; i < n; i++) {
        txt[i] = strip_spaces(items[i]->text);
        tcp[i] = utf8_cps(txt[i]);
        nup[i] = items[i]->r->m();
    }
    int nlong_h = 0, nlong_v = 0;
    for (int i : H) nlong_h += tcp[i].size() > 1 && nup[i] > 2;
    for (int i : V) nlong_v += tcp[i].size() > 1 && nup[i] > 2;
    int ncv = 0;
    for (Item* it : items) ncv += it->script == 1 && it->cat == 2;
    bool cjk_vert = (float)ncv >= (float)n * 0.1f;
    std::vector<float> ratio(n, 0.f);
    std::vector<std::vector<int>> adj(n);
    AreaCache cache;
    for (int v : V)
        for (int h : H) {
            Line &a = *items[h]->r, &b = *items[v]->r;
            if (!boxes_touch(a, b)) continue;
            float inter = (float)inter_area(a, b, cache);
            float rh = inter / (float)a.area, rv = inter / (float)b.area;
            if (txt[h].size() <= 4 && txt[h] == txt[v] && tcp[h].size() == 1) {
                float th = rh * 2.5f, tv = rv * 2.5f;
                rh = th < 1.0f ? th : 1.0f;  // Python min(F32(1), x)
                rv = tv < 1.0f ? tv : 1.0f;
            }
            ratio[h] = ratio[h] + rh, ratio[v] = ratio[v] + rv;
            float m = rv > rh ? rv : rh;  // Python max(rh, rv)
            bool same;
            if (std::fabs((double)m - 0.2) > 0.1) {
                same = (double)m > 0.2;
            } else {
                same = false;
                for (uint32_t c : tcp[h])
                    if (std::find(tcp[v].begin(), tcp[v].end(), c) != tcp[v].end()) same = true;
            }
            if (same) adj[h].push_back(v), adj[v].push_back(h);
        }
    std::vector<char> drop(n, 0), seen(n, 0);
    for (int s = 0; s < n; s++) {
        if (seen[s]) continue;
        std::vector<int> comp{s};
        seen[s] = 1;
        for (size_t k = 0; k < comp.size(); k++)
            for (int j : adj[comp[k]])
                if (!seen[j]) seen[j] = 1, comp.push_back(j);
        std::vector<int> X, Y;
        for (int i : comp) (items[i]->r->hor ? X : Y).push_back(i);
        if (X.empty() || Y.empty()) continue;
        auto rel = [](float a, float b) {
            float m = b > a ? b : a;
            return (double)m > 1e-6 ? (a - b) / m : 0.0f;
        };
        for (int i : comp)
            if (!items[i]->has_conf) items[i]->conf = line_confidence(*items[i]), items[i]->has_conf = true;
        float sx = 0, sy = 0;
        for (int i : X) sx = sx + items[i]->conf;
        for (int i : Y) sy = sy + items[i]->conf;
        float cx = sx / (float)X.size(), cy = sy / (float)Y.size();
        i64 nx = 0, ny = 0;
        for (int i : X) nx += (i64)tcp[i].size();
        for (int i : Y) ny += (i64)tcp[i].size();
        float score = rel((float)nx, (float)ny) + rel(cx, cy);
        if (cjk_vert) score = score + rel((float)nlong_h, (float)nlong_v) * 0.5f;
        bool keep_x = score > 0;
        int frags = 0, cjk = 0;
        for (int i : comp) {
            frags += nup[i] <= 2 || tcp[i].size() == 1;
            bool c = false;
            for (uint32_t ch : tcp[i]) c = c || is_cjk_cp(ch);
            cjk += c;
        }
        int half = (int)comp.size() / 2;
        if (cjk < half && half < frags) keep_x = nlong_h >= nlong_v;
        for (int i : comp)
            if (items[i]->r->hor != keep_x && ratio[i] >= 0.4f) drop[i] = 1;
    }
    std::vector<Item*> out;
    for (int i = 0; i < n; i++)
        if (!drop[i]) out.push_back(items[i]);
    return out;
}

// page_angle
static double page_angle(const std::vector<float>& angles) {
    std::vector<float> b[4];
    for (float a : angles) {
        while (a < -45) a = a + 360.0f;
        while (a >= 315) a = a - 360.0f;
        int q = (int)(double)(a + 45.0f) / 90;
        b[std::min(q, 3)].push_back(a);
    }
    int best = 0;
    for (int k = 1; k < 4; k++)
        if (b[k].size() > b[best].size()) best = k;
    if (b[best].empty()) return 0.0;
    std::vector<float> s = b[best];
    std::sort(s.begin(), s.end());
    float a = s[s.size() / 2];
    if (a < 0) a = a + 360.0f;
    return a;
}

struct OLine {
    Item* it;
    std::string text;
    float box[8];
    double line_angle;
    std::vector<OWord> words;
    int style;
    bool has_sconf;
    float sconf;
    int script;
    double hw_score, score;
    float R[8];  // reading_order's rotated box
};

// reading_order (MSVC std::sort with the DLL's comparator on the rotated boxes)
static void reading_order(std::vector<OLine*>& lines, double angle) {
    int nr = 0;
    for (OLine* l : lines) nr += script_rtl(l->script);
    bool rtl = (double)nr > (double)lines.size() * 0.4;
    if (lines.size() < 2) return;
    const double PI = 3.141592653589793;
    float t = (float)((double)(float)angle * PI / 180.0);
    float A = (float)std::cos((double)t), B = (float)std::sin((double)t);
    for (OLine* l : lines)
        for (int k = 0; k < 4; k++) {
            float X = l->box[2 * k], Y = l->box[2 * k + 1];
            l->R[2 * k] = B * Y + A * X;
            l->R[2 * k + 1] = A * Y - B * X;
        }
    int k = rtl ? 2 : 0, kh = rtl ? 3 : 1, hi_ = rtl ? 5 : 7, lo_ = rtl ? 3 : 1;
    auto lt = [&](const OLine* p, const OLine* q) {
        const float *a = p->R, *b = q->R;
        float left = b[0] > a[0] ? b[0] : a[0];
        float right = b[2] < a[2] ? b[2] : a[2];
        float num = -(left - right);
        num = 0.0f > num ? 0.0f : num;
        float mn = a[0] > b[0] ? b[0] : a[0];
        float mx = b[2] > a[2] ? b[2] : a[2];
        float ov = num / std::fabs((mx - mn) + 1.0f);
        float ha = std::fabs(a[hi_] - a[lo_]), hb = std::fabs(b[hi_] - b[lo_]);
        float mh = hb < ha ? hb : ha;
        float ya = a[kh], yb = b[kh];
        bool side = rtl ? a[k] > b[k] : b[k] > a[k];
        return (ov > 0.2f || std::fabs(ya - yb) > mh) ? yb > ya : side;
    };
    msvc_sort(lines, lt);
}

// OneOCR._run (native line pipeline; limits: refuse a side outside 50..10000 as the DLL does) with the accent passes
// when accent mode is on; false on an error (C.err)
// (engine.cpp) when each stage of the last page ended, ms: found the lines, read them (1, 2), finished
static double g_stage_ms[4];
static double stage_now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static bool run_page_out(Core& C, const u8* rgb, int W, int H, bool limits, PageOut& out) {
    if (limits && !(50 <= H && H <= 10000 && 50 <= W && W <= 10000)) {
        char b[128];
        std::snprintf(b, sizeof b, "image size %dx%d outside 50..10000 (oneocr.dll status 3)", W, H);
        return C.err = b, false;
    }
    std::vector<std::unique_ptr<Line>> pool;
    std::vector<Line*> regions;
    DetStats dst;
    if (!detect_lines(C, rgb, W, H, pool, regions, dst)) return false;
    g_stage_ms[0] = stage_now();
    if (C.mode.accents && !accent_send(C)) return false;
    PageStats pst;
    pst.fallback = dst.fallback;
    int nl = (int)regions.size();
    std::vector<std::unique_ptr<Item>> ipool;
    std::vector<Item*> items;
    int nlay[3] = {0, 0, 0};
    on_ort_phase(1);
    void* page = nullptr;
    struct PhaseEnd {  // on every way out: the page freed, the allocator's phase ended (as _run's finally)
        void*& pg;
        bool on = true;
        void end() {
            if (pg) on_page_free(pg);
            pg = nullptr;
            if (on) on_ort_phase(0);
            on = false;
        }
        ~PhaseEnd() { end(); }
    } phase_end{page};
    // _lines_native
    std::vector<int> li(6 * (size_t)std::max(nl, 1), 0);
    std::vector<float> pts;
    for (int i = 0; i < nl; i++) {
        Line& r = *regions[i];
        int* d = &li[6 * (size_t)i];
        d[0] = r.n, d[1] = r.m(), d[2] = (int)r.x0, d[3] = (int)r.y0, d[4] = (int)r.x1, d[5] = (int)r.y1;
        pts.insert(pts.end(), r.up.begin(), r.up.end());
        pts.insert(pts.end(), r.lo.begin(), r.lo.end());
    }
    if (pts.empty()) pts.push_back(0);
    page = on_page_new(C.eng, rgb, H, W, nl, li.data(), pts.data());
    if (!page) return C.err = "on_page_new failed", false;
    int ni, nf;
    on_page_layout(&ni, &nf);
    int nr = std::max(nl, 1);
    std::vector<int> rec((size_t)nr * ni, 0);
    std::vector<float> frec((size_t)nr * nf, 0.f), sc((size_t)nr * K_SCRIPTS, 0.f);
    auto R = [&](int i, int k) { return rec[(size_t)i * ni + k]; };
    auto F = [&](int i, int k) { return frec[(size_t)i * nf + k]; };
    // _lines_native_run
    std::vector<int> order(nl);
    for (int i = 0; i < nl; i++) order[i] = i;
    auto size = [&](int i) { return std::max(regions[i]->x1 - regions[i]->x0, regions[i]->y1 - regions[i]->y0); };
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return -size(a) < -size(b); });
    int th = C.threads;
    on_page_run1(page, th, order.data(), rec.data(), frec.data(), sc.data());
    g_stage_ms[1] = stage_now();
    std::vector<int> script(nl, -1);  // -1 Unknown
    std::vector<char> py(nl, 0);
    int counts[K_SCRIPTS] = {0};  // decided scripts (index 0: NonText)
    for (int i = 0; i < nl; i++) {
        if (R(i, R_ST) < 1) {
            py[i] = 1;  // (crop_line + classify in Python)
            pst.fallback++;
            continue;
        }
        script[i] = R(i, R_SCRIPT) >= 0 ? R(i, R_SCRIPT) : -1;
        if (script[i] >= 0) counts[script[i]]++;
    }
    // flip_decisions (the classifier's scripts, before the fallback)
    std::vector<char> flips(nl, 0);
    {
        float lo = (float)C.M.flip, hi = (float)C.M.upright;
        std::vector<int> state(nl, 0);
        int cnt[2][3] = {{0, 0, 0}, {0, 0, 0}};
        for (int i = 0; i < nl; i++) {
            if (py[i]) continue;
            float s = F(i, F_FLIP);
            state[i] = s <= lo ? 2 : (s > hi ? 1 : 0);
            if (state[i] && script[i] != 0) cnt[regions[i]->vertical][state[i]]++;
        }
        for (int i = 0; i < nl; i++) {
            if (py[i]) continue;
            int st = state[i];
            if (st == 0 && script[i] != 0) {
                float up = (float)cnt[regions[i]->vertical][1], down = (float)cnt[regions[i]->vertical][2];
                float m = down > up ? down : up;
                float term = 3.0f >= m ? 0.4f : (up - down) / m;
                float sig = 1.0f / (dll_expf(-F(i, F_FLIP)) + 1.0f);
                st = term + (sig - 0.5f) < 0.0f ? 2 : 1;
            }
            flips[i] = st == 2;
        }
    }
    std::vector<int> late;
    for (int i = 0; i < nl; i++) {
        if (py[i] || script[i] == 0) continue;
        if (script[i] < 0) script[i] = fallback_script(&sc[(size_t)i * K_SCRIPTS], counts);
        if (R(i, R_READ) && (R(i, R_FLIPPED) != 0) == (flips[i] != 0)) continue;  // read in stage 1
        std::string prof = C.M.profile_for(script[i]);
        NativeProf* P = prof.empty() ? nullptr : native_prof(C, prof);
        if (!P || P->idx < 0) {
            pst.fallback++;  // (read by the Python code)
            py[i] = 1;
            continue;
        }
        on_eng_script_profile(C.eng, script[i], P->idx);
        late.push_back(i);
    }
    if (!late.empty()) {
        std::stable_sort(late.begin(), late.end(), [&](int a, int b) { return -R(a, R_CW) < -R(b, R_CW); });
        std::vector<u8> fl;
        std::vector<int> scr;
        for (int i : late) fl.push_back(flips[i]), scr.push_back(script[i]);
        on_page_run2(page, th, (int)late.size(), late.data(), fl.data(), scr.data(), rec.data(), frec.data());
        for (int i : late)
            if (R(i, R_ST) < 1) pst.fallback++, py[i] = 1;
    }
    g_stage_ms[2] = stage_now();
    std::vector<int> nat;
    for (int i = 0; i < nl; i++)
        if (!py[i] && script[i] != 0 && R(i, R_ST) >= 1 && R(i, R_READ)) nat.push_back(i);
    std::vector<Item*> by_line(nl, nullptr);
    std::vector<char> has_result(nl, 0);
    std::vector<int> res_layout(nl, 0);
    if (!nat.empty()) {
        i64 n0s = 1, n1s = 1, n2s = 1;
        for (int i : nat) n0s += R(i, R_NRUNS), n1s += R(i, R_NW0), n2s += R(i, R_N0IDS);
        std::vector<i64> rid((size_t)n0s), wids((size_t)n2s);
        std::vector<int> wlen((size_t)n1s);
        on_page_text(page, (int)nat.size(), nat.data(), rid.data(), wids.data(), wlen.data());
        size_t a = 0, b = 0, d = 0;
        for (int i : nat) {
            int n0 = R(i, R_NRUNS), n1 = R(i, R_NW0), n2 = R(i, R_N0IDS);
            std::vector<i64> ids(rid.begin() + a, rid.begin() + a + n0);
            std::vector<std::vector<i64>> w0;
            size_t e = b;
            for (int k = 0; k < n1; k++) {
                int m = wlen[d + k];
                w0.emplace_back(wids.begin() + e, wids.begin() + e + m);
                e += m;
            }
            a += n0, b += n2, d += n1;
            std::string prof = C.M.profile_for(script[i]);
            NativeProf* P = native_prof(C, prof);
            std::string text;
            if (!P->v.ok || !text_from_ids(ids, P->v, text) || (!text.empty()) != (R(i, R_TEXT) != 0)) {
                pst.fallback++;  // (the Python code decides)
                continue;
            }
            int layout = R(i, R_LAYOUT);
            has_result[i] = 1, res_layout[i] = layout;
            if (R(i, R_ACC) && !text.empty()) {
                std::unique_ptr<Item> it(new Item());
                it->i = i, it->r = regions[i], it->script = script[i];
                it->hw = F(i, F_HW), it->flip = F(i, F_FLIP), it->cat = R(i, R_CAT), it->style = R(i, R_STYLE);
                it->has_sconf = R(i, R_HAS_SCONF) != 0, it->sconf = F(i, F_SCONF);
                it->prof = prof, it->P = P, it->text = text, it->w0 = w0, it->layout = layout;
                it->flipped = R(i, R_FLIPPED) != 0;
                if (script_rtl(script[i])) {
                    std::string logical;
                    std::vector<BidiWord> bw;
                    if (dll_bidi(text, logical, bw)) it->visual = text, it->text = logical, it->bidi = bw, it->has_bidi = true;
                }
                by_line[i] = it.get();
                ipool.push_back(std::move(it));
            }
        }
    }
    for (int i = 0; i < nl; i++) {
        if (!has_result[i]) continue;
        nlay[res_layout[i] >= 0 && res_layout[i] < 3 ? res_layout[i] : 0] += script[i] == 1;
        if (by_line[i]) items.push_back(by_line[i]);
    }
    int page_layout = nlay[2] < nlay[1] ? 1 : 2;
    for (Item* it : items)
        if (it->layout == 0) it->layout = page_layout;
    if (C.mode.accents && !accent_passes(C, page, items, pst)) return false;
    // _native_results
    std::vector<Item*> todo;
    for (Item* it : items)
        if (!R(it->i, R_RES)) todo.push_back(it);
    if (!todo.empty()) {
        std::stable_sort(todo.begin(), todo.end(), [&](Item* a, Item* b) { return -R(a->i, R_CW) < -R(b->i, R_CW); });
        std::vector<int> idx, lay, flags;
        std::vector<i64> boff{0}, bounds, doff{0}, bidi;
        for (Item* it : todo) {
            int f = 0;
            const Vocab& v = it->P->v;
            bool thai = false;
            for (auto& w : it->w0)
                for (i64 k : w) thai = thai || v.thai[(size_t)k];
            if (thai) {
                std::string s;
                bool first = true;
                for (auto& w : it->w0) {
                    if (w.empty()) continue;
                    if (!first) s += ' ';
                    first = false;
                    for (i64 k : w) s += v.disp[(size_t)k];
                }
                std::vector<i64> bb;
                if (dll_thai_breaks(s, bb)) bounds.insert(bounds.end(), bb.begin(), bb.end());
                f |= 1;
            }
            if (it->has_bidi && !it->bidi.empty()) {
                for (auto& bw : it->bidi) bidi.push_back(bw.owner), bidi.push_back(bw.off), bidi.push_back(bw.cnt);
                f |= 2;
            }
            idx.push_back(it->i), lay.push_back(it->layout), flags.push_back(f);
            boff.push_back((i64)bounds.size()), doff.push_back((i64)bidi.size() / 3);
        }
        bounds.push_back(0);
        if (bidi.empty()) bidi = {0, 0, 0};
        on_page_run3(page, th, (int)idx.size(), idx.data(), lay.data(), flags.data(), boff.data(), bounds.data(),
                     doff.data(), bidi.data(), rec.data(), frec.data());
    }
    {
        // a failure in the line work (an ONNX Runtime run that failed, e.g. out of memory; an exception) fails the
        // page: the lines it left unread would otherwise be missing from the result (oneocr_native's PageFail)
        const char* m = nullptr;
        if (on_page_failed(page, &m) > 0) return C.err = std::string("line run: ") + (m ? m : ""), false;
    }
    std::vector<Item*> ok;
    for (Item* it : items) {
        if (R(it->i, R_ST) >= 1 && R(it->i, R_RES))
            ok.push_back(it);
        else
            pst.fallback++;  // (read again by the Python code)
    }
    if (!ok.empty()) {
        i64 no = 1, nfe = 1, nid = 1;
        std::vector<int> ix;
        for (Item* it : ok) no += R(it->i, R_NOUT), nfe += R(it->i, R_NFEAT), nid += R(it->i, R_NIDS), ix.push_back(it->i);
        std::vector<float> boxes((size_t)no * 8), oconf((size_t)no), fconf((size_t)nfe);
        std::vector<int> fwgt((size_t)nfe), fn((size_t)nfe);
        std::vector<i64> fids((size_t)nid);
        on_page_res(page, (int)ix.size(), ix.data(), boxes.data(), oconf.data(), fconf.data(), fwgt.data(), fn.data(),
                    fids.data());
        size_t a = 0, b = 0, c = 0;
        for (Item* it : ok) {
            int i = it->i, n_out = R(i, R_NOUT), n_feat = R(i, R_NFEAT), n_ids = R(i, R_NIDS);
            it->wgt.assign(fwgt.begin() + b, fwgt.begin() + b + n_feat);
            it->has_wconf = R(i, R_HAS_CONF) != 0;
            if (it->has_wconf) it->wconf.assign(fconf.begin() + b, fconf.begin() + b + n_feat);
            std::vector<std::string> texts = py_split_space(it->has_bidi ? it->visual : it->text);
            if ((int)texts.size() != n_feat) {
                texts.clear();
                size_t e = c;
                for (int k = 0; k < n_feat; k++) {
                    int m = fn[b + k];
                    std::string s, t;
                    for (int q = 0; q < m; q++) s += it->P->v.alphabet[(size_t)fids[e + q]];
                    e += m;
                    if (!nfc(s, t)) t = s;
                    texts.push_back(t);
                }
            }
            if (it->has_bidi) {
                texts.clear();
                for (auto& bw : it->bidi) texts.push_back(bw.text);
            }
            size_t nw = std::min((size_t)n_out, texts.size());
            it->words.resize(nw);
            for (size_t k = 0; k < nw; k++) {
                it->words[k].text = texts[k];
                std::memcpy(it->words[k].box, &boxes[(a + k) * 8], sizeof(float) * 8);
                it->words[k].conf = oconf[a + k];
            }
            for (int k = 0; k < 8; k++) it->q[k] = F(i, F_Q + k);
            it->angle = F(i, F_ANGLE);
            it->has_res = true;
            a += n_out, b += n_feat, c += n_ids;
        }
    }
    {
        std::vector<Item*> kept;
        for (Item* it : items)
            if (it->has_res) kept.push_back(it);
        items.swap(kept);
    }
    phase_end.end();
    items = filter_xy_lines(items);
    std::vector<OLine> ol(items.size());
    std::vector<OLine*> lines;
    std::vector<float> angles;
    for (size_t k = 0; k < items.size(); k++) {
        Item* it = items[k];
        OLine& L = ol[k];
        L.it = it, L.text = it->text;
        std::memcpy(L.box, it->q, sizeof L.box);
        L.line_angle = it->angle;
        L.words = it->words;
        if (it->has_old) {  // results built from the first reading: its words take the new marks
            std::vector<std::string> o = py_split_space(it->old), nw = py_split_space(it->text);
            bool same = L.words.size() == o.size() && o.size() == nw.size();
            for (size_t j = 0; same && j < o.size(); j++) same = L.words[j].text == o[j];
            if (same)
                for (size_t j = 0; j < o.size(); j++) L.words[j].text = nw[j];
        }
        L.style = it->style, L.has_sconf = it->has_sconf, L.sconf = it->sconf;
        L.script = it->script;
        L.hw_score = py_round(it->hw, 3);
        L.score = py_round(it->r->score, 4);
        lines.push_back(&L);
        if (!L.words.empty()) angles.push_back(it->angle);
    }
    double angle = page_angle(angles);
    reading_order(lines, angle);
    out.angle = angle;
    out.fallback = pst.fallback;
    out.lines.clear();
    for (OLine* L : lines) {
        OutLine o;
        o.text = L->text;
        for (int k = 0; k < 8; k++) o.box[k] = L->box[k];
        for (const OWord& w : L->words) {
            OutWord x;
            x.text = w.text;
            for (int k = 0; k < 8; k++) x.box[k] = w.box[k];
            x.conf = w.conf;
            o.words.push_back(x);
        }
        o.line_angle = L->line_angle;
        o.style = L->style, o.has_sconf = L->has_sconf, o.sconf = L->sconf;
        o.script = L->script, o.hw_score = L->hw_score, o.score = L->score;
        out.lines.push_back(o);
    }
    return true;
}

static void json_quad(JW& w, const double* q) {
    w.raw("[");
    for (int k = 0; k < 4; k++) {
        w.raw("[");
        w.num(q[2 * k]);
        w.raw(",");
        w.num(q[2 * k + 1]);
        w.raw(k < 3 ? "]," : "]");
    }
    w.raw("]");
}

static void page_json(const PageOut& P, std::string& json) {
    JW w;
    w.raw("{");
    w.key("angle"), w.num(P.angle), w.raw(",");
    w.key("fallback"), w.inum(P.fallback), w.raw(",");
    w.key("lines"), w.raw("[");
    for (size_t k = 0; k < P.lines.size(); k++) {
        const OutLine& L = P.lines[k];
        if (k) w.raw(",");
        w.raw("{");
        w.key("text"), w.str(L.text), w.raw(",");
        w.key("box"), json_quad(w, L.box), w.raw(",");
        w.key("words"), w.raw("[");
        for (size_t j = 0; j < L.words.size(); j++) {
            if (j) w.raw(",");
            w.raw("{");
            w.key("text"), w.str(L.words[j].text), w.raw(",");
            w.key("box");
            if (L.words[j].has_box)
                json_quad(w, L.words[j].box);
            else
                w.raw("null");
            w.raw(",");
            w.key("conf"), w.num(L.words[j].conf);
            w.raw("}");
        }
        w.raw("],");
        w.key("line_angle"), w.num(L.line_angle), w.raw(",");
        w.key("style"), w.inum(L.style), w.raw(",");
        w.key("style_conf"), L.has_sconf ? w.num(L.sconf) : w.raw("null"), w.raw(",");
        w.key("script"), w.str(L.script >= 0 ? CLS_SCRIPTS[L.script] : "Unknown"), w.raw(",");
        w.key("handwritten_score"), w.num(L.hw_score), w.raw(",");
        w.key("score");
        if (L.has_score)
            w.num(L.score);
        else
            w.raw("null");
        w.raw("}");
    }
    w.raw("]}");
    json.swap(w.s);
}
