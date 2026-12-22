// oneocr_core: the improved modes besides accent mode, all off by default (they are not the DLL's behaviour):
// size fix (OneOCR._run_sized, ONEOCR_SIZEFIX) and crop mode (OneOCR._run_crop and its EXPERIMENTAL fallback
// _crop_fallback, ONEOCR_CROP / ONEOCR_CROP_FALLBACK). M2b of research/port/PLAN.md: the same result as the Python
// engine in each mode (research/port/M2B_MODES.md). Part of oneocr_core.cpp.

// ONEOCR_SIZEFIX: "" / "0" off, "1" = "scale50", else asis | scaleN | padN
static bool parse_size_fix(const std::string& v, std::string& out) {
    if (v.empty() || v == "0") {
        out.clear();
        return true;
    }
    std::string m = v == "1" ? "scale50" : v;
    auto digits = [](const std::string& s) {
        if (s.empty() || s.size() > 6) return false;  // (up to 999999: a larger canvas is not a real use)
        for (char c : s)
            if (c < '0' || c > '9') return false;
        return true;
    };
    if (m == "asis" || (m.compare(0, 5, "scale") == 0 && digits(m.substr(5))) ||
        (m.compare(0, 3, "pad") == 0 && digits(m.substr(3)))) {
        out = m;
        return true;
    }
    return false;
}

// np.median(border, axis=0).astype(np.uint8) of the image's first and last rows and columns (2 (w + h) pixels:
// always an even count, the mean of the two middle values, truncated)
static void median_border(const u8* img, int w, int h, u8 out[3]) {
    for (int c = 0; c < 3; c++) {
        std::vector<int> v;
        v.reserve((size_t)2 * (w + h));
        for (int x = 0; x < w; x++) v.push_back(img[(size_t)x * 3 + c]);
        for (int x = 0; x < w; x++) v.push_back(img[((size_t)(h - 1) * w + x) * 3 + c]);
        for (int y = 0; y < h; y++) v.push_back(img[(size_t)y * w * 3 + c]);
        for (int y = 0; y < h; y++) v.push_back(img[((size_t)y * w + w - 1) * 3 + c]);
        size_t n = v.size(), k = n / 2;
        std::nth_element(v.begin(), v.begin() + k, v.end());
        int hi = v[k];
        int lo = *std::max_element(v.begin(), v.begin() + k);
        out[c] = (u8)(int)(((double)lo + (double)hi) / 2.0);
    }
}

// boxes back to the source image: (b * (fx, fy) - (dx, dy)) * (sx, sy), np.clip to [0, w] x [0, h]
static void map_back(PageOut& P, double fx, double fy, double dx, double dy, double sx, double sy, int w, int h) {
    auto back = [&](double* q) {
        for (int k = 0; k < 4; k++) {
            double x = (q[2 * k] * fx - dx) * sx, y = (q[2 * k + 1] * fy - dy) * sy;
            x = x != x ? x : (x > 0.0 ? x : 0.0);
            y = y != y ? y : (y > 0.0 ? y : 0.0);
            q[2 * k] = x != x ? x : (x < (double)w ? x : (double)w);
            q[2 * k + 1] = y != y ? y : (y < (double)h ? y : (double)h);
        }
    };
    for (OutLine& L : P.lines) {
        back(L.box);
        for (OutWord& wd : L.words)
            if (wd.has_box) back(wd.box);
    }
}

// OneOCR._run_sized: an image with a side outside 50..10000 is brought inside (see ONEOCR_SIZEFIX) and read
static bool run_sized(Core& C, const u8* rgb, int w, int h, PageOut& out) {
    const int lo = 50, hi = 10000;
    if (lo <= h && h <= hi && lo <= w && w <= hi) return run_page_out(C, rgb, w, h, true, out);
    const std::string& mode = C.mode.size_fix;
    std::vector<u8> a, b;
    const u8* img = rgb;
    int w2 = w, h2 = h;
    if (std::max(h, w) > hi) {  // scale down into the limit
        double r = (double)hi / std::max(h, w);
        int nw = (int)std::max(1.0, std::min((double)hi, std::nearbyint((double)w * r)));
        int nh = (int)std::max(1.0, std::min((double)hi, std::nearbyint((double)h * r)));
        a.resize((size_t)nw * nh * 3);
        if (!cv_resize_area_u8(rgb, w, h, 3, a.data(), nw, nh)) return C.err = "size fix: resize not ported", false;
        img = a.data(), w2 = nw, h2 = nh;
    }
    int iw = w2, ih = h2, dx = 0, dy = 0;
    bool padded = false;
    if (std::min(h2, w2) < lo && mode != "asis") {
        bool scale = mode.compare(0, 5, "scale") == 0;
        long long n = std::stoll(scale ? mode.substr(5) : mode.substr(3));
        if (scale) {
            double r = (double)n / std::min(h2, w2);
            long long nw = std::max(n, (long long)std::nearbyint((double)w2 * r));
            long long nh = std::max(n, (long long)std::nearbyint((double)h2 * r));
            if (std::max(nw, nh) > hi) {
                r = (double)hi / std::max(w2, h2);
                nw = std::max(1LL, (long long)std::nearbyint((double)w2 * r));
                nh = std::max(1LL, (long long)std::nearbyint((double)h2 * r));
            }
            if (nw < 1 || nh < 1) return C.err = "size fix: empty scaled image", false;
            b.resize((size_t)nw * nh * 3);
            cv_resize_u8(img, w2, h2, 3, b.data(), (int)nw, (int)nh);
            iw = (int)nw, ih = (int)nh;
        } else {
            u8 med[3];
            median_border(img, w2, h2, med);
            int nh = std::max<long long>(h2, n), nw = std::max<long long>(w2, n);
            b.resize((size_t)nw * nh * 3);
            for (size_t p = 0; p < (size_t)nw * nh; p++) std::memcpy(&b[p * 3], med, 3);
            dy = (nh - h2) / 2, dx = (nw - w2) / 2;
            for (int y = 0; y < h2; y++)
                std::memcpy(&b[((size_t)(dy + y) * nw + dx) * 3], img + (size_t)y * w2 * 3, (size_t)w2 * 3);
            iw = nw, ih = nh;
            padded = true;
        }
        img = b.data();
    }
    double sx = (double)w / w2, sy = (double)h / h2;
    double fx = padded ? 1.0 : (double)w2 / iw, fy = padded ? 1.0 : (double)h2 / ih;
    if (!run_page_out(C, img, iw, ih, false, out)) return false;
    map_back(out, fx, fy, dx, dy, sx, sy, w, h);
    return true;
}

// OneOCR._crop_fallback: the page pipeline on the crop scaled to height 64 on a 16 px border of its median border
// colour; taken when it is one line spanning >= 0.7 of the crop's width with a mean word confidence above conf.
// false: an error (C.err); `taken` false: no fallback result.
static bool crop_fallback(Core& C, const u8* rgb, int w, int h, double conf, PageOut& out, bool& taken) {
    taken = false;
    if (C.mode.crop_fallback <= 0) return true;
    const int height = 64, pad = 16;
    int nw = std::max(1, (int)std::nearbyint((double)w * height / h));
    u8 med[3];
    median_border(rgb, w, h, med);
    int IW = nw + 2 * pad, IH = height + 2 * pad;
    std::vector<u8> img((size_t)IW * IH * 3), rs((size_t)nw * height * 3);
    for (size_t p = 0; p < (size_t)IW * IH; p++) std::memcpy(&img[p * 3], med, 3);
    cv_resize_cubic_u8(rgb, w, h, 3, rs.data(), nw, height);
    for (int y = 0; y < height; y++)
        std::memcpy(&img[((size_t)(pad + y) * IW + pad) * 3], &rs[(size_t)y * nw * 3], (size_t)nw * 3);
    if (!(50 <= IH && IH <= 10000 && 50 <= IW && IW <= 10000)) return true;  // (_run's ValueError)
    PageOut P;
    if (!run_page_out(C, img.data(), IW, IH, true, P)) return false;
    if (P.lines.size() != 1) return true;
    const OutLine& L = P.lines[0];
    double xmin = L.box[0], xmax = L.box[0];
    for (int k = 1; k < 4; k++) xmin = std::min(xmin, L.box[2 * k]), xmax = std::max(xmax, L.box[2 * k]);
    double hiw = xmax < (double)(pad + nw) ? xmax : (double)(pad + nw), low = xmin > (double)pad ? xmin : (double)pad;
    if ((hiw - low) / nw < 0.7) return true;
    std::vector<double> cs;
    for (const OutWord& wd : L.words) cs.push_back(wd.conf);
    double mean = cs.empty() ? -1.0 : np_sum(cs.data(), (i64)cs.size(), 1) / (double)cs.size();
    if (mean <= conf) return true;
    map_back(P, 1.0, 1.0, pad, pad, (double)w / nw, (double)h / height, w, h);
    out = P;
    taken = true;
    return true;
}

// OneOCR._run_crop: the image is one text line already cut out; read as the line stage reads a line crop
static bool run_crop(Core& C, const u8* rgb, int w, int h, PageOut& out) {
    out = PageOut();
    NEng* E = eng_get(C.eng);
    if (!E) return C.err = "no native engine", false;
    int cw = std::max(1, (int)std::nearbyint((double)w * 60 / h));
    NLine L;
    L.n = 1, L.m = 2, L.x0 = 0, L.y0 = 0, L.x1 = w, L.y1 = h;
    L.up = {0.f, 0.f, (float)w, 0.f};
    L.lo = {(float)w, (float)h, 0.f, (float)h};
    L.cw = cw;
    L.crop.resize((size_t)60 * cw * 3);
    if (!cv_resize_rgb(rgb, w, h, L.crop.data(), cw, 60, h < 60 ? CV_INTER_LINEAR : CV_INTER_AREA))
        return C.err = "crop mode: resize not ported", false;
    float A[6] = {(float)((double)w / cw), 0.f, 0.f, 0.f, (float)((double)h / 60), 0.f};
    std::memcpy(L.A, A, sizeof A);
    L.piece = false, L.mx0 = 0.f, L.my0 = 0.f;
    if (n_classify(*E, L) < 0) return C.err = "crop mode: classifier failed", false;
    int script = L.script;
    if (script <= 0) {  // NonText / Unknown: one line, no page: the classifier's own best script
        int zeros[K_SCRIPTS] = {0};
        script = fallback_script(L.sc.data(), zeros);
    }
    bool flipped = L.flip <= (float)C.M.flip;
    std::string prof = C.M.profile_for(script);
    NativeProf* P = prof.empty() ? nullptr : native_prof(C, prof);
    NProf* NP = P && P->idx >= 0 ? E->profile(P->idx) : nullptr;
    if (!NP) {
        out.fallback = 1;  // (read by the Python code)
        return true;
    }
    int rr;
    g_tl_noreject = true;  // no line rejection: the caller says there is text
    try {
        rr = n_read(*E, *NP, L, flipped, script == 1);
    } catch (...) {
        rr = -1;
    }
    g_tl_noreject = false;
    if (rr < 0) return C.err = "crop mode: recognizer failed", false;
    int layout = L.layout == 0 ? 2 : L.layout;
    std::string text;
    if (!P->v.ok || !text_from_ids(L.rid, P->v, text) || (!text.empty()) != L.text) {
        out.fallback = 1;
        return true;
    }
    if (text.empty()) {
        bool taken;
        if (!crop_fallback(C, rgb, w, h, 0.0, out, taken)) return false;
        if (!taken) out = PageOut();
        return true;
    }
    Item it;
    it.text = text, it.script = script, it.prof = prof, it.P = P;
    if (script_rtl(script)) {
        std::string logical;
        std::vector<BidiWord> bw;
        if (dll_bidi(text, logical, bw)) it.visual = text, it.text = logical, it.bidi = bw, it.has_bidi = true;
    }
    // line_result (n_result with the Thai word bounds and the bidi words as _native_results gives them)
    const Vocab& v = P->v;
    std::vector<i64> bounds, bidi;
    bool thai = false;
    for (const NWord& wd : L.words)
        for (const Run& r : wd) thai = thai || v.thai[(size_t)r.id];
    if (thai) {
        std::string s;
        bool first = true;
        for (const NWord& wd : L.words) {
            if (wd.empty()) continue;
            if (!first) s += ' ';
            first = false;
            for (const Run& r : wd) s += v.disp[(size_t)r.id];
        }
        std::vector<i64> bb;
        if (dll_thai_breaks(s, bb)) bounds = bb;
    }
    for (auto& bw : it.bidi) bidi.push_back(bw.owner), bidi.push_back(bw.off), bidi.push_back(bw.cnt);
    bounds.push_back(0);
    if (bidi.empty()) bidi = {0, 0, 0};
    L.flipped = flipped;
    int q = n_result(*E, *NP, L, layout, bounds.data(), (int)bounds.size() - 1, thai, bidi.data(),
                     it.has_bidi ? (int)it.bidi.size() : 0, it.has_bidi && !it.bidi.empty());
    if (q != 1) return C.err = "crop mode: line result failed", false;
    int n_out = (int)L.oconf.size(), n_feat = (int)L.fn.size();
    std::vector<std::string> texts = py_split_space(it.has_bidi ? it.visual : it.text);
    if ((int)texts.size() != n_feat) {
        texts.clear();
        size_t e = 0;
        for (int k = 0; k < n_feat; k++) {
            std::string s, t;
            for (int z = 0; z < L.fn[k]; z++) s += v.alphabet[(size_t)L.fids[e + z]];
            e += L.fn[k];
            if (!nfc(s, t)) t = s;
            texts.push_back(t);
        }
    }
    if (it.has_bidi) {
        texts.clear();
        for (auto& bw : it.bidi) texts.push_back(bw.text);
    }
    OutLine o;
    o.text = it.text;
    for (int k = 0; k < 8; k++) o.box[k] = L.q[k];
    size_t nw = std::min((size_t)n_out, texts.size());
    for (size_t k = 0; k < nw; k++) {
        OutWord x;
        x.text = texts[k];
        for (int z = 0; z < 8; z++) x.box[z] = L.boxes[k * 8 + z];
        x.conf = L.oconf[k];
        o.words.push_back(x);
    }
    o.line_angle = L.angle;
    o.style = L.style, o.has_sconf = L.has_sconf, o.sconf = L.sconf;
    o.script = script, o.hw_score = py_round(L.hw, 3), o.has_score = false, o.score = 0;
    if (C.mode.crop_fallback > 0) {
        Item ci;
        ci.text = it.text, ci.wgt = L.fwgt, ci.wconf = L.fconf, ci.has_wconf = L.has_conf;
        double conf = line_confidence(ci);
        if (conf < C.mode.crop_fallback) {
            bool taken;
            if (!crop_fallback(C, rgb, w, h, conf, out, taken)) return false;
            if (taken) return true;
        }
    }
    out.angle = page_angle({L.angle});
    out.lines.push_back(o);
    return true;
}

// The image read in the handle's mode (OneOCR.run): crop mode, else size fix, else the page (accents inside)
static bool run_modes(Core& C, const u8* rgb, int W, int H, PageOut& out) {
    if (C.mode.crop) return run_crop(C, rgb, W, H, out);
    if (!C.mode.size_fix.empty()) return run_sized(C, rgb, W, H, out);
    return run_page_out(C, rgb, W, H, true, out);
}

// One mode setting (the environment variable's value syntax); false: an unknown name or a bad value (C.err)
static bool set_mode(Core& C, const std::string& name, const std::string& value) {
    if (name == "accents" || name == "ONEOCR_ACCENTS") {
        C.mode.accents = value != "0";
    } else if (name == "crop" || name == "ONEOCR_CROP") {
        C.mode.crop = value != "0";
    } else if (name == "crop_fallback" || name == "ONEOCR_CROP_FALLBACK") {
        char* end = nullptr;
        double v = std::strtod(value.c_str(), &end);
        while (end && (*end == ' ' || *end == '\t' || *end == '\n' || *end == '\r')) end++;
        if (value.empty() || !end || *end) return C.err = "ONEOCR_CROP_FALLBACK=" + value + ": not a number", false;
        C.mode.crop_fallback = v;
    } else if (name == "sizefix" || name == "size_fix" || name == "ONEOCR_SIZEFIX") {
        if (!parse_size_fix(value, C.mode.size_fix))
            return C.err = "ONEOCR_SIZEFIX=" + value + ": expected 0, 1, asis, scaleN or padN", false;
    } else if (name == "webgpu" || name == "ONEOCR_WEBGPU") {
        // (port M4; runtime choice, not a mode of the output) model roles run with ONNX Runtime's WebGPU EP: "0",
        // "all", or a comma list of det, cls, rec, rej, conf, lay. Process-wide; applies to the sessions made after
        // it (each is made on the first run that needs it), so set it before the first run.
        int m = 0;
        static const char* const kNames[] = {"det", "cls", "rec", "rej", "conf", "lay"};
        if (value == "all" || value == "1") {
            m = (1 << kRoleCount) - 1;
        } else if (value != "0" && !value.empty()) {
            size_t a = 0;
            while (a <= value.size()) {
                size_t b = value.find(',', a);
                if (b == std::string::npos) b = value.size();
                std::string w = value.substr(a, b - a);
                int r = -1;
                for (int k = 0; k < kRoleCount; k++)
                    if (w == kNames[k]) r = k;
                if (r < 0) return C.err = "ONEOCR_WEBGPU=" + value + ": expected 0, all or det,cls,rec,rej,conf,lay", false;
                m |= 1 << r;
                a = b + 1;
            }
        }
#ifdef ONEOCR_WEBGPU
        g_webgpu = m;
#else
        if (m) return C.err = "ONEOCR_WEBGPU: this build has no WebGPU (the WebAssembly + WebGPU build has)", false;
#endif
    } else {
        return C.err = "unknown mode " + name, false;
    }
    return true;
}
