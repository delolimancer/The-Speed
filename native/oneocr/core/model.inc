// oneocr_core: the model folder (manifest.json, config.pb, resources) and the recognizer vocabularies, read as
// OneOCR.__init__, vocab, _groups, _make_native_engine and _make_native_prof read them. Part of oneocr_core.cpp.

static const char* const CLS_SCRIPTS[] = {"NonText", "CJK",   "Latin", "Cyrillic", "Arabic",
                                          "Devanagari", "Greek", "Thai",  "Hebrew",   "Tamil"};
static const int K_SCRIPTS = 10;
static const char* const FRAME_RULE_ORDER[] = {"CJK", "Tamil", "Cyrillic", "Arabic", "Devanagari", "Greek", "Thai", "Hebrew"};
static int script_index(const std::string& s) {
    for (int k = 0; k < K_SCRIPTS; k++)
        if (s == CLS_SCRIPTS[k]) return k;
    return -1;
}
static bool script_rtl(int k) { return k == 4 || k == 8; }  // Arabic, Hebrew

// 0x63b5a0: Han, Hangul, CJK symbols/kana and full-width forms
static bool is_cjk_cp(uint32_t o) {
    static const uint32_t R[][2] = {{0x1100, 0x11FF},   {0x2E80, 0x2FDF},   {0x3000, 0x318F},   {0x31A0, 0x33FF},
                                    {0x3400, 0x4DBF},   {0x4E00, 0x9FFF},   {0xAC00, 0xD7FF},   {0xFF00, 0xFFEF},
                                    {0x20000, 0x2A6DF}, {0x2A700, 0x2EBEF}, {0x30000, 0x3134F}};
    for (auto& r : R)
        if (o >= r[0] && o <= r[1]) return true;
    return false;
}

// char_type (0x4fe580) of an alphabet token
static int char_type(const std::string& tok) {
    if (tok == "<blank>") return 4;
    if (tok == "<space>") return 5;
    if (tok == "<trash_as_space>") return 8;
    if (tok == "'") return 6;
    std::vector<uint32_t> c = utf8_cps(tok);
    if (!c.empty() && c[0] < 0x80 && ((c[0] | 0x20) >= 'a' && (c[0] | 0x20) <= 'z')) return 1;
    if (c.size() == 1 && is_cjk_cp(c[0])) return 2;
    if (c.size() == 1 && c[0] >= 0xE00 && c[0] <= 0xE7F) return 3;
    static const uint32_t T7[] = {0x2E, 0x2A, 0x2D, 0x3D, 0xB7,   0x30FB, 0x21, 0x2026, 0x3A, 0x3002,
                                  0x3F, 0x5F, 0x3B, 0x3001, 0x203B, 0xA1,  0x7E, 0xBF,  0x2022, 0x3C};
    if (c.size() == 1)
        for (uint32_t t : T7)
            if (c[0] == t) return 7;
    return 0;
}

// str.splitlines() (Python line boundaries)
static std::vector<std::string> py_splitlines(const std::string& s) {
    std::vector<std::string> out;
    std::vector<uint32_t> cps = utf8_cps(s), cur;
    bool open = false;
    for (size_t i = 0; i < cps.size(); i++) {
        uint32_t c = cps[i];
        bool br = c == '\n' || c == '\r' || c == 0x0B || c == 0x0C || c == 0x1C || c == 0x1D || c == 0x1E ||
                  c == 0x85 || c == 0x2028 || c == 0x2029;
        if (br) {
            out.push_back(utf8_from(cur));
            cur.clear();
            open = false;
            if (c == '\r' && i + 1 < cps.size() && cps[i + 1] == '\n') i++;
        } else {
            cur.push_back(c);
            open = true;
        }
    }
    if (open) out.push_back(utf8_from(cur));
    return out;
}

static std::string py_strip(const std::string& s) {
    std::vector<uint32_t> c = utf8_cps(s);
    size_t a = 0, b = c.size();
    while (a < b && py_isspace(c[a])) a++;
    while (b > a && py_isspace(c[b - 1])) b--;
    return utf8_from(std::vector<uint32_t>(c.begin() + a, c.begin() + b));
}

// int(s) for ASCII digits (Python: surrounding whitespace, a sign, single underscores between digits)
static bool py_int(const std::string& s0, i64& v) {
    std::string s = py_strip(s0);
    size_t i = 0;
    bool neg = false;
    if (i < s.size() && (s[i] == '+' || s[i] == '-')) neg = s[i++] == '-';
    if (i >= s.size()) return false;
    i64 r = 0;
    bool digit = false;
    for (; i < s.size(); i++) {
        char c = s[i];
        if (c >= '0' && c <= '9') {
            r = r * 10 + (c - '0');
            digit = true;
            if (r > (i64(1) << 52)) return false;
        } else if (c == '_' && digit && i + 1 < s.size() && s[i + 1] >= '0' && s[i + 1] <= '9') {
            digit = false;
        } else {
            return false;
        }
    }
    v = neg ? -r : r;
    return true;
}

static bool ends_with(const std::string& s, const std::string& t) {
    return s.size() >= t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0;
}

// ------------------------------------------------------------------ config
struct ProfCfg {
    double stride = 4, raw = 1e-4, max_classes = 30, blank = 0.99, arc = 0.05;
    bool stride_int = true;
    double span[4] = {4, 0, 0, 0};
};

struct Vocab {
    bool ok = false;
    std::vector<std::string> alphabet, disp, toks;
    i64 blank = 0, space = -1, trash = -1;
    std::vector<i64> fold, gcol, rep, gfirst;
    std::vector<u8> ctype, cjk, thai, gsep, nonws;
    i64 ngroups = 0, gB = 0, gS = 0;
    std::string tokbuf;
    std::vector<i64> tokoff;
};

struct Model {
    std::string dir;
    std::vector<std::pair<std::vector<std::string>, std::string>> res;  // path parts after Model_Edge/ -> file
    // det_opts
    double det_score = 0.7, det_link = 0.8, det_nms = 0.2, line_iou = 0.3, line_cover = 0.4;
    bool det_split = false;
    std::vector<std::pair<int, double>> line_thr;  // level -> threshold (config "P<level>")
    // cls_opts
    bool has_cls = false;
    double cls_thr = 4.1, nontext_thr = 5.0, flip = -5.0, upright = 5.0, hw_min = -2.0, hw_max = 0.0, hw_frames = 3;
    std::vector<std::pair<std::string, i64>> runs;
    double layout_lo = 2.85, layout_hi = 3.1;
    std::vector<std::pair<float, float>> hw_calib;
    std::vector<std::pair<std::string, ProfCfg>> profiles;
    std::vector<std::pair<std::string, std::pair<double, double>>> rejection;  // name -> (thr, single)
    std::string script_profile[K_SCRIPTS];                                     // "" when none
    std::string err;

    const std::string* find(const std::vector<std::string>& prefix, const std::string& suffix = ".onnx") const {
        for (auto& kv : res) {
            const auto& k = kv.first;
            if (k.size() < prefix.size()) continue;
            bool m = true;
            for (size_t i = 0; i < prefix.size() && m; i++) m = k[i] == prefix[i];
            if (m && ends_with(k.back(), suffix)) return &kv.second;
        }
        return nullptr;
    }
    const ProfCfg* profile(const std::string& name) const {
        for (auto& p : profiles)
            if (p.first == name) return &p.second;
        return nullptr;
    }
    const std::pair<double, double>* rej(const std::string& name) const {
        for (auto& p : rejection)
            if (p.first == name) return &p.second;
        return nullptr;
    }
    std::string profile_for(int script) const {  // script_profile.get(script, script_profile.get("Latin"))
        if (script >= 0 && script < K_SCRIPTS && !script_profile[script].empty()) return script_profile[script];
        return script_profile[2];
    }
};

template <class V>
static void dict_set(std::vector<std::pair<std::string, V>>& d, const std::string& k, const V& v) {
    for (auto& kv : d)
        if (kv.first == k) {
            kv.second = v;
            return;
        }
    d.emplace_back(k, v);
}

static bool load_model(Model& M, const std::string& dir) {
    M.dir = dir;
    std::string text;
    if (!read_file(path_join(dir, "manifest.json"), text)) return M.err = "cannot read manifest.json", false;
    JV man;
    if (!json_parse(text, man)) return M.err = "bad manifest.json", false;
    const JV* rs = man.get("resources");
    if (!rs || rs->t != JV::ARR) return M.err = "manifest.json: no resources", false;
    for (const JV& r : rs->a) {
        const JV* on = r.get("originalName");
        const JV* fl = r.get("file");
        if (!on || !fl || on->t != JV::STR || fl->t != JV::STR) return M.err = "manifest.json: bad resource", false;
        std::string s = on->s;
        for (char& c : s)
            if (c == '\\') c = '/';
        size_t at = s.rfind("Model_Edge/");
        if (at != std::string::npos) s = s.substr(at + 11);
        std::vector<std::string> parts;
        std::string cur;
        for (char c : s) {
            if (c == '/') {
                parts.push_back(cur);
                cur.clear();
            } else {
                cur += c;
            }
        }
        parts.push_back(cur);
        std::string path = path_join(path_join(dir, "resources"), fl->s);
        bool dup = false;
        for (auto& kv : M.res)
            if (kv.first == parts) {
                kv.second = path;
                dup = true;
            }
        if (!dup) M.res.emplace_back(parts, path);
    }
    std::string pb;
    if (!read_file(path_join(dir, "config.pb"), pb)) return M.err = "cannot read config.pb", false;
    PBF cfg, det;
    if (!pb_fields(pb, cfg) || !pb_has(cfg, 1) || !pb_fields(cfg[1][0].b, det)) return M.err = "bad config.pb", false;
    M.det_score = pb_num(det, 8, 0.7), M.det_link = pb_num(det, 13, 0.8), M.det_nms = pb_num(det, 10, 0.2);
    M.line_iou = pb_num(det, 15, 0.3), M.line_cover = pb_num(det, 17, 0.4), M.det_split = pb_has(det, 18);
    std::vector<std::pair<std::string, double>> line;
    if (pb_has(det, 9))
        for (const PBV& x : det[9]) {
            PBF f;
            if (!pb_fields(x.b, f) || !pb_has(f, 1) || !pb_has(f, 2)) return M.err = "bad config.pb line", false;
            dict_set(line, f[1][0].b, pb_num(f, 2, 0));
        }
    for (auto& kv : line) {  // {int(k[1:]): v for k, v in line.items() if k[1:].isdigit()}
        std::string d = kv.first.size() > 1 ? kv.first.substr(1) : std::string();
        bool dig = !d.empty();
        for (char c : d) dig = dig && c >= '0' && c <= '9';
        if (!dig || d.size() > 9) continue;
        int lv = std::atoi(d.c_str());
        bool set = false;
        for (auto& t : M.line_thr)
            if (t.first == lv) t.second = kv.second, set = true;
        if (!set) M.line_thr.emplace_back(lv, kv.second);
    }
    if (pb_has(cfg, 20)) {
        PBF c;
        if (!pb_fields(cfg[20][0].b, c)) return M.err = "bad config.pb classifier", false;
        M.has_cls = true;
        M.cls_thr = pb_num(c, 3, 4.1), M.nontext_thr = pb_num(c, 11, 5.0);
        M.flip = pb_num(c, 6, -5.0), M.upright = pb_num(c, 7, 5.0);
        M.hw_min = pb_num(c, 4, -2.0), M.hw_max = pb_num(c, 5, 0.0);
        M.hw_frames = (double)(i64)pb_num(c, 9, 3);
        if (pb_has(c, 10))
            for (const PBV& x : c[10]) {
                PBF f;
                if (!pb_fields(x.b, f) || !pb_has(f, 1)) return M.err = "bad config.pb runs", false;
                dict_set(M.runs, f[1][0].b, (i64)pb_num(f, 2, 0));
            }
    }
    if (pb_has(cfg, 13)) {
        PBF c;
        if (!pb_fields(cfg[13][0].b, c)) return M.err = "bad config.pb layout", false;
        M.layout_lo = pb_num(c, 3, 2.85), M.layout_hi = pb_num(c, 4, 3.1);
    }
    if (const std::string* cal = M.find({"AuxMltCls"}, "calibration_map.txt")) {
        std::string t;
        if (!read_file(*cal, t)) return M.err = "cannot read calibration map", false;
        size_t a = 0;
        while (a <= t.size()) {
            size_t b = t.find('\n', a);
            if (b == std::string::npos) b = t.size();
            std::string ln = t.substr(a, b - a);
            a = b + 1;
            std::vector<std::string> w;
            std::string cur;
            for (uint32_t c : utf8_cps(ln)) {
                if (py_isspace(c)) {
                    if (!cur.empty()) w.push_back(cur), cur.clear();
                } else {
                    utf8_put(cur, c);
                }
            }
            if (!cur.empty()) w.push_back(cur);
            if (w.empty()) continue;
            if (w.size() != 2) return M.err = "bad calibration map", false;
            M.hw_calib.emplace_back((float)std::strtod(w[0].c_str(), nullptr), (float)std::strtod(w[1].c_str(), nullptr));
        }
        std::stable_sort(M.hw_calib.begin(), M.hw_calib.end(),
                         [](const std::pair<float, float>& x, const std::pair<float, float>& y) { return x.first < y.first; });
    }
    if (pb_has(cfg, 3))
        for (const PBV& raw : cfg[3]) {
            PBF p;
            if (!pb_fields(raw.b, p) || !pb_has(p, 1)) return M.err = "bad config.pb profile", false;
            ProfCfg P;
            auto num = [&](int k, double d, bool* is_int) {
                auto it = p.find(k);
                if (it == p.end() || it->second.empty()) {
                    if (is_int) *is_int = true;
                    return d;
                }
                const PBV& v = it->second[0];
                if (is_int) *is_int = v.wt == 0;
                if (v.wt == 0) return v.v >= (uint64_t(1) << 63) ? -(double)(~v.v + 1) : (double)v.v;  // int64
                return v.wt == 1 || v.wt == 5 ? v.d : d;
            };
            P.stride = num(7, 4, &P.stride_int);
            P.raw = num(13, 1e-4, nullptr), P.max_classes = num(14, 30, nullptr);
            P.blank = num(15, 0.99, nullptr), P.arc = num(16, 0.05, nullptr);
            P.span[0] = num(7, 4, nullptr), P.span[1] = num(8, 0, nullptr);
            P.span[2] = num(9, 0, nullptr), P.span[3] = num(10, 0, nullptr);
            dict_set(M.profiles, p[1][0].b, P);
        }
    if (pb_has(cfg, 7))
        for (const PBV& raw : cfg[7]) {
            PBF p;
            if (!pb_fields(raw.b, p) || !pb_has(p, 1)) return M.err = "bad config.pb rejection", false;
            dict_set(M.rejection, p[1][0].b, std::make_pair(pb_num(p, 3, 0.5), pb_num(p, 4, 0.5)));
        }
    for (auto& kv : M.res) {
        const auto& k = kv.first;
        if (k.size() >= 2 && k[0] == "Character" && ends_with(k.back(), ".onnx")) {
            const std::string& prof = k[1];
            for (int s = 1; s < K_SCRIPTS; s++)
                if (prof.compare(0, std::strlen(CLS_SCRIPTS[s]), CLS_SCRIPTS[s]) == 0) M.script_profile[s] = prof;
        }
    }
    return true;
}

// OneOCR.vocab + _groups; v.ok false where the Python code raises (the profile is then not run natively)
static void load_vocab(const Model& M, const std::string& profile, Vocab& v) {
    v = Vocab();
    auto rows = [&](const char* name, std::vector<std::string>& out) {
        out.clear();
        const std::string* p = M.find({"Character", profile}, name);
        if (!p) return true;
        std::string t;
        if (!read_file(*p, t)) return false;
        for (const std::string& ln : py_splitlines(t))
            if (!ln.empty() && ln.compare(0, 2, "//") != 0) out.push_back(ln);
        return true;
    };
    std::vector<std::string> lines;
    std::vector<std::pair<std::string, std::string>> comp;
    if (!rows("composite_chars_map", lines)) return;
    for (const std::string& ln : lines) {
        size_t sp = ln.find(' ');
        if (sp == std::string::npos)
            dict_set(comp, ln, std::string());
        else
            dict_set(comp, ln.substr(0, sp), ln.substr(sp + 1));
    }
    auto composite = [&](const std::string& t) -> const std::string& {
        for (auto& kv : comp)
            if (kv.first == t) return kv.second;
        return t;
    };
    if (!rows("char2ind.txt", lines)) return;
    std::map<i64, std::string> tokens;
    std::unordered_map<std::string, i64> ids;
    for (const std::string& ln : lines) {
        if (py_strip(ln).find(' ') == std::string::npos) return;  // (the Python code raises)
        size_t sp = ln.rfind(' ');
        i64 idx;
        if (!py_int(ln.substr(sp + 1), idx) || idx < 0) return;
        std::string tok = ln.substr(0, sp);
        tokens[idx] = tok;
        ids[tok] = idx;
    }
    if (tokens.empty() || !ids.count("<blank>")) return;
    i64 n = tokens.rbegin()->first + 1;
    if (n > (1 << 24)) return;
    v.blank = ids["<blank>"];
    v.space = ids.count("<space>") ? ids["<space>"] : -1;
    v.trash = ids.count("<trash_as_space>") ? ids["<trash_as_space>"] : -1;
    v.toks.assign((size_t)n, std::string());
    for (auto& kv : tokens) v.toks[(size_t)kv.first] = kv.second;
    v.alphabet.resize((size_t)n);
    v.disp.resize((size_t)n);
    for (i64 i = 0; i < n; i++) {
        const std::string& t = v.toks[(size_t)i];
        v.disp[(size_t)i] = composite(t);
        if (i == v.blank)
            v.alphabet[(size_t)i] = "";
        else if (t == "<space>" || t == "<trash_as_space>")
            v.alphabet[(size_t)i] = " ";
        else if (!nfc(composite(t), v.alphabet[(size_t)i]))
            return;
    }
    v.fold.resize((size_t)n);
    for (i64 i = 0; i < n; i++) v.fold[(size_t)i] = i;
    if (!rows("char2inschar.txt", lines)) return;
    for (const std::string& ln : lines) {
        size_t sp = ln.find(' ');
        std::string a = sp == std::string::npos ? ln : ln.substr(0, sp);
        std::string b = sp == std::string::npos ? std::string() : ln.substr(sp + 1);
        auto ia = ids.find(a), ib = ids.find(b);
        if (ia != ids.end() && ib != ids.end()) v.fold[(size_t)ia->second] = ib->second;
    }
    v.ctype.resize((size_t)n), v.cjk.resize((size_t)n), v.thai.resize((size_t)n), v.nonws.resize((size_t)n);
    for (i64 i = 0; i < n; i++) {
        int c = char_type(v.toks[(size_t)i]);
        v.ctype[(size_t)i] = (u8)c, v.cjk[(size_t)i] = c == 2, v.thai[(size_t)i] = c == 3;
        bool nw = false;
        for (uint32_t ch : utf8_cps(v.alphabet[(size_t)i])) nw = nw || !py_isspace(ch);
        v.nonws[(size_t)i] = nw;
    }
    // _groups: np.unique(fold, return_inverse=True)
    std::vector<i64> uniq(v.fold);
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    v.rep = uniq;
    v.ngroups = (i64)uniq.size();
    v.gcol.resize((size_t)n);
    for (i64 i = 0; i < n; i++)
        v.gcol[(size_t)i] = std::lower_bound(uniq.begin(), uniq.end(), v.fold[(size_t)i]) - uniq.begin();
    if (v.space < 0) return;  // (_groups raises without a space class)
    v.gB = v.gcol[(size_t)v.blank];
    v.gS = v.gcol[(size_t)v.space];
    v.gsep.assign((size_t)v.ngroups, 0);
    for (i64 i = 0; i < n; i++)
        if (v.alphabet[(size_t)i] == " ") v.gsep[(size_t)v.gcol[(size_t)i]] = 1;
    v.gfirst.assign((size_t)v.ngroups, -1);
    for (i64 i = 0; i < n; i++)
        if (v.gfirst[(size_t)v.gcol[(size_t)i]] < 0) v.gfirst[(size_t)v.gcol[(size_t)i]] = i;
    v.tokoff.assign(1, 0);
    for (i64 i = 0; i < n; i++) {
        const std::string& t = v.toks[(size_t)v.fold[(size_t)i]];
        v.tokbuf += t;
        v.tokoff.push_back((i64)v.tokbuf.size());
    }
    v.ok = true;
}
