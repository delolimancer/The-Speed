// oneocr_core: accent mode (improved mode ONEOCR_ACCENTS=1, off by default): OneOCR._accent_map, _accent_native,
// _latin_page, _accent_pass, _runsub_pass, _docdict_pass, splice_marks (difflib.SequenceMatcher) of oneocr_onnx,
// on oneocr_native's on_page_amb / on_page_reread / on_page_runsub. M2b of research/port/PLAN.md: the same result
// as the Python engine with ONEOCR_ACCENTS=1 (research/port/M2B_MODES.md). Part of oneocr_core.cpp.

// OneOCR._accent_map of the Latin profile, and what the passes derive from it
struct AccentMap {
    bool ok = false;
    std::vector<U32> alpha;
    std::map<i64, std::vector<i64>> var_d, base_d;  // plain letter -> marked forms; marked letter -> plain forms
    std::vector<i64> off, ids, poff, pids;          // CSR of var_d / base_d over the alphabet (ids padded by one 0)
    int nmarked = 1;
    std::map<i64, std::set<i64>> forms;  // _runsub_forms: marked forms of the same case
    std::vector<char> isal;              // _runsub_alpha
    std::map<U32, i64> cls;              // _docdict_pass's {entry: last id} (non-empty entries)
};

static bool build_accent_map(const Vocab& v, AccentMap& m) {
    if (!py_props_ok()) return false;
    size_t n = v.alphabet.size();
    m.alpha.resize(n);
    for (size_t i = 0; i < n; i++) m.alpha[i] = utf8_cps(v.alphabet[i]);
    std::map<U32, std::vector<i64>> marked, plain;
    std::vector<U32> nfd(n);
    for (size_t i = 0; i < n; i++) {
        const U32& ch = m.alpha[i];
        if (ch.size() != 1) continue;
        const U32& d = nfd[i] = py_nfd(ch);
        bool allmn = true;
        for (size_t k = 1; k < d.size(); k++) allmn = allmn && py_is_mn(d[k]);
        if (d.size() > 1 && py_isalpha_c(d[0]) && allmn) marked[py_lower(U32{d[0]})].push_back((i64)i);
        if (d.size() == 1 && py_isalpha(ch)) plain[py_lower(ch)].push_back((i64)i);
    }
    for (size_t i = 0; i < n; i++) {
        const U32& ch = m.alpha[i];
        if (ch.size() != 1) continue;
        const U32& d = nfd[i];
        if (d.size() == 1 && py_isalpha(ch)) {
            auto it = marked.find(py_lower(ch));
            if (it != marked.end()) {
                m.var_d[(i64)i] = it->second;
                continue;
            }
        }
        if (d.size() > 1 && py_isalpha_c(d[0])) {
            auto it = plain.find(py_lower(U32{d[0]}));
            if (it != plain.end()) m.base_d[(i64)i] = it->second;
        }
    }
    auto csr = [&](const std::map<i64, std::vector<i64>>& mp, std::vector<i64>& off, std::vector<i64>& ids) {
        off.assign(1, 0);
        ids.clear();
        for (size_t i = 0; i < n; i++) {
            auto it = mp.find((i64)i);
            if (it != mp.end()) ids.insert(ids.end(), it->second.begin(), it->second.end());
            off.push_back((i64)ids.size());
        }
        ids.push_back(0);
    };
    csr(m.var_d, m.off, m.ids);
    csr(m.base_d, m.poff, m.pids);
    std::set<i64> mk;
    for (auto& kv : m.var_d) mk.insert(kv.second.begin(), kv.second.end());
    m.nmarked = (int)mk.size() + 1;
    for (auto& kv : m.var_d) {
        std::set<i64>& f = m.forms[kv.first];
        for (i64 j : kv.second) {
            U32 d = py_nfd(m.alpha[(size_t)j]);
            if (!d.empty() && U32{d[0]} == m.alpha[(size_t)kv.first]) f.insert(j);
        }
    }
    m.isal.resize(n);
    for (size_t i = 0; i < n; i++) {
        m.isal[i] = py_isalpha(m.alpha[i]);
        if (!m.alpha[i].empty()) m.cls[m.alpha[i]] = (i64)i;
    }
    m.ok = true;
    return true;
}

// ------------------------------------------------------------------ difflib.SequenceMatcher(autojunk=False)
// get_matching_blocks of two sequences (no junk): (i, j, size) triples, sorted, adjacent ones joined, the (la, lb, 0)
// sentinel last.
template <class T>
static std::vector<std::array<int, 3>> seq_matching_blocks(const std::vector<T>& a, const std::vector<T>& b) {
    std::map<T, std::vector<int>> b2j;
    for (int j = 0; j < (int)b.size(); j++) b2j[b[j]].push_back(j);
    auto longest = [&](int alo, int ahi, int blo, int bhi) {
        int besti = alo, bestj = blo, bestsize = 0;
        std::map<int, int> j2len;
        for (int i = alo; i < ahi; i++) {
            std::map<int, int> newj2len;
            auto f = b2j.find(a[i]);
            if (f != b2j.end())
                for (int j : f->second) {
                    if (j < blo) continue;
                    if (j >= bhi) break;
                    auto p = j2len.find(j - 1);
                    int k = newj2len[j] = (p == j2len.end() ? 0 : p->second) + 1;
                    if (k > bestsize) besti = i - k + 1, bestj = j - k + 1, bestsize = k;
                }
            j2len.swap(newj2len);
        }
        while (besti > alo && bestj > blo && a[besti - 1] == b[bestj - 1]) besti--, bestj--, bestsize++;
        while (besti + bestsize < ahi && bestj + bestsize < bhi && a[besti + bestsize] == b[bestj + bestsize]) bestsize++;
        return std::array<int, 3>{besti, bestj, bestsize};
    };
    int la = (int)a.size(), lb = (int)b.size();
    std::vector<std::array<int, 4>> queue{{0, la, 0, lb}};
    std::vector<std::array<int, 3>> mb;
    while (!queue.empty()) {
        std::array<int, 4> q = queue.back();
        queue.pop_back();
        std::array<int, 3> x = longest(q[0], q[1], q[2], q[3]);
        int i = x[0], j = x[1], k = x[2];
        if (k) {
            mb.push_back(x);
            if (q[0] < i && q[2] < j) queue.push_back({q[0], i, q[2], j});
            if (i + k < q[1] && j + k < q[3]) queue.push_back({i + k, q[1], j + k, q[3]});
        }
    }
    std::sort(mb.begin(), mb.end());
    std::vector<std::array<int, 3>> out;
    int i1 = 0, j1 = 0, k1 = 0;
    for (auto& x : mb) {
        if (i1 + k1 == x[0] && j1 + k1 == x[1]) {
            k1 += x[2];
        } else {
            if (k1) out.push_back({i1, j1, k1});
            i1 = x[0], j1 = x[1], k1 = x[2];
        }
    }
    if (k1) out.push_back({i1, j1, k1});
    out.push_back({la, lb, 0});
    return out;
}

// splice_marks(base, new, ok): base's words, each replaced by its counterpart in new ("equal" opcodes of the words
// without marks) when that one has no fewer marks and ok(letter) holds for each of its marked letters differing
// from base's
template <class OK>
static U32 splice_marks(const U32& base, const U32& nw_, OK ok) {
    std::vector<U32> bw = py_split_sp(base), nw = py_split_sp(nw_), out = bw, sa, sb;
    for (auto& w : bw) sa.push_back(strip_marks(w));
    for (auto& w : nw) sb.push_back(strip_marks(w));
    for (auto& blk : seq_matching_blocks(sa, sb)) {  // the "equal" opcodes are the blocks of size > 0
        for (int k = 0; k < blk[2]; k++) {
            const U32 &w = nw[(size_t)(blk[1] + k)], &o = bw[(size_t)(blk[0] + k)];
            if (n_marks(w) < n_marks(o)) continue;
            bool good = true;
            for (size_t q = 0; q < std::min(w.size(), o.size()) && good; q++)
                if (w[q] != o[q] && has_marks_c(w[q]) && !ok(w[q])) good = false;
            if (good) out[(size_t)(blk[0] + k)] = w;
        }
    }
    return py_join_sp(out);
}

// ------------------------------------------------------------------ the passes
// d[k] = max(d.get(k, -inf), v) (Python max: v only when v > the old value)
template <class K>
static void py_max_into(std::map<K, double>& d, const K& k, double v) {
    auto f = d.find(k);
    double old = f == d.end() ? -INFINITY : f->second;
    d[k] = v > old ? v : old;
}

struct AccentLine {  // a Latin item of the page
    Item* it;
    U32 text0;   // its text as read (_latin_page's texts)
    int nw, nm;  // its words, words with marks
};

static const double ACCENT_PAD_T = 0.3, ACCENT_PAD_B = 0.1, ACCENT_TAU = -4.0, ACCENT_PAGE = 0.01,
                    ACCENT_PROBE = 0.3, ACCENT_BAND = 0.6, ACCENT_EVIDENCE = -1.0, RUNSUB_PAGE_LO = 0.01,
                    RUNSUB_PAGE_HI = 0.5, RUNSUB_CONF = 0.93, DOCDICT_LO = -5.0;
static const int DOCDICT_INV = 2;

static double runsub_tau(const U32& ch) {
    if (ch.size() != 1) return NAN;
    switch (ch[0]) {
        case 0xE0: case 0xE2: case 0xE3: case 0xE4: case 0xE7: case 0xE8: case 0xEA: case 0xF2: case 0xF3:
        case 0xF4: case 0xF6: case 0xFA: case 0xFC: case 0x119:
            return 2.0;
        case 0xE9: case 0xF1:
            return 1.0;
        case 0xE1: case 0xED:
            return 0.5;
    }
    return NAN;
}

static void set_text(Item* it, const U32& t, bool keep_old) {
    if (!it->has_old || !keep_old) it->old = it->text, it->has_old = true;
    it->text = utf8_from(t);
}

// _accent_crop: the engine's rectifier on the line polygon, top edge moved up by pt and bottom edge down by pb line
// heights. 1: crop (60 x cw x 3); 0: none (Python None); -1: a case only the Python code takes.
static int accent_crop(const NPage& pg, const NLine& L, double pt, double pb, std::vector<u8>& crop, int& cw) {
    int m = L.m;
    std::vector<float> T((size_t)2 * m), B((size_t)2 * m);
    for (int i = 0; i < m; i++)
        for (int c = 0; c < 2; c++) {
            float t0 = L.up[2 * i + c], b0 = L.lo[2 * (m - 1 - i) + c];
            double d = (double)b0 - (double)t0;
            T[2 * i + c] = (float)((double)t0 - pt * d);
            B[2 * i + c] = (float)((double)b0 + pb * d);
        }
    if (L.n >= 2) {
        if (m < 2 || m > 64) return -1;
        int Wc = on_rect_width(T.data(), B.data(), m, 60);
        if (Wc < 1) return -1;
        crop.resize((size_t)60 * Wc * 3);
        std::vector<float> mt((size_t)2 * m * 6), mi((size_t)2 * m * 10);
        int k = on_rectify_poly(pg.rgb, 1, pg.H, pg.W, 3, T.data(), B.data(), m, 60, Wc, 0.0, 0.0, crop.data(), mt.data(),
                                mi.data());
        if (k < 0) return -1;
        cw = Wc;
        return 1;
    }
    NLine R;
    R.n = L.n, R.m = m, R.x0 = L.x0, R.y0 = L.y0, R.x1 = L.x1, R.y1 = L.y1;
    R.up = T;
    R.lo.resize(B.size());
    for (int i = 0; i < m; i++) R.lo[2 * i] = B[2 * (m - 1 - i)], R.lo[2 * i + 1] = B[2 * (m - 1 - i) + 1];
    if (pt != 0 || pb != 0) {
        float mnx = T[0], mny = T[1], mxx = T[0], mxy = T[1];
        for (const std::vector<float>* P : {&T, &B})
            for (int i = 0; i < m; i++) {
                float x = (*P)[2 * i], y = (*P)[2 * i + 1];
                if (x != x || y != y) return -1;
                mnx = std::min(mnx, x), mxx = std::max(mxx, x), mny = std::min(mny, y), mxy = std::max(mxy, y);
            }
        R.x0 = std::max(std::min(R.x0, (int)std::floor(mnx)), 0);
        R.y0 = std::max(std::min(R.y0, (int)std::floor(mny)), 0);
        R.x1 = std::min(std::max(R.x1, (int)std::ceil(mxx)), pg.W - 1);
        R.y1 = std::min(std::max(R.y1, (int)std::ceil(mxy)), pg.H - 1);
    }
    int r = n_rectify_rect(pg, R);
    if (r <= 0) return r;
    crop.swap(R.crop);
    cw = R.cw;
    return 1;
}

// _accent_band_free: ink (the side of the base crop's Otsu threshold with fewer pixels) in fewer than ACCENT_BAND
// of the columns of the band just above the line and of the band further up
static bool accent_band_free(const std::vector<u8>& base, int bw_, const std::vector<u8>& probe, int pw) {
    size_t nb = (size_t)60 * bw_, np_ = (size_t)60 * pw;
    std::vector<u8> g(nb), gp(np_);
    cv_rgb2gray(base.data(), (i64)nb, g.data());
    cv_rgb2gray(probe.data(), (i64)np_, gp.data());
    int thr = cv_otsu_u8(g.data(), nb);
    size_t zero = 0;
    for (u8 v : g) zero += v <= thr;
    bool dark = (double)zero / (double)nb <= 0.5;  // (bw == 0).mean() <= 0.5: ink is g <= thr
    double h = 60 / (1 + 2 * ACCENT_PROBE);
    int top0 = (int)std::nearbyint(ACCENT_PROBE * h), a = std::max((int)std::nearbyint(0.12 * h), 1);
    int r0[2] = {std::max(top0 - a, 0), 0}, r1[2] = {top0, std::max(top0 - a, 0)};
    for (int b = 0; b < 2; b++) {
        int rows = r1[b] - r0[b];
        if (rows <= 0 || pw <= 0) continue;
        int cols = 0;
        for (int x = 0; x < pw; x++) {
            bool any = false;
            for (int y = r0[b]; y < r1[b] && !any; y++) {
                u8 v = gp[(size_t)y * pw + x];
                any = dark ? v <= thr : v > thr;
            }
            cols += any;
        }
        if ((double)cols / (double)pw >= ACCENT_BAND) return false;
    }
    return true;
}

// _run_cands over oneocr_native: per line (index into `lines`) its greedy runs' ids, best log probs and (run, marked
// form, margin) candidates; a line without candidates is left out
struct RunCands {
    std::vector<i64> rid;
    std::vector<float> rmx;
    std::vector<std::tuple<int, i64, float>> cands;
};
static std::map<Item*, RunCands> run_cands(void* page, const std::vector<Item*>& lines) {
    std::map<Item*, RunCands> got;
    int n = (int)lines.size();
    if (!n) return got;
    std::vector<int> idx;
    i64 cap = 64;
    for (Item* it : lines) idx.push_back(it->i), cap += (i64)py_len(it->text) * 2;
    std::vector<int> nrun(n), ncand(n), crun;
    std::vector<i64> rid, cid;
    std::vector<float> rmx, cm;
    int rc;
    for (;;) {
        rid.assign((size_t)cap, 0), rmx.assign((size_t)cap, 0.f);
        crun.assign((size_t)cap * 8, 0), cid.assign((size_t)cap * 8, 0), cm.assign((size_t)cap * 8, 0.f);
        rc = on_page_runsub(page, n, idx.data(), nrun.data(), rid.data(), rmx.data(), cap, ncand.data(), crun.data(),
                            cid.data(), cm.data(), cap * 8);
        if (rc != -2) break;
        cap *= 4;
    }
    if (rc != 0) return got;
    size_t a = 0, b = 0;
    for (int k = 0; k < n; k++) {
        int K = nrun[k], c = ncand[k];
        if (K < 0) continue;
        if (c) {
            RunCands& R = got[lines[k]];
            R.rid.assign(rid.begin() + a, rid.begin() + a + K);
            R.rmx.assign(rmx.begin() + a, rmx.begin() + a + K);
            for (int q = 0; q < c; q++) R.cands.emplace_back(crun[b + q], cid[b + q], cm[b + q]);
        }
        a += K, b += c;
    }
    return got;
}

static bool text_of_ids(const std::vector<i64>& ids, const Vocab& v, U32& out) {
    std::string s;
    if (!text_from_ids(ids, v, s)) return false;
    out = utf8_cps(s);
    return true;
}

// The three passes in order on the page's items (OneOCR._run with accents: _latin_page, _accent_pass, _runsub_pass,
// _docdict_pass); false when a step cannot be taken as the Python code takes it (C.err).
static bool accent_passes(Core& C, void* page, std::vector<Item*>& items, PageStats& pst) {
    const std::string& lat = C.M.script_profile[2];
    if (lat.empty()) return true;
    NativeProf* LP = native_prof(C, lat);
    if (!LP || LP->idx < 0 || !C.amap || !C.amap->ok) return true;  // (no accent map sent: the native reads keep no scores)
    const AccentMap& am = *C.amap;
    const Vocab& voc = LP->v;
    NPage& pg = *(NPage*)page;
    // _latin_page
    std::vector<AccentLine> lines;
    for (Item* it : items)
        if (it->prof == lat) {
            AccentLine L{it, utf8_cps(it->text), 0, 0};
            for (const U32& w : py_split_ws(L.text0)) L.nw++, L.nm += marked_word(w);
            lines.push_back(L);
        }
    if (lines.size() < 2) return true;
    i64 NW = 0, NM = 0;
    for (auto& L : lines) NW += L.nw, NM += L.nm;
    auto share = [&](const AccentLine& L) { return (double)(NM - L.nm) / (double)(NW - L.nw); };

    // ---- _accent_pass
    std::vector<Item*> pgl;
    for (auto& L : lines)
        if (NW > L.nw && share(L) >= ACCENT_PAGE && !L.it->flipped) pgl.push_back(L.it);
    if (!pgl.empty()) {
        int n = (int)pgl.size(), K = am.nmarked;
        std::vector<int> idx;
        for (Item* it : pgl) idx.push_back(it->i);
        std::vector<float> amb(n), cm((size_t)n * K);
        std::vector<int> ncand(n);
        std::vector<i64> cid((size_t)n * K);
        if (on_page_amb(page, n, idx.data(), amb.data(), ncand.data(), cid.data(), cm.data(), (i64)n * K) == 0) {
            std::vector<std::map<U32, double>> near(n);
            size_t a = 0;
            for (int k = 0; k < n; k++) {
                for (int q = 0; q < ncand[k]; q++) {
                    double v = cm[a + q];
                    if (v > ACCENT_TAU) {
                        py_max_into(near[k], am.alpha[(size_t)cid[a + q]], v);
                    }
                }
                a += ncand[k];
            }
            std::vector<int> cand;
            for (int k = 0; k < n; k++)
                if ((double)amb[k] > ACCENT_TAU) cand.push_back(k);
            // prep: band gate, then the padded crop
            std::vector<std::vector<u8>> crops(cand.size());
            std::vector<int> cws(cand.size(), 0), st(cand.size(), 0);
            par_for((int)cand.size(), C.threads, nullptr, [&](int q) {
                try {
                    const NLine& L = pg.L[(size_t)pgl[(size_t)cand[(size_t)q]]->i];
                    std::vector<u8> base, probe;
                    int bw = 0, pw = 0;
                    int r1 = accent_crop(pg, L, 0.0, 0.0, base, bw);
                    int r2 = accent_crop(pg, L, ACCENT_PROBE, ACCENT_PROBE, probe, pw);
                    if (r1 < 0 || r2 < 0) return void(st[q] = -1);
                    if (r1 == 0 || r2 == 0 || !accent_band_free(base, bw, probe, pw)) return;
                    int r3 = accent_crop(pg, L, ACCENT_PAD_T, ACCENT_PAD_B, crops[q], cws[q]);
                    if (r3 < 0) return void(st[q] = -1);
                    st[q] = r3 == 1 && cws[q] >= 1 ? 1 : 0;
                } catch (...) {
                    st[q] = -2;  // (out of memory: fails the page below)
                }
            });
            if (std::find(st.begin(), st.end(), -2) != st.end())
                return C.err = "accent pass: out of memory while cropping lines", false;
            std::vector<int> todo;  // positions in cand
            for (size_t q = 0; q < cand.size(); q++) {
                if (st[q] < 0) pst.fallback++;  // (a crop the Python code makes another way)
                if (st[q] == 1) todo.push_back((int)q);
            }
            if (!todo.empty()) {
                int nt = (int)todo.size();
                std::vector<int> ridx, cw;
                std::vector<u8> cat;
                i64 cap = 16;
                for (int q : todo) {
                    ridx.push_back(pgl[(size_t)cand[(size_t)q]]->i), cw.push_back(cws[(size_t)q]);
                    cat.insert(cat.end(), crops[(size_t)q].begin(), crops[(size_t)q].end());
                    cap += cws[(size_t)q];
                }
                i64 cap2 = (i64)nt * (i64)am.alpha.size();
                std::vector<i64> rid((size_t)cap), mid((size_t)std::max<i64>(cap2, 1));
                std::vector<int> nrid(nt), acc(nt), nmark(nt);
                std::vector<float> mm((size_t)std::max<i64>(cap2, 1));
                std::map<int, std::pair<U32, std::map<U32, double>>> news;  // todo position -> (text, read)
                if (on_page_reread(page, C.threads, nt, ridx.data(), cat.data(), cw.data(), rid.data(), cap, nrid.data(),
                                   acc.data(), nmark.data(), mid.data(), mm.data(), cap2) == 0) {
                    size_t ra = 0, rb = 0;
                    for (int k = 0; k < nt; k++) {
                        if (nrid[k] < 0) continue;
                        std::map<U32, double> read;
                        for (int q = 0; q < nmark[k]; q++) {
                            py_max_into(read, am.alpha[(size_t)mid[rb + q]], (double)mm[rb + q]);
                        }
                        if (acc[k]) {
                            std::vector<i64> ids(rid.begin() + ra, rid.begin() + ra + nrid[k]);
                            U32 t;
                            if (!text_of_ids(ids, voc, t)) return C.err = "accent pass: bad reading", false;
                            news[k] = {t, read};
                        }
                        ra += nrid[k], rb += nmark[k];
                    }
                }
                for (int k = 0; k < nt; k++) {
                    auto f = news.find(k);
                    if (f == news.end()) continue;
                    int pk = cand[(size_t)todo[(size_t)k]];
                    Item* it = pgl[(size_t)pk];
                    const std::map<U32, double>&nr = near[(size_t)pk], &rd = f->second.second;
                    U32 cur = utf8_cps(it->text);
                    U32 t = splice_marks(cur, f->second.first, [&](uint32_t x) {
                        U32 key{x};
                        auto a1 = nr.find(key);
                        auto a2 = rd.find(key);
                        double s = (a1 == nr.end() ? -INFINITY : a1->second) + (a2 == rd.end() ? -INFINITY : a2->second);
                        return s > ACCENT_EVIDENCE;
                    });
                    if (t != cur) set_text(it, t, false);
                }
            }
        }
    }

    // ---- _runsub_pass (on the texts as read)
    {
        std::vector<int> todo;
        for (size_t k = 0; k < lines.size(); k++) {
            const AccentLine& L = lines[k];
            if (L.it->has_old || !(NW > L.nw)) continue;
            double s = share(L);
            if (RUNSUB_PAGE_LO <= s && s <= RUNSUB_PAGE_HI) todo.push_back((int)k);
        }
        if (!todo.empty()) {
            std::vector<std::map<U32, int>> inv(lines.size());
            std::map<U32, int> allinv;
            for (size_t k = 0; k < lines.size(); k++) {
                if (!lines[k].nm) continue;
                for (uint32_t c : py_nfc(lines[k].text0))
                    if (c >= 0x80 && has_marks_c(c)) inv[k][py_lower(U32{c})]++;
                for (auto& kv : inv[k]) allinv[kv.first] += kv.second;
            }
            std::vector<Item*> tl;
            for (int k : todo) tl.push_back(lines[(size_t)k].it);
            std::map<Item*, RunCands> got = run_cands(page, tl);
            for (int k : todo) {
                Item* it = lines[(size_t)k].it;
                auto g = got.find(it);
                if (g == got.end()) continue;
                const RunCands& R = g->second;
                std::map<int, std::pair<i64, float>> best;
                for (auto& c : R.cands) {
                    int rk = std::get<0>(c);
                    i64 j = std::get<1>(c);
                    float x = std::get<2>(c);
                    auto fm = am.forms.find(R.rid[(size_t)rk]);
                    if (fm == am.forms.end() || !fm->second.count(j)) continue;
                    auto b = best.find(rk);
                    if (b == best.end() || x > b->second.second) best[rk] = {j, x};
                }
                std::map<int, i64> sub;
                for (auto& kv : best) {
                    U32 ch = py_lower(am.alpha[(size_t)kv.second.first]);
                    double tau = runsub_tau(ch);
                    if (tau != tau) continue;
                    auto ai = allinv.find(ch);
                    auto oi = inv[(size_t)k].find(ch);
                    int other = (ai == allinv.end() ? 0 : ai->second) - (oi == inv[(size_t)k].end() ? 0 : oi->second);
                    if ((double)kv.second.second > -tau && other >= 1) sub[kv.first] = kv.second.first;
                }
                if (sub.empty()) continue;
                std::vector<double> p;
                for (size_t q = 0; q < R.rid.size(); q++)
                    if (am.isal[(size_t)R.rid[q]]) p.push_back((double)np_expf(R.rmx[q]));
                if (p.empty() || np_sum(p.data(), (i64)p.size(), 1) / (double)p.size() < RUNSUB_CONF) continue;
                std::vector<i64> ids = R.rid;
                for (auto& kv : sub) ids[(size_t)kv.first] = kv.second;
                U32 t0, t1, cur = utf8_cps(it->text);
                if (!text_of_ids(R.rid, voc, t0) || !text_of_ids(ids, voc, t1))
                    return C.err = "runsub pass: bad reading", false;
                if (t0 == cur && t1 != cur) set_text(it, t1, false);
            }
        }
    }

    // ---- _docdict_pass (every Latin line, texts after the passes above)
    {
        std::vector<Item*> dl;
        for (Item* it : items)
            if (it->prof == lat) dl.push_back(it);
        if (dl.size() < 2) return true;
        typedef std::map<U32, std::map<U32, int>> Forms;  // key (lower, no marks) -> marked form (lower) -> count
        struct DW {
            int a, b;  // code point span in the text
            U32 w;
        };
        auto docwords = [](const U32& t) {
            std::vector<DW> out;
            for (size_t i = 0; i < t.size();) {
                if (!py_docword_c(t[i])) {
                    i++;
                    continue;
                }
                size_t j = i;
                while (j < t.size() && py_docword_c(t[j])) j++;
                out.push_back({(int)i, (int)j, U32(t.begin() + i, t.begin() + j)});
                i = j;
            }
            return out;
        };
        std::vector<Forms> own;
        std::vector<U32> txt;
        Forms total;
        for (Item* it : dl) {
            Forms c;
            txt.push_back(utf8_cps(it->text));
            for (const DW& w : docwords(txt.back()))
                if (marked_word(w.w)) {
                    U32 lw = py_lower(w.w);
                    c[strip_marks(lw)][lw]++;
                }
            for (auto& kv : c)
                for (auto& f : kv.second) total[kv.first][f.first] += f.second;
            own.push_back(c);
        }
        if (total.empty()) return true;
        auto marked_letters = [](const U32& f) {
            std::set<uint32_t> s(f.begin(), f.end());
            std::vector<U32> o;
            for (uint32_t ch : s)
                if (ch >= 0x80 && has_marks_c(ch)) o.push_back(U32{ch});
            return o;
        };
        std::map<U32, int> lwt;
        for (auto& kv : total)
            for (auto& f : kv.second)
                for (const U32& l : marked_letters(f.first)) lwt[l]++;
        struct Sub {
            int a, b;
            U32 nw;
            std::vector<int> pos;
        };
        std::vector<std::pair<size_t, std::vector<Sub>>> plan;
        for (size_t li = 0; li < dl.size(); li++) {
            const Forms& c = own[li];
            std::vector<DW> words;
            for (const DW& w : docwords(txt[li]))
                if (!marked_word(w.w)) words.push_back(w);
            std::vector<U32> keys;
            bool anyk = false;
            for (const DW& w : words) keys.push_back(strip_marks(py_lower(w.w))), anyk = anyk || total.count(keys.back());
            if (!anyk) continue;
            std::map<U32, int> lw = lwt;
            for (auto& kv : c)
                for (auto& f : kv.second)
                    if (total[kv.first][f.first] == f.second)
                        for (const U32& l : marked_letters(f.first)) lw[l]--;
            std::vector<Sub> subs;
            for (size_t q = 0; q < words.size(); q++) {
                auto tk = total.find(keys[q]);
                if (tk == total.end()) continue;
                std::map<U32, int> forms = tk->second;
                auto ck = c.find(keys[q]);
                if (ck != c.end()) {
                    for (auto& f : ck->second) forms[f.first] -= f.second;
                    for (auto it2 = forms.begin(); it2 != forms.end();)
                        it2 = it2->second <= 0 ? forms.erase(it2) : std::next(it2);
                }
                if (forms.empty()) continue;
                int nmax = 0, nties = 0;
                const U32* f = nullptr;
                for (auto& kv : forms) {
                    if (kv.second > nmax) nmax = kv.second, nties = 1, f = &kv.first;
                    else if (kv.second == nmax) nties++;
                }
                if (nties > 1) continue;  // two marked forms equally common
                const U32& w = words[q].w;
                U32 nw;
                if (py_isupper(w)) {
                    nw = py_upper(*f);
                } else if (py_isupper(U32(w.begin(), w.begin() + 1)) && py_islower(U32(w.begin() + 1, w.end()))) {
                    nw = py_upper(U32(f->begin(), f->begin() + std::min<size_t>(1, f->size())));
                    nw.insert(nw.end(), f->begin() + std::min<size_t>(1, f->size()), f->end());
                } else if (py_islower(w)) {
                    nw = *f;
                } else {
                    continue;
                }
                if (nw.size() != w.size()) continue;
                std::vector<int> pos;
                for (size_t z = 0; z < w.size(); z++)
                    if (w[z] != nw[z]) pos.push_back((int)z);
                bool ok = true;
                for (int z : pos) {
                    auto l = lw.find(py_lower(U32{nw[(size_t)z]}));
                    if ((l == lw.end() ? 0 : l->second) < DOCDICT_INV) ok = false;
                }
                if (!ok) continue;
                subs.push_back({words[q].a, words[q].b, nw, pos});
            }
            if (!subs.empty()) plan.emplace_back(li, subs);
        }
        if (plan.empty()) return true;
        std::vector<Item*> pl;
        for (auto& p : plan) pl.push_back(dl[p.first]);
        std::map<Item*, RunCands> got = run_cands(page, pl);
        for (auto& p : plan) {
            Item* it = dl[p.first];
            auto g = got.find(it);
            if (g == got.end()) continue;
            const RunCands& R = g->second;
            std::vector<int> orun;
            for (size_t k = 0; k < R.rid.size(); k++)
                for (uint32_t ch : am.alpha[(size_t)R.rid[k]])
                    if (ch != ' ') orun.push_back((int)k);
            U32 t = utf8_cps(it->text);
            size_t nsp_n = 0;
            for (uint32_t ch : t) nsp_n += ch != ' ';
            if (orun.size() != nsp_n) continue;
            std::map<std::pair<int, i64>, float> marg;
            for (auto& c : R.cands) {
                auto key = std::make_pair(std::get<0>(c), std::get<1>(c));
                auto f = marg.find(key);
                if (std::get<2>(c) > (f == marg.end() ? -INFINITY : f->second)) marg[key] = std::get<2>(c);
            }
            std::vector<int> nsp{0};
            for (uint32_t ch : t) nsp.push_back(nsp.back() + (ch != ' '));
            std::vector<Sub> subs = p.second;
            std::sort(subs.begin(), subs.end(), [](const Sub& x, const Sub& y) { return x.a > y.a; });
            U32 nt = t;
            for (const Sub& s : subs) {
                bool ok = true;
                for (int q : s.pos) {
                    auto cl = am.cls.find(U32{s.nw[(size_t)q]});
                    i64 j = cl == am.cls.end() ? -1 : cl->second;
                    auto f = marg.find(std::make_pair(orun[(size_t)nsp[(size_t)(s.a + q)]], j));
                    double v = f == marg.end() ? -INFINITY : (double)f->second;
                    if (!(v >= DOCDICT_LO)) ok = false;
                }
                if (ok) {
                    U32 x(nt.begin(), nt.begin() + s.a);
                    x.insert(x.end(), s.nw.begin(), s.nw.end());
                    x.insert(x.end(), nt.begin() + s.b, nt.end());
                    nt.swap(x);
                }
            }
            if (nt != t) set_text(it, nt, true);
        }
    }
    return true;
}

// _accent_native: the Latin profile's accent map to the native engine once (its reads then keep the scores); before
// the page's lines are read
static bool accent_send(Core& C) {
    if (C.amap_sent) return true;
    const std::string& lat = C.M.script_profile[2];
    if (lat.empty()) return C.amap_sent = true, true;
    NativeProf* P = native_prof(C, lat);
    if (P && P->idx >= 0) {
        C.amap = std::make_shared<AccentMap>();
        if (!build_accent_map(P->v, *C.amap)) return C.err = "accent mode: ICU without case mapping / properties", false;
        const AccentMap& m = *C.amap;
        if (on_eng_profile_accents(C.eng, P->idx, m.off.data(), m.ids.data(), m.poff.data(), m.pids.data(),
                                   (int)m.off.size() - 1) != 0)
            return C.err = "oneocr_native: accent map rejected", false;
    }
    C.amap_sent = true;
    return true;
}
