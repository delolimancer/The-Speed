// oneocr_core: the detector stage (OneOCR.detect, regions_from_outputs, line_nms, merge_lines, rebuild_line), on top
// of oneocr_native's resize, ONNX Runtime, SegLink component / chain / polygon code. Part of oneocr_core.cpp.

struct Line {  // a line candidate (the Python _LineDict fields the default pipeline reads)
    int id = 0;  // identity (the Python code keys its overlap cache on id())
    int n = 0, level = 0, merged = 1;
    bool hor = true, vertical = false;
    double score = 0;  // float32 value
    i64 x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    double bbarea = 0;
    std::vector<float> up, lo;  // m points (x, y) each
    std::vector<double> ctr;    // m points
    double area = 0, cx = 0, cy = 0, h = 0;
    std::vector<double> tris;  // _line_tris (6 doubles each), rebuilt after a merge
    std::vector<u8> tflag;
    bool tris_ok = false;
    int m() const { return (int)(up.size() / 2); }
};

struct DetStats {  // branches of the Python code the core does not take (expected never; see M2_CORE.md section 2)
    int fallback = 0;
};

// OneOCR.detector_size
static void detector_size(int w, int h, int& Wi, int& Hi) {
    auto tgt = [](int v, int cap) {
        float f = (float)v * 1.5f;
        return std::min((int)((double)f + 1e-6), cap);
    };
    int st = tgt(std::min(w, h), 768), lt = tgt(std::max(w, h), 1152);
    i64 shrt, lng;
    if (h >= w)
        shrt = w, lng = h;
    else
        shrt = h, lng = w;
    auto fdiv = [](i64 a, i64 b) { return a >= 0 ? a / b : -((-a + b - 1) / b); };  // Python //
    if (shrt < st) lng = fdiv((i64)st * lng, shrt), shrt = st;
    if (lt > 0 && lng > lt) shrt = fdiv((i64)lt * shrt, lng), lng = lt;
    if (st > 0 && shrt > st) lng = fdiv((i64)st * lng, shrt), shrt = st;
    i64 a = h >= w ? shrt : lng, b = h >= w ? lng : shrt;
    auto up32 = [&](i64 v) { return (int)(std::max<i64>(1, -fdiv(-v, 32)) * 32); };
    Wi = up32(a), Hi = up32(b);
}

// _line_shape on m upper / m lower points (as on_chain_line computes it)
static void line_shape(Line& L) {
    int np_ = L.m(), M = 2 * np_;
    std::vector<double> PX(M), PY(M), t(M), hh(np_);
    for (int i = 0; i < np_; i++) {
        PX[i] = L.up[2 * i], PY[i] = L.up[2 * i + 1];
        PX[np_ + i] = L.lo[2 * i], PY[np_ + i] = L.lo[2 * i + 1];
    }
    for (int i = 0; i < M; i++) {
        int j = (i + 1) % M;
        t[i] = PX[i] * PY[j] - PX[j] * PY[i];
    }
    L.area = std::fabs(np_sum(t.data(), M, 1)) / 2;
    L.ctr.assign(2 * (size_t)np_, 0.0);
    for (int i = 0; i < np_; i++) {
        const float* l = L.lo.data() + 2 * (np_ - 1 - i);
        double ax = L.up[2 * i], ay = L.up[2 * i + 1], lxv = l[0], lyv = l[1];
        L.ctr[2 * i] = (ax + lxv) / 2;
        L.ctr[2 * i + 1] = (ay + lyv) / 2;
        double dx = ax - lxv, dy = ay - lyv;
        hh[i] = std::sqrt((0.0 + dx * dx) + dy * dy);
    }
    L.cx = np_sum(L.ctr.data(), np_, 2) / np_;
    L.cy = np_sum(L.ctr.data() + 1, np_, 2) / np_;
    L.h = np_sum(hh.data(), np_, 1) / np_;
}

// _line_tris
static void line_tris(Line& L) {
    if (L.tris_ok) return;
    int m = L.m();
    L.tris.clear();
    L.tflag.clear();
    auto U = [&](int k, int c) { return (double)L.up[2 * k + c]; };
    auto D = [&](int k, int c) { return (double)L.lo[2 * (m - 1 - k) + c]; };  // lo reversed
    for (int k = 0; k + 1 < m; k++) {
        double t1[6] = {U(k, 0), U(k, 1), U(k + 1, 0), U(k + 1, 1), D(k + 1, 0), D(k + 1, 1)};
        double t2[6] = {D(k + 1, 0), D(k + 1, 1), D(k, 0), D(k, 1), U(k, 0), U(k, 1)};
        for (double* t : {t1, t2}) {
            double ax = t[0], ay = t[1], bx = t[2], by = t[3], cx = t[4], cy = t[5];
            double cr = (cy - by) * (bx - ax) - (cx - bx) * (by - ay);
            bool ccw = std::fabs(cr) < 1e-8 || cr > 0;
            if (ccw)
                L.tris.insert(L.tris.end(), t, t + 6);
            else
                L.tris.insert(L.tris.end(), {bx, by, ax, ay, cx, cy});
            L.tflag.push_back(ccw);
        }
    }
    L.tris_ok = true;
}

typedef std::map<std::pair<int, int>, double> AreaCache;

// _inter_area (cached on the pair's identities: a grown line keeps its earlier overlap values)
static double inter_area(Line& a, Line& b, AreaCache& cache) {
    std::pair<int, int> key = a.id < b.id ? std::make_pair(a.id, b.id) : std::make_pair(b.id, a.id);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    line_tris(a);
    line_tris(b);
    double v = on_inter_area(a.tris.data(), a.tflag.data(), (int)a.tflag.size(), b.tris.data(), b.tflag.data(),
                             (int)b.tflag.size());
    cache[key] = v;
    return v;
}

static bool boxes_touch(const Line& a, const Line& b) {
    return !(a.x0 > b.x1 || b.x0 > a.x1 || a.y0 > b.y1 || b.y0 > a.y1);
}

static std::vector<std::vector<int>> touch_lists(const std::vector<Line*>& L) {
    std::vector<std::vector<int>> out(L.size());
    for (size_t i = 0; i < L.size(); i++)
        for (size_t j = 0; j < L.size(); j++)
            if (boxes_touch(*L[i], *L[j])) out[i].push_back((int)j);
    return out;
}

static double line_angle(const Line& l) {
    int m = l.m();
    const float *p0 = &l.up[0], *p1 = &l.up[2 * (m - 1)], *p2 = &l.lo[0], *p3 = &l.lo[2 * (m - 1)];
    double a1 = std::atan2((double)(float)(p1[1] - p0[1]), (double)(float)(p1[0] - p0[0]));
    double a2 = std::atan2((double)(float)(p2[1] - p3[1]), (double)(float)(p2[0] - p3[0]));
    const double PI = 3.141592653589793;
    double mm = (a1 + a2) * 0.5 + (std::fabs(a1 - a2) > PI ? PI : 0.0);
    double ang = mm / PI * 180;
    ang = ang < 0 ? ang + 360 : ang;
    while (ang > 90) ang -= 180;
    return std::fabs(ang);
}

// _line_covered
static bool line_covered(Line& a, Line& b, double thr, AreaCache& cache, DetStats& st) {
    if (a.hor != b.hor) return false;
    double ac = a.hor ? a.cx : a.cy;
    double blo = (double)(a.hor ? b.x0 : b.y0), bhi = (double)(a.hor ? b.x1 : b.y1);
    if (ac < blo || bhi < ac) return false;
    double ov = inter_area(a, b, cache) / a.area;
    if (ov <= thr) return false;
    if (ov >= 0.99) return true;
    i64 ap0 = a.hor ? a.y0 : a.x0, ap1 = a.hor ? a.y1 : a.x1, aq0 = a.hor ? a.x0 : a.y0, aq1 = a.hor ? a.x1 : a.y1;
    i64 bp0 = a.hor ? b.y0 : b.x0, bp1 = a.hor ? b.y1 : b.x1, bq0 = a.hor ? b.x0 : b.y0, bq1 = a.hor ? b.x1 : b.y1;
    double r = std::max((double)(std::min(bp1, ap1) - std::max(bp0, ap0)), 0.0) /
               (double)(std::max(bp1, ap1) - std::min(bp0, ap0));
    if (r > 0.7 && 0.6 > std::max((double)(std::min(bq1, aq1) - std::max(bq0, aq0)), 0.0) / (double)(aq1 - aq0))
        return false;
    if (0.2 * (double)(bq1 - bq0) > (double)(aq1 - aq0)) return true;
    int m = b.m();
    std::vector<double> us(m), vs(m);
    for (int i = 0; i < m; i++) {
        us[i] = b.hor ? b.ctr[2 * i] : b.ctr[2 * i + 1];
        vs[i] = b.hor ? b.ctr[2 * i + 1] : b.ctr[2 * i];
    }
    float cf[3];
    if (lsq_fit(us.data(), vs.data(), m, 2, cf, true) != 0) {
        st.fallback++;  // (a singular fit lsq_minnorm does not solve: the Python code's lstsq)
        return false;
    }
    double c0 = cf[0], c1 = cf[1], c2 = cf[2];
    double tol = std::min(b.h, a.h) * 0.2;
    bool pos = false, neg = false;
    for (int s = 0; s < 2; s++) {
        const std::vector<float>& P = s ? a.lo : a.up;
        for (int i = 0; i < a.m(); i++) {
            double px = P[2 * i], py = P[2 * i + 1];
            double u = b.hor ? px : py, v = b.hor ? py : px;
            double f = (c0 + c1 * u) + c2 * u * u;
            if (std::fabs(v - f) > tol) (v > f ? pos : neg) = true;
        }
    }
    return pos && neg;
}

// line_nms
static std::vector<Line*> line_nms(std::vector<Line*> order, const std::vector<std::pair<int, double>>& level_thr,
                                   double iou, double cover, bool split, AreaCache& cache, DetStats& st) {
    msvc_sort(order, [](const Line* a, const Line* b) { return a->score > b->score; });
    size_t n = order.size();
    std::vector<char> S(n, 0);
    std::vector<std::vector<int>> touch = touch_lists(order);
    for (size_t i = 0; i < n; i++) {
        if (S[i]) continue;
        Line& li = *order[i];
        double ang = line_angle(li);
        double lt = 0.0;
        for (auto& t : level_thr)
            if (t.first == li.level) lt = t.second;
        if (lt > li.score || (li.hor && !(ang < 50)) || (!li.hor && !(ang > 40))) {
            S[i] = 1;
            continue;
        }
        for (int j : touch[i]) {
            if (j <= (int)i) continue;
            Line& lj = *order[j];
            if (S[j]) continue;
            i64 iw = std::max<i64>(std::min(lj.x1, li.x1) - std::max(lj.x0, li.x0) + 1, 0);
            i64 ih = std::max<i64>(std::min(lj.y1, li.y1) - std::max(lj.y0, li.y0) + 1, 0);
            if (!((double)(float)(double)(iw * ih) > (lj.bbarea + li.bbarea) / (iou + 1.0) * iou)) continue;
            double inter = inter_area(li, lj, cache);
            double ov = inter / (li.area + lj.area - inter);
            if (ov > iou && (!split || li.hor == lj.hor || (ov >= 0.95 && std::min(li.m(), lj.m()) > 4))) S[j] = 1;
        }
    }
    for (size_t i = 0; i < n; i++) {
        if (S[i]) continue;
        Line& li = *order[i];
        for (int j : touch[i]) {
            Line& lj = *order[j];
            if (j == (int)i || S[j] || (split && li.hor != lj.hor)) continue;
            if (line_covered(li, lj, cover, cache, st)) {
                if (li.score > lj.score && line_covered(lj, li, cover, cache, st)) {
                    S[j] = 1;
                } else {
                    S[i] = 1;
                    break;
                }
            }
        }
    }
    std::vector<Line*> out;
    for (size_t i = 0; i < n; i++)
        if (!S[i]) out.push_back(order[i]);
    return out;
}

static inline void end_mid(const float* p, const float* q, float* o) {
    o[0] = (p[0] + q[0]) * 0.5f;
    o[1] = (p[1] + q[1]) * 0.5f;
}

static inline float dist_f32(const float* p, const float* q) {
    float dy = p[1] - q[1], dx = p[0] - q[0];
    return std::sqrt(dy * dy + dx * dx);
}

static inline float point_line_dist(float x1, float y1, float x2, float y2, float px, float py) {
    float a = x1 - x2, b = y2 - y1;
    float c = y1 * x2 - x1 * y2;
    float num = std::fabs((a * py + b * px) + c);
    return num / std::sqrt(a * a + b * b);
}

static bool near_axis(const Line& L, const float* p, const float* q, bool hor, double tol) {
    int m = L.m();
    float A[2], B[2], M[2];
    end_mid(&L.lo[2 * (m - 1)], &L.up[0], A);
    end_mid(&L.up[2 * (m - 1)], &L.lo[0], B);
    end_mid(p, q, M);
    if (!hor) std::swap(A[0], A[1]), std::swap(B[0], B[1]), std::swap(M[0], M[1]);
    return tol > (double)point_line_dist(A[0], A[1], B[0], B[1], M[0], M[1]);
}

// cv::pointPolygonTest(contour (float32), pt, measureDist=false)
static double cv_point_polygon(const std::vector<float>& c, float px, float py) {
    int total = (int)(c.size() / 2), counter = 0;
    if (total == 0) return -1;
    float vx = c[2 * (total - 1)], vy = c[2 * (total - 1) + 1];
    for (int i = 0; i < total; i++) {
        float v0x = vx, v0y = vy;
        vx = c[2 * i], vy = c[2 * i + 1];
        if ((v0y <= py && vy <= py) || (v0y > py && vy > py) || (v0x < px && vx < px)) {
            if (py == vy && (px == vx || (py == v0y && ((v0x <= px && px <= vx) || (vx <= px && px <= v0x))))) return 0;
            continue;
        }
        double dist = (double)(py - v0y) * (double)(vx - v0x) - (double)(px - v0x) * (double)(vy - v0y);
        if (dist == 0) return 0;
        if (vy < v0y) dist = -dist;
        counter += dist > 0;
    }
    return counter % 2 == 0 ? -1 : 1;
}

// _merge_pair_ok
static bool merge_pair_ok(Line& cur, Line& oth, AreaCache& cache, float thr_dist, float thr_ratio) {
    if (cur.hor != oth.hor || !boxes_touch(cur, oth)) return false;
    i64 iw = std::max<i64>(std::min(oth.x1, cur.x1) - std::max(oth.x0, cur.x0) + 1, 0);
    i64 ih = std::max<i64>(std::min(oth.y1, cur.y1) - std::max(oth.y0, cur.y0) + 1, 0);
    if (!(iw * ih > 0) || 0.01 > inter_area(cur, oth, cache)) return false;
    i64 ck = cur.hor ? cur.x0 : cur.y1, ok = cur.hor ? oth.x0 : oth.y1;
    Line& L = ok > ck ? cur : oth;
    Line& R = ck >= ok ? cur : oth;
    int lm = L.m(), rm = R.m();
    float pl[2], pr[2];
    end_mid(&L.up[2 * (lm - 1)], &L.lo[0], pl);
    end_mid(&R.up[0], &R.lo[2 * (rm - 1)], pr);
    auto poly = [](const Line& l) {
        std::vector<float> p(l.up);
        p.insert(p.end(), l.lo.begin(), l.lo.end());
        return p;
    };
    if (cv_point_polygon(poly(L), pr[0], pr[1]) < 0 && cv_point_polygon(poly(R), pl[0], pl[1]) < 0) return false;
    float hl = dist_f32(&L.up[2 * (lm - 1)], &L.lo[0]), hr = dist_f32(&R.up[0], &R.lo[2 * (rm - 1)]);
    float mx = hr > hl ? hr : hl, mn = hr > hl ? hl : hr;
    if ((double)mx >= (double)mn * thr_ratio || thr_dist == 0) return false;
    double tol = (double)mn / thr_dist;
    return near_axis(L, &R.up[0], &R.lo[2 * (rm - 1)], cur.hor, tol) &&
           near_axis(R, &L.up[2 * (lm - 1)], &L.lo[0], cur.hor, tol);
}

// _fit_points (y = f(x) on the given point sets); false where the Python code would take another path
static bool fit_points(const std::vector<double>& ux, const std::vector<double>& uy, const std::vector<double>& lx,
                       const std::vector<double>& ly, std::vector<float>& top, std::vector<float>& bot, int& n) {
    float cu[3], cl[3];
    if (lsq_fit(ux.data(), uy.data(), (int)ux.size(), 2, cu, true) != 0 ||
        lsq_fit(lx.data(), ly.data(), (int)lx.size(), 2, cl, true) != 0)
        return false;
    double mnu = ux[0], mxu = ux[0], mnl = lx[0], mxl = lx[0];
    for (size_t i = 0; i < ux.size(); i++) {
        if (ux[i] != ux[i]) return false;
        mnu = std::min(mnu, ux[i]), mxu = std::max(mxu, ux[i]);
    }
    for (size_t i = 0; i < lx.size(); i++) {
        if (lx[i] != lx[i]) return false;
        mnl = std::min(mnl, lx[i]), mxl = std::max(mxl, lx[i]);
    }
    auto horner = [](const float* c, float x) { return ((c[2] * x + c[1]) * x) + c[0]; };
    float x0 = (float)mnu, x1 = (float)mxu, x2 = (float)mxl, x3 = (float)mnl;
    float P0[2] = {x0, horner(cu, x0)}, P1[2] = {x1, horner(cu, x1)};
    float P2[2] = {x2, horner(cl, x2)}, P3[2] = {x3, horner(cl, x3)};
    float h = hypf_np(P0[0], P0[1], P3[0], P3[1]), wd = hypf_np(P0[0], P0[1], P1[0], P1[1]);
    int kk = 0;
    if ((double)h > 1e-6) {
        float r = wd / h;
        if (!(std::fabs(r) < 2e9f)) return false;
        kk = (int)r;
    }
    n = std::min(std::max(kk, 0), 8) - 1;
    auto sample = [&](const float* c, const float* a, const float* b, std::vector<float>& o) {
        o.assign(2 * (size_t)(n + 1), 0.f);
        float step = (b[0] - a[0]) / (float)n;
        o[0] = a[0], o[1] = a[1];
        for (int i = 1; i < n; i++) {
            float xs = (float)i * step + a[0];
            o[2 * i] = xs;
            o[2 * i + 1] = ((c[2] * (xs * xs)) + (xs * c[1])) + c[0];
        }
        o[2 * n] = b[0], o[2 * n + 1] = b[1];
    };
    if (n < 2) {
        top = {P0[0], P0[1], P1[0], P1[1]};
        bot = {P2[0], P2[1], P3[0], P3[1]};
    } else {
        sample(cu, P0, P1, top);
        sample(cl, P2, P3, bot);
    }
    return true;
}

// _merge_into
static bool merge_into(Line& cur, const Line& oth) {
    std::vector<double> ux, uy, lx, ly;
    const Line* both[2] = {&cur, &oth};
    for (const Line* l : both)
        for (int i = 0; i < l->m(); i++) {
            double a = l->up[2 * i], b = l->up[2 * i + 1], c = l->lo[2 * i], d = l->lo[2 * i + 1];
            if (cur.vertical) std::swap(a, b), std::swap(c, d);
            ux.push_back(a), uy.push_back(b), lx.push_back(c), ly.push_back(d);
        }
    std::vector<float> top, bot;
    int n;
    if (!fit_points(ux, uy, lx, ly, top, bot, n)) return false;
    if (cur.vertical)
        for (std::vector<float>* v : {&top, &bot})
            for (size_t i = 0; i < v->size(); i += 2) std::swap((*v)[i], (*v)[i + 1]);
    cur.x0 = std::min(cur.x0, oth.x0), cur.x1 = std::max(cur.x1, oth.x1);
    cur.y0 = std::min(cur.y0, oth.y0), cur.y1 = std::max(cur.y1, oth.y1);
    float lbx = (float)cur.x0, lby = (float)cur.y0, hbx = (float)cur.x1, hby = (float)cur.y1;
    for (std::vector<float>* v : {&top, &bot})
        for (size_t i = 0; i < v->size(); i += 2) {
            (*v)[i] = np_clipf((*v)[i], lbx, hbx);
            (*v)[i + 1] = np_clipf((*v)[i + 1], lby, hby);
        }
    cur.up = top, cur.lo = bot;
    line_shape(cur);
    cur.n = n;
    cur.bbarea = (double)((cur.x1 - cur.x0 + 1) * (cur.y1 - cur.y0 + 1));
    cur.tris_ok = false;
    cur.merged += oth.merged;
    return true;
}

// merge_lines
static std::vector<Line*> merge_lines(const std::vector<Line*>& lines, AreaCache& cache, DetStats& st) {
    size_t n = lines.size();
    std::vector<char> used(n, 0);
    std::vector<Line*> out;
    std::vector<std::vector<int>> tl = touch_lists(lines);
    std::vector<std::vector<char>> touch(n, std::vector<char>(n, 0));
    for (size_t i = 0; i < n; i++)
        for (int j : tl[i]) touch[i][j] = 1;
    for (size_t i = 0; i < n; i++) {
        if (used[i]) continue;
        Line& cur = *lines[i];
        bool grown = false;
        size_t j = i + 1;
        while (j < n) {
            if (!used[j] && (grown || touch[i][j])) {
                used[j] = merge_pair_ok(cur, *lines[j], cache, 4.0f, 2.0f);
                if (used[j]) {
                    if (!merge_into(cur, *lines[j])) st.fallback++;
                    grown = true;
                    j = i + 1;
                }
            }
            j++;
        }
        out.push_back(&cur);
    }
    return out;
}

// rebuild_line
static void rebuild_line(Line& L, int W, int H) {
    if (!(L.merged > 1)) return;
    float lx = (float)(W - 1), ly = (float)(H - 1);
    std::vector<float> up(L.up), lo(L.lo);
    for (std::vector<float>* v : {&up, &lo})
        for (size_t i = 0; i < v->size(); i += 2) {
            (*v)[i] = np_clipf((*v)[i], 0.0f, lx);
            (*v)[i + 1] = np_clipf((*v)[i + 1], 0.0f, ly);
        }
    double mnx = up[0], mny = up[1], mxx = up[0], mxy = up[1];
    for (std::vector<float>* v : {&up, &lo})
        for (size_t i = 0; i < v->size(); i += 2) {
            double x = (*v)[i], y = (*v)[i + 1];
            mnx = std::min(mnx, x), mxx = std::max(mxx, x), mny = std::min(mny, y), mxy = std::max(mxy, y);
        }
    L.x0 = (i64)std::floor(mnx), L.y0 = (i64)std::floor(mny), L.x1 = (i64)std::ceil(mxx), L.y1 = (i64)std::ceil(mxy);
    L.bbarea = (double)((L.x1 - L.x0 + 1) * (L.y1 - L.y0 + 1));
    bool same = up.size() == L.up.size() && lo.size() == L.lo.size();
    for (size_t i = 0; same && i < up.size(); i++) same = up[i] == L.up[i];
    for (size_t i = 0; same && i < lo.size(); i++) same = lo[i] == L.lo[i];
    if (!same) {
        L.up = up, L.lo = lo;
        line_shape(L);
        L.tris_ok = false;
    }
}

struct DetOut {  // one detector output
    std::vector<float> v;
    std::vector<i64> shape;
};

// Lat engine: the detector network on the GPU (src/gpu.inc). `x` is the planar input, `outs` the named outputs, equal
// value for value to the INT8 graph's (tools/detector_gpu.py). Null, or false returned: the CPU session runs as before.
typedef bool (*DetectorHook)(const float* x, int Hi, int Wi, std::map<std::string, DetOut>& outs);
static DetectorHook g_detector_hook = nullptr;

// OneOCR.detect + regions_from_outputs: the page's line regions (owned by `pool`), or false on an error
static bool detect_lines(Core& C, const u8* rgb, int W, int H, std::vector<std::unique_ptr<Line>>& pool,
                         std::vector<Line*>& lines, DetStats& st) {
    const Model& M = C.M;
    int Wi, Hi;
    detector_size(W, H, Wi, Hi);
    std::vector<float> x((size_t)3 * Wi * Hi);
    if ((double)Wi * (double)Hi / (double)((i64)W * H) <= 0.04) {
        if (!cv_resize_area_planar(rgb, W, H, Wi, Hi, x.data())) {
            st.fallback++;  // (OpenCV's area resize with a growing side: not ported)
            return C.err = "INTER_AREA resize growing a side", false;
        }
    } else if (W == 2 * Wi && H == 2 * Hi) {  // resize_planar: the exact 2x shrink comes channels last
        std::vector<float> t((size_t)3 * Wi * Hi);
        on_half(rgb, 1, H, W, 3, t.data());
        for (i64 p = 0; p < (i64)Wi * Hi; p++)
            for (int c = 0; c < 3; c++) x[(size_t)(c * (i64)Wi * Hi + p)] = t[(size_t)(p * 3 + c)];
    } else {
        std::vector<i64> xo, yo;
        std::vector<float> xa0, xa1, yb0, yb1;
        resize_coeffs(W, Wi, true, xo, xa0, xa1);
        resize_coeffs(H, Hi, false, yo, yb0, yb1);
        std::vector<i64> x1(Wi), ya(Hi), yb(Hi);
        for (int i = 0; i < Wi; i++) x1[i] = std::min<i64>(xo[i] + 1, W - 1);
        for (int i = 0; i < Hi; i++) {
            ya[i] = std::min<i64>(std::max<i64>(yo[i], 0), H - 1);
            yb[i] = std::min<i64>(std::max<i64>(yo[i] + 1, 0), H - 1);
        }
        if (on_resize2(rgb, 1, H, W, 3, x.data(), Hi, Wi, xo.data(), x1.data(), xa0.data(), xa1.data(), ya.data(),
                       yb.data(), yb0.data(), yb1.data(), 1, std::min(8, C.threads)) != 0)
            return C.err = "resize failed", false;
    }
    std::map<std::string, DetOut> outs;
    if (!g_detector_hook || !g_detector_hook(x.data(), Hi, Wi, outs)) {
    outs.clear();
    // _detect_native
    {
        std::lock_guard<std::mutex> lk(C.mx);
        if (C.det_sid == -2) {
            const std::string* dp = M.find({"Detector"});
            std::basic_string<ortchar> p = dp ? ort_path_of(*dp) : std::basic_string<ortchar>();
            C.det_sid = dp ? ort_session(p.c_str(), C.det_threads, kRoleDet) : -1;
            for (int k = 0; C.det_sid >= 0; k++) {
                const char* nm = on_ort_name(C.det_sid, 1, k);
                if (!nm) break;
                C.det_names.push_back(nm);
            }
        }
    }
    if (C.det_sid < 0) return C.err = std::string("detector: ") + on_ort_error(), false;
    float info[3] = {(float)Hi, (float)Wi, 1.f};
    const char* names[2] = {"data", "im_info"};
    const float* data[2] = {x.data(), info};
    i64 shapes[6] = {1, 3, Hi, Wi, 1, 3};
    int nd[2] = {4, 2};
    i64 cap = (i64)4 * Hi * Wi + 4096;
    std::vector<float> out((size_t)cap);
    std::vector<i64> dims(9 * C.det_names.size(), 0);
    on_ort_phase(1);
    i64 nout = on_ort_run(C.det_sid, 2, names, data, shapes, nd, out.data(), cap, dims.data());
    on_ort_phase(0);
    if (nout < 0) return C.err = std::string("detector run: ") + on_ort_error(), false;
    i64 at = 0;
    for (size_t k = 0; k < C.det_names.size(); k++) {
        DetOut& o = outs[C.det_names[k]];
        i64 n = 1;
        for (i64 d = 0; d < dims[9 * k]; d++) o.shape.push_back(dims[9 * k + 1 + d]), n *= dims[9 * k + 1 + d];
        o.v.assign(out.begin() + at, out.begin() + at + n);
        at += n;
    }
    out.clear();
    out.shrink_to_fit();
    }
    x.clear();
    x.shrink_to_fit();
    // regions_from_outputs
    double sx = (double)Wi / W, sy = (double)Hi / H;
    float fsx = (float)sx, fsy = (float)sy;
    std::vector<Line*> cands;
    for (int lvl = 2; lvl <= 4; lvl++) {
        int stride = 1 << lvl;
        float kf = (float)(8 * stride - 1);
        for (int d = 0; d < 2; d++) {
            const char* dn = d ? "vert" : "hori";
            char k1[64], k2[64], k3[64];
            std::snprintf(k1, sizeof k1, "scores_%s_fpn%d", dn, lvl);
            std::snprintf(k2, sizeof k2, "bbox_deltas_%s_fpn%d", dn, lvl);
            std::snprintf(k3, sizeof k3, "link_scores_%s_fpn%d", dn, lvl);
            auto i1 = outs.find(k1), i2 = outs.find(k2), i3 = outs.find(k3);
            if (i1 == outs.end() || i2 == outs.end() || i3 == outs.end() || i1->second.shape.size() != 4 ||
                i2->second.shape.size() != 4 || i3->second.shape.size() != 4)
                return C.err = "detector outputs", false;
            int h = (int)i1->second.shape[2], w = (int)i1->second.shape[3];
            if (i3->second.shape[1] != 8 || i3->second.shape[2] != h || i3->second.shape[3] != w ||
                i2->second.shape[1] < 8 || i2->second.shape[2] != h || i2->second.shape[3] != w)
                return C.err = "detector output shapes", false;
            const float* sc = i1->second.v.data();
            const float* dl = i2->second.v.data();
            const float* lk = i3->second.v.data();
            i64 hw = (i64)h * w;
            std::vector<i64> cells((size_t)hw), starts((size_t)hw + 1);
            int nc = on_components(sc, lk, h, w, (float)M.det_score, (float)M.det_link, cells.data(), starts.data());
            i64 ncell = starts[nc];
            if (!ncell) continue;
            std::vector<float> dets((size_t)ncell * 8), css((size_t)ncell);
            for (i64 i = 0; i < ncell; i++) {
                i64 ys = cells[i] / w, xs = cells[i] % w;
                float cxf = (float)((double)(xs * stride) + (stride - 1) / 2.0);
                float cyf = (float)((double)(ys * stride) + (stride - 1) / 2.0);
                for (int c = 0; c < 4; c++) {
                    dets[8 * i + 2 * c] = cxf + dl[(2 * c) * hw + cells[i]] * kf;
                    dets[8 * i + 2 * c + 1] = cyf + dl[(2 * c + 1) * hw + cells[i]] * kf;
                }
                css[i] = sc[cells[i]];
            }
            std::vector<float> det_out(dets.size());
            std::vector<i64> ci((size_t)std::max<i64>(ncell, 1)), cl((size_t)std::max<i64>(ncell, 1));
            std::vector<int> nch((size_t)std::max(nc, 1));
            on_seg_components(dets.data(), css.data(), cells.data(), starts.data(), nc, d == 0, (float)(Wi - 1),
                              (float)(Hi - 1), 0.5f, det_out.data(), ci.data(), cl.data(), nch.data());
            for (int c = 0; c < nc; c++) {
                if (nch[c] < 0) {  // (segment_nodes / seg_chains in Python: never met, M2_CORE.md section 2)
                    st.fallback++;
                    continue;
                }
                i64 a0 = starts[c], off = 0;
                for (int t = 0; t < nch[c]; t++) {
                    i64 len = cl[(size_t)(a0 + t)];
                    std::vector<float> seg((size_t)len * 8), cs((size_t)len);
                    for (i64 q = 0; q < len; q++) {
                        i64 cell = ci[(size_t)(a0 + off + q)] + a0;
                        for (int e = 0; e < 8; e++)
                            seg[(size_t)(8 * q + e)] = det_out[(size_t)(8 * cell + e)] / (e % 2 ? fsy : fsx);
                        cs[(size_t)q] = css[(size_t)cell];
                    }
                    off += len;
                    std::unique_ptr<Line> L(new Line());
                    float up[16], lo[16], score;
                    int meta[2];
                    i64 box[4];
                    double shape[4], ctr[16];
                    int s = chain_line_impl(seg.data(), (int)len, d, len > 1, cs.data(), (int)len, W, H, up, lo, meta,
                                            box, &score, shape, ctr, true);
                    if (s == 1) continue;  // curved polygon: no line
                    if (s != 0) {          // (chain_line in Python)
                        st.fallback++;
                        continue;
                    }
                    if (!(shape[3] > 0)) continue;
                    int m = meta[0];
                    L->id = (int)pool.size();
                    L->n = meta[1], L->level = lvl, L->hor = d == 0, L->vertical = d == 1;
                    L->score = score;
                    L->x0 = box[0], L->y0 = box[1], L->x1 = box[2], L->y1 = box[3];
                    L->bbarea = (double)((L->x1 - L->x0 + 1) * (L->y1 - L->y0 + 1));
                    L->up.assign(up, up + 2 * m);
                    L->lo.assign(lo, lo + 2 * m);
                    L->ctr.assign(ctr, ctr + 2 * m);
                    L->area = shape[0], L->cx = shape[1], L->cy = shape[2], L->h = shape[3];
                    cands.push_back(L.get());
                    pool.push_back(std::move(L));
                }
            }
        }
    }
    AreaCache cache;
    std::vector<Line*> kept = line_nms(cands, M.line_thr, M.line_iou, M.line_cover, M.det_split, cache, st);
    lines = merge_lines(kept, cache, st);
    for (Line* l : lines) rebuild_line(*l, W, H);
    return true;
}
