// oneocr_core: small utilities (UTF-8 / UTF-16, Python string semantics, files, JSON, protobuf wire format).
// Part of oneocr_core.cpp (one translation unit with oneocr_native.cpp).

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

// ------------------------------------------------------------------ UTF-8 / UTF-16
static void utf8_put(std::string& s, uint32_t c) {
    if (c < 0x80) {
        s += (char)c;
    } else if (c < 0x800) {
        s += (char)(0xC0 | (c >> 6));
        s += (char)(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
        s += (char)(0xE0 | (c >> 12));
        s += (char)(0x80 | ((c >> 6) & 0x3F));
        s += (char)(0x80 | (c & 0x3F));
    } else {
        s += (char)(0xF0 | (c >> 18));
        s += (char)(0x80 | ((c >> 12) & 0x3F));
        s += (char)(0x80 | ((c >> 6) & 0x3F));
        s += (char)(0x80 | (c & 0x3F));
    }
}

// Code points of a UTF-8 string (the engine only builds valid UTF-8; a bad byte becomes U+FFFD)
static std::vector<uint32_t> utf8_cps(const std::string& s) {
    std::vector<uint32_t> out;
    out.reserve(s.size());
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char b = (unsigned char)s[i];
        uint32_t c;
        int k;
        if (b < 0x80) c = b, k = 0;
        else if ((b & 0xE0) == 0xC0) c = b & 0x1F, k = 1;
        else if ((b & 0xF0) == 0xE0) c = b & 0x0F, k = 2;
        else if ((b & 0xF8) == 0xF0) c = b & 0x07, k = 3;
        else {
            out.push_back(0xFFFD);
            i++;
            continue;
        }
        if (k && i + k >= n) {  // truncated sequence
            out.push_back(0xFFFD);
            break;
        }
        bool ok = true;
        for (int j = 1; j <= k; j++) {
            unsigned char t = (unsigned char)s[i + j];
            if ((t & 0xC0) != 0x80) {
                ok = false;
                break;
            }
            c = (c << 6) | (t & 0x3F);
        }
        if (!ok) {
            out.push_back(0xFFFD);
            i++;
            continue;
        }
        out.push_back(c);
        i += k + 1;
    }
    return out;
}

static std::string utf8_from(const std::vector<uint32_t>& cps) {
    std::string s;
    for (uint32_t c : cps) utf8_put(s, c);
    return s;
}

// str.encode("utf-16-le") as code units
static std::vector<uint16_t> utf16_of(const std::string& s) {
    std::vector<uint16_t> u;
    for (uint32_t c : utf8_cps(s)) {
        if (c >= 0x10000) {
            c -= 0x10000;
            u.push_back((uint16_t)(0xD800 | (c >> 10)));
            u.push_back((uint16_t)(0xDC00 | (c & 0x3FF)));
        } else {
            u.push_back((uint16_t)c);
        }
    }
    return u;
}

// bytes.decode("utf-16-le", "replace"): an unpaired surrogate becomes U+FFFD
static std::string utf8_of16(const uint16_t* u, size_t n) {
    std::string s;
    for (size_t i = 0; i < n; i++) {
        uint32_t c = u[i];
        if (c >= 0xD800 && c < 0xDC00) {
            if (i + 1 < n && u[i + 1] >= 0xDC00 && u[i + 1] < 0xE000) {
                c = 0x10000 + ((c - 0xD800) << 10) + (u[i + 1] - 0xDC00);
                i++;
            } else {
                c = 0xFFFD;
            }
        } else if (c >= 0xDC00 && c < 0xE000) {
            c = 0xFFFD;
        }
        utf8_put(s, c);
    }
    return s;
}

// Python str.isspace() for one code point (Unicode 15: category Zs or bidi class WS / B / S)
static bool py_isspace(uint32_t c) {
    if (c <= 0x20) return c == 0x20 || (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x1F);
    return c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 ||
           c == 0x202F || c == 0x205F || c == 0x3000;
}

// " ".join(s.split()) (Python whitespace)
static std::string py_norm_spaces(const std::string& s) {
    std::vector<uint32_t> out;
    bool pend = false;
    for (uint32_t c : utf8_cps(s)) {
        if (py_isspace(c)) {
            pend = !out.empty();
            continue;
        }
        if (pend) out.push_back(' ');
        pend = false;
        out.push_back(c);
    }
    return utf8_from(out);
}

// s.split(" ") (Python: every single space separates, empty pieces kept)
static std::vector<std::string> py_split_space(const std::string& s) {
    std::vector<std::string> out(1);
    for (char ch : s) {
        if (ch == ' ')
            out.emplace_back();
        else
            out.back() += ch;
    }
    return out;
}

static size_t py_len(const std::string& s) { return utf8_cps(s).size(); }

// ------------------------------------------------------------------ files
#ifdef _WIN32
extern "C" __declspec(dllimport) int __stdcall MultiByteToWideChar(unsigned cp, unsigned long fl, const char* s, int n,
                                                                   wchar_t* w, int wn);
static std::wstring wide_of(const std::string& s) {
    int n = MultiByteToWideChar(65001, 0, s.c_str(), (int)s.size(), nullptr, 0);
    std::wstring w(n, L'\0');
    if (n) MultiByteToWideChar(65001, 0, s.c_str(), (int)s.size(), &w[0], n);
    return w;
}
#endif

static bool read_file(const std::string& path, std::string& out) {
#ifdef _WIN32
    FILE* f = _wfopen(wide_of(path).c_str(), L"rb");
#else
    FILE* f = std::fopen(path.c_str(), "rb");
#endif
    if (!f) return false;
    out.clear();
    char buf[65536];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
    std::fclose(f);
    return true;
}

static std::string path_join(const std::string& a, const std::string& b) {
    if (a.empty()) return b;
    char e = a.back();
    return (e == '/' || e == '\\') ? a + b : a + "/" + b;
}

static std::basic_string<ortchar> ort_path_of(const std::string& p) {
#ifdef _WIN32
    return wide_of(p);
#else
    return p;
#endif
}

// ------------------------------------------------------------------ JSON (reading: manifest.json only)
struct JV {
    enum T { NUL, BOOL, NUM, STR, ARR, OBJ } t = NUL;
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<JV> a;
    std::vector<std::pair<std::string, JV>> o;
    const JV* get(const char* k) const {
        for (auto& kv : o)
            if (kv.first == k) return &kv.second;
        return nullptr;
    }
};

struct JParse {
    const char* p;
    const char* e;
    void ws() {
        while (p < e && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    }
    bool hex4(uint32_t& v) {
        if (e - p < 4) return false;
        v = 0;
        for (int i = 0; i < 4; i++) {
            char c = *p++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= c - '0';
            else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
            else return false;
        }
        return true;
    }
    bool str(std::string& out) {
        if (p >= e || *p != '"') return false;
        p++;
        while (p < e && *p != '"') {
            char c = *p++;
            if (c != '\\') {
                out += c;
                continue;
            }
            if (p >= e) return false;
            c = *p++;
            switch (c) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t v;
                    if (!hex4(v)) return false;
                    if (v >= 0xD800 && v < 0xDC00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                        const char* q = p;
                        p += 2;
                        uint32_t w;
                        if (hex4(w) && w >= 0xDC00 && w < 0xE000)
                            v = 0x10000 + ((v - 0xD800) << 10) + (w - 0xDC00);
                        else
                            p = q;
                    }
                    utf8_put(out, v);
                    break;
                }
                default: return false;
            }
        }
        if (p >= e) return false;
        p++;
        return true;
    }
    bool val(JV& v, int depth) {
        if (depth > 64) return false;
        ws();
        if (p >= e) return false;
        char c = *p;
        if (c == '{') {
            v.t = JV::OBJ;
            p++;
            ws();
            if (p < e && *p == '}') return ++p, true;
            for (;;) {
                ws();
                std::string k;
                if (!str(k)) return false;
                ws();
                if (p >= e || *p != ':') return false;
                p++;
                v.o.emplace_back(k, JV());
                if (!val(v.o.back().second, depth + 1)) return false;
                ws();
                if (p < e && *p == ',') {
                    p++;
                    continue;
                }
                if (p < e && *p == '}') return ++p, true;
                return false;
            }
        }
        if (c == '[') {
            v.t = JV::ARR;
            p++;
            ws();
            if (p < e && *p == ']') return ++p, true;
            for (;;) {
                v.a.emplace_back();
                if (!val(v.a.back(), depth + 1)) return false;
                ws();
                if (p < e && *p == ',') {
                    p++;
                    continue;
                }
                if (p < e && *p == ']') return ++p, true;
                return false;
            }
        }
        if (c == '"') return v.t = JV::STR, str(v.s);
        if (e - p >= 4 && !std::strncmp(p, "true", 4)) return v.t = JV::BOOL, v.b = true, p += 4, true;
        if (e - p >= 5 && !std::strncmp(p, "false", 5)) return v.t = JV::BOOL, p += 5, true;
        if (e - p >= 4 && !std::strncmp(p, "null", 4)) return v.t = JV::NUL, p += 4, true;
        std::string num;
        while (p < e && (std::strchr("+-0123456789.eE", *p) != nullptr)) num += *p++;
        if (num.empty()) return false;
        v.t = JV::NUM;
        v.n = std::strtod(num.c_str(), nullptr);
        return true;
    }
};

static bool json_parse(const std::string& text, JV& out) {
    JParse jp{text.data(), text.data() + text.size()};
    if (text.size() >= 3 && (unsigned char)text[0] == 0xEF && (unsigned char)text[1] == 0xBB &&
        (unsigned char)text[2] == 0xBF)
        jp.p += 3;
    if (!jp.val(out, 0)) return false;
    jp.ws();
    return jp.p == jp.e;
}

// ------------------------------------------------------------------ JSON (writing results)
struct JW {
    std::string s;
    void raw(const char* t) { s += t; }
    void str(const std::string& t) {
        s += '"';
        for (unsigned char c : t) {
            if (c == '"') s += "\\\"";
            else if (c == '\\') s += "\\\\";
            else if (c < 0x20) {
                char b[8];
                std::snprintf(b, sizeof b, "\\u%04x", c);
                s += b;
            } else s += (char)c;
        }
        s += '"';
    }
    // a double that reads back to the same value (17 significant digits)
    void num(double v) {
        if (v != v || v - v != 0) {  // NaN / inf: not valid JSON; Python json writes these names
            s += v != v ? "NaN" : (v > 0 ? "Infinity" : "-Infinity");
            return;
        }
        char b[40];
        std::snprintf(b, sizeof b, "%.17g", v);
        s += b;
    }
    void inum(i64 v) {
        char b[32];
        std::snprintf(b, sizeof b, "%lld", (long long)v);
        s += b;
    }
    void key(const char* k) {
        str(k);
        s += ':';
    }
};

// ------------------------------------------------------------------ protobuf wire format (pb_fields)
struct PBV {
    int wt = 0;      // 0 varint, 1 fixed64 (double), 2 bytes, 5 fixed32 (float)
    uint64_t v = 0;  // varint
    double d = 0;    // fixed64 / fixed32 value as a double
    std::string b;   // bytes
};
typedef std::map<int, std::vector<PBV>> PBF;

static bool pb_varint(const std::string& b, size_t& i, uint64_t& r) {
    r = 0;
    int s = 0;
    while (i < b.size() && s < 64) {
        unsigned char x = (unsigned char)b[i++];
        r |= (uint64_t)(x & 0x7F) << s;
        s += 7;
        if (x < 0x80) return true;
    }
    return false;
}

static bool pb_fields(const std::string& b, PBF& out) {
    out.clear();
    size_t i = 0;
    while (i < b.size()) {
        uint64_t key;
        if (!pb_varint(b, i, key)) return false;
        PBV v;
        v.wt = (int)(key & 7);
        int f = (int)(key >> 3);
        if (v.wt == 0) {
            if (!pb_varint(b, i, v.v)) return false;
        } else if (v.wt == 1) {
            if (i + 8 > b.size()) return false;
            std::memcpy(&v.d, b.data() + i, 8);
            i += 8;
        } else if (v.wt == 5) {
            if (i + 4 > b.size()) return false;
            float fl;
            std::memcpy(&fl, b.data() + i, 4);
            v.d = fl;
            i += 4;
        } else if (v.wt == 2) {
            uint64_t n;
            if (!pb_varint(b, i, n) || i + n > b.size()) return false;
            v.b = b.substr(i, (size_t)n);
            i += (size_t)n;
        } else {
            return false;
        }
        out[f].push_back(std::move(v));
    }
    return true;
}

// _f(fields, k, default) as a number: the first value of field k (varint as an integer, fixed as its float)
static double pb_num(const PBF& f, int k, double dflt) {
    auto it = f.find(k);
    if (it == f.end() || it->second.empty()) return dflt;
    const PBV& v = it->second[0];
    if (v.wt == 0) return (double)v.v;
    if (v.wt == 1 || v.wt == 5) return v.d;
    return dflt;
}
static bool pb_has(const PBF& f, int k) { return f.find(k) != f.end(); }
static std::string pb_str(const PBF& f, int k) {
    auto it = f.find(k);
    return it == f.end() || it->second.empty() ? std::string() : it->second[0].b;
}
