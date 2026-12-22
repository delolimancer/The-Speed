// oneocr_core: the Python str / unicodedata semantics the accent passes use, on code point vectors (ICU, see
// icu.inc): unicodedata.normalize NFD / NFC, category Mn, str.isalpha / isupper / islower / isascii / lower / upper
// (full case mapping), re's [^\W\d_] (a letter, or a digit / numeric character that is not a decimal digit), and
// the helpers n_marks / has_marks / strip_marks of oneocr_onnx. Part of oneocr_core.cpp.

typedef std::vector<uint32_t> U32;

// The ICU functions below need these (false: the improved modes that use them cannot run)
static bool py_props_ok() {
    Icu* I = icu_api();
    return I && I->props;
}

enum { UCAT_LU = 1, UCAT_LL = 2, UCAT_LT = 3, UCAT_LM = 4, UCAT_LO = 5, UCAT_MN = 6 };
enum { UPROP_LOWERCASE = 22, UPROP_UPPERCASE = 30, UPROP_NUMERIC_TYPE = 0x1009 };
enum { UNT_DECIMAL = 1, UNT_DIGIT = 2, UNT_NUMERIC = 3 };
#ifdef ONEOCR_ICU_STATIC
static_assert(UPROP_LOWERCASE == UCHAR_LOWERCASE && UPROP_UPPERCASE == UCHAR_UPPERCASE &&
                  UPROP_NUMERIC_TYPE == UCHAR_NUMERIC_TYPE && UCAT_MN == U_NON_SPACING_MARK &&
                  UCAT_LT == U_TITLECASE_LETTER && UNT_DIGIT == U_NT_DIGIT && UNT_NUMERIC == U_NT_NUMERIC,
              "ICU constants");
#endif

static int py_cat(uint32_t c) { return g_icu.u_charType((int32_t)c); }
static bool py_isalpha_c(uint32_t c) {
    int k = py_cat(c);
    return k >= UCAT_LU && k <= UCAT_LO;
}
static bool py_is_mn(uint32_t c) { return py_cat(c) == UCAT_MN; }
static bool py_isupper_c(uint32_t c) { return g_icu.u_hasBinaryProperty((int32_t)c, UPROP_UPPERCASE) != 0; }
static bool py_islower_c(uint32_t c) { return g_icu.u_hasBinaryProperty((int32_t)c, UPROP_LOWERCASE) != 0; }
static bool py_istitle_c(uint32_t c) { return py_cat(c) == UCAT_LT; }
// re [^\W\d_] (str pattern): \w is isalnum() or "_", \d is a decimal digit
static bool py_docword_c(uint32_t c) {
    if (py_isalpha_c(c)) return true;
    int nt = g_icu.u_getIntPropertyValue((int32_t)c, UPROP_NUMERIC_TYPE);
    return nt == UNT_DIGIT || nt == UNT_NUMERIC;
}

static bool py_isascii(const U32& s) {
    for (uint32_t c : s)
        if (c >= 0x80) return false;
    return true;
}
static bool py_isalpha(const U32& s) {
    if (s.empty()) return false;
    for (uint32_t c : s)
        if (!py_isalpha_c(c)) return false;
    return true;
}
static bool py_isupper(const U32& s) {
    if (s.size() == 1) return py_isupper_c(s[0]);
    bool cased = false;
    for (uint32_t c : s) {
        if (py_islower_c(c) || py_istitle_c(c)) return false;
        if (!cased && py_isupper_c(c)) cased = true;
    }
    return cased;
}
static bool py_islower(const U32& s) {
    if (s.size() == 1) return py_islower_c(s[0]);
    bool cased = false;
    for (uint32_t c : s) {
        if (py_isupper_c(c) || py_istitle_c(c)) return false;
        if (!cased && py_islower_c(c)) cased = true;
    }
    return cased;
}

static std::vector<UCh> u16_of(const U32& s) {
    std::vector<UCh> o;
    for (uint32_t c : s) {
        if (c >= 0x10000) {
            c -= 0x10000;
            o.push_back((UCh)(0xD800 + (c >> 10)));
            o.push_back((UCh)(0xDC00 + (c & 0x3FF)));
        } else {
            o.push_back((UCh)c);
        }
    }
    return o;
}
static U32 u32_of(const UCh* u, size_t n) {
    U32 o;
    for (size_t i = 0; i < n; i++) {
        uint32_t c = u[i];
        if (c >= 0xD800 && c < 0xDC00 && i + 1 < n && u[i + 1] >= 0xDC00 && u[i + 1] < 0xE000)
            c = 0x10000 + ((c - 0xD800) << 10) + (u[++i] - 0xDC00);
        o.push_back(c);
    }
    return o;
}

// str.lower() / str.upper(): ICU's root-locale full case mapping (SpecialCasing, final sigma), as Python's
static U32 py_case(const U32& s, bool upper) {
    if (s.empty()) return s;
    std::vector<UCh> src = u16_of(s), dst(src.size() * 3 + 8);
    int err = 0;
    auto f = upper ? g_icu.u_strToUpper : g_icu.u_strToLower;
    int32_t m = f(dst.data(), (int32_t)dst.size(), src.data(), (int32_t)src.size(), "", &err);
    if (err == 15) {
        dst.assign((size_t)m + 1, 0);
        err = 0;
        m = f(dst.data(), (int32_t)dst.size(), src.data(), (int32_t)src.size(), "", &err);
    }
    if (err > 0) throw std::runtime_error("ICU case mapping failed");
    return u32_of(dst.data(), (size_t)m);
}
static U32 py_lower(const U32& s) { return py_case(s, false); }
static U32 py_upper(const U32& s) { return py_case(s, true); }

static U32 py_norm(const U32& s, bool nfd) {
    bool ascii = py_isascii(s);
    if (ascii) return s;
    int err = 0;
    const void* n2 = nfd ? g_icu.unorm2_getNFDInstance(&err) : g_icu.unorm2_getNFCInstance(&err);
    if (err > 0 || !n2) throw std::runtime_error("ICU normalizer unavailable");
    std::vector<UCh> src = u16_of(s), dst(src.size() * 4 + 16);
    err = 0;
    int32_t m = g_icu.unorm2_normalize(n2, src.data(), (int32_t)src.size(), dst.data(), (int32_t)dst.size(), &err);
    if (err == 15) {
        dst.assign((size_t)m + 1, 0);
        err = 0;
        m = g_icu.unorm2_normalize(n2, src.data(), (int32_t)src.size(), dst.data(), (int32_t)dst.size(), &err);
    }
    if (err > 0) throw std::runtime_error("ICU normalization failed");
    return u32_of(dst.data(), (size_t)m);
}
static U32 py_nfd(const U32& s) { return py_norm(s, true); }
static U32 py_nfc(const U32& s) { return py_norm(s, false); }

static int n_marks(const U32& s) {
    int n = 0;
    for (uint32_t c : py_nfd(s)) n += py_is_mn(c);
    return n;
}
static bool has_marks(const U32& s) { return n_marks(s) > 0; }
static bool has_marks_c(uint32_t c) { return has_marks(U32{c}); }
static U32 strip_marks(const U32& s) {
    U32 o;
    for (uint32_t c : py_nfd(s))
        if (!py_is_mn(c)) o.push_back(c);
    return py_nfc(o);
}
// the word is ASCII or has no marks ("not w.isascii() and has_marks(w)" negated)
static bool marked_word(const U32& w) { return !py_isascii(w) && has_marks(w); }

// s.split() (any run of Python whitespace separates; no empty pieces)
static std::vector<U32> py_split_ws(const U32& s) {
    std::vector<U32> out;
    U32 cur;
    for (uint32_t c : s) {
        if (py_isspace(c)) {
            if (!cur.empty()) out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}
// s.split(" ")
static std::vector<U32> py_split_sp(const U32& s) {
    std::vector<U32> out(1);
    for (uint32_t c : s) {
        if (c == ' ')
            out.emplace_back();
        else
            out.back().push_back(c);
    }
    return out;
}
static U32 py_join_sp(const std::vector<U32>& w) {
    U32 o;
    for (size_t k = 0; k < w.size(); k++) {
        if (k) o.push_back(' ');
        o.insert(o.end(), w[k].begin(), w[k].end());
    }
    return o;
}
