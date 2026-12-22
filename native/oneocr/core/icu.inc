// oneocr_core: the ICU C API, loaded at run time (as oneocr_onnx._icu does): Windows 10 1903+ icu.dll (unversioned
// names), Linux libicuuc (names carry a _NN suffix), macOS libicucore (unversioned, in the dyld shared cache).
// Used for NFC (the Python engine's unicodedata.normalize("NFC")), right-to-left reordering (dll_bidi) and Thai
// word breaks (dll_thai_breaks). Part of oneocr_core.cpp.

typedef uint16_t UCh;

#ifdef ONEOCR_ICU_STATIC  // linked with ICU (WebAssembly: ICU 72.1, as Windows' icu.dll, built by build_wasm.py)
#include <unicode/ubidi.h>
#include <unicode/ubrk.h>
#include <unicode/uchar.h>
#include <unicode/udata.h>
#include <unicode/unorm2.h>
#include <unicode/ustring.h>
#elif defined(_WIN32)
#ifdef ONEOCR_ORT_STATIC  // (oneocr_native.cpp declares the loader calls only when it loads ONNX Runtime itself)
extern "C" __declspec(dllimport) void* __stdcall LoadLibraryW(const wchar_t* name);
extern "C" __declspec(dllimport) void* __stdcall GetProcAddress(void* module, const char* name);
#endif
#else
#include <dlfcn.h>
#endif

struct Icu {
    bool ok = false;
    void* (*ubidi_open)();
    void (*ubidi_close)(void*);
    void (*ubidi_setReorderingMode)(void*, int);
    void (*ubidi_setReorderingOptions)(void*, uint32_t);
    void (*ubidi_setPara)(void*, const UCh*, int32_t, uint8_t, uint8_t*, int*);
    int32_t (*ubidi_getResultLength)(void*);  // (one argument: ICU's ubidi_getResultLength(const UBiDi*))
    int32_t (*ubidi_writeReordered)(void*, UCh*, int32_t, uint16_t, int*);
    void (*ubidi_getVisualMap)(void*, int32_t*, int*);
    int (*ublock_getCode)(int32_t);
    void* (*ubrk_open)(int, const char*, const UCh*, int32_t, int*);
    void (*ubrk_close)(void*);
    int32_t (*ubrk_first)(void*);
    int32_t (*ubrk_next)(void*);
    const void* (*unorm2_getNFCInstance)(int*);
    int32_t (*unorm2_normalize)(const void*, const UCh*, int32_t, UCh*, int32_t, int*);
    // improved modes only (accent passes, core/pystr.inc); `props` false when one is missing
    bool props = false;
    const void* (*unorm2_getNFDInstance)(int*);
    int8_t (*u_charType)(int32_t);
    int32_t (*u_getIntPropertyValue)(int32_t, int);
    int8_t (*u_hasBinaryProperty)(int32_t, int);
    int32_t (*u_strToLower)(UCh*, int32_t, const UCh*, int32_t, const char*, int*);
    int32_t (*u_strToUpper)(UCh*, int32_t, const UCh*, int32_t, const char*, int*);
};

static Icu g_icu;
static std::once_flag g_icu_once;

#ifdef ONEOCR_ICU_STATIC
// The ICU data the linked library reads (break iterator rules + the Thai dictionary; NFC, bidi and blocks are built
// into the code). Set by oc_icu_data before the first OCR; without it Thai word breaks fail (as without ICU).
static const void* g_icu_data = nullptr;

static void icu_load() {
    if (g_icu_data) {
        UErrorCode e = U_ZERO_ERROR;
        udata_setCommonData(g_icu_data, &e);
    }
    Icu I;
    // (function pointer casts: the same signatures at the machine / wasm level, i32 pointers and enums)
    I.ubidi_open = (void* (*)())ubidi_open;
    I.ubidi_close = (void (*)(void*))ubidi_close;
    I.ubidi_setReorderingMode = (void (*)(void*, int))ubidi_setReorderingMode;
    I.ubidi_setReorderingOptions = (void (*)(void*, uint32_t))ubidi_setReorderingOptions;
    I.ubidi_setPara = (void (*)(void*, const UCh*, int32_t, uint8_t, uint8_t*, int*))ubidi_setPara;
    I.ubidi_getResultLength = (int32_t (*)(void*))ubidi_getResultLength;
    I.ubidi_writeReordered = (int32_t (*)(void*, UCh*, int32_t, uint16_t, int*))ubidi_writeReordered;
    I.ubidi_getVisualMap = (void (*)(void*, int32_t*, int*))ubidi_getVisualMap;
    I.ublock_getCode = (int (*)(int32_t))ublock_getCode;
    I.ubrk_open = (void* (*)(int, const char*, const UCh*, int32_t, int*))ubrk_open;
    I.ubrk_close = (void (*)(void*))ubrk_close;
    I.ubrk_first = (int32_t (*)(void*))ubrk_first;
    I.ubrk_next = (int32_t (*)(void*))ubrk_next;
    I.unorm2_getNFCInstance = (const void* (*)(int*))unorm2_getNFCInstance;
    I.unorm2_normalize = (int32_t (*)(const void*, const UCh*, int32_t, UCh*, int32_t, int*))unorm2_normalize;
    I.unorm2_getNFDInstance = (const void* (*)(int*))unorm2_getNFDInstance;
    I.u_charType = (int8_t (*)(int32_t))u_charType;
    I.u_getIntPropertyValue = (int32_t (*)(int32_t, int))u_getIntPropertyValue;
    I.u_hasBinaryProperty = (int8_t (*)(int32_t, int))u_hasBinaryProperty;
    I.u_strToLower = (int32_t (*)(UCh*, int32_t, const UCh*, int32_t, const char*, int*))u_strToLower;
    I.u_strToUpper = (int32_t (*)(UCh*, int32_t, const UCh*, int32_t, const char*, int*))u_strToUpper;
    I.props = true;
    I.ok = true;
    g_icu = I;
}
#else
static void* icu_sym(void* lib, const char* name, const std::string& sfx) {
    std::string n = std::string(name) + sfx;
#ifdef _WIN32
    return GetProcAddress(lib, n.c_str());
#else
    return dlsym(lib, n.c_str());
#endif
}

static void* icu_open(const char* name) {
#ifdef _WIN32
    std::wstring w;
    for (const char* p = name; *p; p++) w += (wchar_t)*p;
    return (void*)LoadLibraryW(w.c_str());
#else
    return dlopen(name, RTLD_NOW | RTLD_LOCAL);
#endif
}

static void icu_load() {
    std::vector<std::string> names;
#if defined(_WIN32)
    names = {"icu.dll", "icuuc.dll"};
#elif defined(__APPLE__)
    names = {"/usr/lib/libicucore.dylib", "libicucore.dylib", "libicuuc.dylib"};
#else
    names = {"libicuuc.so"};
    for (int v = 90; v >= 50; v--) names.push_back("libicuuc.so." + std::to_string(v));
#endif
    if (const char* e = std::getenv("ONEOCR_ICU_LIB")) names.insert(names.begin(), e);
    for (const std::string& nm : names) {
        void* lib = icu_open(nm.c_str());
        if (!lib) continue;
        std::string sfx;
        bool found = icu_sym(lib, "ubidi_open", "") != nullptr;
        for (int v = 90; !found && v >= 40; v--) {
            sfx = "_" + std::to_string(v);
            found = icu_sym(lib, "ubidi_open", sfx) != nullptr;
        }
        if (!found) continue;
        Icu I;
        bool all = true;
#define ICU_FN(f)                                                  \
    do {                                                           \
        void* p = icu_sym(lib, #f, sfx);                           \
        if (!p) all = false;                                       \
        std::memcpy((void*)&I.f, &p, sizeof p);                    \
    } while (0)
        ICU_FN(ubidi_open);
        ICU_FN(ubidi_close);
        ICU_FN(ubidi_setReorderingMode);
        ICU_FN(ubidi_setReorderingOptions);
        ICU_FN(ubidi_setPara);
        ICU_FN(ubidi_getResultLength);
        ICU_FN(ubidi_writeReordered);
        ICU_FN(ubidi_getVisualMap);
        ICU_FN(ublock_getCode);
        ICU_FN(ubrk_open);
        ICU_FN(ubrk_close);
        ICU_FN(ubrk_first);
        ICU_FN(ubrk_next);
        ICU_FN(unorm2_getNFCInstance);
        ICU_FN(unorm2_normalize);
        if (!all) continue;
        ICU_FN(unorm2_getNFDInstance);
        ICU_FN(u_charType);
        ICU_FN(u_getIntPropertyValue);
        ICU_FN(u_hasBinaryProperty);
        ICU_FN(u_strToLower);
        ICU_FN(u_strToUpper);
#undef ICU_FN
        I.props = all;
        all = true;
        I.ok = true;
        g_icu = I;
        return;
    }
}

#endif  // ONEOCR_ICU_STATIC

static Icu* icu_api() {
    std::call_once(g_icu_once, icu_load);
    return g_icu.ok ? &g_icu : nullptr;
}

// unicodedata.normalize("NFC", s); false without ICU or on an ICU error
static bool nfc(const std::string& s, std::string& out) {
    bool ascii = true;
    for (unsigned char c : s)
        if (c >= 0x80) {
            ascii = false;
            break;
        }
    if (ascii) {  // ASCII is always NFC
        out = s;
        return true;
    }
    Icu* I = icu_api();
    if (!I) return false;
    int err = 0;
    const void* n2 = I->unorm2_getNFCInstance(&err);
    if (err > 0 || !n2) return false;
    std::vector<UCh> src = utf16_of(s);
    std::vector<UCh> dst(src.size() * 3 + 16);
    err = 0;
    int32_t m = I->unorm2_normalize(n2, src.data(), (int32_t)src.size(), dst.data(), (int32_t)dst.size(), &err);
    if (err == 15) {  // U_BUFFER_OVERFLOW_ERROR
        dst.assign((size_t)m + 1, 0);
        err = 0;
        m = I->unorm2_normalize(n2, src.data(), (int32_t)src.size(), dst.data(), (int32_t)dst.size(), &err);
    }
    if (err > 0) return false;
    out = utf8_of16(dst.data(), (size_t)m);
    return true;
}

// 0x63fab0: UBlockCode values that start a paragraph right-to-left by default (Hebrew, Arabic and its supplements /
// presentation forms); U+20AA too
static bool rtl_block(int b) { return b == 11 || b == 12 || b == 81 || b == 85 || b == 128 || b == 192 || b == 210 || b == 211; }

struct BidiWord {
    std::string text;
    int owner, off, cnt;  // visual word index, first UTF-16 offset in that visual word, UTF-16 count
};

// dll_bidi: (logical text, words); false without ICU, for an empty text or on an ICU error
static bool dll_bidi(const std::string& text, std::string& logical, std::vector<BidiWord>& words) {
    Icu* I = icu_api();
    if (!I || text.empty()) return false;
    std::vector<UCh> src = utf16_of(text);
    int n = (int)src.size();
    uint8_t level = 0xFE;
    for (UCh ch : src)
        if (ch == 0x20AA || rtl_block(I->ublock_getCode(ch))) {
            level = 0xFF;
            break;
        }
    int err = 0;
    void* p = I->ubidi_open();
    if (!p) return false;
    I->ubidi_setReorderingMode(p, 5);
    I->ubidi_setReorderingOptions(p, 0);
    I->ubidi_setPara(p, src.data(), n, level, nullptr, &err);
    int32_t m = I->ubidi_getResultLength(p);
    if (err > 0 || m <= 0) {
        I->ubidi_close(p);
        return false;
    }
    std::vector<UCh> out((size_t)m);
    std::vector<int32_t> vmap((size_t)m);
    I->ubidi_writeReordered(p, out.data(), m, 2, &err);
    I->ubidi_getVisualMap(p, vmap.data(), &err);
    I->ubidi_close(p);
    if (err > 0) return false;
    std::vector<int> A(n), B(n);
    int wi = 0, ws = 0;
    for (int i = 0; i < n; i++) {
        if (src[i] == 0x20) {
            wi++, ws = i + 1;
            A[i] = B[i] = -1;
        } else {
            A[i] = wi, B[i] = i - ws;
        }
    }
    words.clear();
    std::vector<UCh> cur;
    std::vector<int> offs;
    int owner = -1;
    auto flush = [&]() {
        int mn = 0;
        if (!offs.empty()) mn = *std::min_element(offs.begin(), offs.end());
        words.push_back({utf8_of16(cur.data(), cur.size()), owner, mn, (int)offs.size()});
    };
    for (int k = 0; k < m; k++) {
        if (out[k] == 0x20) {
            flush();
            cur.clear(), offs.clear(), owner = -1;
            continue;
        }
        int j = vmap[k];
        if (j < 0 || j >= n) return false;  // (ICU never maps outside the source here)
        if (owner == -1) {
            owner = A[j];
        } else if (owner != A[j]) {
            flush();
            cur.clear(), offs.clear(), owner = A[j];
        }
        offs.push_back(B[j]);
        cur.push_back(out[k]);
    }
    flush();
    logical = utf8_of16(out.data(), out.size());
    return true;
}

// dll_thai_breaks: UTF-16 offsets; false without ICU, for an empty text or on an ICU error
static bool dll_thai_breaks(const std::string& text, std::vector<i64>& out) {
    Icu* I = icu_api();
    if (!I || text.empty()) return false;
    std::vector<UCh> buf = utf16_of(text);
    int n = (int)buf.size();
    int err = 0;
    void* it = I->ubrk_open(1, "th", buf.data(), n, &err);
    if (err > 0 || !it) return false;
    out.clear();
    int32_t pos = I->ubrk_first(it);
    while (pos != -1) {
        if (0 < pos && !(pos < n && buf[pos] == 0x20) && buf[pos - 1] != 0x20 &&
            (pos == n || I->ublock_getCode(buf[pos]) == 25 || I->ublock_getCode(buf[pos - 1]) == 25))
            out.push_back(pos);
        pos = I->ubrk_next(it);
    }
    I->ubrk_close(it);
    return true;
}
