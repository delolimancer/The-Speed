// oneocr_cli: the C++ engine (oneocr_core) as a command, no Python. One binary with the core inside; needs the ONNX
// Runtime shared library (--ort, ONEOCR_ORT_LIB, else onnxruntime.dll / libonnxruntime.so / .dylib on the search
// path) and the system ICU.
//
//   oneocr_cli [--ort LIB] [--threads N] [--text] [MODE ...] MODEL_DIR IMAGE [IMAGE ...]   (or MODEL_DIR --list FILE)
//   MODE (improved modes, off by default, not the DLL's behaviour; research/port/M2B_MODES.md): --accents,
//   --sizefix [asis|scaleN|padN] (alone: scale50), --crop, --crop-fallback CONF (EXPERIMENTAL), or --mode NAME=VALUE
//   (oc_set_mode). They override the ONEOCR_ACCENTS / ONEOCR_SIZEFIX / ONEOCR_CROP / ONEOCR_CROP_FALLBACK variables.
//   oneocr_cli --decode DIR IMAGE [IMAGE ...]    (check of the decoder: DIR/<k>.rgb raw pixels, no OCR)
//
// Prints one JSON object per image and line: {"image": path, "result": {angle, lines}} (OneOCR.run's result) or
// {"image": path, "error": message}; --text prints the lines' text instead. Images: PNG, JPEG, BMP, GIF, TGA, PNM,
// PSD, decoded as OpenCV's IMREAD_COLOR does (cv2.imdecode, the Python engine's decoder): JPEG by libjpeg-turbo 3.1.2
// (third_party/libjpeg-turbo, OpenCV 5.1's version and settings: islow IDCT, fancy upsampling, CMYK converted with
// OpenCV's formula), the others by stb_image (third_party/stb_image.h; PNG: alpha dropped, 16-bit samples cut to
// their high byte, grey replicated, as libpng in OpenCV); EXIF orientation applied (JPEG APP1, PNG eXIf). Same
// pixels as cv2 on research/port/cli_check.py's sample.
#include "../oneocr_core.cpp"

#include "image.inc"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

static bool load_image(const std::string& path, std::vector<u8>& rgb, int& W, int& H, std::string& err) {
    std::string f;
    if (!read_file(path, f)) return err = "cannot read file", false;
    return decode_image(f, rgb, W, H, err);
}

static int usage() {
    std::fprintf(stderr, "usage: oneocr_cli [--ort LIB] [--threads N] [--text] [MODE ...] MODEL_DIR IMAGE [IMAGE ...]\n"
                         "       oneocr_cli [--ort LIB] [--threads N] [--text] [MODE ...] MODEL_DIR --list FILE\n"
                         "MODE: --accents | --sizefix [asis|scaleN|padN] | --crop | --crop-fallback CONF |"
                         " --mode NAME=VALUE\n");
    return 2;
}

// --decode: raw RGB of every image as DIR/<k>.rgb, a JSON line {"image", "w", "h"} or {"image", "error"} each
static int decode_only(const std::string& dir, const std::vector<std::string>& imgs) {
    int bad = 0;
    for (size_t k = 0; k < imgs.size(); k++) {
        std::vector<u8> rgb;
        int W = 0, H = 0;
        std::string err;
        JW w;
        w.raw("{"), w.key("image"), w.str(imgs[k]), w.raw(",");
        if (load_image(imgs[k], rgb, W, H, err)) {
            std::string p = path_join(dir, std::to_string(k) + ".rgb");
#ifdef _WIN32
            FILE* f = _wfopen(wide_of(p).c_str(), L"wb");
#else
            FILE* f = std::fopen(p.c_str(), "wb");
#endif
            if (f) std::fwrite(rgb.data(), 1, rgb.size(), f), std::fclose(f);
            w.key("w"), w.inum(W), w.raw(","), w.key("h"), w.inum(H);
        } else {
            w.key("error"), w.str(err);
            bad++;
        }
        w.raw("}");
        std::printf("%s\n", w.s.c_str());
    }
    return bad ? 1 : 0;
}

static int cli_main(std::vector<std::string> a) {
    if (a.size() >= 3 && a[1] == "--decode") return decode_only(a[2], std::vector<std::string>(a.begin() + 3, a.end()));
    std::string ort;
    int threads = 0;
    bool text = false;
    std::vector<std::string> pos;
    std::vector<std::pair<std::string, std::string>> modes;
    auto mode_value = [&](size_t i) {  // --sizefix's optional value
        return i + 1 < a.size() && (a[i + 1] == "asis" || a[i + 1].compare(0, 5, "scale") == 0 ||
                                    a[i + 1].compare(0, 3, "pad") == 0 || a[i + 1] == "0" || a[i + 1] == "1");
    };
    for (size_t i = 1; i < a.size(); i++) {
        if (a[i] == "--accents")
            modes.push_back({"accents", "1"});
        else if (a[i] == "--crop")
            modes.push_back({"crop", "1"});
        else if (a[i] == "--crop-fallback" && i + 1 < a.size())
            modes.push_back({"crop_fallback", a[++i]});
        else if (a[i] == "--sizefix")
            modes.push_back({"sizefix", mode_value(i) ? a[++i] : std::string("1")});
        else if (a[i] == "--mode" && i + 1 < a.size()) {
            size_t e = a[++i].find('=');
            if (e == std::string::npos) return usage();
            modes.push_back({a[i].substr(0, e), a[i].substr(e + 1)});
        }
        else if (a[i] == "--ort" && i + 1 < a.size())
            ort = a[++i];
        else if (a[i] == "--threads" && i + 1 < a.size())
            threads = std::atoi(a[++i].c_str());
        else if (a[i] == "--text")
            text = true;
        else if (a[i] == "--list" && i + 1 < a.size()) {  // image paths, one per line (UTF-8)
            std::string s;
            if (!read_file(a[++i], s)) {
                std::fprintf(stderr, "oneocr_cli: cannot read %s\n", a[i].c_str());
                return 2;
            }
            if (pos.empty()) {
                std::fprintf(stderr, "oneocr_cli: MODEL_DIR goes before --list\n");
                return 2;
            }
            size_t b = 0;
            while (b < s.size()) {
                size_t e = s.find('\n', b);
                if (e == std::string::npos) e = s.size();
                std::string l = s.substr(b, e - b);
                while (!l.empty() && (l.back() == '\r' || l.back() == ' ')) l.pop_back();
                if (!l.empty()) pos.push_back(l);
                b = e + 1;
            }
        }
        else if (a[i].size() > 1 && a[i][0] == '-')
            return usage();
        else
            pos.push_back(a[i]);
    }
    if (pos.size() < 2) return usage();
    void* h = oc_create(pos[0].c_str(), ort.empty() ? nullptr : ort.c_str(), threads);
    if (!h) {
        std::fprintf(stderr, "oneocr_cli: %s\n", oc_last_error());
        return 1;
    }
    for (auto& m : modes)
        if (oc_set_mode(h, m.first.c_str(), m.second.c_str()) != 0) {
            std::fprintf(stderr, "oneocr_cli: %s\n", oc_error(h));
            oc_destroy(h);
            return 2;
        }
    int bad = 0;
    for (size_t k = 1; k < pos.size(); k++) {
        std::vector<u8> rgb;
        int W = 0, H = 0;
        std::string err;
        char* js = nullptr;
        if (load_image(pos[k], rgb, W, H, err)) {
            js = oc_run(h, rgb.data(), W, H, W * 3);
            if (!js) err = oc_error(h);
        }
        if (text) {
            if (!js) {
                std::fprintf(stderr, "%s: %s\n", pos[k].c_str(), err.c_str());
            } else {
                JV v;
                const JV* lines = json_parse(js, v) ? v.get("lines") : nullptr;
                if (lines)
                    for (const JV& l : lines->a)
                        if (const JV* s = l.get("text")) std::printf("%s\n", s->s.c_str());
            }
        } else {
            JW w;
            w.raw("{"), w.key("image"), w.str(pos[k]), w.raw(",");
            if (js)
                w.key("result"), w.raw(js);
            else
                w.key("error"), w.str(err);
            w.raw("}");
            std::printf("%s\n", w.s.c_str());
        }
        bad += !js;
        oc_free(js);
        std::fflush(stdout);
    }
    oc_destroy(h);
    return bad ? 1 : 0;
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
    _setmode(_fileno(stdout), _O_BINARY);  // UTF-8 bytes as they are
    std::vector<std::string> a;
    for (int i = 0; i < argc; i++) {
        a.push_back(utf8_of16((const uint16_t*)argv[i], std::wcslen(argv[i])));
    }
    return cli_main(a);
}
#else
int main(int argc, char** argv) { return cli_main(std::vector<std::string>(argv, argv + argc)); }
#endif
