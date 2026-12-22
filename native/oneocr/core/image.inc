// oneocr_core: image decoding as the Python engine's cv2.imdecode(IMREAD_COLOR) + BGR2RGB, for oneocr_cli and the
// WebAssembly build: JPEG by libjpeg-turbo 3.1.2 (third_party/libjpeg-turbo, OpenCV 5.1's version and settings),
// the other formats (PNG, BMP, GIF, TGA, PNM, PSD) by stb_image (third_party/stb_image.h); EXIF orientation
// applied. Same pixels as cv2 on research/port/cli_check.py's sample (1055/1055). Needs the libjpeg-turbo C sources
// linked in (build_native.py --cli, build_wasm.py).

#define STBI_NO_HDR
#define STBI_NO_LINEAR
#define STBI_FAILURE_USERMSG
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "../third_party/stb_image.h"

#include <csetjmp>
extern "C" {
#include "jpeglib.h"
}

// JPEG through libjpeg-turbo as OpenCV's JpegDecoder::readData with IMREAD_COLOR: 3 components or fewer -> RGB from
// the library's own colour conversion (OpenCV asks JCS_EXT_BGR, the same samples), 4 -> JCS_CMYK and OpenCV's
// icvCvt_CMYK2RGB_8u_C4C3R. No C++ object lives across setjmp / longjmp here.
struct JErr {
    jpeg_error_mgr pub;
    jmp_buf jb;
    char msg[JMSG_LENGTH_MAX];
};

static void jerr_exit(j_common_ptr c) {
    JErr* e = (JErr*)c->err;
    (*c->err->format_message)(c, e->msg);
    longjmp(e->jb, 1);
}

static void jerr_quiet(j_common_ptr) {}

static u8* jpeg_decode_rgb(const u8* data, size_t n, int* W, int* H, char* err) {
    jpeg_decompress_struct ci;
    JErr je;
    u8* volatile out = nullptr;
    u8* volatile row = nullptr;
    ci.err = jpeg_std_error(&je.pub);
    je.pub.error_exit = jerr_exit;
    je.pub.output_message = jerr_quiet;
    je.msg[0] = 0;
    if (setjmp(je.jb)) {
        jpeg_destroy_decompress(&ci);
        std::free(out);
        std::free(row);
        std::snprintf(err, JMSG_LENGTH_MAX, "%s", je.msg);
        return nullptr;
    }
    jpeg_create_decompress(&ci);
    jpeg_mem_src(&ci, data, (unsigned long)n);
    jpeg_read_header(&ci, TRUE);
    bool cmyk = ci.num_components == 4;
    ci.out_color_space = cmyk ? JCS_CMYK : JCS_EXT_RGB;
    jpeg_start_decompress(&ci);
    int w = (int)ci.output_width, h = (int)ci.output_height, nc = ci.output_components;
    out = (u8*)std::malloc((size_t)w * h * 3);
    row = (u8*)std::malloc((size_t)w * nc);
    if (!out || !row) {
        std::snprintf(je.msg, sizeof je.msg, "out of memory");
        longjmp(je.jb, 1);
    }
    while (ci.output_scanline < ci.output_height) {
        int y = (int)ci.output_scanline;
        JSAMPROW rp = row;
        jpeg_read_scanlines(&ci, &rp, 1);
        u8* d = out + (size_t)y * w * 3;
        if (!cmyk) {
            std::memcpy(d, row, (size_t)w * 3);
        } else {
            for (int x = 0; x < w; x++) {
                int c = row[4 * x], m = row[4 * x + 1], yy = row[4 * x + 2], k = row[4 * x + 3];
                d[3 * x] = (u8)(k - ((255 - c) * k >> 8));
                d[3 * x + 1] = (u8)(k - ((255 - m) * k >> 8));
                d[3 * x + 2] = (u8)(k - ((255 - yy) * k >> 8));
            }
        }
    }
    jpeg_finish_decompress(&ci);
    jpeg_destroy_decompress(&ci);
    std::free(row);
    *W = w, *H = h;
    return out;
}

// EXIF orientation (1..8) from TIFF data, 0 when absent
static int exif_orientation_tiff(const u8* p, size_t n) {
    if (n < 8) return 0;
    bool le = p[0] == 'I' && p[1] == 'I';
    if (!le && !(p[0] == 'M' && p[1] == 'M')) return 0;
    auto u16 = [&](size_t o) -> unsigned { return o + 2 > n ? 0 : le ? p[o] | p[o + 1] << 8 : p[o] << 8 | p[o + 1]; };
    auto u32 = [&](size_t o) -> size_t {
        if (o + 4 > n) return 0;
        return le ? (size_t)p[o] | (size_t)p[o + 1] << 8 | (size_t)p[o + 2] << 16 | (size_t)p[o + 3] << 24
                  : (size_t)p[o] << 24 | (size_t)p[o + 1] << 16 | (size_t)p[o + 2] << 8 | (size_t)p[o + 3];
    };
    if (u16(2) != 42) return 0;
    size_t ifd = u32(4);
    unsigned cnt = u16(ifd);
    for (unsigned k = 0; k < cnt; k++) {
        size_t e = ifd + 2 + 12 * (size_t)k;
        if (e + 12 > n) break;
        if (u16(e) == 0x0112 && u16(e + 2) == 3) {
            unsigned v = u16(e + 8);
            return v >= 1 && v <= 8 ? (int)v : 0;
        }
    }
    return 0;
}

static int exif_orientation(const std::string& f) {
    const u8* p = (const u8*)f.data();
    size_t n = f.size();
    if (n > 4 && p[0] == 0xFF && p[1] == 0xD8) {  // JPEG: APP1 "Exif\0\0" before the scan
        size_t o = 2;
        while (o + 4 <= n && p[o] == 0xFF) {
            u8 m = p[o + 1];
            if (m == 0xD8 || m == 0x01 || (m >= 0xD0 && m <= 0xD7)) {
                o += 2;
                continue;
            }
            if (m == 0xDA || m == 0xD9) break;
            size_t len = (size_t)p[o + 2] << 8 | p[o + 3];
            if (len < 2 || o + 2 + len > n) break;
            if (m == 0xE1 && len >= 8 && std::memcmp(p + o + 4, "Exif\0\0", 6) == 0)
                return exif_orientation_tiff(p + o + 10, len - 8);
            o += 2 + len;
        }
    } else if (n > 8 && std::memcmp(p, "\x89PNG\r\n\x1a\n", 8) == 0) {  // PNG: eXIf chunk
        size_t o = 8;
        while (o + 12 <= n) {
            size_t len = (size_t)p[o] << 24 | (size_t)p[o + 1] << 16 | (size_t)p[o + 2] << 8 | p[o + 3];
            if (o + 12 + len > n) break;
            if (std::memcmp(p + o + 4, "eXIf", 4) == 0) return exif_orientation_tiff(p + o + 8, len);
            if (std::memcmp(p + o + 4, "IDAT", 4) == 0 || std::memcmp(p + o + 4, "IEND", 4) == 0) break;
            o += 12 + len;
        }
    }
    return 0;
}

// OpenCV's ExifTransform: 2 flip x, 3 rotate 180, 4 flip y, 5 transpose, 6 rotate 90 cw, 7 transverse, 8 rotate 90 ccw
static void apply_orientation(std::vector<u8>& rgb, int& W, int& H, int o) {
    if (o < 2) return;
    bool tr = o >= 5;
    int w2 = tr ? H : W, h2 = tr ? W : H;
    std::vector<u8> out((size_t)w2 * h2 * 3);
    for (int y = 0; y < h2; y++)
        for (int x = 0; x < w2; x++) {
            int sx, sy;  // source pixel of destination (x, y)
            switch (o) {
                case 2: sx = W - 1 - x, sy = y; break;
                case 3: sx = W - 1 - x, sy = H - 1 - y; break;
                case 4: sx = x, sy = H - 1 - y; break;
                case 5: sx = y, sy = x; break;
                case 6: sx = y, sy = H - 1 - x; break;
                case 7: sx = W - 1 - y, sy = H - 1 - x; break;
                default: sx = W - 1 - y, sy = x; break;  // 8
            }
            std::memcpy(&out[((size_t)y * w2 + x) * 3], &rgb[((size_t)sy * W + sx) * 3], 3);
        }
    rgb.swap(out);
    W = w2, H = h2;
}

// Encoded image bytes -> RGB as cv2.imdecode(IMREAD_COLOR) + cvtColor(BGR2RGB)
static bool decode_image(const std::string& f, std::vector<u8>& rgb, int& W, int& H, std::string& err) {
    if (f.size() > 3 && (u8)f[0] == 0xFF && (u8)f[1] == 0xD8 && (u8)f[2] == 0xFF) {  // JPEG (cv2 goes by content too)
        char msg[JMSG_LENGTH_MAX];
        u8* px = jpeg_decode_rgb((const u8*)f.data(), f.size(), &W, &H, msg);
        if (!px) return err = std::string("cannot decode JPEG: ") + msg, false;
        rgb.assign(px, px + (size_t)W * H * 3);
        std::free(px);
    } else {
        int n = 0;
        stbi_uc* px = stbi_load_from_memory((const stbi_uc*)f.data(), (int)f.size(), &W, &H, &n, 3);
        if (!px) return err = std::string("cannot decode image: ") + stbi_failure_reason(), false;
        rgb.assign(px, px + (size_t)W * H * 3);
        stbi_image_free(px);
    }
    apply_orientation(rgb, W, H, exif_orientation(f));
    return true;
}

