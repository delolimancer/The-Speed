# Third-party notices

OneOCR standalone uses the following third-party software; their licences are in `licenses/`.

| Component | Version | Licence | Where |
|---|---|---|---|
| ONNX Runtime (static, WebAssembly) | 1.27.0 | MIT (+ its ThirdPartyNotices) | oneocr.wasm |
| ICU | 72.1 | Unicode License V3 | oneocr.wasm (NFC, bidi, Thai word breaks) |
| Emscripten runtime | 4.0.23 | MIT / University of Illinois NCSA | oneocr.mjs |
| Dawn (emdawnwebgpu) | ORT 1.27 dependency | BSD-3-Clause | oneocr_gpu.* only (experimental) |
| libjpeg-turbo | 3.1.2 | IJG + BSD-3-Clause + zlib | JPEG decoder (oneocr_cli, WebAssembly) |
| stb_image | 2.34 | MIT or Public Domain | PNG / BMP / GIF / ... decoder |

`model/`: Microsoft's OneOCR models, from Windows Snipping Tool (`oneocr.onemodel`). They are Microsoft's property and are not covered by this project's MIT licence. Included for private use; do not publish them.
