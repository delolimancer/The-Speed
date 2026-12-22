"""Builds native/engine/: thespeed_engine.exe (MSVC) and its folder (ONNX Runtime, CUDA libraries, models).

    python build.py            compile only
    python build.py --setup    also fill the folder with hard links to files already on this machine (no downloads)

--setup needs these, each with a default:
    --gpu-python EXE   a Python that has onnxruntime-gpu 1.19.2 and torch 2.6 for CUDA 12.4   [this Python]
    --ocr-python EXE   a Python that has onnxruntime 1.27, which reads the text               [this Python]
    --oneocr DIR       the extracted OneOCR model                                             [public/oneocr/model]
The two versions of ONNX Runtime do not fit into one Python, so at least one of the first two has to be given.
This Python needs onnx and numpy.
"""
import argparse, glob, os, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "engine")
ROOT = os.path.dirname(HERE)
args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
args.add_argument("--setup", action="store_true")
args.add_argument("--gpu-python", default=sys.executable)
args.add_argument("--ocr-python", default=sys.executable)
args.add_argument("--oneocr", default=os.path.join(ROOT, "public", "oneocr", "model"))
args = args.parse_args()


def package(python, name, version):
    """The folder of a package in another Python, without importing it."""
    code = f"import importlib.util as u, importlib.metadata as m; print(u.find_spec({name[0]!r}).submodule_search_locations[0]); print(m.version({name[1]!r}))"
    r = subprocess.run([python, "-c", code], capture_output=True, text=True)
    if r.returncode or not r.stdout.splitlines()[1].startswith(version):
        sys.exit(f"{python} has no {name[1]} {version}: {(r.stderr or r.stdout).strip().splitlines()[-1]}")
    return r.stdout.splitlines()[0]


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def setup():
    if not os.path.exists(os.path.join(args.oneocr, "manifest.json")):
        sys.exit(f"no OneOCR model in {args.oneocr} (see README)")
    gpu = package(args.gpu_python, ("onnxruntime", "onnxruntime-gpu"), "1.19.")
    ocr = package(args.ocr_python, ("onnxruntime", "onnxruntime"), "1.27.")
    tl = os.path.join(package(args.gpu_python, ("torch", "torch"), "2.6."), "lib")
    for n in ("onnxruntime.dll", "onnxruntime_providers_shared.dll", "onnxruntime_providers_cuda.dll"):
        link(os.path.join(gpu, "capi", n), os.path.join(OUT, n))
    link(os.path.join(ocr, "capi", "onnxruntime.dll"), os.path.join(OUT, "onnxruntime_ocr.dll"))
    for n in ["cublas64_12", "cublasLt64_12", "cudart64_12", "cufft64_11"] + [os.path.splitext(os.path.basename(p))[0] for p in glob.glob(tl + r"\cudnn*.dll")]:
        link(os.path.join(tl, n + ".dll"), os.path.join(OUT, n + ".dll"))
    for d, _, fs in os.walk(args.oneocr):
        for f in fs:
            p = os.path.join(d, f)
            link(p, os.path.join(OUT, "models", "ocr", os.path.relpath(p, args.oneocr)))
    for n in ("layout-yolo26s", "aot-inpainting-fp16", "aot-inpainting", "lama-manga"):
        src = os.path.join(ROOT, "public", "koharu", n + ".onnx")
        if not os.path.exists(src):
            sys.exit(f"no {src}: run \"node scripts/setup.mjs\" first")
        link(src, os.path.join(OUT, "models", n + ".onnx"))
    # the parts of the OneOCR model that run on the card
    tools, det = os.path.join(HERE, "tools"), os.path.join(OUT, "models", "ocr_detector_gpu.onnx")
    if os.path.exists(det):
        os.remove(det)
    subprocess.run([sys.executable, os.path.join(tools, "detector_gpu.py"), glob.glob(os.path.join(args.oneocr, "resources", "000_*.onnx"))[0], det], check=True)
    subprocess.run([sys.executable, os.path.join(tools, "make_line_models.py")], check=True)


def build():
    vs = subprocess.run([r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe", "-latest", "-products", "*", "-requires",
                         "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"], capture_output=True, text=True).stdout.strip()
    vc = os.path.join(vs, r"VC\Auxiliary\Build\vcvars64.bat")
    jp = os.path.join(HERE, "third_party", "libjpeg-turbo")
    obj = os.path.join(HERE, "obj")
    os.makedirs(obj, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    inc = f'/I"{jp}\\config" /I"{jp}\\src"'
    lib = os.path.join(obj, "jpeg.lib")
    if not os.path.exists(lib):
        src = " ".join(f'"{os.path.join(jp, s)}"' for s in open(os.path.join(jp, "sources.txt")).read().split())
        jo = os.path.join(obj, "jpeg")
        os.makedirs(jo, exist_ok=True)
        r = subprocess.run(f'call "{vc}" >nul 2>&1 && cl /nologo /O2 /MD /MP /c {inc} {src} /Fo:"{jo}\\\\" >nul && lib /nologo /out:"{lib}" "{jo}\\*.obj"', shell=True, cwd=obj)
        if r.returncode:
            sys.exit("libjpeg-turbo: build failed")
    # /fp:precise as the OneOCR build: its results must not change
    r = subprocess.run(f'call "{vc}" >nul 2>&1 && rc /nologo /fo "{obj}\\engine.res" "{HERE}\\src\\engine.rc" && cl /nologo /O2 /fp:precise /EHsc /std:c++17 /utf-8 /MD {inc} "{HERE}\\src\\engine.cpp" "{lib}" "{obj}\\engine.res" '
                       f'/Fo:"{obj}\\engine.obj" /Fe:"{OUT}\\thespeed_engine.exe" /Zi /Fd:"{obj}\\engine.pdb" /link /NOLOGO /DEBUG /OPT:REF /MAP:"{obj}\\engine.map" /PDB:"{obj}\\thespeed_engine.pdb"', shell=True, cwd=obj)
    if r.returncode:
        sys.exit("build failed")
    print("built", os.path.join(OUT, "thespeed_engine.exe"))


if args.setup:
    setup()
build()
