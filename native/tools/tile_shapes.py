"""Times the AOT fp16 graph on every tile shape the engine can use, with the engine's CUDA options (and one variant)."""
import os, random, sys, time
import numpy as np
import torch  # its lib folder holds the CUDA and cuDNN DLLs
import onnxruntime as ort
here = os.path.dirname(os.path.abspath(__file__))
model = os.path.join(here, '..', 'engine', 'models', 'aot-inpainting-fp16.onnx')
if not os.path.exists(model):
    for r, _, f in os.walk(os.path.join(here, '..', 'engine')):
        if 'aot-inpainting-fp16.onnx' in f: model = os.path.join(r, 'aot-inpainting-fp16.onnx')
base = {'cudnn_conv_algo_search': sys.argv[1] if len(sys.argv) > 1 else 'HEURISTIC', 'arena_extend_strategy': 'kSameAsRequested',
        'cudnn_conv_use_max_workspace': sys.argv[2] if len(sys.argv) > 2 else '1'}
s = ort.InferenceSession(model, providers=[('CUDAExecutionProvider', base)])
assert s.get_providers()[0].startswith('CUDA')
sizes = range(320, 769, 64)
shapes = [(h, w) for h in sizes for w in sizes]
t = {k: [] for k in shapes}
rng = np.random.default_rng(0)
feeds = {(h, w): {'image': rng.random((1, 3, h, w), np.float32), 'mask': (rng.random((1, 1, h, w)) > .9).astype(np.float32)} for h, w in shapes}
random.seed(1)
for rep in range(4):
    random.shuffle(shapes)
    for k in shapes:
        a = time.perf_counter(); s.run(None, feeds[k]); t[k].append((time.perf_counter() - a) * 1e3)
print(base)
print('h\\w   ' + ' '.join(f'{w:>9}' for w in sizes) + '   (median / max of the 3 warm runs)')
for h in sizes: print(h, ' '.join('%4.0f/%4.0f' % (np.median(t[h, w][1:]), max(t[h, w][1:])) for w in sizes))
