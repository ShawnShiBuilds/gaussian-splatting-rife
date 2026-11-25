import time
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
from practical_rife_a6i.interpolation import _compute_padding, load_rife_model, make_inference

device = torch.device('cuda')
a = np.asarray(Image.open(r'analysis_outputs/garden_orbit_interpolation/frames/frame_000.png').convert('RGB'), dtype=np.float32) / 255.0
b = np.asarray(Image.open(r'analysis_outputs/garden_orbit_interpolation/frames/frame_008.png').convert('RGB'), dtype=np.float32) / 255.0
ta = torch.from_numpy(a).permute(2,0,1).unsqueeze(0).to(device)
tb = torch.from_numpy(b).permute(2,0,1).unsqueeze(0).to(device)
pad = _compute_padding(624, 960, 2.0)
ta = F.pad(ta, pad)
tb = F.pad(tb, pad)
print('shape', tuple(ta.shape), 'pad', pad)
model, device = load_rife_model(device=device)
# warmup
with torch.inference_mode():
    for _ in range(10):
        make_inference(model, ta, tb, 1, 2.0)
torch.cuda.synchronize()
for n in [1, 3, 7]:
    with torch.inference_mode():
        t0=time.perf_counter()
        for _ in range(30):
            outputs = make_inference(model, ta, tb, n, 2.0)
        torch.cuda.synchronize()
    dt=(time.perf_counter()-t0)/30
    print(f'n={n}, frames_per_call={n}, latency_ms={dt*1000:.3f}, output_fps={n/dt:.2f}, input_pair_fps={1/dt:.2f}')
print('allocated_MB', torch.cuda.max_memory_allocated()/1024/1024)
