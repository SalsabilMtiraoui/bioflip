"""Same fixed workload on any GPU: DINOv3 ViT-S/16 embeddings + attack steps (fp32, like the notebook).
Writes gpu_benchmark_<gpu name>.json in the current folder."""
import json
import os
import time

import torch
from torch import nn
from transformers import AutoModel

dev = "cuda"
model = AutoModel.from_pretrained("facebook/dinov3-vits16-pretrain-lvd1689m",
                                  token=os.environ.get("HF_TOKEN")).to(dev).eval().requires_grad_(False)
head = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 1081)).to(dev)   # same size as the real classifier


def classify(x):
    return head(model(pixel_values=x).last_hidden_state[:, 0])


def timed(fn, repeats):
    fn()                                   # warm-up
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / repeats


torch.cuda.reset_peak_memory_stats()
x64 = torch.rand(64, 3, 256, 256, device=dev)
with torch.no_grad():
    embed_s = timed(lambda: model(pixel_values=x64), 10)

x16 = torch.rand(16, 3, 256, 256, device=dev)
noise = torch.zeros_like(x16, requires_grad=True)
opt = torch.optim.Adam([noise], lr=0.01)


def attack_step():
    loss = classify((x16 + noise).clamp(0, 1)).sum()
    opt.zero_grad()
    loss.backward()
    opt.step()


step_s = timed(attack_step, 20)
name = torch.cuda.get_device_name(0)
res = {
    "gpu": name,
    "embedding (images/s)": round(64 / embed_s, 1),
    "full Pl@ntNet embedding, 275k images (min)": round(275_034 / (64 / embed_s) / 60, 1),
    "attack: ms per Adam step per image": round(step_s / 16 * 1000, 2),
    "steps experiment, 389 images x 750 steps (min)": round(step_s / 16 * 389 * 750 / 60, 1),
    "peak GPU memory (GB)": round(torch.cuda.max_memory_allocated() / 2**30, 2),
}
print(json.dumps(res, indent=2))
json.dump(res, open(f"gpu_benchmark_{name.replace(' ', '_')}.json", "w"), indent=2)