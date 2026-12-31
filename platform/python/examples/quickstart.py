"""The BioCompute SDK target API, running for real.

Uses gpu:0 when a Vulkan device is present, otherwise the CPU reference
backend:  python examples/quickstart.py [--device cpu]
"""
import argparse

import biocompute as bc

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="gpu:0" if bc.is_gpu_available() else "cpu")
parser.add_argument("--steps", type=int, default=5)
args = parser.parse_args()

device = bc.device(args.device)

model = bc.nn.Sequential(
    bc.nn.Linear(640, 2560),
    bc.nn.GELU(),
    bc.nn.Linear(2560, 640)
).to(device)

optimizer = bc.optim.AdamW(
    model.parameters(),
    lr=0.001
)

x = bc.randn((128, 640), device=device)
target = bc.randn((128, 640), device=device)

for step in range(args.steps):
    optimizer.zero_grad()
    output = model(x)
    loss = bc.nn.mse_loss(output, target)
    loss.backward()
    optimizer.step()
    print(f"step {step}: loss {loss.item():.6f}")

print(f"device {device} ({device.capabilities.get('name')}), parameters {model.num_parameters():,}")
