import torch

ckpt_path = r"d:\repos\ncps\examples\log\lightning_logs\version_5\checkpoints\epoch=399-step=400.ckpt"
ckpt = torch.load(ckpt_path, map_location="cpu")

print(ckpt.keys())

for k in ckpt["state_dict"].keys():
    print(k)