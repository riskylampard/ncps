import torch

ckpt_path = "log/lightning_logs/version_6/checkpoints/epoch=399-step=400.ckpt"
# CPU 加载（适配你的 Mac 环境）
checkpoint = torch.load(ckpt_path, map_location="cpu")

# 1. 打印基础训练信息
print("=" * 50)
print(f"训练 Epoch: {checkpoint['epoch']}")
print(f"全局 Step: {checkpoint['global_step']}")
print("=" * 50)

# 2. 提取核心权重字典
state_dict = checkpoint["state_dict"]

# 3. 遍历所有网络参数：参数名 + 张量形状
print("【全部网络参数列表（名称 | shape）】")
for name, param in state_dict.items():
    print(f"{name:<60} | shape: {param.shape}")

# 快照转列表，解决迭代报错
all_items = list(state_dict.items())

# 存储每层信息
layer0_neuron = None
layer0_in = None
layer1_neuron = None
layer1_in = None
layer2_neuron = None
layer2_in = None

# 遍历统计每层神经元数 & 层内输入维度
for name, param in all_items:
    if "layer_0.ff1.weight" in name:
        layer0_neuron, layer0_in = param.shape
    elif "layer_1.ff1.weight" in name:
        layer1_neuron, layer1_in = param.shape
    elif "layer_2.ff1.weight" in name:
        layer2_neuron, layer2_in = param.shape

# 打印维度验算（对应你外部 2 维输入）
print("===== 层级 & 维度拼接核验（外部输入=2维） =====")
print(f"Layer0 感觉层: 神经元={layer0_neuron}, 层内总输入={layer0_in}")
print(f"计算公式: 外部输入(2) + 本层历史状态({layer0_neuron}) = {2 + layer0_neuron}")
print("-" * 40)

print(f"Layer1 中间层: 神经元={layer1_neuron}, 层内总输入={layer1_in}")
print(f"计算公式: 上层输出({layer0_neuron}) + 本层历史状态({layer1_neuron}) = {layer0_neuron + layer1_neuron}")
print("-" * 40)

print(f"Layer2 输出层: 神经元={layer2_neuron}, 层内总输入={layer2_in}")
print(f"计算公式: 上层输出({layer1_neuron}) + 本层历史状态({layer2_neuron}) = {layer1_neuron + layer2_neuron}")
print("-" * 40)

print(f"总神经元数量: {layer0_neuron} + {layer1_neuron} + {layer2_neuron} = {layer0_neuron+layer1_neuron+layer2_neuron}")

for name, mask in all_items:
    if "sparsity_mask" in name:
        print(f"\n{name} | shape: {mask.shape}")
        # 转为numpy查看掩码（0=断开连接，1=导通连接）
        mask_np = mask.detach().cpu().numpy()
        print("掩码矩阵:\n", mask_np)