import numpy as np
import torch.nn as nn
from ncps.wirings import AutoNCP
from ncps.torch import CfC
import pytorch_lightning as pl
import torch
import torch.utils.data as data

import matplotlib.pyplot as plt
import seaborn as sns

N = 48
out_features = 1
in_features = 2

CKPT_PATH = "log/lightning_logs/version_6/checkpoints/epoch=399-step=400.ckpt"
SAVE_JIT_PATH = "model_jit.pt"

def main():
    # 使用 AutoNCP：自动构造一个稀疏的、有生物启发的分层神经线路连接结构（模仿秀丽隐杆线虫 C.elegans 的神经元连接模式）
    # AutoNCP 内部会将总数自动分配为三类神经元：
    #  - 感觉层 → 中间神经元（inter） → 命令神经元（command） → 运动神经元（motor，即输出层）
    # 第一个参数 16：隐藏层的神经元总数（包括中间和命令神经元，控制模型容量）
    # - 为什么是 16？这是对简单正弦拟合任务的合理经验值，
    # - 太小（如 8）可能欠拟合，太大（如 64）可能过拟合，
    # - 推荐范围：简单任务 16-32，复杂任务可尝试 64-256 并结合验证调优
    # 第二个参数 out_features：输出层神经元数（这里是 1，对应单变量正弦输出）
    wiring = AutoNCP(16, out_features)
    # 使用 CfC 替代 LTC：CfC 是 LTC 的闭式近似版本，无需 ODE 求解器，训练和推理更快。
    cfc_model = CfC(in_features, wiring, batch_first=True)

    # 加载ckpt权重
    checkpoint = torch.load(CKPT_PATH, map_location="cpu")
    raw_state_dict = checkpoint["state_dict"]
    
    # ========== 核心修复：批量移除 model. 前缀 ==========
    new_state_dict = {}
    prefix = "model."
    for key, value in raw_state_dict.items():
        if key.startswith(prefix):
            # 去掉开头的 model.
            new_key = key[len(prefix):]
            new_state_dict[new_key] = value
        else:
            new_state_dict[key] = value

    cfc_model.load_state_dict(new_state_dict, strict=True)
    cfc_model.eval()  # 推理模式（必须！影响稀疏掩码/BN等） 
    
    # ===================== 2. 导出 TorchScript（时序模型用 trace） =====================
    # 构造模拟输入：shape [batch, seq_len, feature]  PyTorch 标准时序格式
    batch = 1
    seq_len = 10  # 任意时序长度，推理时可动态修改
    dummy_input = torch.randn(batch, seq_len, in_features)

    # 追踪导出（循环/LTC 推荐用 trace，script 对部分自定义循环支持差）
    traced_model = torch.jit.trace(cfc_model, dummy_input)  

    # 保存模型（C++ 加载这个文件，而非原ckpt）
    traced_model.save(SAVE_JIT_PATH)
    print(f"TorchScript 模型已导出至: {SAVE_JIT_PATH}")

    # ===================== 核心修复：拆分返回的元组 =====================
    with torch.no_grad():
        # 返回格式: (output_tensor, final_hidden_state)
        out_tuple = traced_model(dummy_input)
        pred_out = out_tuple[0]       # 真正的模型输出（时序结果）
        final_hidden = out_tuple[1]  # 最后一步隐状态（流式推理会用到）

    # 打印维度（现在 pred_out 是 Tensor，可以正常调用 .shape）
    print(f"输入 shape: {dummy_input.shape}")
    print(f"模型输出 shape: {pred_out.shape}")
    print(f"最终隐状态 shape: {final_hidden.shape}")


if __name__ == "__main__":
    main()
