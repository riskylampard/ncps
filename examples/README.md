# 示例说明

这个目录包含 `ncps` 的可运行示例脚本，以及一些仍有参考价值的旧版
`kerasncp` 兼容示例。

## 如何阅读这个目录

- 如果你刚接触本项目，建议先从仍在维护的 `ncps` 示例开始。
- 如果你需要查看旧 API 用法、序列化问题复现或尚未迁移的实验性写法，再参考 legacy 示例。
- 不少脚本会把图片、日志或模型检查点直接写到当前工作目录，因此建议在 `examples/` 目录下或仓库根目录执行。

## 仍在维护的 `ncps` 示例

| 文件 | 框架 | 用途 |
| --- | --- | --- |
| `pt_example.py` | PyTorch | 使用 Lightning 在玩具正弦序列任务上拟合 LTC |
| `atari_torch.py` | PyTorch | 用 Atari 行为克隆训练卷积 CfC 策略 |
| `atari_tf.py` | TensorFlow | Atari 行为克隆示例的 TensorFlow 版本 |
| `atari_ppo.py` | TensorFlow + RLlib | 在 Atari 环境上用 PPO 训练带 CfC 的循环策略 |

## Legacy / 实验性示例

这些脚本仍然保留了一些有价值的思路，但依赖较旧的 `kerasncp` 包或实验性 API。
更适合作为参考材料，而不是当前主线用法。

| 文件 | 状态 | 说明 |
| --- | --- | --- |
| `bidirectional.py` | Legacy | 最小化的双向 LTC 示例 |
| `infer_states.py` | Legacy | 从单步 LTC 模型重建隐藏状态轨迹 |
| `save_model.py` | Legacy | 保存并重新加载 LTC Keras 模型 |
| `keras_save.py` | Legacy/调试 | 复现自定义 RNN Cell 的序列化问题 |
| `stacking_ncp.py` | Legacy | 在 LTC 控制头前堆叠 CNN 特征提取层 |
| `pt_implicit.py` | Legacy | 演示带隐式参数约束的 `LTCCell` 训练 |
| `pd_example.py` | Legacy | PaddlePaddle 序列学习示例 |
| `torch_cfc_sinusoidal.py` | Experimental | 比较多种实验性 CfC 变体 |

## 推荐阅读顺序

1. `pt_example.py`
2. `docs/quickstart.rst`
3. `docs/examples/torch_first_steps.rst`
4. `docs/examples/tf_first_steps.rst`
5. `atari_torch.py` 或 `atari_tf.py`
6. `atari_ppo.py`

## 备注

- Atari 相关脚本需要额外安装 `gym`、`ale-py`、`ray[rllib]` 等环境依赖。
- 一些 legacy 脚本依赖 `kerasncp`，它和主 README 中介绍的当前 `ncps` 包并不是同一套 API。
- 部分脚本有意保留了历史行为，即使代码风格不是当前最新推荐写法，也仍然适合作为回归排查或迁移参考。
