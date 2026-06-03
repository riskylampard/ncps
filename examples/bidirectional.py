# Copyright (2017-2020)
# The Wormnet project
# Mathias Lechner (mlechner@ist.ac.at)
"""基于 legacy `kerasncp` API 的最小双向 LTC 示例。

这个脚本展示了如何用最小配置把 `LTCCell` 包进
`tf.keras.layers.Bidirectional`。代码特意保持精简，重点放在线路结构，
而不是数据集处理流程上。
"""

import numpy as np
import tensorflow as tf
from kerasncp import wirings
from kerasncp.tf import LTCCell


# 使用较短的合成序列，让示例可以快速运行。
N = 48

# 每个时间步提供两个输入特征：
# 1. 正弦波
# 2. 余弦波
data_x = np.stack(
    [np.sin(np.linspace(0, 3 * np.pi, N)), np.cos(np.linspace(0, 3 * np.pi, N))],
    axis=1,
)

# Keras RNN 层要求输入带 batch 维，因此这里构造一条长度为 N 的单样本序列。
data_x = np.expand_dims(data_x, axis=0).astype(np.float32)

# 目标输出是另一条序列：频率翻倍的正弦波。
data_y = np.sin(np.linspace(0, 6 * np.pi, N)).reshape([1, N, 1]).astype(np.float32)
print("data_y.shape: ", str(data_y.shape))

# 构造一套全连接 LTC wiring，包含 8 个神经元和 1 个 motor neuron。
fc_wiring = wirings.FullyConnected(8, 1)
ltc_cell = LTCCell(fc_wiring)

# 把 LTC cell 包到双向 RNN 里，让序列能同时按正向和反向处理。
# 最后再接一个 Dense 层投影到单输出。
model = tf.keras.models.Sequential(
    [
        tf.keras.layers.InputLayer(input_shape=(None, 2)),
        tf.keras.layers.Bidirectional(tf.keras.layers.RNN(ltc_cell)),
        tf.keras.layers.Dense(1),
        # 如果你想输出整段序列，而不是单个汇总向量，
        # 可以改成返回序列的 RNN 形式。
        # tf.keras.layers.RNN(ltc_cell, return_sequences=True),
    ]
)
model.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss="mean_squared_error")

# 打印模型结构，并在这个小型合成数据集上训练。
model.summary()
model.fit(x=data_x, y=data_y, batch_size=1, epochs=200)
