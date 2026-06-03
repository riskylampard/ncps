# Copyright 2021 Mathias Lechner
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""保存并恢复 legacy `kerasncp` LTC 序列模型。"""

import numpy as np
import tensorflow as tf
import kerasncp as kncp
from kerasncp.tf import LTCCell


# 构造一个随机的玩具序列回归数据集。
data_x = np.random.default_rng().normal(size=(100, 16, 10))
data_y = np.random.default_rng().normal(size=(100, 16, 1))
print("data_y.shape: ", str(data_y.shape))

# 使用一套稀疏随机 wiring，其中包含 32 个神经元和 1 个 motor neuron。
arch = kncp.wirings.Random(32, 1, sparsity_level=0.5)
rnn_cell = LTCCell(arch)

# 这个序列模型只是把 LTC cell 包进标准 Keras RNN 层里。
model = tf.keras.models.Sequential(
    [
        tf.keras.Input((None, 10)),
        tf.keras.layers.RNN(rnn_cell, return_sequences=True),
    ]
)
model.compile(
    optimizer=tf.keras.optimizers.Adam(0.01),
    loss=tf.keras.losses.MeanSquaredError(),
)

# 先训练一次模型，保证序列化时保存的是有意义的参数。
model.fit(x=data_x, y=data_y, batch_size=25, epochs=20)
model.evaluate(x=data_x, y=data_y)

# 保存到磁盘后重新加载，并验证模型仍然可以正常运行。
model.save("test.h5")
restored_model = tf.keras.models.load_model("test.h5")
restored_model.evaluate(x=data_x, y=data_y)
