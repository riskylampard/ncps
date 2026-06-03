# Copyright (2017-2020)
# The Wormnet project
# Mathias Lechner (mlechner@ist.ac.at)
"""逐步推断 legacy `kerasncp` LTC 模型的隐藏状态。

这个示例会先训练一个序列到序列模型，再把学到的状态转移过程重建成单步模型，
从而显式还原每个时间步的隐藏状态轨迹。
"""

import numpy as np
import tensorflow as tf
import kerasncp as kncp
from kerasncp.tf import LTCCell


# 构造一个合成数据集：100 条序列，每条序列有 16 个时间步、每步 10 个特征。
data_x = np.random.default_rng().normal(size=(100, 16, 10))
data_y = np.random.default_rng().normal(size=(100, 16, 1))
print("data_y.shape: ", str(data_y.shape))

# 构造一个稠密 LTC wiring，包含 16 个神经元，其中 8 个是 motor neuron。
wiring = kncp.wirings.FullyConnected(16, 8)
rnn_cell = LTCCell(wiring)

# 这两个 Dense 层会同时复用于可训练序列模型和单步状态推断模型，
# 这样两边就能共享权重。
dense1 = tf.keras.layers.Dense(16, activation="tanh")
dense2 = tf.keras.layers.Dense(1)

# 先训练一个普通的序列模型。
inputs = tf.keras.Input(shape=(None, 10))
x = dense1(inputs)
x = tf.keras.layers.RNN(rnn_cell, return_sequences=True)(x)
x = dense2(x)
trainable_model = tf.keras.Model(inputs, x)
trainable_model.compile(
    optimizer=tf.keras.optimizers.Adam(0.01),
    loss=tf.keras.losses.MeanSquaredError(),
)
trainable_model.fit(x=data_x, y=data_y, batch_size=25, epochs=10)
trainable_model.evaluate(x=data_x, y=data_y)

# 把循环状态转移过程重建成单步模型。
# 这个模型接收“当前一步输入 + 上一步隐藏状态”，输出下一步隐藏状态。
inputs_single = tf.keras.Input(shape=(10,))
inputs_state = tf.keras.Input(shape=(rnn_cell.state_size,))
x = dense1(inputs_single)
_, output_states = rnn_cell(x, inputs_state)
single_step_model = tf.keras.Model([inputs_single, inputs_state], output_states)


def infer_hidden_states(single_step_model, state_size, data_x):
    """前向展开单步 RNN 模型，并收集全部隐藏状态。"""

    batch_size = data_x.shape[0]
    seq_len = data_x.shape[1]

    # 每条序列都从全零隐藏状态开始，这和常见 RNN 初始化方式一致。
    hidden = tf.zeros((batch_size, state_size))
    hidden_states = [hidden]

    for t in range(seq_len):
        # 将当前观测和上一步隐藏状态一起送入单步状态转移模型。
        hidden = single_step_model([data_x[:, t], hidden])
        hidden_states.append(hidden)

    # 输出长度是 seq_len + 1，因为把初始状态也一并保存了。
    return tf.stack(hidden_states, axis=1)


# 对整个数据集做隐藏状态推断，并查看第一个样本的结果。
states = infer_hidden_states(single_step_model, rnn_cell.state_size, data_x)
print("Hidden states of first example ", states[0])

# wiring 对象知道每个神经元的语义类型，把它打印出来后更容易理解隐藏状态各维度含义。
for i in range(wiring.units):
    print("Neuron {:0d} is a {:} neuron".format(i, wiring.get_type_of_neuron(i)))
