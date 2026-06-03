"""自定义 RNN Cell 的最小 Keras 序列化示例。

这个文件并不是直接演示 `ncps` 模型，而是用来说明 Keras 如何序列化
用户自定义的 `AbstractRNNCell`。最后的 `load_model` 调用被有意保留，
因为原始脚本记录了一个曾用于调试的失败场景。
"""

import numpy as np
import tensorflow as tf


# 构造一个很小的随机序列到序列回归任务。
data_x = np.random.default_rng().normal(size=(100, 16, 10))
data_y = np.random.default_rng().normal(size=(100, 16, 1))


@tf.keras.utils.register_keras_serializable(package="Custom")
class CustomLayer(tf.keras.layers.AbstractRNNCell):
    """一个玩具循环单元，仅用于演示保存和加载行为。"""

    def __init__(self, units, outputs, **kwargs):
        self.units = units
        self.outputs = outputs
        super(CustomLayer, self).__init__(**kwargs)

    @property
    def state_size(self):
        return self.units

    def build(self, input_shape):
        # ``w`` 负责把输入映射到隐藏状态，``r`` 是循环状态转移矩阵，
        # ``o`` 用来把隐藏状态投影到输出空间。
        self.w = self.add_weight("w", shape=(input_shape[-1], self.units))
        self.o = self.add_weight("o", shape=(self.units, self.outputs))
        self.r = self.add_weight("r", shape=(self.units, self.units))
        self.built = True

    def call(self, inputs, states):
        next_hidden = tf.nn.tanh(
            tf.matmul(inputs, self.w) + tf.matmul(states[0], self.r)
        )
        output = tf.matmul(next_hidden, self.o)
        return output, [next_hidden]

    def get_config(self):
        return {"units": self.units, "outputs": self.outputs}


# 构造一个序列模型，通过 ``tf.keras.layers.RNN`` 暴露这个自定义 cell。
model = tf.keras.models.Sequential(
    [
        tf.keras.Input((16, 10)),
        tf.keras.layers.RNN(CustomLayer(10, 1), return_sequences=True),
    ]
)
model.compile(optimizer="adam", loss="mean_squared_error")

model.summary()

# 先训练并评估一次，保证保存下来的模型已经带有初始化完成的权重。
model.fit(x=data_x, y=data_y, batch_size=25, epochs=1)
model.evaluate(x=data_x, y=data_y)

# 这里保存成旧版 HDF5 格式，因为原始复现场景就是围绕这个格式产生的。
model.save("test_2.h5")

# 原始脚本特意强调了这一步在当时环境下会崩溃，因此保留这行以便继续复现。
model = tf.keras.models.load_model("test_2.h5")
model.evaluate(x=data_x, y=data_y)
