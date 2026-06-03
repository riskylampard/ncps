"""在 LTC 策略前堆叠 CNN 层的 legacy `kerasncp` 示例。

该脚本使用 LIDAR 碰撞规避数据集，演示如何将 `TimeDistributed`
特征提取器与 NCP/LTC 控制头组合起来。
"""

import numpy as np
from tensorflow import keras
import tensorflow as tf
import kerasncp as kncp
from kerasncp.tf import LTCCell
import matplotlib.pyplot as plt
import seaborn as sns


# 下载 legacy 包中自带的序列数据集。
(
    (x_train, y_train),
    (x_valid, y_valid),
) = kncp.datasets.icra2020_lidar_collision_avoidance.load_data()
print("x_train", str(x_train.shape))
print("y_train", str(y_train.shape))


def plot_lidar(lidar, ax):
    """把一帧极坐标 LIDAR 扫描画成笛卡尔坐标图。"""

    angles = np.linspace(-2.35, 2.35, len(lidar))
    x = lidar * np.cos(angles)
    y = lidar * np.sin(angles)
    ax.plot(y, x)
    ax.scatter([0], [0], marker="^", color="black")
    ax.set_xlim((-6, 6))
    ax.set_ylim((-2, 6))


# 可视化几条训练样本，便于理解序列数据结构。
sns.set()
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4))
plot_lidar(x_train[0, 0, :, 0], ax1)
plot_lidar(x_train[0, 12, :, 0], ax2)
plot_lidar(x_train[9, 0, :, 0], ax3)
ax1.set_title("Label: {:0.2f}".format(y_train[0, 0, 0]))
ax2.set_title("Label: {:0.2f}".format(y_train[0, 12, 0]))
ax3.set_title("Label: {:0.2f}".format(y_train[9, 0, 0]))
fig.suptitle("LIDAR collision avoidance training examples")
fig.savefig("lidar_examples.png")


# 从数据集中推导每个时间步的传感器张量形状。
N = x_train.shape[2]
channels = x_train.shape[3]

# 为控制头手动构造一套 NCP wiring。
wiring = kncp.wirings.NCP(
    inter_neurons=12,
    command_neurons=8,
    motor_neurons=1,
    sensory_fanout=4,
    inter_fanout=4,
    recurrent_command_synapses=4,
    motor_fanin=6,
)
rnn_cell = LTCCell(wiring)

# 在每个时间步独立应用 1D 卷积，再把提取出来的特征送入 LTC 控制器。
model = keras.models.Sequential(
    [
        keras.layers.InputLayer(input_shape=(None, N, channels)),
        keras.layers.TimeDistributed(
            keras.layers.Conv1D(18, 5, strides=3, activation="relu")
        ),
        keras.layers.TimeDistributed(
            keras.layers.Conv1D(20, 5, strides=2, activation="relu")
        ),
        keras.layers.TimeDistributed(keras.layers.MaxPool1D()),
        keras.layers.TimeDistributed(keras.layers.Conv1D(22, 5, activation="relu")),
        keras.layers.TimeDistributed(keras.layers.MaxPool1D()),
        keras.layers.TimeDistributed(keras.layers.Conv1D(24, 5, activation="relu")),
        keras.layers.TimeDistributed(keras.layers.Flatten()),
        keras.layers.TimeDistributed(keras.layers.Dense(32, activation="relu")),
        keras.layers.RNN(rnn_cell, return_sequences=True),
    ]
)
model.compile(
    optimizer=keras.optimizers.Adam(0.01),
    loss="mean_squared_error",
)

model.summary(line_length=100)

# 单独把线路拓扑可视化出来，与时序模型主体分开查看。
sns.set_style("white")
plt.figure(figsize=(12, 12))
legend_handles = rnn_cell.draw_graph(
    layout="spiral", neuron_colors={"command": "tab:cyan"}
)
plt.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(1, 1))
sns.despine(left=True, bottom=True)
plt.tight_layout()
plt.savefig("architecture.png")

# 训练前后都做一次评估，展示拟合带来的效果提升。
print("Validation set MSE before training")
model.evaluate(x_valid, y_valid)

model.fit(
    x=x_train,
    y=y_train,
    batch_size=32,
    epochs=20,
    validation_data=(x_valid, y_valid),
)

print("Validation set MSE after training")
model.evaluate(x_valid, y_valid)
