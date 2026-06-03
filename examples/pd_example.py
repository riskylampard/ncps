"""使用 legacy `kerasncp` API 的 PaddlePaddle 序列学习示例。"""

import paddle
import numpy as np
import paddle.nn as nn
import kerasncp as kncp
from paddle.optimizer import Adam
from kerasncp.paddle import LTCCell
from paddle.io import DataLoader, TensorDataset


class RNNSequence(nn.Layer):
    """把 LTC cell 在完整序列上手动展开。"""

    def __init__(self, rnn_cell):
        super(RNNSequence, self).__init__()
        self.rnn_cell = rnn_cell

    def forward(self, x):
        batch_size, seq_len = x.shape[:2]

        # 每条序列都从全零隐藏状态开始。
        hidden_state = paddle.zeros((batch_size, self.rnn_cell.state_size))
        outputs = []

        for t in range(seq_len):
            # 逐时间步处理输入，并把隐藏状态向前传递。
            inputs = x[:, t]
            new_output, hidden_state = self.rnn_cell.forward(inputs, hidden_state)
            outputs.append(new_output)

        # 将每个时间步的输出重新堆叠成完整序列张量。
        outputs = paddle.stack(outputs, axis=1)
        return outputs


class SequenceLearner(paddle.Model):
    """为这个 LTC 示例定制 Paddle 的高层训练钩子。"""

    def train_batch(self, inputs, labels=None, update=True):
        x, y = inputs[0], labels[0]
        y_hat = self.network.forward(x)
        y_hat = y_hat.reshape(y.shape)
        loss = self._loss(y_hat, y)
        loss.backward()

        if update:
            self._optimizer.step()
            self._optimizer.clear_grad()

            # LTC cell 可能带有权重约束，因此每次优化后都要重新施加。
            self.network.rnn_cell.apply_weight_constraints()

        return [loss.numpy()]

    def eval_batch(self, inputs, labels=None):
        x, y = inputs[0], labels[0]
        y_hat = self.network.forward(x)
        y_hat = y_hat.reshape(y.shape)
        loss = self._loss(y_hat, y)
        return [loss.numpy()]

    def predict_batch(self, inputs):
        x = inputs[0]
        y_hat = self.network.forward(x)
        return [x.numpy(), y_hat.numpy()]


if __name__ == "__main__":
    in_features = 2
    out_features = 1
    N = 48

    # 构造和其他示例相同的玩具序列任务：
    # 输入是正弦/余弦对，目标是更高频率的正弦波。
    data_x = np.stack(
        [np.sin(np.linspace(0, 3 * np.pi, N)), np.cos(np.linspace(0, 3 * np.pi, N))],
        axis=1,
    )
    data_x = np.expand_dims(data_x, axis=0).astype(np.float32)
    data_y = np.sin(np.linspace(0, 6 * np.pi, N)).reshape([1, N, 1]).astype(np.float32)
    data_x = paddle.to_tensor(data_x)
    data_y = paddle.to_tensor(data_y)
    print("data_y.shape: ", str(data_y.shape))

    # 创建一个带稠密 wiring 的 LTC cell，并用上面的手动展开模块进行封装。
    wiring = kncp.wirings.FullyConnected(8, out_features)
    ltc_cell = LTCCell(wiring, in_features)
    dataloader = DataLoader(
        TensorDataset([data_x, data_y]), batch_size=1, shuffle=True, num_workers=4
    )

    ltc_sequence = RNNSequence(ltc_cell)
    learn = SequenceLearner(ltc_sequence)
    opt = Adam(learning_rate=0.01, parameters=ltc_sequence.parameters())
    loss = nn.MSELoss()
    learn.prepare(opt, loss)

    # 先训练，再在同一份小数据集上评估，仅用于演示流程。
    learn.fit(dataloader, epochs=400, verbose=1)
    results = learn.evaluate(dataloader)
