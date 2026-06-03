# Copyright (2017-2021)
# The Wormnet project
# Mathias Lechner (mlechner@ist.ac.at)
"""带隐式 LTC 参数约束的 PyTorch Lightning 示例。

这是一个 legacy `kerasncp` 示例，用来演示如何手动展开 `LTCCell`，
并在训练时启用 `implicit_param_constraints=True`。
"""

import numpy as np
import torch.nn as nn
import kerasncp as kncp
from kerasncp.torch import LTCCell
import pytorch_lightning as pl
import torch
import torch.utils.data as data


class RNNSequence(nn.Module):
    """将一个循环单元在完整序列张量上手动展开。"""

    def __init__(self, rnn_cell):
        super(RNNSequence, self).__init__()
        self.rnn_cell = rnn_cell

    def forward(self, x):
        device = x.device
        batch_size = x.size(0)
        seq_len = x.size(1)

        # 在和输入相同的设备上初始化隐藏状态。
        hidden_state = torch.zeros((batch_size, self.rnn_cell.state_size), device=device)
        outputs = []

        for t in range(seq_len):
            inputs = x[:, t]
            new_output, hidden_state = self.rnn_cell.forward(inputs, hidden_state)
            outputs.append(new_output)

        # 将逐时间步的输出重新拼回标准的 (batch, time, features) 张量。
        outputs = torch.stack(outputs, dim=1)
        return outputs


class SequenceLearner(pl.LightningModule):
    """用于优化手动展开模型的最小 Lightning 封装。"""

    def __init__(self, model, lr=0.005):
        super().__init__()
        self.model = model
        self.lr = lr

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.model.forward(x)
        y_hat = y_hat.view_as(y)
        loss = nn.MSELoss()(y_hat, y)
        self.log("train_loss", loss, prog_bar=True)
        return {"loss": loss}

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.model.forward(x)
        y_hat = y_hat.view_as(y)
        loss = nn.MSELoss()(y_hat, y)
        self.log("val_loss", loss, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        # 测试阶段直接复用验证逻辑，因为指标一致。
        return self.validation_step(batch, batch_idx)

    def configure_optimizers(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.lr)


in_features = 2
out_features = 1
N = 48

# 构造示例集中常用的玩具序列任务。
data_x = np.stack(
    [np.sin(np.linspace(0, 3 * np.pi, N)), np.cos(np.linspace(0, 3 * np.pi, N))],
    axis=1,
)
data_x = np.expand_dims(data_x, axis=0).astype(np.float32)
data_y = np.sin(np.linspace(0, 6 * np.pi, N)).reshape([1, N, 1]).astype(np.float32)
data_x = torch.Tensor(data_x)
data_y = torch.Tensor(data_y)
print("data_y.shape: ", str(data_y.shape))

# ``implicit_param_constraints=True`` 表示把参数约束逻辑交给 cell 内部处理，
# 而不是在外部手动强制施加。
wiring = kncp.wirings.FullyConnected(8, out_features)
ltc_cell = LTCCell(wiring, in_features, implicit_param_constraints=True)
dataloader = data.DataLoader(
    data.TensorDataset(data_x, data_y),
    batch_size=1,
    shuffle=True,
    num_workers=4,
)

ltc_sequence = RNNSequence(ltc_cell)
learn = SequenceLearner(ltc_sequence, lr=0.01)
trainer = pl.Trainer(
    logger=pl.loggers.CSVLogger("log"),
    max_epochs=400,
    progress_bar_refresh_rate=1,
    gradient_clip_val=1,
    gpus=1,
)
trainer.fit(learn, dataloader)
results = trainer.test(learn, dataloader)
