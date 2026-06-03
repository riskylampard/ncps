"""使用 PyTorch Lightning 在正弦序列任务上拟合 LTC 的示例。"""

import numpy as np
import torch.nn as nn
from ncps.wirings import AutoNCP
from ncps.torch import LTC
import pytorch_lightning as pl
import torch
import torch.utils.data as data

import matplotlib.pyplot as plt
import seaborn as sns


# 构造一个很小的合成序列任务。
N = 48
out_features = 1
in_features = 2

# 每个时间步都包含一个正弦值和一个余弦值。
data_x = np.stack(
    [np.sin(np.linspace(0, 3 * np.pi, N)), np.cos(np.linspace(0, 3 * np.pi, N))],
    axis=1,
)
data_x = np.expand_dims(data_x, axis=0).astype(np.float32)

# 目标输出是频率为输入两倍的正弦波。
data_y = np.sin(np.linspace(0, 6 * np.pi, N)).reshape([1, N, 1]).astype(np.float32)
print("data_x.shape: ", str(data_x.shape))
print("data_y.shape: ", str(data_y.shape))

data_x = torch.Tensor(data_x)
data_y = torch.Tensor(data_y)
dataloader = data.DataLoader(
    data.TensorDataset(data_x, data_y),
    batch_size=1,
    shuffle=True,
    num_workers=4,
)

# 先把训练数据画出来，方便直观看到任务目标。
sns.set()
plt.figure(figsize=(6, 4))
plt.plot(data_x[0, :, 0], label="Input feature 1")
plt.plot(data_x[0, :, 1], label="Input feature 2")
plt.plot(data_y[0, :, 0], label="Target output")
plt.ylim((-1, 1))
plt.title("Training data")
plt.legend(loc="upper right")
plt.savefig("pt_plot1.png")


class SequenceLearner(pl.LightningModule):
    """对 LTC 序列模型做了一层轻量级 Lightning 封装。"""

    def __init__(self, model, lr=0.005):
        super().__init__()
        self.model = model
        self.lr = lr

    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat, _ = self.model.forward(x)
        y_hat = y_hat.view_as(y)
        loss = nn.MSELoss()(y_hat, y)
        self.log("train_loss", loss, prog_bar=True)
        return {"loss": loss}

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat, _ = self.model.forward(x)
        y_hat = y_hat.view_as(y)
        loss = nn.MSELoss()(y_hat, y)
        self.log("val_loss", loss, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        # 测试阶段直接复用验证逻辑，因为指标完全一致。
        return self.validation_step(batch, batch_idx)

    def configure_optimizers(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.lr)


# ``AutoNCP`` 会自动构造一个稀疏神经线路连接结构。
wiring = AutoNCP(16, out_features)
ltc_model = LTC(in_features, wiring, batch_first=True)

# 先保存训练前的预测结果，便于和训练后对比。
sns.set()
with torch.no_grad():
    prediction = ltc_model(data_x)[0].numpy()
plt.figure(figsize=(6, 4))
plt.plot(data_y[0, :, 0], label="Target output")
plt.plot(prediction[0, :, 0], label="NCP output")
plt.ylim((-1, 1))
plt.title("Before training")
plt.legend(loc="upper right")
plt.savefig("pt_plot2.png")

learn = SequenceLearner(ltc_model, lr=0.01)
trainer = pl.Trainer(
    logger=pl.loggers.CSVLogger("log"),
    max_epochs=400,
    gradient_clip_val=1,  # 进行梯度裁剪，提升训练稳定性。
)

# 在这个玩具数据集上训练模型。
trainer.fit(learn, dataloader)

# 在同一条序列上评估训练后的模型，并保存对比图。
sns.set()
with torch.no_grad():
    prediction = ltc_model(data_x)[0].numpy()
plt.figure(figsize=(6, 4))
plt.plot(data_y[0, :, 0], label="Target output")
plt.plot(prediction[0, :, 0], label="NCP output")
plt.ylim((-1, 1))
plt.title("After training")
plt.legend(loc="upper right")
plt.savefig("pt_plot3.png")
