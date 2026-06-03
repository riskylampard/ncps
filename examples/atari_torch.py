# Copyright 2022 Mathias Lechner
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
"""使用卷积 CfC 策略进行 Atari 行为克隆的 PyTorch 示例。

该脚本会在离线 Breakout 模仿学习数据集上训练模型，并定期在闭环 Atari
环境中评估学到的策略。
"""

import gym
import ale_py  # noqa: F401  # 为 Atari 环境注册提供导入副作用。
import torch
from ray.rllib.env.wrappers.atari_wrappers import wrap_deepmind
import torch.optim as optim

import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from ncps.torch import CfC
from ncps.datasets.torch import AtariCloningDataset


class ConvBlock(nn.Module):
    def __init__(self):
        super().__init__()
        # 这里的卷积堆叠与文档中的结构一致：
        # 多层带步长卷积，最后接全局平均池化。
        self.conv1 = nn.Conv2d(4, 64, 5, padding=2, stride=2)
        self.conv2 = nn.Conv2d(64, 128, 5, padding=2, stride=2)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 128, 5, padding=2, stride=2)
        self.conv4 = nn.Conv2d(128, 256, 5, padding=2, stride=2)
        self.bn4 = nn.BatchNorm2d(256)

    def forward(self, x):
        # ``x`` 是一批按通道优先格式组织的 Atari 帧堆叠。
        x = F.relu(self.conv1(x))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.conv3(x))
        x = F.relu(self.bn4(self.conv4(x)))
        x = x.mean((-1, -2))  # Global average pooling
        return x


class ConvCfC(nn.Module):
    def __init__(self, n_actions):
        super().__init__()
        self.conv_block = ConvBlock()
        # ``proj_size`` 让 CfC 直接输出动作 logits。
        self.rnn = CfC(256, 64, batch_first=True, proj_size=n_actions)

    def forward(self, x, hx=None):
        batch_size = x.size(0)
        seq_len = x.size(1)
        # 合并时间维和 batch 维，让 CNN 像处理普通图像 batch 一样工作。
        x = x.view(batch_size * seq_len, *x.shape[2:])
        x = self.conv_block(x)
        # 在进入 CfC 前，再恢复成原始的 (batch, time, features) 布局。
        x = x.view(batch_size, seq_len, *x.shape[1:])
        # ``hx`` 用来在不同序列片段之间传递循环状态。
        x, hx = self.rnn(x, hx)
        return x, hx


def eval(model, valloader):
    """在离线验证集上评估损失和准确率。"""

    losses, accs = [], []
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        for inputs, labels in valloader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs, _ = model(inputs)
            # 展平时间维，让交叉熵看到的是标准分类 batch。
            outputs = outputs.reshape(-1, *outputs.shape[2:])
            labels = labels.view(-1, *labels.shape[2:])
            loss = criterion(outputs, labels)
            acc = (outputs.argmax(-1) == labels).float().mean()
            losses.append(loss.item())
            accs.append(acc.item())
    return np.mean(losses), np.mean(accs)


def train_one_epoch(model, criterion, optimizer, trainloader):
    """执行一轮监督式行为克隆训练。"""

    running_loss = 0.0
    pbar = tqdm(total=len(trainloader))
    model.train()
    device = next(model.parameters()).device
    for i, (inputs, labels) in enumerate(trainloader):
        inputs = inputs.to(device)
        labels = labels.to(device)

        # 在下一次优化前清空梯度。
        optimizer.zero_grad()
        # 前向通过 ConvCfC 策略网络，并优化模仿学习损失。
        outputs, hx = model(inputs)
        labels = labels.view(-1, *labels.shape[2:])
        outputs = outputs.reshape(-1, *outputs.shape[2:])
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        # 用当前平均损失更新进度条显示。
        running_loss += loss.item()
        pbar.set_description(f"loss={running_loss / (i + 1):0.4g}")
        pbar.update(1)
    pbar.close()


def run_closed_loop(model, env, num_episodes=None):
    """将训练好的策略直接放入环境中闭环运行。"""

    obs = env.reset()
    device = next(model.parameters()).device
    # 在同一回合内跨环境步持续保留循环状态。
    hx = None
    returns = []
    total_reward = 0
    with torch.no_grad():
        while True:
            # PyTorch 卷积要求输入是通道优先格式。
            obs = np.transpose(obs, [2, 0, 1]).astype(np.float32)
            # 在当前配置下，环境返回的观测已经做过归一化。
            # obs = np.transpose(obs, [2, 0, 1]).astype(np.float32) / 255.0
            # 因为模型处理的是序列，所以需要补上 batch 维和时间维。
            obs = torch.from_numpy(obs).unsqueeze(0).unsqueeze(0).to(device)
            pred, hx = model(obs, hx)
            # 去掉补出来的维度，再选取概率最大的动作。
            action = pred.squeeze(0).squeeze(0).argmax().item()
            obs, r, done, _ = env.step(action)
            total_reward += r
            if done:
                obs = env.reset()
                # 新回合开始时要重置隐藏状态。
                hx = None
                returns.append(total_reward)
                total_reward = 0
                if num_episodes is not None:
                    # 达到指定评估回合数后就停止。
                    num_episodes = num_episodes - 1
                    if num_episodes == 0:
                        return returns


if __name__ == "__main__":
    env = gym.make("ALE/Breakout-v5")
    # 使用 DeepMind/RLlib 示例里常见的 Atari 预处理包装。
    env = wrap_deepmind(env)

    # 载入预先收集好的专家轨迹，用于离线模仿学习。
    train_ds = AtariCloningDataset("breakout", split="train")
    val_ds = AtariCloningDataset("breakout", split="val")
    trainloader = torch.utils.data.DataLoader(
        train_ds, batch_size=32, num_workers=4, shuffle=True
    )
    valloader = torch.utils.data.DataLoader(val_ds, batch_size=32, num_workers=4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConvCfC(n_actions=env.action_space.n).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)

    # 在离线监督训练和环境回放评估之间交替进行。
    for epoch in range(50):
        train_one_epoch(model, criterion, optimizer, trainloader)

        # 在留出的验证集上评估。
        val_loss, val_acc = eval(model, valloader)
        print(f"Epoch {epoch+1}, val_loss={val_loss:0.4g}, val_acc={100*val_acc:0.2f}%")

        # 检查克隆得到的策略是否已经能在游戏里合理行动。
        returns = run_closed_loop(model, env, num_episodes=10)
        print(f"Mean return {np.mean(returns)} (n={len(returns)})")

    # 训练结束后，持续渲染实时闭环回放。
    env = gym.make("ALE/Breakout-v5", render_mode="human")
    env = wrap_deepmind(env)
    run_closed_loop(model, env)
