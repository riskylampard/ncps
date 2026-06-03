# ncps Harness 文档

## 1. 文档目的

本文档用于说明 `ncps` 仓库当前的构建、测试与文档产出方式，并给出一套适合迁移到 Harness 的最小接入方案。

当前仓库中 **没有现成的 Harness 配置文件**。仓库已有自动化主要来自以下两部分：

- GitHub Actions: `.github/workflows/python-test.yml`
- Read the Docs / Sphinx: `.readthedocs.yml`、`docs/conf.py`

因此，本文档的定位是：

- 说明仓库现状
- 给出 Harness 中建议落地的 stage 和命令
- 让后续接入时尽量复用当前 CI 行为，避免引入额外偏差

## 2. 仓库概览

`ncps` 是一个 Python 机器学习库，提供 Neural Circuit Policies 相关实现，覆盖以下后端：

- `ncps.torch`
- `ncps.tf`
- `ncps.keras`
- `ncps.wirings`

仓库关键目录如下：

| 路径 | 说明 |
| --- | --- |
| `ncps/` | 主 Python 包 |
| `ncps/tests/` | 测试代码 |
| `examples/` | 示例脚本 |
| `docs/` | Sphinx 文档 |
| `.github/workflows/python-test.yml` | 当前 CI 定义 |
| `.readthedocs.yml` | 文档构建入口 |
| `setup.py` | 打包与安装元数据 |
| `requirements.txt` | 当前基础依赖 |

## 3. 当前自动化现状

### 3.1 测试与检查

当前 GitHub Actions 配置了两个 job：

1. `build_pytorch_backend`
2. `build_tensorflow_backend`

两者的共同特点如下：

- 触发条件：`push`、`pull_request`
- 都会执行 `flake8`
- 都会设置 `PYTHONPATH=.`
- 都会执行 `pytest ncps/tests/test_keras.py`

差异点如下：

| Job | 容器镜像 | 环境变量 |
| --- | --- | --- |
| `build_pytorch_backend` | `pytorch/pytorch:2.3.1-cuda11.8-cudnn8-runtime` | `KERAS_BACKEND=torch` |
| `build_tensorflow_backend` | `tensorflow/tensorflow:2.17.0` | `KERAS_BACKEND=tensorflow` |

需要注意：

- 当前 CI 并未执行 `ncps/tests/test_tf.py` 和 `ncps/tests/test_torch.py`
- 当前 CI 的测试重点是验证 Keras 接口在不同后端下的兼容性
- `setup.py` 没有强依赖安装 `torch` 和 `tensorflow`，因此在 CI 中必须通过镜像或额外安装保证运行环境完整

### 3.2 文档构建

仓库文档基于 Sphinx：

- 配置文件：`docs/conf.py`
- 构建入口：`docs/Makefile`、`docs/make.bat`
- 托管配置：`.readthedocs.yml`

文档首页组织了以下内容：

- `quickstart`
- `examples/index`
- `api/index`

## 4. Harness 接入目标

建议在 Harness 中先实现一套与当前 GitHub Actions 等价的最小流水线，再按需要逐步增强。

建议分为以下 3 类目标：

1. 基线校验
   - 与当前 GitHub Actions 对齐
   - 保证迁移后结果一致

2. 文档校验
   - 确认 Sphinx 文档可以正常构建
   - 避免 API 或示例修改后文档失效

3. 可选增强
   - 追加 `test_tf.py`、`test_torch.py`
   - 增加发布前检查或产物归档

## 5. 推荐的 Harness 流水线设计

建议至少拆成以下 stage：

### Stage A: Lint

目标：复用现有 flake8 行为，尽早发现语法或基础风格问题。

推荐命令：

```bash
python -m pip install --upgrade pip
pip install flake8 pytest
if [ -f requirements.txt ]; then pip install -r requirements.txt; fi
flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
flake8 . --count --exit-zero --max-complexity=10 --max-line-length=127 --statistics
```

说明：

- 第一条 `flake8` 命令用于拦截语法错误和未定义名称
- 第二条 `flake8` 命令保持与当前仓库 CI 一致，不阻断非致命风格问题

### Stage B: Test With Torch Backend

目标：对齐当前 `build_pytorch_backend` job。

推荐运行环境：

- 容器镜像：`pytorch/pytorch:2.3.1-cuda11.8-cudnn8-runtime`
- 环境变量：`KERAS_BACKEND=torch`

推荐命令：

```bash
python -m pip install --upgrade pip
pip install flake8 pytest
if [ -f requirements.txt ]; then pip install -r requirements.txt; fi
export PYTHONPATH=.
pytest ncps/tests/test_keras.py
```

如果 Harness 执行环境不是 Linux shell，而是平台变量注入方式，需将 `PYTHONPATH=.` 改为对应的环境变量配置。

### Stage C: Test With TensorFlow Backend

目标：对齐当前 `build_tensorflow_backend` job。

推荐运行环境：

- 容器镜像：`tensorflow/tensorflow:2.17.0`
- 环境变量：`KERAS_BACKEND=tensorflow`

推荐命令：

```bash
python -m pip install --upgrade pip
pip install flake8 pytest networkx
if [ -f requirements.txt ]; then pip install -r requirements.txt; fi
export PYTHONPATH=.
pytest ncps/tests/test_keras.py
```

说明：

- 当前 GitHub Actions 在 TensorFlow job 中额外安装了 `networkx`
- 该行为建议在 Harness 中保持一致，避免环境差异导致结果不一致

### Stage D: Docs Build

目标：验证文档是否能正常产出。

推荐命令：

```bash
python -m pip install --upgrade pip
pip install -r .readthedocs-requirements.txt
python -m pip install -e .
make -C docs html
```

如果运行环境为 Windows，可替换为：

```powershell
python -m pip install --upgrade pip
pip install -r .readthedocs-requirements.txt
python -m pip install -e .
.\docs\make.bat html
```

## 6. 推荐的最小执行顺序

建议在 Harness 中按以下顺序执行：

1. Checkout 代码
2. Lint
3. Torch 后端测试
4. TensorFlow 后端测试
5. 文档构建

这样设计的原因是：

- Lint 失败时可尽早退出
- 两个后端测试可以串行执行，也可以拆成并行 stage
- 文档构建放在测试之后，便于将失败原因分层定位

## 7. 环境变量与依赖要求

接入 Harness 时，至少需要关注以下变量和依赖：

| 项目 | 用途 |
| --- | --- |
| `KERAS_BACKEND` | 切换 Keras 后端，当前仓库依赖该变量分别验证 `torch` 和 `tensorflow` |
| `PYTHONPATH=.` | 让测试直接引用当前仓库代码 |
| `flake8` | 代码检查 |
| `pytest` | 测试执行 |
| `networkx` | TensorFlow 测试 job 中额外安装 |
| `torch` / `tensorflow` | 由镜像或环境预装，不在 `setup.py` 中强依赖安装 |

## 8. 建议的接入策略

### 8.1 第一阶段

先 1:1 迁移当前 GitHub Actions 行为，不主动扩大测试范围。

这样做的好处是：

- 迁移风险最低
- 便于比对 GitHub Actions 与 Harness 的执行结果
- 可以快速验证 Harness 环境、镜像和变量设置是否正确

### 8.2 第二阶段

在基线跑通后，再考虑追加以下增强项：

- 补充执行 `ncps/tests/test_tf.py`
- 补充执行 `ncps/tests/test_torch.py`
- 归档 `docs/_build/html`
- 将测试报告与日志作为 Harness artifact 输出

## 9. 风险与注意事项

接入 Harness 时，以下几点最容易导致结果偏差：

1. 运行镜像不同
   - 当前 GitHub Actions 明确依赖两套不同容器镜像

2. 忘记设置 `KERAS_BACKEND`
   - 会直接影响 Keras 选择的底层实现

3. 忘记设置 `PYTHONPATH=.`
   - 可能导致测试引用到错误的安装包版本

4. 误以为 `setup.py` 会自动安装框架依赖
   - 实际上 `torch`、`tensorflow` 需要自行准备

5. 直接扩大测试范围
   - 如果目标是迁移现有流程，应优先保持与当前 CI 一致

## 10. 建议的落地结果

如果后续要在仓库中正式接入 Harness，建议至少补充以下资产：

- `HARNESS.md`
- 一份实际可执行的 Harness pipeline 配置
- 失败日志和测试报告的归档策略
- 文档构建产物的保存策略

在没有正式 Harness YAML 或平台配置前，本文档可作为该仓库的 Harness 接入基线说明。
