# 项目开发与实验问题日志（DEVLOG）

本日志记录项目从环境搭建、数据处理、模型对比到实机联调过程中遇到的真实问题、根因分析与解决方案，可直接用于课程报告“系统局限与改进”及“附录：AI 工具使用与人工修改说明”。

---

## 1. 环境搭建与依赖兼容性问题
- **问题 1：Python 3.14 与 MediaPipe 不兼容**
  - **现象**：本机全局 Python 为 `3.14.3`，`mediapipe` 暂无对应预编译轮子。
  - **解决**：使用 `uv` 创建独立的 Python `3.12.13` 虚拟环境（`.venv`），并安装支持 RTX 5070 Ti（Blackwell 架构）的 CUDA 12.8 版 `torch==2.10.0+cu128` 与 `torchvision==0.25.0+cu128`。
- **问题 2：`pyarrow` 与 `numpy` 版本冲突**
  - **现象**：初次验证导入 `datasets` 时报错 `ImportError: pyarrow requires NumPy 2.0 or newer, found 1.26.4`。
  - **解决**：将 `requirements.txt` 中的 `numpy` 约束调整为 `numpy>=2.0.0`（实装 `2.5.5`），重新验证全部 12 个核心库导入正常。

## 2. 数据下载与 MediaPipe 特征提取问题
- **问题 3：HaGRID 数据集流式加载超时**
  - **现象**：`ntsrigaud/hagrid-subset` 仓库包含 19,200 个独立 `.jpg` 文件，直接调用 `datasets.load_dataset(..., streaming=True)` 列举文件耗时极长。
  - **解决**：先拉取 `annotations.csv` 索引表，筛选目标 4 类（`fist`→`rock`、`palm`→`paper`、`peace`→`scissors`、`no_gesture`→`none`）共 3,200 张图片，通过多线程脚本 `data/download_hagrid.py` 定向下载（成功获取 3,196 张）。
- **问题 4：MediaPipe 1.4.0 API 变更与中文路径报错**
  - **现象**：新版 `mediapipe==1.4.0` 已移除 `mp.solutions.hands`，需改用 Tasks API（`HandLandmarker`）；同时在含中文字符的 Windows 路径下直接传入 `model_asset_path` 会触发 C++ 底层 `FileNotFoundError`。
  - **解决**：在 `data/hand_features.py` 中改用 `BaseOptions(model_asset_buffer=model_path.read_bytes())` 内存加载 `.task` 模型，并过滤掉 172 张非 `none` 类却未检测到手部的样本，最终构建 `train (2284) / val (278) / test (462)` 无泄漏数据集（跨集 `group_id` 重叠数为 0）。

## 3. 实机摄像头联调发现的关键问题（重点案例）
- **问题 5：正对摄像头识别极准，手势旋转 90° 后识别失效**
  - **现象**：第一轮实验在 HaGRID 测试集上取得 95.67% 准确率（`mlp` 与 `mobilenetv3`），实机正对摄像头出拳时几乎 100% 准确；但将手势横过来旋转 90° 后，模型无法正确识别。
  - **根因分析**：
    1. HaGRID 公开数据集中的手部样本绝大多数为指尖朝上（约 0°）拍摄；
    2. `normalize_landmarks` 仅消除了手腕平移与手掌大小缩放差异，未消除平面旋转差异；
    3. 第一轮训练中关键点模型未加入旋转增强，`MobileNetV3` 也仅使用了 `±15°` 小角度旋转，导致模型把“竖直朝向”学成了隐含判别特征。
  - **解决与对比设计**：
    - 在 `ml/run_experiments.py` 中为 `mlp`、`cnn1d` 加入 **±180° 随机二维旋转增强 + 随机水平镜像翻转**，并将 `MobileNetV3` 的 `RandomRotation` 扩大至 `180°`；
    - 保留 `svm` 作为“无旋转增强的传统基线”，与改进后的深度学习模型形成直观对比。
  - **重训结果对比（写入 `results/metrics_v2.csv`）**：
    - `mlp` 测试集准确率由 `0.9567` 略降至 `0.9416`（`Macro-F1 = 0.9418`），`cnn1d` 为 `0.9329`，`mobilenetv3` 为 `0.9307`。
    - 原因：在竖直为主的 HaGRID 测试集上引入 360° 旋转增强会略微分散模型对“竖直特征”的集中拟合，但换来了真实摄像头下横着/斜着出拳的全向鲁棒性（典型“基准准确率 vs 实际场景泛化”权衡）。
