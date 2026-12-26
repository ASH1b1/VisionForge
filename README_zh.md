<a id="top"></a>

<p align="center">
  <img src="./assets/readme/hero-zh.svg" width="100%" alt="VisionForge：面向 Windows 的 AI 辅助视觉标注工作台，支持文本提示检测、SAM3 交互式多边形分割与多格式训练集导出">
</p>

<p align="center">
<strong><a href="README_zh.md">简体中文</a></strong> · <a href="README.md">English</a>  
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#工作流与核心能力">工作流</a> ·
  <a href="#支持的任务与格式">任务与格式</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#模型权重与离线路径">模型权重</a> ·
  <a href="#许可协议">许可协议</a> ·
  <a href="https://github.com/ASH1b1/VisionForge/issues">Issues</a>
</p>

<p align="center">
  <img src="./assets/readme/Code_Generated_Image.gif" width="100%" alt="VisionForge 桌面工作台主界面：输入文本提示 person, car 生成带置信度的检测框、右侧归一化坐标标注目录与底部 Train/Val/Test 数据集划分面板">
</p>

<p align="center">
  <sub>Annotate 工作台实景：底部输入 <code>person, car</code> 自动出框，右侧同步维护归一化坐标目录与 <code>Train / Val / Test</code> 划分。</sub>
</p>

---

## 工作流与核心能力

**VisionForge** 是面向 Windows 的桌面端 AI 辅助图像标注工作台。它把「文本提示自动出框」「非破坏性检测预览」「SAM3 交互式点选精修」与「多格式训练集导出」整合进同一界面，用于快速构建或扩充 YOLO、COCO、VOC、Pose 与 OBB 数据集。

<p align="center">
  <img src="./assets/readme/workflow-zh.svg" width="100%" alt="VisionForge 四步标注流程：01 提示或自定义 YOLO 预标、02 Detect 非破坏性预览、03 SAM3 交互精修与顶点编辑、04 数据集划分与多格式导出">
</p>

- **双模式隔离（Annotate / Detect）**：**Annotate 模式**直接用 GroundingDINO 文本提示出框并按需调用 SAM3 生成精细多边形；**Detect 模式**非破坏性地预览检测结果并实时调置信度，确认后再转入正式标注工程。
- **文本提示检测**：输入 `person, car` 等开放词表提示，几秒内返回带置信度的检测框。
- **SAM3 交互式分割**：支持框转多边形、正负点选修正、`Backspace` 撤销单点、`Enter` 写回同一标注对象。
- **自定义 YOLO 预标**：加载用户导出的检测 ONNX（如 YOLOv8 / YOLO11 默认 `yolo export format=onnx`），先在 Detect 模式预览筛选，再转入标注。
- **精细多边形顶点编辑**：闭合后的多边形支持直接拖动顶点、双击边插入新顶点、`Delete` 删除顶点。
- **`.gsproj` 工程文件（schema v4）**：内置相对路径管理、撤销栈、`train / val / test` 划分与关键点元数据。
- **OpenMP 启动环境垫片**：统一处理 PyTorch 与 SAM3 重复加载 `libiomp5md.dll` 导致的 `OMP Error #15` 冲突。

---

## 支持的任务与格式

| 任务 | 几何类型 | 导入格式 | 导出格式 |
| :--- | :--- | :--- | :--- |
| **目标检测** | 轴对齐检测框（HBB） | YOLO、COCO、VOC、LabelImg | YOLO、COCO、VOC、LabelImg |
| **实例分割** | 多边形 / Mask | YOLO-seg、COCO polygon、PNG mask | YOLO-seg、COCO polygon、PNG mask |
| **姿态估计** | 人体关键点 | YOLO-Pose、COCO keypoints | YOLO-Pose、COCO keypoints |
| **旋转目标检测** | 归一化四角 OBB | YOLO-OBB | YOLO-OBB |
| **检测预览** | Detect 非破坏性结果 | — | Detect 结果导出 |

### 内置与扩展模型

| 能力 | 模型 | 说明 |
| :--- | :--- | :--- |
| 文本提示检测 | **GroundingDINO** | 默认必选，离线加载，按开放文本生成检测框 |
| 交互式分割 | **SAM3** | 可选，支持框提示与正负点提示精修多边形 |
| 自定义封闭集预标 | **YOLO 检测 ONNX** | 可选，加载用户自行导出的检测 `.onnx` 权重 |

> 模型权重体积较大，未提交到 Git 仓库，请按下方[模型权重与离线路径](#模型权重与离线路径)放置。

---

## 快速开始

### 方式一：直接下载 Windows 免安装版（推荐，无需配置 Python 环境）

前往 [GitHub Releases](https://github.com/ASH1b1/VisionForge/releases) 下载免安装便携包：

1. **选择并解压主程序包**：
   - **NVIDIA GPU 加速版（CUDA 12.1，无 N 卡自动回退 CPU）**：`VisionForge-v1.0.0-win64-cuda121.7z`（约 1.40 GB，可用 Windows 11 自带解压、7-Zip、Bandizip 或 WinRAR 解压）
   - **CPU 轻量通用版**：`VisionForge-v1.0.0-win64-cpu.zip`（约 254 MB）
2. **放置离线 GroundingDINO 权重**：在同一 Release 页面下载 `VisionForge-models-grounding-dino-base.zip`（约 825 MB），直接解压到 `VisionForge/` 根目录，使 `models/grounding_dino/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb/model.safetensors` 位于 `VisionForge.exe` 同级的 `models/` 目录下。
   （可选）如需使用 SAM3 交互式精细分割，请按下方[模型权重与离线路径](#模型权重与离线路径)放置 `models/sam3/sam3/sam3.pt`。
3. **启动**：直接双击 `VisionForge.exe` 即可运行（已内置 ONNX Runtime，支持直接加载自定义 YOLO `.onnx` 权重）。

---

### 方式二：从源码运行

#### 1. 环境要求

- **操作系统**：Windows 10 / 11（x86_64）
- **基础工具**：Git、Anaconda 或 Miniconda（Python 3.10+）
- **硬件建议**：8 GB 内存起步；如需 GPU 加速推理，请准备兼容的 NVIDIA 驱动

#### 2. 安装依赖

```powershell
git clone https://github.com/ASH1b1/VisionForge.git
cd VisionForge
conda create -n visionforge python=3.10 -y
conda activate visionforge
pip install -r requirements-cpu.txt
```

如需启用 NVIDIA GPU 推理，将最后一步替换为：

```powershell
pip install -r requirements-gpu.txt
```

#### 3. 下载基础模型权重（GroundingDINO）

首次运行至少需放置 GroundingDINO 离线权重：

```powershell
mkdir models\grounding_dino
huggingface-cli download IDEA-Research/grounding-dino-base `
  --revision 12bdfa3120f3e7ec7b434d90674b3396eccf88eb `
  --local-dir models/grounding_dino/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb `
  --include "*.safetensors" "*.json" "*.txt"
```

确认最终文件路径符合以下锁定快照路径：

```text
models/grounding_dino/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb/model.safetensors
```

#### 4. 启动与完成第一张 AI 标注

双击运行启动脚本，或在终端启动：

```bat
start.bat
```

```powershell
conda run -n visionforge python src/main.py
```

进入界面后四步即可产出训练集：

1. 导入任意图片或图片目录。
2. 在底部提示框输入 `person, car` 并回车，生成带置信度的检测框。
3. （可选）切换到 **SAM3** 工具，点击检测框并配合正/负点修正精细轮廓。
4. 点击 **导出 → YOLO**，获得 `.txt` 标签文件与 `data.yaml`。

---

## 模型权重与离线路径

以下模型文件因体积较大或来源独立未进入 GitHub，请按路径手动放置：

| 本机路径 | 约占空间 | 缺少时的影响 |
| :--- | :---: | :--- |
| `models/grounding_dino/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb/model.safetensors` | ~890 MB | 无法执行文本提示检测 |
| `models/sam3/sam3/sam3.pt` | ~3.3 GB | 无法使用 SAM3 交互式分割 |

> GroundingDINO 强制离线加载（`TRANSFORMERS_OFFLINE=1`），快照哈希已锁定。
>
> **国内用户可选网盘加速镜像**：关注公众号 **Jade的工坊**，回复关键词 **VF** 获取（[二维码](#致谢与社区)）。

### SAM3 (`sam3.pt`) — 官方 Hugging Face 下载（推荐主方式）

1. 先前往 [`facebook/sam3`](https://huggingface.co/facebook/sam3) 同意 **Meta SAM License** 并申请访问权限（官方仓库：[`facebookresearch/sam3`](https://github.com/facebookresearch/sam3)）。
2. 登录 Hugging Face 并下载 `sam3.pt`：

```powershell
hf auth login
hf download facebook/sam3 sam3.pt --local-dir models/sam3/sam3
```

<details>
<summary><strong>进阶：使用自定义 YOLO 检测 ONNX 进行封闭集预标</strong></summary>

1. 在训练机导出标准检测 ONNX（标注机无需安装训练框架）：

```text
yolo export model=best.pt format=onnx
```

2. 在标注环境按需安装 ONNX Runtime（未写入 `requirements*.txt`）：

```powershell
pip install onnxruntime
# NVIDIA GPU 环境可使用：
# pip install onnxruntime-gpu
```

3. 将 `best.onnx` 与（如有）`data.yaml` 置于同一目录，在 VisionForge 中选择 **模型 → 加载自定义 YOLO → 选择 `.onnx`**。

> **限制说明**：仅支持默认检测导出（图内不含 NMS）。请勿附加 `nms=True`，也不支持将姿态（Pose）或旋转框（OBB）ONNX 用于预标。

</details>

---

## 最新动态

- **`2026-09-19`**：v3.1 核心能力设计完成——交互式 SAM 点选修正、自定义 Ultralytics YOLO 预标、YOLO-Pose / YOLO-OBB 导入导出、多边形顶点拖动编辑、统一 OpenMP 环境垫片。
- **`2026-08-27`**：公众号连载《告别 LabelImg？这套 AI 标注工具安装只要一行命令》发布，提供 5 分钟上手指南。
- **`2026-08-25`**：仓库结构升级为独立 VisionForge 产品仓。

---

## 参与贡献

欢迎提交 Issue 与 Pull Request。开发新功能请按 `Controller / Model / Exporter / Importer` 拆分，避免将业务逻辑堆叠进 `MainWindow`，工程写入统一走 `ProjectDocument`。

提交前请确保测试套件全部通过：

```powershell
conda run -n visionforge python -m pytest src/tests/ -v --tb=short
```

所有提交须遵守 [Developer Certificate of Origin (DCO)](CONTRIBUTING.md)，请使用 `git commit -s` 附上 `Signed-off-by` 签名行。如果 VisionForge 提升了你的标注效率，欢迎点一颗 Star。

---

## 许可协议

本仓库采用**混合许可（Mixed License）**：

- **VisionForge 原创代码（含 `src/`）**：以 [Apache License 2.0](LICENSE) 授权，详见 [NOTICE](NOTICE)。
- **`sam3_src/`**：遵循 Meta [SAM License](sam3_src/LICENSE)（非 OSI 标准许可）。再分发必须继续采用该许可并附带许可副本。
- **其他第三方依赖**：保留各自原有许可，详见 [NOTICE](NOTICE)。

> **SAM3 用途限制**：SAM License 禁止将 SAM 材料用于军事、战争、ITAR 或贸易管制禁止的最终用途。Apache 2.0 仅覆盖 VisionForge 自有代码与 GroundingDINO 路径，不会取消上述限制。

---

## 致谢与社区

感谢以下开源项目为 VisionForge 提供的技术基础与设计启发：

[GroundingDINO](https://github.com/IDEA-Research/GroundingDINO) ·
[Segment Anything Model 3 (SAM3)](https://github.com/facebookresearch/segment-anything-3) ·
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics) ·
[LabelImg](https://github.com/tzutalin/labelImg) ·
[LabelMe](https://github.com/wkentaro/labelme) ·
[X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling)

**国内用户可选网盘加速镜像**：关注公众号 **Jade的工坊**，回复关键词 **VF** 获取可选网盘加速镜像链接、教程索引与读者交流群：

<p align="center">
  <img src="./assets/公众号.png" alt="Jade的工坊 微信公众号二维码" width="200">
</p>

<p align="center">
  <a href="#top">↑ 回到顶部</a>
</p>
