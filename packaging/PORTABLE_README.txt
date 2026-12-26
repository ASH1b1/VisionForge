============================================================
  VisionForge v1.0.0 — Windows 免安装便携版使用说明
  VisionForge v1.0.0 — Windows Portable Quick Start
============================================================

【中文说明】
1. 启动软件
   直接双击本目录下的 VisionForge.exe 即可启动，无需安装 Python 或 Conda。
   （请保留同级目录中的 _internal 文件夹，不要单独移动 VisionForge.exe。）

2. 放置模型权重（解压到本目录即可）
   本程序包不含大体积模型权重，请将权重放置到与 VisionForge.exe 同级的 models 目录中：

   - GroundingDINO（文本提示检测，约 890 MB，推荐必装）：
     从 GitHub Release 下载 VisionForge-models-grounding-dino-base.zip，
     直接解压到本目录，使文件位于：
     models\grounding_dino\models--IDEA-Research--grounding-dino-base\snapshots\12bdfa3120f3e7ec7b434d90674b3396eccf88eb\model.safetensors

   - SAM3（交互式点选精细分割，约 3.3 GB，按需可选）：
     前往 Hugging Face (https://huggingface.co/facebook/sam3) 同意 Meta SAM License 下载 sam3.pt，
     或关注微信公众号「Jade的工坊」回复 VF 获取国内加速镜像，放置到：
     models\sam3\sam3\sam3.pt

   - 自定义 YOLO ONNX（封闭集预标，按需可选）：
     内置 ONNX Runtime，直接在软件菜单「模型 -> 加载自定义 YOLO」选择你的 .onnx 文件即可。

3. 许可协议
   VisionForge 原创代码采用 Apache License 2.0（见 LICENSE 与 NOTICE）；
   内置的 sam3_src 遵循 Meta SAM License（见 SAM3_LICENSE.txt）。

------------------------------------------------------------

[English]
1. Launch
   Double-click VisionForge.exe in this folder. No Python or Conda installation is required.
   (Keep the _internal directory next to VisionForge.exe.)

2. Place Offline Model Weights
   Model weights are distributed separately from the application binary.
   Place weights under the models\ folder right next to VisionForge.exe:

   - GroundingDINO (~890 MB, required for text-prompt detection):
     Download VisionForge-models-grounding-dino-base.zip from the GitHub Release page
     and extract it directly into this folder so that:
     models\grounding_dino\models--IDEA-Research--grounding-dino-base\snapshots\12bdfa3120f3e7ec7b434d90674b3396eccf88eb\model.safetensors

   - SAM3 (~3.3 GB, optional for interactive polygon segmentation):
     Request access under the Meta SAM License at https://huggingface.co/facebook/sam3
     and place sam3.pt at:
     models\sam3\sam3\sam3.pt

   - Custom YOLO Detection ONNX (optional):
     ONNX Runtime is pre-bundled. Open Model -> Load Custom YOLO to pick your .onnx file.

3. License
   Original VisionForge code is licensed under Apache License 2.0 (see LICENSE and NOTICE).
   Bundled sam3_src components are licensed under the Meta SAM License (see SAM3_LICENSE.txt).

GitHub: https://github.com/ASH1b1/VisionForge
