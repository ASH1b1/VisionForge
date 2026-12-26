<a id="top"></a>

<p align="center">
  <img src="./assets/readme/hero-en.svg" width="100%" alt="VisionForge: AI-assisted desktop vision annotation workbench for Windows with text-prompt detection, interactive SAM3 segmentation, and multi-format export">
</p>

<p align="center">
<a href="README_zh.md">简体中文</a> · <strong><a href="README.md">English</a></strong>  
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="#workflow--capabilities">Workflow</a> ·
  <a href="#supported-tasks--formats">Tasks &amp; Formats</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#model-weights--offline-paths">Model Weights</a> ·
  <a href="#license">License</a> ·
  <a href="https://github.com/ASH1b1/VisionForge/issues">Issues</a>
</p>

<p align="center">
  <img src="./assets/readme/Code_Generated_Image.gif" width="100%" alt="VisionForge desktop workbench showing text-prompt detection for person and car, normalized annotation index, and Train/Val/Test split controls">
</p>

<p align="center">
  <sub>Annotate workbench: type <code>person, car</code> in the prompt bar to generate confidence-scored boxes, track normalized coordinates in the index, and assign <code>Train / Val / Test</code> splits in place.</sub>
</p>

---

## Workflow & Capabilities

**VisionForge** is a Windows desktop workbench for AI-assisted image annotation. It brings open-vocabulary text-prompt detection, non-destructive detection preview, interactive SAM3 polygon refinement, and multi-format dataset export into one interface for building YOLO, COCO, VOC, Pose, and OBB training sets.

<p align="center">
  <img src="./assets/readme/workflow-en.svg" width="100%" alt="VisionForge four-stage pipeline: 01 Text prompt or custom YOLO ONNX pre-labeling, 02 Non-destructive Detect preview, 03 Interactive SAM3 refinement and vertex editing, 04 Dataset split and multi-format export">
</p>

- **Two isolated modes (Annotate / Detect)**: **Annotate mode** generates bounding boxes from text prompts with GroundingDINO and refines them into polygon masks with SAM3; **Detect mode** previews detections non-destructively while tuning confidence thresholds before promoting accepted results into the project.
- **Text-prompt detection**: Enter class prompts such as `person, car` to get confidence-scored bounding boxes in seconds.
- **Interactive SAM3 segmentation**: Convert boxes into polygons, refine masks with positive/negative clicks, undo single points with `Backspace`, and commit back to the same object with `Enter`.
- **Custom YOLO pre-labeling**: Load a user-exported detection ONNX (e.g., YOLOv8 / YOLO11 default `yolo export format=onnx`), review in Detect mode, and promote to annotations.
- **Direct polygon vertex editing**: Drag vertices on closed polygons, double-click an edge to insert a vertex, or press `Delete` to remove one.
- **`.gsproj` project format (schema v4)**: Stores relative paths, undo stack, `train / val / test` splits, and keypoint metadata.
- **OpenMP environment bootstrap**: Prevents `OMP Error #15` caused by duplicate `libiomp5md.dll` loading between PyTorch and SAM3 on Windows.

---

## Supported Tasks & Formats

| Task | Geometry | Import | Export |
| :--- | :--- | :--- | :--- |
| **Object Detection** | Axis-aligned boxes (HBB) | YOLO, COCO, VOC, LabelImg | YOLO, COCO, VOC, LabelImg |
| **Instance Segmentation** | Polygons / masks | YOLO-seg, COCO polygon, PNG mask | YOLO-seg, COCO polygon, PNG mask |
| **Pose Estimation** | Keypoints | YOLO-Pose, COCO keypoints | YOLO-Pose, COCO keypoints |
| **Oriented Detection** | Normalized 4-corner OBB | YOLO-OBB | YOLO-OBB |
| **Detection Preview** | Non-destructive Detect results | — | Export Detect results |

### Built-in & Optional Models

| Capability | Model | Notes |
| :--- | :--- | :--- |
| Text-prompt detection | **GroundingDINO** | Default detector; loaded offline from a pinned snapshot |
| Interactive segmentation | **SAM3** | Optional; supports box prompts and positive/negative point refinement |
| Closed-set pre-labeling | **Custom YOLO ONNX** | Optional; load a user-exported detection `.onnx` model |

> Model weights are large and not committed to Git. Place them manually following [Model Weights & Offline Paths](#model-weights--offline-paths).

---

## Quick Start

### Option A: Prebuilt Windows Executable (Recommended, No Python Required)

Download the portable Windows build from [GitHub Releases](https://github.com/ASH1b1/VisionForge/releases):

1. **Choose a program package** and extract it:
   - **NVIDIA GPU (CUDA 12.1 + CPU fallback)**: `VisionForge-v1.0.0-win64-cuda121.7z` (~1.40 GB; extract with Windows 11 built-in extractor, 7-Zip, Bandizip, or WinRAR)
   - **CPU Lightweight (universal)**: `VisionForge-v1.0.0-win64-cpu.zip` (~254 MB)
2. **Place offline GroundingDINO weights**: Download `VisionForge-models-grounding-dino-base.zip` (~825 MB) from the same Release and extract it directly into the `VisionForge/` folder so that `models/grounding_dino/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb/model.safetensors` sits next to `VisionForge.exe`.
   *(Optional)* Place `models/sam3/sam3/sam3.pt` for interactive SAM3 segmentation (see [Model Weights & Offline Paths](#model-weights--offline-paths)).
3. **Launch**: Double-click `VisionForge.exe`. ONNX Runtime is pre-bundled for custom YOLO `.onnx` pre-labeling.

---

### Option B: Run from Source

#### 1. Requirements

- **OS**: Windows 10 / 11 (`x86_64`)
- **Tools**: Git, Anaconda or Miniconda (`Python 3.10+`)
- **Hardware**: 8 GB RAM minimum; compatible NVIDIA GPU + driver optional for faster inference

#### 2. Install

```powershell
git clone https://github.com/ASH1b1/VisionForge.git
cd VisionForge
conda create -n visionforge python=3.10 -y
conda activate visionforge
pip install -r requirements-cpu.txt
```

For NVIDIA GPU inference, replace the last command with:

```powershell
pip install -r requirements-gpu.txt
```

#### 3. Download GroundingDINO Weights

At minimum, download the offline GroundingDINO weights before first launch:

```powershell
mkdir models\grounding_dino
huggingface-cli download IDEA-Research/grounding-dino-base `
  --revision 12bdfa3120f3e7ec7b434d90674b3396eccf88eb `
  --local-dir models/grounding_dino/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb `
  --include "*.safetensors" "*.json" "*.txt"
```

Verify the final file resolves to the pinned snapshot path:

```text
models/grounding_dino/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb/model.safetensors
```

#### 4. Launch & Create Your First AI Annotation

Run the launcher script or start from PowerShell:

```bat
start.bat
```

```powershell
conda run -n visionforge python src/main.py
```

Four steps to your first exported dataset:

1. Open an image or folder.
2. Type `person, car` in the bottom prompt box and press Enter.
3. *(Optional)* Switch to the **SAM3** tool, click any bounding box, and refine the polygon with positive/negative points.
4. Click **Export → YOLO** to generate `.txt` labels and `data.yaml`.

---

## Model Weights & Offline Paths

The following weight files are excluded from Git due to size or separate licensing and must be placed manually:

| Local path | Approx. size | Impact if missing |
| :--- | :---: | :--- |
| `models/grounding_dino/models--IDEA-Research--grounding-dino-base/snapshots/12bdfa3120f3e7ec7b434d90674b3396eccf88eb/model.safetensors` | ~890 MB | Text-prompt detection unavailable |
| `models/sam3/sam3/sam3.pt` | ~3.3 GB | Interactive SAM3 segmentation unavailable |

> GroundingDINO loads strictly offline (`TRANSFORMERS_OFFLINE=1`) against the pinned snapshot hash above.
>
> **Optional fast mirror for users in Mainland China**: Follow the WeChat public account **Jade的工坊** and reply **VF** ([QR code](#acknowledgements--community)).

### SAM3 (`sam3.pt`) — Official Hugging Face Download (Primary)

1. Visit [`facebook/sam3`](https://huggingface.co/facebook/sam3) and agree to the **Meta SAM License** to request access (official repository: [`facebookresearch/sam3`](https://github.com/facebookresearch/sam3)).
2. Authenticate and download `sam3.pt`:

```powershell
hf auth login
hf download facebook/sam3 sam3.pt --local-dir models/sam3/sam3
```

<details>
<summary><strong>Advanced: Pre-label with a Custom YOLO Detection ONNX</strong></summary>

1. Export a standard detection ONNX on your training machine (no training library needed on the annotation machine):

```text
yolo export model=best.pt format=onnx
```

2. Install ONNX Runtime in the annotation environment if needed (not included in `requirements*.txt`):

```powershell
pip install onnxruntime
# For NVIDIA GPU:
# pip install onnxruntime-gpu
```

3. Keep `best.onnx` next to `data.yaml` (if available), then open **Model → Load Custom YOLO → choose `.onnx`** in VisionForge.

> **Limitations**: Only default detection exports (without in-graph NMS) are supported. Do not pass `nms=True`, and do not use pose or OBB ONNX models for pre-labeling.

</details>

---

## What's New

- **`2026-09-19`**: v3.1 capabilities designed — interactive SAM point refinement, custom Ultralytics YOLO pre-labeling, YOLO-Pose / YOLO-OBB import-export, polygon vertex editing, and unified OpenMP environment bootstrap.
- **`2026-08-27`**: WeChat article series published: *"Goodbye LabelImg? Install this AI annotation tool with one command."*
- **`2026-08-25`**: Repository restructured as the standalone VisionForge product repository.

---

## Contributing

Issues and pull requests are welcome. Place new behavior in the owning `Controller / Model / Exporter / Importer` rather than `MainWindow`, and persist project state through `ProjectDocument`.

Ensure the test suite passes before submitting:

```powershell
conda run -n visionforge python -m pytest src/tests/ -v --tb=short
```

All contributions must follow the [Developer Certificate of Origin (DCO)](CONTRIBUTING.md) with a `Signed-off-by` commit trailer (`git commit -s`). If VisionForge saves you annotation time, consider starring the repository.

---

## License

This repository uses a **mixed license**:

- **Original VisionForge source (including `src/`)**: Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE).
- **`sam3_src/`**: Licensed under Meta's [SAM License](sam3_src/LICENSE) (not an OSI-approved license). Redistribution must remain under that license and include a copy of it.
- **Other third-party dependencies**: Retain their respective original licenses; see [NOTICE](NOTICE).

> **SAM3 use restriction**: The SAM License does not permit using SAM Materials for military, warfare, ITAR, or other end uses prohibited by Trade Controls. Apache 2.0 covers original VisionForge code and the GroundingDINO path; it does not remove those restrictions.

---

## Acknowledgements & Community

Built with inspiration and foundations from:

[GroundingDINO](https://github.com/IDEA-Research/GroundingDINO) ·
[Segment Anything Model 3 (SAM3)](https://github.com/facebookresearch/segment-anything-3) ·
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics) ·
[LabelImg](https://github.com/tzutalin/labelImg) ·
[LabelMe](https://github.com/wkentaro/labelme) ·
[X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling)

**Optional fast mirror for users in Mainland China** (国内用户可选网盘加速镜像): Follow the WeChat public account **Jade的工坊** and reply **VF** for optional mirror links, tutorial links, and the community group:

<p align="center">
  <img src="./assets/公众号.png" alt="Jade的工坊 WeChat public account QR code" width="200">
</p>

<p align="center">
  <a href="#top">↑ Back to Top</a>
</p>
