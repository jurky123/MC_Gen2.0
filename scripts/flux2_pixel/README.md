# FLUX.2-klein-base-4B 16×16 像素物品微调（Phase 1 T2I）

基于开源非蒸馏基座 `black-forest-labs/FLUX.2-klein-base-4B`（Apache 2.0，原生 Qwen3-4B 中英双语编码器），通过 **512×512 精确 16×16 网格锁定（每 1 MC 像素 = 32×32 色块 + `#FF00FF` 洋红底）** 与 **全量纯 MC 盲标清洗黄金集 `flux2_t2i_items_v2`（4,509 条，0% HD 幻觉泄露）** 训练高质量 16×16 RGBA 物品文生图 LoRA。

训出的 LoRA **直接兼容 4 步蒸馏版 `FLUX.2-klein-4B`**，可在 8GB 显存本机（如 RTX 4060）快速推理。

## 任意 GPU 服务器一键开训（Linux / AutoDL / RunPod / Colab）

### 1. 拉取代码与安装依赖

```bash
git clone https://github.com/jurky123/MC_Gen2.0.git
cd MC_Gen2.0
pip install -U "diffusers>=0.37.0" "transformers>=4.51.0" "peft>=0.14.0" "accelerate>=1.2.0" \
  bitsandbytes safetensors sentencepiece protobuf "huggingface_hub>=0.26"
```

### 2. 从 Hugging Face 拉取清洗后的黄金数据集（仅 3.94 MiB）

```bash
hf download Risposta/MC_Gen \
  --repo-type dataset \
  --include "data/flux2_t2i_items_v2.zip" \
  --local-dir .
unzip -q -o data/flux2_t2i_items_v2.zip -d data/
```

### 3. 启动训练（支持 `--resume` 断点续训）

**A100 / H100 / RTX 4090 / A6000（40GB+ 显存推荐）**：

```bash
PYTHONPATH=src python scripts/flux2_pixel/train_flux2_t2i_lora.py \
  --data-dir data/flux2_t2i_items_v2 \
  --out outputs/flux2_klein_t2i_items_r32_v2 \
  --model-id black-forest-labs/FLUX.2-klein-base-4B \
  --resolution 512 \
  --steps 3000 \
  --batch-size 4 --grad-accum 2 \
  --lr 1e-4 --warmup-steps 100 --rank 32 --alpha 32 --ema-decay 0.995 \
  --save-every 500 --val-every 500 --val-samples 12 --resume
```

**L4 / RTX 3090 / 4090 24GB 显存省显存配置**：

```bash
PYTHONPATH=src python scripts/flux2_pixel/train_flux2_t2i_lora.py \
  --data-dir data/flux2_t2i_items_v2 \
  --out outputs/flux2_klein_t2i_items_r32_v2 \
  --model-id black-forest-labs/FLUX.2-klein-base-4B \
  --resolution 512 \
  --steps 3000 \
  --batch-size 2 --grad-accum 4 \
  --lr 1e-4 --warmup-steps 100 --rank 32 --alpha 32 --ema-decay 0.995 \
  --save-every 500 --val-every 500 --val-samples 12 --resume \
  --adam8bit --text-encoder-8bit
```

## 本机 8GB GPU 推理实测（RTX 4060 Laptop 8GB）

已发布 `step 3000` EMA LoRA 权重：[`checkpoints/flux2-klein-t2i-v2-step3000`](https://huggingface.co/datasets/Risposta/MC_Gen/tree/main/checkpoints/flux2-klein-t2i-v2-step3000)（服务器 24 步验证 `mean_inner_cell_std = 0.6718`）。

`infer_local.py` 已内置 **两阶段低显存管线（自动释放 Qwen3 内存）+ 单层 GPU LoRA 融合 + 合并 `[pos, neg]` 批处理 CFG + Windows/Linux 中文字体画廊**，本机 RTX 4060 实测对比：

| 推理模式 | 网格纯度 `mean_inner_cell_std` ↓ | 峰值显存 | 单张耗时 | 推荐场景 |
| :--- | :---: | :---: | :---: | :--- |
| **无蒸馏 `FLUX.2-klein-base-4B`（24 步 CFG 4.0, `scale=1.0`）** | **`0.8080`**（零杂边成品） | `3.34 GB` | `44.5s`（`batch=4`） | 最高画质成品导出 |
| 4 步蒸馏 `FLUX.2-klein-4B`（4 步 CFG 1.0, `scale=1.7~2.0`） | `4.7648` | `2.54 GB` | `7.9s` | 快速抽卡预览（原生 4 步 `std < 1.0` 见下方 v3 蒸馏规划） |

```bash
# 1) 无蒸馏满血成品模式（24 步 CFG=4.0，推荐）
PYTHONPATH=src python scripts/flux2_pixel/infer_local.py \
  --lora checkpoints/flux2-klein-t2i-v2-step3000/lora_ema_latest \
  --model-id black-forest-labs/FLUX.2-klein-base-4B \
  --steps 24 --guidance 4.0 --lora-scale 1.0 \
  --prompt "赛博朋克机械蜂蜜锤" \
  --out outputs/hammer_base_16.png

# 2) 4 步蒸馏快速预览模式（8 秒/张，建议 lora-scale 1.75）
PYTHONPATH=src python scripts/flux2_pixel/infer_local.py \
  --lora checkpoints/flux2-klein-t2i-v2-step3000/lora_ema_latest \
  --model-id black-forest-labs/FLUX.2-klein-4B \
  --steps 4 --guidance 1.0 --lora-scale 1.75 \
  --prompt "赛博朋克机械蜂蜜锤" \
  --out outputs/hammer_4step_16.png
```

## v3 扩充数据 + 4 步一体化蒸馏一键训练（Stage 1 → Stage 2 → Stage 3）

详细设计与数学原理见 [`docs/FLUX2_V3_EXPANSION_AND_4STEP_DISTILL_PLAN.md`](../../docs/FLUX2_V3_EXPANSION_AND_4STEP_DISTILL_PLAN.md)。当 `flux2_t2i_items_v3_mini.zip` 就绪后，可在任意单卡 GPU 服务器一键串行跑完 **扩充 Teacher（`base-4B`, Rank 64, 质量退火）→ 10K CFG=4.0 轨迹缓存 → 4 步 Student 蒸馏（`klein-4B`, 含可微 16×16 网格平坦度损失）**：

```bash
# A100 40GB/80GB 推荐配置（约 3.5~5 小时全程自动断点续跑）
bash scripts/flux2_pixel/run_v3_distill_pipeline.sh

# RTX 4090 / L4 24GB 省显存配置
LOW_VRAM=1 bash scripts/flux2_pixel/run_v3_distill_pipeline.sh
```

## 相关文件

- **v3 扩充数据 + 4 步一体化蒸馏规划**：[`docs/FLUX2_V3_EXPANSION_AND_4STEP_DISTILL_PLAN.md`](../../docs/FLUX2_V3_EXPANSION_AND_4STEP_DISTILL_PLAN.md)
- 编解码器与可微网格损失：`src/mcgen/flux2_pixel.py`（单元测试：`tests/test_flux2_pixel.py`）
- M1 候选用料挖掘：`scripts/flux2_pixel/mine_v3_candidates.py`
- v2 / v3 数据构建：`scripts/flux2_pixel/prepare_t2i_dataset.py`、`scripts/flux2_pixel/prepare_t2i_dataset_v3.py`
- Stage 1 Teacher 训练：`scripts/flux2_pixel/train_flux2_t2i_lora.py`（支持 Gold/Silver 质量退火与 memmap 零内存 VAE 缓存）
- Stage 2 轨迹缓存：`scripts/flux2_pixel/generate_teacher_trajectories.py`
- Stage 3 4 步蒸馏训练：`scripts/flux2_pixel/train_flux2_4step_distill.py`
- 一键服务器脚本：`scripts/flux2_pixel/run_v3_distill_pipeline.sh`
- 本地推理：`scripts/flux2_pixel/infer_local.py`
- Colab Pro Notebook：`notebooks/MC_Gen_FLUX2_Klein_T2I_Colab.ipynb`
- 数据清洗验收回执：`data/stratified_post_audit_v2.json`
