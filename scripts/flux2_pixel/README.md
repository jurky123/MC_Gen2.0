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

## 本机 8GB GPU 快速推理（如 RTX 4060 Laptop）

将训好的 `lora_ema_latest/` 放到 `checkpoints/flux2_t2i_lora/` 后直接运行（自动启用 sequential CPU offload，并支持加载到 4 步蒸馏版 `black-forest-labs/FLUX.2-klein-4B`）：

```bash
PYTHONPATH=src python scripts/flux2_pixel/infer_local.py \
  --lora checkpoints/flux2_t2i_lora \
  --model-id black-forest-labs/FLUX.2-klein-4B \
  --steps 4 --guidance 1.0 \
  --prompt "赛博朋克机械蜂蜜锤" \
  --out outputs/hammer_16.png
```

## 相关文件

- 编解码器：`src/mcgen/flux2_pixel.py`（单元测试：`tests/test_flux2_pixel.py`）
- 数据构建：`scripts/flux2_pixel/prepare_t2i_dataset.py`
- 训练脚本：`scripts/flux2_pixel/train_flux2_t2i_lora.py`
- 本地推理：`scripts/flux2_pixel/infer_local.py`
- Colab Pro Notebook：`notebooks/MC_Gen_FLUX2_Klein_T2I_Colab.ipynb`
- 数据清洗验收回执：`data/stratified_post_audit_v2.json`
