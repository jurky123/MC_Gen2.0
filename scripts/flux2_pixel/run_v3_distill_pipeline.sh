#!/usr/bin/env bash
# End-to-end 3-stage FLUX.2-klein v3 training + 4-step distillation pipeline (single GPU: A100/4090/L4).
# Usage:
#   bash scripts/flux2_pixel/run_v3_distill_pipeline.sh               # A100 40GB/80GB preset (default)
#   LOW_VRAM=1 bash scripts/flux2_pixel/run_v3_distill_pipeline.sh    # 24GB RTX 4090 / L4 preset
set -euo pipefail

DATA_DIR="${DATA_DIR:-data/flux2_t2i_items_v3_mini}"
OUT_ROOT="${OUT_ROOT:-outputs/flux2_klein_v3_mini}"
TEACHER_STEPS="${TEACHER_STEPS:-6000}"
TRAJ_SAMPLES="${TRAJ_SAMPLES:-10000}"
DISTILL_STEPS="${DISTILL_STEPS:-2000}"
RANK="${RANK:-64}"

EXTRA_FLAGS=""
TEACHER_BS=4
TEACHER_GA=4
TRAJ_BS=8
DISTILL_BS=4
DISTILL_GA=4

if [[ "${LOW_VRAM:-0}" == "1" ]]; then
  echo "[Preset] 24GB GPU low-VRAM mode enabled (--adam8bit --text-encoder-8bit)"
  EXTRA_FLAGS="--adam8bit --text-encoder-8bit"
  TEACHER_BS=2
  TEACHER_GA=8
  TRAJ_BS=4
  DISTILL_BS=2
  DISTILL_GA=8
fi

export PYTHONPATH="src:${PYTHONPATH:-}"

echo "=== [Stage 1/3] Training Expanded Teacher LoRA on FLUX.2-klein-base-4B (${TEACHER_STEPS} steps, rank=${RANK}) ==="
python scripts/flux2_pixel/train_flux2_t2i_lora.py \
  --data-dir "${DATA_DIR}" \
  --out "${OUT_ROOT}/stage1_teacher_base4b" \
  --model-id black-forest-labs/FLUX.2-klein-base-4B \
  --resolution 512 \
  --steps "${TEACHER_STEPS}" \
  --batch-size "${TEACHER_BS}" --grad-accum "${TEACHER_GA}" \
  --lr 1e-4 --warmup-steps 200 --rank "${RANK}" --alpha "${RANK}" --ema-decay 0.997 \
  --gold-prob 0.70 --anneal-start-frac 0.75 --anneal-gold-prob 0.90 \
  --save-every 1000 --val-every 1000 --val-samples 16 --resume ${EXTRA_FLAGS}

echo "=== [Stage 2/3] Generating ${TRAJ_SAMPLES} Purity-Filtered CFG=4.0 Teacher Trajectories ==="
python scripts/flux2_pixel/generate_teacher_trajectories.py \
  --data-dir "${DATA_DIR}" \
  --teacher-lora "${OUT_ROOT}/stage1_teacher_base4b/lora_ema_latest" \
  --out "${OUT_ROOT}/stage2_trajectories" \
  --model-id black-forest-labs/FLUX.2-klein-base-4B \
  --num-samples "${TRAJ_SAMPLES}" --batch-size "${TRAJ_BS}" \
  --steps 24 --guidance 4.0 --max-inner-std 1.8 --resume ${EXTRA_FLAGS:+--text-encoder-8bit}

echo "=== [Stage 3/3] 4-Step Student Distillation on FLUX.2-klein-4B (${DISTILL_STEPS} steps, rank=${RANK}) ==="
python scripts/flux2_pixel/train_flux2_4step_distill.py \
  --traj-dir "${OUT_ROOT}/stage2_trajectories" \
  --data-dir "${DATA_DIR}" \
  --out "${OUT_ROOT}/stage3_student_4step" \
  --model-id black-forest-labs/FLUX.2-klein-4B \
  --resolution 512 \
  --steps "${DISTILL_STEPS}" \
  --batch-size "${DISTILL_BS}" --grad-accum "${DISTILL_GA}" \
  --lr 5e-5 --warmup-steps 100 --rank "${RANK}" --alpha "${RANK}" --ema-decay 0.995 \
  --w-traj 1.0 --w-rollout 0.35 --w-grid 0.35 --w-gt 0.15 --rollout-start-step 200 \
  --save-every 500 --val-every 250 --val-samples 16 --resume ${EXTRA_FLAGS}

echo "=== ALL 3 STAGES COMPLETE! ==="
echo "Teacher (24-step base-4B): ${OUT_ROOT}/stage1_teacher_base4b/lora_ema_latest"
echo "Student (4-step klein-4B): ${OUT_ROOT}/stage3_student_4step/lora_student_4step_latest"
