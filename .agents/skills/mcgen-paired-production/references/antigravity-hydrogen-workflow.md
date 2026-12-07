# Antigravity Hydrogen 并发盲标与审计工作流（`Model="flash"`）

本工作流专门用于：
1. **数据清洗与纯 MC 盲标重写**（如修复 `HDRepair` 重灾区批次，彻底消除 HD 细节幻觉）；
2. **分层随机抽样质量审计**（在训练或发布前量化全池缺陷率与置信区间）。

> **致命避坑**：在 Antigravity 调用 `invoke_subagent` 做看图任务时，**必须显式传 `Model="flash"`**（对应 Hydrogen 强视觉模型），**绝对禁止传 `Model="flash_lite"`**（实测会跳过看图并将 100% 样本误放为 `clean`）。

---

## 第一步：确定性预扫描（0 Token 成本）

先用脚本一键筛出全部像素硬缺陷、元描述泄露、中英漏名词、名称矛盾和 Alpha 孔洞冲突：

```bash
python work/antigravity_batch_kit.py scan \
  --manifest <dataset_pairs.jsonl> \
  --root <dataset_root> \
  --out work/scan_report.json
```

## 第二步：金丝雀校准（开大批量前必做，仅 1–2 张图）

1. 准备 6–8 条已知真值样本（至少包含 3 条 `clean` + 3 条不同类型 `major`），用 `pack-pair-audit` 或 `pack-blind-mc` 打出 2 张校准拼版。
2. 用 `define_subagent` 注册 `blind_mc_captioner` 或 `pair_caption_auditor`（模板见 [antigravity_hydrogen_auditor.md](../assets/toolkit/mcgen_pipeline/templates/antigravity_hydrogen_auditor.md)）。
3. 派 1 个 `invoke_subagent(..., Model="flash")` 跑校准，再运行：
   ```bash
   python work/antigravity_batch_kit.py grade-canary \
     --truth canary_truth.json \
     --predictions canary_pred.json
   ```
4. 只有返回 `"calibrated": true` 时才放行大批量并发。

## 第三步：打包 4 视角拼版并并发派发 Hydrogen

### 路线 A：纯 MC 盲标重写（推荐用于 T2I 训练集黄金化）
完全隐藏 HD 图，每张拼版含 4 个物品 × 4 视角（灰棋盘格 + 纯白 + 纯黑 + Alpha + 精确像素统计）：

```bash
python work/antigravity_batch_kit.py pack-blind-mc \
  --manifest <target_subset.jsonl> \
  --root <dataset_root> \
  --outdir work/blind_mc_pack \
  --workers 8 \
  --items-per-sheet 4 \
  --skip-failed-sprites
```

- 每个并发 Hydrogen 子 Agent（`Model="flash"`）分配 1 个 `worker_XX/assignment.json`（建议每 worker 16–24 条，即 4–6 张 PNG，单轮看图稳定不退化）。
- 子 Agent 必须对每张 `sheet_XXX.png` 调用 `read_file` 后输出严格 JSON。

### 路线 B：分层随机抽样质量审计（发布前必做）
同时显示 HD + 多底色 MC + 双 Alpha + 现有标注文本：

```bash
python work/antigravity_batch_kit.py pack-pair-audit \
  --manifest <pairs.jsonl> \
  --root <dataset_root> \
  --outdir work/audit_pack \
  --sample 160 \
  --stratify-by group \
  --workers 10 \
  --items-per-sheet 4
```

## 第四步：合并、程序化强校验与主控人工复核

1. 收集所有 worker 输出 JSON，运行自动化门禁：
   ```bash
   python work/antigravity_batch_kit.py merge-validate \
     --pack-dir work/blind_mc_pack \
     --results work/blind_mc_pack/worker_*_out.json \
     --outdir work/blind_mc_validated
   ```
   - `validated_accepted.jsonl`：全部通过 v3 媒介词、元前缀、中英名词、Alpha 孔洞、名称极性校验的干净记录；
   - `rejected_for_retry.jsonl`：含具体报错原因，仅对这极少数条目定向重试。
2. **主控二次看图复核**：
   - 审计模式：主控亲自 `read_file` 复核 **100% 的 `major` 项** + **至少 20 条随机 `clean` 项**，确认精确率与零严重漏检后，写入 `stratified_audit.json` 作为 `batch_release.py` 发布凭证。
   - 盲标重写模式：主控随机抽查 3–5% 拼版核对命名与描述质量，确认无误后再重建训练集（如 `prepare_t2i_dataset.py`）。
