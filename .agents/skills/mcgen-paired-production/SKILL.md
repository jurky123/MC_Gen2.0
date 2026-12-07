---
name: mcgen-paired-production
description: >-
  Use when producing, auditing, cleaning, or re-captioning deduplicated Minecraft 16x16 RGBA
  and native >=1024 HD paired training data for MC_Gen. Supports deterministic pixel quality gates,
  blind-MC caption isolation, Antigravity Hydrogen (Model="flash") batch workflows, and the
  SQLite + MCP Shared Task Hub. Do not use for unrelated one-off image generation.
---

# MC_Gen 配对数据生产与质检指南（v2 / `continuous-object-v3`）

先读工作区 `AGENTS.md`、`HANDOFF.md`（若存在）及当前批次的 SQLite 状态。本 Skill 采用**“像素硬质检前置 + 纯 MC 盲标隔离 + 金丝雀校准 + 分层抽检”**四道防线，从源头根除 HD 幻觉泄露、青蓝底隐身误判、去色名误杀和弱模型放水问题。

## 工具安装与验证

- 新工作区安装工具包：`python <skill>/scripts/install_tools.py --workspace <root>`（默认不覆盖既有队列与数据；仅升级核心库可加 `--upgrade-core`）。
- 依赖：Python 3.10+、`Pillow`、`numpy`（MCP Hub 另需 `mcp`、`uvicorn`、`starlette`）。
- 端到端健康检查：`python -m mcgen_pipeline.smoke_test`（纯合成 fixture，零模型调用，确认 6 大核心检查全通过）。
- 核心契约与 CLI：[CONTRACT.md](assets/toolkit/mcgen_pipeline/CONTRACT.md)。

## 六条铁律（所有运行环境强制生效）

1. **严格原生尺寸与参考配方**：MC 域严格原生 `16×16 RGBA`（item_icon）；HD 域严格原生方形 `≥1024×1024`（item_icon 必须 `RGBA`）；`mc_to_hd` 默认参考为 `NN896-margin64-premultiplied-Gaussian16-RGBA1024`（r16）。禁止缩图伪装 MC 或拼图裁切伪装 HD。
2. **像素硬质检前置**：所有候选 MC16 进入人工/模型看图前，必须先过 `mc_sprite_audit`（自动剔除 `colors <= 2` 单色剪影、`colors >= 60` 双线性模糊非像素图、`semi >= 10` 重度半透明雾边、`fg < 12` 退化图）。
3. **纯 MC 盲标与 HD 物理隔离**：
   - `mc_to_hd` 路线的 `name_en/zh` 与 `mc_annotation_en/zh` 必须在**完全不显示 HD 图**的 4 视角多底色卡（中性灰棋盘格 + 纯白底 + 纯黑底 + Alpha + 像素统计）上定稿并锁定（`blind_mc_verified=true`）。
   - `pair_review` 阶段自动继承已锁定的盲标 MC 描述，只写 HD 实图描述与连续轮廓验收；若发现盲标本身有误，仅打标 `mc_caption_flag=true` 退回 MC-only 盲标重审，**严禁看着 HD 改写 MC 描述**。
4. **如实精简，严禁凑字数与泄露**：
   - 取消旧版 25 词强制注水门槛；`mc_annotation_en` 如实写 **12–40 词**（最低 10 词），`annotation_en` 写 **25–65 词**（最低 20 词），中文完整保留所有核心名词。
   - 严禁媒介词（`pixel`、`voxel`、`Minecraft`、`像素`、`马赛克`、`栅格`）和元描述前缀（`The MC shows`、`MC呈现`、`small square pieces`、`小方格`）。
   - 任何“通孔 / 镂空”描述必须与 `alpha_audit` 零冲突；瓶罐含液体时严禁命名 `"Empty"`。
5. **诚实命名，严禁按去色名称去重**：去重仅依赖 `source_row`、`visible_rgba_sha256`（清零透明 RGB）和 `palette_structure_sha256`（调色板结构哈希），**绝不剥离颜色词去重物品名**（避免逼出 `"Rounded Orb"` 等怪异名称）。
6. **模型校准 + 分层抽检才允许发布**：
   - 视觉任务**严禁使用 `flash_lite` 或低推理档（`low`）**。开工前须通过 6–8 条黄金金丝雀校准（`grade-canary`：`major_recall >= 0.85`、`major_precision >= 0.75`、零全员放行）。
   - 发布前必须由主控运行 `work/batch_release.py --check` 并完成 **5%–10% 分层独立实图抽检**（严重错误率 `<= 3%` 才可发布不可变 Release + ZIP CRC）。

## 按场景选择执行路径

| 场景 | 推荐路线 | 详细指引 |
| :--- | :--- | :--- |
| **清洗 / 盲标重写 / 抽样审计既有数据集** | Antigravity Hydrogen（`Model="flash"`）+ `work/antigravity_batch_kit.py` | [Antigravity Hydrogen 工作流](references/antigravity-hydrogen-workflow.md) |
| **新建批次选样、MC→HD / HD→MC 生产** | `work/batch_selector.py` + SQLite Queue + MCP Shared Hub / 本地评审 | [共享任务 Hub 协议](references/shared-task-hub.md) |
| **查阅所有质检阈值、反幻觉与校准标准** | `mcgen_pipeline/quality_gate.py` & `prompt_policy.py` | [质量门禁与校准规范](references/quality-gates.md) |
| **跨机器迁移或接续现有队列** | `work/relocate_workspace.py --batch <dir> --old-root <old>` | [跨机器迁移指引](references/migration.md) |

## 常用快捷命令

```bash
# 1. 全量确定性扫描（像素质量 + 文本泄露 + Alpha 孔洞冲突 + 中英名词一致）
python work/antigravity_batch_kit.py scan --manifest <pairs.jsonl> --root <data_root> --out scan_report.json

# 2. 打包纯 MC 盲标拼版（不显示 HD，4 视角多底色，供 Hydrogen Model="flash" 并发重写）
python work/antigravity_batch_kit.py pack-blind-mc --manifest <pairs.jsonl> --root <data_root> --outdir work/blind_mc_pack --workers 8 --skip-failed-sprites

# 3. 合并并强制校对 Hydrogen 产出
python work/antigravity_batch_kit.py merge-validate --pack-dir work/blind_mc_pack --results work/blind_mc_pack/worker_*_out.json --outdir work/blind_mc_validated

# 4. 生产批次发布前门禁校验
python work/batch_release.py --batch outputs/<batch_name> --check --audit-receipt outputs/<batch_name>/stratified_audit.json
```
