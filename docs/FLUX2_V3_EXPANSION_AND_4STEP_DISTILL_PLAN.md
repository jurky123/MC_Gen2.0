# MC-Gen 2.0 · FLUX.2-klein v3 数据集扩充与 4 步一体化蒸馏规划

> **日期**：2026-12-09  
> **阶段定位**：Phase 1.5（在已跑通的 `FLUX.2-klein-base-4B` Phase 1 v2 基线之上，同步完成 **多倍高质量数据扩充** 与 **原生 4 步蒸馏训练**，实现本机 8GB 显存秒级/成品级 16×16 RGBA 物品生成，并为后续 Phase 2 图生图奠定更强底座）  
> **前置基线**：`flux2-klein-t2i-v2-step3000`（[Hugging Face 权重](https://huggingface.co/datasets/Risposta/MC_Gen/tree/main/checkpoints/flux2-klein-t2i-v2-step3000) · [黄金盲标数据集 `flux2_t2i_items_v2.zip`](https://huggingface.co/datasets/Risposta/MC_Gen/blob/main/data/flux2_t2i_items_v2.zip)）

---

## 1. 背景与实测基线（v2 复盘）

### 1.1 已验证的关键实测数据

基于全量纯 MC 盲标清洗的 `flux2_t2i_items_v2`（4,509 条唯一 16×16 RGBA 物品，4,284 训练 / 225 零泄漏验证，抽检严重错误率 `0/24`，HD 幻觉泄露 `0%`），在非蒸馏基座 `black-forest-labs/FLUX.2-klein-base-4B` 上训练 3,000 步（Rank 32, EMA 0.995）后，服务器验证与本机 RTX 4060 (8GB) 实测结果如下：

| 推理配置（512×512 → 提取 16×16 RGBA） | 评测样本 | 网格纯度 `mean_inner_cell_std` ↓ | 洋红杂边 | 本机 RTX 4060 峰值显存 | 本机单张耗时 | 视觉结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **服务器验证**：`base-4B` + EMA LoRA（24 步 CFG 4.0, `scale=1.0`） | 24 条（16 Val + 8 OOD） | **`0.6718`** | **0** | — | — | 像素网格完全锁死，中英双语与细粒度描述极准 |
| **本机无蒸馏**：`base-4B` + EMA LoRA（24 步 CFG 4.0, `scale=1.0`） | 12 条（6 对照 + 6 新词） | **`0.8080`** | **0** | `3.34 GB` | `44.5s`（`batch=4` 批处理 CFG） | **12/12 模组成品级 16×16**，零杂边 |
| **本机 4 步蒸馏**：`klein-4B` + 同一 LoRA（4 步 CFG 1.0, `scale=1.0`） | 同上 12 条 | `11.2601` | 明显 | `2.54 GB` | **`7.9s`** | 语义准，但蒸馏先验拉向高分像素，边缘出现洋红杂边 |
| **本机 4 步蒸馏调权**：`klein-4B` + 同一 LoRA（4 步 CFG 1.0, `scale=2.0`） | 4 条对照 | `4.7648` | 轻度残边 | `2.54 GB` | **`7.9s`** | 噪声下降 2.4×，但距 `std < 1.0` 仍有结构性差距 |

![本机 RTX 4060 无蒸馏 base-4B 24步实测画廊](images/flux2_v2/base4b_24step_eval.png)

![本机 RTX 4060 4步蒸馏 klein-4B LoRA 权重扫描对照](images/flux2_v2/klein4b_4step_scale_sweep.png)

### 1.2 4 步蒸馏存在差距的精确数学根因

实测检查 `FLUX.2-klein-4B` 的 `FlowMatchEulerDiscreteScheduler` 在 `512×512`（`vae_scale=8`，2×2 打包后 `image_seq_len = 1024`，`channels = 128`）下的真实采样轨迹：

- **经验偏移系数**：`mu = 2.0307`（24 步下为 `1.8878`）
- **4 步蒸馏推理时间步**：`timesteps = [1000.00, 958.09, 883.98, 717.50]`
- **对应噪声水平**：`sigmas = [1.0000, 0.9581, 0.8840, 0.7175, 0.0000]`

**核心诊断**：
1. **最后一步跨度极大**：4 步蒸馏版在第 4 步直接从 `σ₃ = 0.7175` 一步跳到 `σ₄ = 0.0000`（`Δσ = -0.7175`），而非蒸馏 `base-4B` 在 `0.7175` 之后还有整整 10 步精细去噪来把每个 `32×32` 色块压平。
2. **CFG 分布错配**：`base-4B` 上用无引导随机噪声 Flow Matching 训出的 LoRA，没有学会把 `CFG = 4.0` 的语义锐化和精确 `16×16` 网格吸附一次性烘焙进这 4 个离散时间步。

因此，v3 的核心目标非常明确：**扩充高多样性高质量训练语料（解决品类与造型覆盖瓶颈） + 训练流水线原生集成 4 步蒸馏（让 4 步推理直接达到 `base-4B` 24 步同等 `std < 1.0` 成品画质）**。

---

## 2. v3 总体目标与硬验收指标（KPI Gates）

| 维度 | v2 基线（当前） | v3 目标（验收门槛） |
| :--- | :---: | :---: |
| **数据集总规模** | 4,509（纯 Gold） | **25,000 ~ 40,000**（**Tier-A Gold 12K~15K** + **Tier-B Silver 15K~25K**） |
| **Gold 盲标数据错误率** | 0/24 严重错误，0% HD 泄露 | 分层目视抽检（≥ 50 条）严重错误率 **`< 1.0%`**，`0%` HD 泄露 |
| **验证集零泄漏保障** | 225 条 `val_v2` | **完全冻结 `val_v2` 全部 225 条及其 Mod/名称谱系** + 新增 ~275 条扩展验证（共 500 条 `val_v3`） |
| **Teacher 模型（`base-4B`, 24 步 CFG 4.0）** | `std = 0.67`（v2 Val） | `val_v2` & `val_v3` **`mean_inner_cell_std <= 0.70`**，食物/药水/科技/自然/饰品/容器多样性显著提升 |
| **4 步蒸馏 Student（`klein-4B`, 4 步 CFG 1.0, `scale=1.0`）** | `std = 11.26`（未蒸馏适配） | **`mean_inner_cell_std <= 1.20`（目标 `<= 1.00`）**，≥95% 样本零可见洋红杂边，与 24 步 Teacher 语义/美学对齐度 ≥90% |
| **本机 RTX 4060 (8GB) 推理体验** | 无蒸馏 44.5s / 4 步 7.9s | 4 步原精度 bf16 **`<= 8.0s/张`（~2.5 GB 显存）**；可选 FP8/NF4 量化 **`<= 2.0s/张`** |

---

## 3. 第一部分：数据集扩充规划（`flux2_t2i_items_v2` → `v3`）

### 3.1 现有本地与远端语料资产盘点（2026-12-09 实测）

| 语料来源 | 位置 | 原始规模 | 实测可用性 & 纳入策略 |
| :--- | :--- | ---: | :--- |
| **`flux2_t2i_items_v2`** | `data/flux2_t2i_items_v2/` | 4,509 | **100% 纳入 Tier-A Gold 核心**（已完成 Blind-MC v2 重标与质检） |
| **`reference-20261107`**（lossless16） | `data/reference-20261107/` | 1,631 唯一目标 | 去重后纳入 Tier-A 候选（**严格排除 `excluded_true32` 的 500 条真实 32×32，且保留 `test 56` 永不进训练集**） |
| **`minecraft_16x_finetune32`** | `data/processed/minecraft_16x_finetune32/` | 1,498 | 过滤非方块透明物品 + SHA-256 去重后纳入 Tier-A 候选 |
| **`modrinth32`** | `data/processed/modrinth32/` | 10,818 | 过滤原生 16×16 透明物品 + 去重后纳入 Tier-A/B 候选 |
| **`raw/mc_gen`** | `data/raw/mc_gen/` | 31,713 PNG | 校验原生 16×16 透明物品 + 查明来源与去重后择优纳入 |
| **`mc_text2image32_wl`（`type='item'`）** | `data/build/mc_text2image32_wl/` | **552,357** | **核心扩充富矿！** 2,000 条抽样实测：**100.0% 原生 16×16 无损放大、99.9% 含透明通道、97.9% 通过非空检查**；含 `project_id`/`mod_slug` 谱系及 `filename_prompts` / `prompt_views` |
| `mc_text2image32_wl`（`type='block'`） | 同上 | 481,700 | **排除**（不透明方块贴图，留在后续方块专题，不混入透明物品训练） |
| `itch_pixel` / `alucard` / `kaggle` / `kenney` | `data/raw/*` | >2.2M | **排除**（非 Minecraft 物品画风，避免破坏纯正 MC 像素美学） |

### 3.2 防退化铁律（为什么绝不盲目灌入 55 万原始数据）

结合 `PROGRESS.md` 的历史教训与本轮数据诊断，在 `FLUX.2-klein-4B` 这类强预训练基座上微调 LoRA，**数据信噪比与结构多样性远大于绝对条数**：
1. **原始标签噪声高**：`mc_text2image32_wl` 的 `text` 字段多为无信息模板（`a 16x16 pixel art minecraft texture of texture...`），`file_name` 充斥模组自造黑话（如 `stagnant_overthium`、`item_04`），早期 27B VLM 标注（`coarse_annotations`）存在明显幻觉。
2. **严重换色复读（Recolor Spam）**：模组素材中 60% 以上是同一套锭/粉/矿/剑轮廓换 50 种颜色，直接灌入会让模型退化为单一模板。
3. **验证泄漏风险**：必须按 `sha256`、`pHash` 和 `project_id`/`mod_slug` 三重隔离，绝对禁止与冻结的 `val_v2`（225 条）及 `reference-20261107` 历史测试集重叠。

### 3.3 五步确定性漏斗挖掘管线（`scripts/flux2_pixel/mine_v3_candidates.py`）

```mermaid
flowchart TD
    S0["原始候选池: 552K wl-items + 44K modrinth/mc_gen/curated"] --> S1["1. 原生16x16无损还原与像素质检<br/>to_native_16x16 + quality_gate"]
    S1 --> S2["2. 三重去重与泄漏隔离<br/>SHA-256 + pHash + 冻结 val_v2/test 谱系剔除"]
    S2 --> S3["3. 轮廓哈希反换色限流<br/>同轮廓模组内 <=3, 全局 <=8"]
    S3 --> S4["4. 16大物品类别均衡分层抽样<br/>补齐食物/药水/科技/自然/饰品/容器短板"]
    S4 --> TA["Tier-A Gold 候选 (8K~10K)<br/>mcgen-paired-production v2 4视角纯MC盲标"]
    S4 --> TB["Tier-B Silver 广域池 (15K~25K)<br/>严格词法过滤后的干净英文短标签"]
    TA --> V3["合并现有 4,509 v2 Gold -> flux2_t2i_items_v3"]
    TB --> V3
```

**每一步的关键硬规则**：
1. **像素质量门禁**：强制验证严格 `2×2` 无损还原至 `16×16 Straight-RGBA`，丢弃 `fg_pixels < 14`、`colors <= 2`（单色剪影/纯色块）、不透明占比 `>= 95%`（误标为 item 的实心方块）、整张无透明外框或长条动画帧。
2. **三重去重与防泄漏**：计算 `16×16 RGBA` 内容 `SHA-256` + 感知哈希 `dHash`（汉明距离 `<= 2` 合并）+ 严格剔除 `val_v2` 全部 225 条样本及其所属 `project_id`/`mod_slug` 谱系。
3. **轮廓哈希反换色限流（核心降冗余手段）**：对二值前景掩码 `(alpha >= 128)` 计算 `silhouette_hash`，限制**同一模组内完全相同轮廓最多保留 3 条、全局最多保留 8 条**，彻底杜绝“50 种颜色的同一把剑/同一块锭”刷屏。
4. **16 类均衡分层抽样**：基于清洗后的文件名关键词 + 形状特征（长宽比、对角线占比、镂空率、色相分布），将候选均衡分配至 16 大类：
   - 武器刃器 / 工具镐斧 / 护甲头盔 / 弓弩弹药 / 食物饮料 / 药水瓶罐 / 矿石宝石锭 / 科技齿轮红石 / 魔法球杖书卷 / 植物作物种子 / 容器背包箱子 / 灯笼钥匙装饰 / 戒指护符饰品 / 生物蛋玩偶 / 乐器艺术 / 奇特杂项。
5. **双层标注 + 分阶段落地（强烈建议先发 `v3-mini`，验证收益再扩 `v3-full`）**：
   - **里程碑 `v3-mini`（快速闭环验证）**：现有 `4,509` v2 Gold + 新增 **`5,500`** 盲标 Gold（合计 **10,000 Gold**）+ **`10,000`** 清洗 Silver = **20,000 条**。
   - **里程碑 `v3-full`（完整规模）**：合计 **12,000~15,000 Gold**（全量走 `mcgen-paired-production` v2 的 4 视角纯 MC 盲标流程，Hydrogen `model="flash"`，自动剔除破图，最后抽检 50 条）+ **15,000~25,000 Silver**（仅保留无模组黑话、可读英文短词如 `copper wrench`、`blueberry pie`，严格禁止未清洗 VLM 长描述污染）。
   - **混合采样与末期质量退火（Quality Annealing）**：前 75% 训练步采用 **70% Tier-A Gold + 30% Tier-B Silver**；最后 25% 步数退火至 **90% Tier-A Gold + 10% Tier-B Silver**，兼顾广域造型覆盖与极致干净的像素/双语标注质感。

---

## 4. 第二部分：训练时直接集成 4 步蒸馏方案

### 4.1 为什么不能“跳过 Teacher 直接在 `klein-4B` 上跑普通 Flow Matching”？

| 方案 | 原理 | 优缺点评估 | 结论 |
| :--- | :--- | :--- | :---: |
| ❌ **直接对 `klein-4B` 跑普通随机噪声 FM** | 拿 `(随机 z₁, 真实 z₀)` 在 4 步上训速度预测 | 无 CFG 条件下 `E[z₁ - z₀ \| z_t]` 是多模态平均，在 `σ=1.0, 0.958` 会导致边缘发虚、语义变弱，破坏原有 4 步蒸馏几何 | **不作为主方案**（仅可做 30 分钟对照消融） |
| ⚠️ **GAN / LADD 对抗蒸馏** | 额外训练视觉判别器做 4 步对抗匹配 | 超参敏感、易模式塌缩或产生伪像素噪点，双模型+判别器显存大 | **性价比低，暂不采用** |
| ✅ **三阶段一体化：扩充 Teacher → CFG 轨迹耦合缓存 → 4 步 Student 轨迹+网格纯度蒸馏** | 先训稳 `base-4B` v3 Teacher，再自动导出 CFG=4.0 耦合 `(seed, z₀^T)` 缓存，最后专门在 `klein-4B` 的精确 4 步上做耦合轨迹 + 端到端 4 步 Rollout 网格平坦度蒸馏 | **零对抗不稳定、单卡 24GB 即可全流程跑通、同时产出满血 Teacher（兼容 Phase 2 图生图）与 4 步成品 Student（`std < 1.0`）** | **推荐主架构！** |

### 4.2 推荐主架构：三阶段一体化流水线（可一键串行执行）

```mermaid
flowchart TD
    D["flux2_t2i_items_v3<br/>10K~15K Gold + 10K~25K Silver"] --> S1["Stage 1: Teacher LoRA 训练<br/>FLUX.2-klein-base-4B (Rank 64, 6K~8K steps)<br/>质量退火 70/30 -> 90/10"]
    S1 --> T["产物 1: lora_v3_teacher<br/>24步 CFG=4.0, std <= 0.70<br/>同时作为 Phase 2 图生图底座"]
    T --> S2["Stage 2: CFG=4.0 耦合 ODE 轨迹缓存<br/>10,000 多样提示词 (含 OOD 组合词)<br/>自动过滤 inner_cell_std > 1.8 样本 (~2.5 GiB)"]
    S2 --> S3["Stage 3: 4步 Student 蒸馏训练<br/>冻结基座 FLUX.2-klein-4B + Student LoRA (Rank 64)<br/>仅在 sigmas=[1.0, 0.9581, 0.8840, 0.7175] 监督<br/>L_traj + L_rollout + L_grid_flatness + L_gt"]
    S3 --> ST["产物 2: lora_v3_student_4step<br/>4步 CFG=1.0, lora_scale=1.0, std <= 1.00<br/>RTX 4060 7.9s/张 (FP8下 <= 2s/张)"]
```

### 4.3 三阶段核心训练设计细节

#### Stage 1 · 扩充版 Teacher LoRA 训练（`FLUX.2-klein-base-4B`）
- **模型容量升级**：数据扩充 3–6 倍后，LoRA 秩由 `rank=32` 升级为 **`rank=64, alpha=64`**（全部 double + single stream 线性层，权重约 ~385 MB），给予充分容量吸收新类别造型与双语细粒度组合。
- **训练超参**：
  - `resolution = 512`（精确 `32×32` 色块 + `#FF00FF` 抠像编解码）
  - `effective_batch = 16`（如 A100：`bs=4, grad_accum=4`；24GB 卡：`bs=2, grad_accum=8` + `--adam8bit --text-encoder-8bit`）
  - `steps = 6,000`（`v3-mini`）或 `8,000`（`v3-full`），`lr = 1e-4` Cosine + `200` warmup，`ema_decay = 0.997`
  - **两阶段采样退火**：前 75% 步数 `Gold:Silver = 70:30`；后 25% 步数退火至 `90:10`
  - 继续预缓存 VAE latents（orig + 方向安全 hflip），零 VAE 训练开销；每 1,000 步渲染中文字体正常的 `contact_sheet.png` 与 `purity.json`。

#### Stage 2 · 自动 CFG=4.0 耦合 ODE 轨迹缓存（`scripts/flux2_pixel/generate_teacher_trajectories.py`）
- **核心思想（Rectified Flow Coupling + CFG 烘焙）**：
  - 将 Stage 1 的 `lora_v3_teacher`（EMA）融合进 `FLUX.2-klein-base-4B`，以 **`steps=24, guidance_scale=4.0`** 批量采样 **`8,000 ~ 12,000` 条**耦合轨迹。
  - **提示词配方**（防止 4 步蒸馏过拟合训练集、确保零样本 OOD 能力不掉）：
    - `55%` Tier-A Gold 提示词（均衡覆盖 EN short / ZH short / EN detail / ZH detail / combined）
    - `25%` Tier-B Silver 多样化物品短提示词
    - `20%` **合成组合 OOD 提示词**（材质 × 形态 × 发光/装饰 × 中英双语，例如“星光水晶权杖”“蒸汽朋克红石罗盘”等，让 Student 学会在 4 步内直接泛化新概念！）
  - **自动纯度过滤门禁**：生成后实时校验每张 Teacher 输出，自动丢弃 `inner_cell_std > 1.8` 或 `fg_pixels < 12` 的极少数异常样本，确保送入蒸馏的每一对 `(z₁, z₀^T)` 都是刀锋般锐利的 16×16 黄金轨迹。
  - **极致省空间存储**：每个 `512×512` 打包潜变量仅 `1024 × 128 × 2B = 256 KiB`；只需保存 **`(seed, prompt_text, z₀^T)`**（训练时用 `seed` 精确复现 `z₁`），**10,000 条轨迹仅占 `~2.5 GiB` 磁盘**！若额外保存 Teacher ODE 在 `σ = [0.9581, 0.8840, 0.7175]` 的 3 个中间点做分段弦蒸馏，总计也仅 `~10 GiB`。
  - **单卡友好**：解耦 Teacher 生成与 Student 训练，**Stage 3 显存里永远只需要放一个 4B 模型**，单张 24GB 4090/L4 也能丝滑完成全流程！

#### Stage 3 · 4 步 Student 蒸馏训练（`scripts/flux2_pixel/train_flux2_4step_distill.py`）
- **基座与初始化**：冻结官方 4 步蒸馏基座 **`black-forest-labs/FLUX.2-klein-4B`**，挂载可训练 Student LoRA（`rank=64, alpha=64`；默认从零初始化以避免带入 `base-4B` 偏移，亦可做 `lora_v3_teacher` 热启消融）。
- **精确时间步对齐**：只在 `FLUX.2-klein-4B` 真实推理使用的 **4 个离散时间步** 上训练：
  $$\sigma \in \{1.0000,\; 0.9581,\; 0.8840,\; 0.7175\}, \quad \Delta\sigma_k = \sigma_{k+1} - \sigma_k$$
- **三项协同非对抗损失（Total Loss）**：
  1. **耦合轨迹速度蒸馏损失 `L_traj`（主损失，权重 `1.0`）**：
     - 对耦合对 `(z₁, z₀^T)`，在 4 个离散步 `k ∈ {0, 1, 2, 3}` 构造直线插值 `z_k = σ_k z₁ + (1 - σ_k) z₀^T`（或使用缓存的 Teacher ODE 中间状态 `z_k^T` 计算分段弦目标速度 `v_k^* = (z_k^T - z_{k+1}^T) / (σ_k - σ_{k+1})`）。
     - 直线耦合目标 `v^* = z₁ - z₀^T`，用加权 Pseudo-Huber 损失监督，并**给决定最终像素网格的第 4 步（`σ₃ = 0.7175`）赋予 2.0× 权重**（`w = [1.0, 1.0, 1.2, 2.0]`）。
  2. **端到端 4 步 Euler Rollout + 可微 16×16 网格平坦度损失 `L_rollout + L_grid`（权重 `0.35`，核心破局项！）**：
     - 训练后半段（或每步小 batch=1~2）直接用 Student 从 `z₁` 真正跑完 **4 步 Euler 采样** `z₁ → ẑ₁ → ẑ₂ → ẑ₃ → ẑ₀`（前 2–3 步 `no_grad` 或开启 gradient checkpointing，仅反传最后 1–2 步，显存开销极低！）：
       - **终点一致性损失**：`L_end = Huber(ẑ₀, z₀^T)`，彻底消除单步 teacher-forcing 与真实 4 步串联推理之间的误差累积（Exposure Bias）。
       - **可微 16×16 网格平坦度损失（直接优化 `inner_cell_std`！）**：将 `ẑ₀` 经过冻结 VAE 解码得到 `512×512` RGB 图 `x̂`（保留梯度到 `ẑ₀`），直接对每个 `32×32` 格子内部 `20×20` 核区的像素方差施加惩罚：
         $$\mathcal{L}_{\text{grid}}(\hat{x}) = \frac{1}{256} \sum_{i=0}^{15}\sum_{j=0}^{15} \operatorname{Var}\big(\hat{x}_{\text{inner}(i,j)}\big)$$
       - 这一项与 `grid_purity_metrics` 数学同源，**直接强迫第 4 步把每一个 16×16 像素格拍成绝对平色、边界齐整、无洋红晕染**！
  3. **真实 GT 锚定正则 `L_gt`（权重 `0.15`，仅作用于末步 `σ₃ = 0.7175`）**：
     - 混入少量真实 Tier-A Gold 潜变量 `z₀^{GT}` 做低噪声锚定，防止纯蒸馏长期训练带来轻微色彩饱和度漂移。
- **训练预算**：`1,500 ~ 2,500 steps`，`lr = 5e-5` Cosine + `100` warmup，`ema_decay = 0.995`；每 250 步直接用 `Flux2KleinPipeline` 的 **真实 4 步（`steps=4, guidance=1.0`）** 评测 `val_v3` 并记录 `mean_inner_cell_std`。

### 4.4 算力与耗时预算估算

| 阶段 | A100 80GB（单卡） | RTX 4090 / L4 24GB（单卡） | 产出文件 |
| :--- | :---: | :---: | :--- |
| **数据准备（挖掘 + 5.5K~10K 盲标）** | 本机 CPU + Hydrogen API（分片断点续跑） | 同左 | `data/flux2_t2i_items_v3.zip`（~15–30 MiB） |
| **Stage 1 · Teacher LoRA（6K~8K 步）** | ~2.5 ~ 3.5 小时 | ~5 ~ 7 小时（`--adam8bit --text-encoder-8bit`） | `lora_v3_teacher/`（~385 MB） |
| **Stage 2 · 10K Teacher 轨迹生成** | ~20 ~ 30 分钟（`batch=16`） | ~45 ~ 60 分钟（`batch=4`） | `teacher_trajectories_10k.pt`（~2.5 GiB） |
| **Stage 3 · 4 步 Student 蒸馏（2K 步）** | ~30 ~ 45 分钟 | ~1.0 ~ 1.5 小时 | `lora_v3_student_4step/`（~385 MB） |
| **合计 GPU 计算时间** | **~3.5 ~ 5 小时** | **~7 ~ 9.5 小时** | **一套满血 Teacher + 一套 4 步成品 Student** |

---

## 5. 第三部分：工程落地清单与代码模块规划

| 模块 / 脚本 | 状态 | 职责说明 |
| :--- | :---: | :--- |
| `scripts/flux2_pixel/mine_v3_candidates.py` | **待新建** | 从 `mc_text2image32_wl` / `reference-20261107` / `modrinth32` / `minecraft_16x_finetune32` 执行五步漏斗筛选、轮廓哈希去重、16 类分层抽样与防泄漏检查 |
| `scripts/flux2_pixel/prepare_t2i_dataset.py` | **待扩展** | 支持 `v3` 多源构建（合并 `v2` Gold + 新增 Blind-MC Gold 增量 JSONL + Silver 清洗池），写入 `tier` (`gold`/`silver`) 与 `category` 字段，冻结 `val_v2` 谱系 |
| `scripts/flux2_pixel/train_flux2_t2i_lora.py` | **待增强** | ① 支持 `--tier-weights` 与 `--anneal-start-frac` 质量退火采样；② 修复验证画廊中文字体加载（杜绝 `□□□□`）；③ 支持 `--rank 64` |
| `scripts/flux2_pixel/generate_teacher_trajectories.py` | **待新建** | 加载融合后的 `v3_teacher`，按配比生成 8K~12K CFG=4.0 耦合 `(seed, prompt, z₀^T)` 轨迹缓存，自动按 `inner_cell_std <= 1.8` 质检过滤 |
| `scripts/flux2_pixel/train_flux2_4step_distill.py` | **待新建** | 基于 `FLUX.2-klein-4B` 的 4 步固定时间步蒸馏训练脚本（`L_traj + L_rollout + L_grid + L_gt`），支持 `--resume`、EMA 与实时 4 步验证画廊 |
| `scripts/flux2_pixel/infer_local.py` | **已优化 / 可选再升级** | 已支持两阶段低显存、GPU 融合、批处理 CFG、中文字体画廊；后续可追加 `--quant fp8/nf4` 让 4 步 Student 在 RTX 4060 上冲进 **2 秒/张** |
| `notebooks/MC_Gen_FLUX2_Klein_V3_Distill.ipynb` | **待新建** | 云端单卡（A100/4090/Colab）一键跑通 Stage 1 → Stage 2 → Stage 3 并自动推送 Hugging Face 的 Notebook |

---

## 6. 第四部分：分步执行路线图与风险兜底

| 里程碑 | 核心任务 | 退出验收标准（过关再进下一步） |
| :--- | :--- | :--- |
| **M0 · 方案落盘与同步** | 本规划文档定稿 + 推送 GitHub 远端；整理本地 `infer_local.py` 优化代码 | GitHub 远端可见完整规划、实测图与最新本机推理脚本 |
| **M1 · v3 候选池挖掘与质检** | 编写并运行 `mine_v3_candidates.py`，实测产出候选统计报表与 16 类分布可视化 | 0 条泄露到 `val_v2`/`test 56`，换色刷屏比例大幅下降，类别分布均衡 |
| **M2 · `v3-mini` 盲标清洗与打包** | 先用 `mcgen-paired-production` v2 清洗 5,500 条新 Gold + 过滤 10,000 条 Silver，打包 `flux2_t2i_items_v3_mini.zip` 并上传 HF | 50 条分层抽检严重错误 `< 1%`、0% HD 泄露、编解码像素往返准确率 `> 99.98%` |
| **M3 · Stage 1 Teacher 训练** | 云端 GPU 训练 `v3-mini` Teacher LoRA（`base-4B`, Rank 64, 6,000 步） | `val_v2` 不退化（`std <= 0.70`），`val_v3` 新类别（食物/药水/科技/自然等）肉眼显著优于 v2 |
| **M4 · Stage 2+3 四步蒸馏闭环** | 生成 10K CFG=4.0 轨迹缓存，在 `FLUX.2-klein-4B` 上训练 2,000 步 4 步 Student | **4 步推理（`cfg=1.0, scale=1.0`）达成 `mean_inner_cell_std <= 1.20`（目标 `<= 1.00`）**，本机 RTX 4060 实测 ≤8s/张且零杂边 |
| **M5 · 扩量 `v3-full` 与衔接 Phase 2** | 若 M3/M4 收益明确，可按同管线一键扩至 `v3-full`（15K Gold + 25K Silver）；随后以 `v3_teacher` 为基座正式启动 **Phase 2（原生图生图 HD → 16×16 MC）** | 同步发布 `v3_teacher` + `v3_student_4step` 到 Hugging Face 与 GitHub |

### 关键风险与兜底预案
1. **4 步蒸馏若出现轻微细节变软**：优先提高 Stage 3 中 `σ₃ = 0.7175` 权重与 `L_grid` 权重，并开启 Teacher 中间 4 点分段弦目标（Piecewise Chord）替代单一直线插值；仍不够则支持 `steps=6` 或 `8` 轻量档位。
2. **Hydrogen 盲标配额限流**：完全沿用已验证的 `run_workflow` 分片落盘断点续跑机制，先落地 `v3-mini`（+5.5K 约 350 个分片）快速拿结果，再视收益决定是否继续补标到 15K。
3. **Silver 池若轻微稀释细节遵循度**：通过 `val_v2` 的 4 条英文长描述（如四孔蓝陶笛、黑底镂空面具）做硬监控；若出现回落，把退火比例从 `70/30 → 90/10` 收紧到 `80/20 → 95/5`。
