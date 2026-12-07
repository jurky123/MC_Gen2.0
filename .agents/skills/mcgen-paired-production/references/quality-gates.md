# 质量门禁、反幻觉与模型校准规范（v2）

本规范针对历史数据集审计发现的 7 类系统性故障制定硬性防线，所有规则已在 `mcgen_pipeline/quality_gate.py` 与 `mcgen_pipeline/prompt_policy.py` 中以代码落地。

## 1. MC16 像素硬质检门禁（`mc_sprite_audit`）

针对 `asset_type = item_icon`（原生 `16×16 RGBA`）默认阈值：

| 指标 | 阈值 | 级别 | 拦截对象 |
| :--- | :--- | :--- | :--- |
| 尺寸与通道 | 必须 `16×16 RGBA` | 硬拒绝 | 非原生缩放图、无透明通道图 |
| 前景像素数 `fg_pixels` | `< 12` | 硬拒绝 | 空图、噪点、极小残片 |
| 前景唯一色数 `unique_rgb_colors` | `< 3` | 硬拒绝 | 单色/双色纯黑或纯色扁平剪影 |
| 前景唯一色数 `unique_rgb_colors` | `>= 60`（软警告 `>= 45`） | 硬拒绝 / 软警告 | 双线性缩小、非像素风摄影/渲染模糊图 |
| 半透明像素数 `semi_transparent_pixels` | `>= 10`（`0 < alpha < 255`） | 硬拒绝 | 重度半透明雾边/抗锯齿模糊贴图 |
| 棋盘格漏孔 `checkerboard_alpha_pinholes` | `>= 6` | 软警告 | 透明抖动/损坏侧壁（需实图人工复核） |

> **去重规则修复**：使用 `visible_rgba_sha256`（清零透明像素 RGB 噪点）+ `palette_structure_sha256`（色板无关结构哈希）精准识别完全重复与纯换色克隆，**彻底移除旧版按“去色英文名”去重逻辑**，让不同设计的书、剑、水瓶、护腿都能诚实命名。

## 2. 4 视角多底色检视卡（彻底解决青/蓝物品隐身 Bug）

旧版使用单一固定天蓝底 `(95, 178, 221)` 导致浅蓝、青绿、浅青色物品（弓、护腿、刷怪蛋、水瓶、骨头）与底色融为一体而被大面积误判。v2 强制统一使用 4 视角卡：
1. **中性灰棋盘格（20× 或 12× 最近邻）**：主视角，还原 16×16 整数网格；
2. **纯白底 `#FFFFFF`**：看清深色轮廓与暗部结构；
3. **纯黑底 `#000000`**：让白色、浅灰、青绿、浅蓝物品边缘清晰凸显；
4. **Alpha 通道掩码（白=不透明，黑=透明）** + 顶部打印精确 `fg` / `colors` / `semi` / `holes` / `bbox` / `hues` 统计。

## 3. 纯 MC 盲标隔离与文本校验（`continuous-object-v3`）

- **盲标隔离**：`mc_to_hd` 路线先看 **Blind-MC 卡（不含 HD）** 写出 `name_en/zh` 与 `mc_annotation_en/zh`，通过校验后锁定 `provenance.blind_mc_verified = true`。下游 `pair_review` 不允许看着 HD 覆写 MC 描述。
- **如实长度（取消 25 词注水陷阱）**：
  - `mc_annotation_en`: 最低 **10 词**（建议 12–40 词）；`mc_annotation_zh`: 最低 **10 汉字**。
  - `annotation_en` (HD): 最低 **20 词**（建议 25–65 词）；`annotation_zh`: 最低 **18 汉字**。
- **五大确定性文本拦截器**：
  1. **媒介词拦截**：禁止 `pixel / pixelated / voxel / mosaic / Minecraft / raster / 像素 / 马赛克 / 栅格 / 点阵` 等。
  2. **元描述与像素委婉语拦截**：禁止 `The MC shows / The image depicts / MC呈现 / MC图标展示 / small square pieces / 小方格 / 小方块拼成` 等。
  3. **中英文核心名词一致**：若英文含 `leggings / boots / helmet / chestplate / sword / pickaxe / bow / shield / bottle / book / compass / hourglass`，中文必须出现对应核心名词，杜绝漏译。
  4. **Alpha 孔洞反事实拦截**：当 `enclosed_hole_count == 0` 时（4 连通算法即使对 1px 斜向环也能准确识别封闭孔），直接拦截 `through-hole / oval hole / open transparent center / hollow interior / 贯穿孔 / 通孔 / 镂空孔`。
  5. **名称-描述极性一致 & HD/MC 抄袭拦截**：拦截 `Empty` 瓶配 `half-full / liquid` 描述；拦截 HD 与 MC 英文词汇 Jaccard 重叠度 `> 0.78`。

## 4. 黄金金丝雀校准与发布前分层抽检

- **模型准入**：严禁 `flash_lite` 或低推理档（`low`）承担任何看图标注或评审。
- **金丝雀校准（`grade-canary`）**：每个视觉工作者开工前须独立评估 6–8 条混合黄金样本（含 clean + HD 泄露 + 认错物品 + 假镂空 + 名称矛盾），必须全部满足：
  - `rubber_stamp_detected == false`
  - `major_recall >= 0.85`
  - `major_precision >= 0.75`
  - `clean_specificity >= 0.75`
- **发布前分层抽检**：完成全批后，按来源/类别分层随机抽取 **5%–10%（至少 30 条）** 由主控或强模型独立复核并落盘 `stratified_audit.json`；当估算 `major_rate > 3%` 时阻断发布并定位重修热点批次。
