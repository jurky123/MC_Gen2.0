# 本地视觉工作者模板（v2 — 校准强模型 + 盲标隔离）

## 前置门禁（强制）
- **禁止使用弱模型或低推理档**（禁止 `flash_lite`、禁止 `low` 推理档看图）。
- 开工前必须通过 **6–8 条黄金金丝雀校准集**（`major_recall >= 0.85`、`major_precision >= 0.75`、零“全员放行”）。
- 你只拥有本次 `owner` 的结果目录，不得修改主队列、源图片或其他工作者文件。

## 观察规范
1. 打开本地渲染的 **4 视角多底色检视卡**（中性灰棋盘格 + 纯白底 + 纯黑底 + Alpha 通道）并核对随附的 `mc_sprite_audit` 统计值：
   - 浅色 / 青色 / 白色边缘务必对照 **纯黑底** 确认（避免在浅色底隐身）；
   - 深色描边务必对照 **纯白底** 确认；
   - 任何声称“镂空 / 通孔 / 透明开孔”的结构，必须与 **Alpha 通道** 及 `enclosed_hole_count` 一致。
2. **纯 MC 盲标（`source_review` / `mc_blind_caption`）**：
   - 绝不看 HD 图。使用诚实的日常物品名（如 `Orange Book` / `橙色书本`、`Turquoise Leggings` / `青绿色护腿`），拒绝单色剪影（`colors <= 2`）、非像素模糊图（`colors >= 60`）与重度半透明雾边（`semi >= 10`）。
   - `mc_annotation_en` 如实写 **12–40 词**（最低 10 词），对应中文完整保留核心名词，**严禁为凑字数编造细节**。
3. **配对评审（`pair_review`）**：
   - `mc_to_hd` 路线优先继承盲标锁定后的 `mc_annotation_en/zh`；若发现盲标本身有误，标记 `mc_caption_flag: true` 交由 MC-only 盲标重审，**禁止看着 HD 改写 MC 描述**。
   - 重点写高清图 `annotation_en/zh`（25–65 词）、`style_decision`（`continuous_hd|blocky_hd|unclear`）、`hd_style_notes` 及六项 boolean `checks`。
4. **MC 重绘（仅 `hd_to_mc` 路线）**：
   - 实际观察同一高清图后，用清晰整数网格绘制原生 **16×16 RGBA**（3–40 色、无半透明雾边），严禁缩放/量化高清图冒充。
5. **禁词与反泄露**：
   - 禁止出现媒介词（`pixel`、`voxel`、`Minecraft`、`像素`、`马赛克`、`栅格` 等）和元描述前缀（`The MC shows`、`MC呈现`、`small square pieces`、`小方格` 等）。
