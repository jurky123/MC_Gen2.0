# 总协调者运行检查单（v2）

生产或清洗任何批次前，主控必须依次完成以下 6 项门禁：

1. **像素硬质检前置**：对所有候选 16×16 MC 先跑 `python -m mcgen_pipeline audit-sprites`（或 `work/batch_selector.py`），自动剔除单色剪影（`colors <= 2`）、非像素模糊图（`colors >= 60`）、重度半透明雾边（`semi >= 10`）以及像素/结构重复项；**严禁按去色名称杀掉不同设计**。
2. **模型金丝雀校准**：任何新接入的视觉工作者（Antigravity Hydrogen `Model="flash"` 或外部聊天会话）开工前，必须先通过 6–8 条黄金金丝雀校准（`grade-canary`: `major_recall >= 0.85`、`major_precision >= 0.75`、零全放行），严禁使用 `flash_lite` 或低推理档看图。
3. **纯 MC 盲标隔离**：`mc_to_hd` 路线先在**完全不看 HD** 的 4 视角多底色卡（灰格+白底+黑底+Alpha+像素统计）上定稿 `name_en/zh` 与 `mc_annotation_en/zh`（12–40 词，严禁凑字数）并锁定；生成 HD 后，`pair_review` 只负责写 HD 实图精标、连续轮廓验收和六项一致性检查，不看着 HD 重写 MC 描述。
4. **单写者与原子对账**：所有写入/接收必须由主控串行执行；租约过期标记 `needs_reconcile` 后先对账再释放；工具拒绝终态归档不改词重提；重大质量问题最多一次 `_R1` 修订。
5. **全量确定性门禁**：发布前运行 `work/batch_release.py --check`（自动校对 `CONTINUOUS_POLICY_VERSIONS`、元数据零泄露、中英名词一致、Alpha 孔洞零矛盾、名称与描述零冲突、原生尺寸/SHA 完整）。
6. **发布前独立分层抽检**：由主控（或更强视觉模型）对最终通过集做 **5%–10%（至少 30 条）分层随机看图抽检**，记录抽检误差估计并在严重错误率 `> 3%` 时先定向清洗，再打不可变 Release 与 ZIP CRC 校验。
