# 文字工作者模板（v2）

仅处理指定的文字清单、分类平衡与元数据核对。

- 原始弱提示词、扩写生成意图（`hd_object_description` / `generation_prompt`）、纯 MC 盲标实图描述（`mc_annotation`）与高清实图描述（`annotation`）必须严格分列，永不混用。
- 没有实际看图时，不得填写或修改 `mc_annotation` / `annotation` 或声称视觉复核已完成。
- 命名去重只用于同像素/同结构克隆排查，**严禁按“去色后的物品名词”删除不同设计的常见物品**（例如不同剑、书、水瓶、护腿）。
- 所有文本字段须通过 `prompt_policy.validate_caption`（无媒介词、无 `The MC shows` / `MC呈现` 元前缀）。
