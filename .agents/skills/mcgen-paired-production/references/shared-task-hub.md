# 共享任务 Hub 协议（v2 — SQLite 单写者 + 多端协作）

用于同一批次、同一 `queue.sqlite3` 的跨会话持续协作（兼容 Antigravity 本地视觉工作者、Codex 子智能体与普通 ChatGPT 聊天）。不使用 ChatGPT Work 派新任务。

## 1. 服务启动与门禁配置

安装 Hub 依赖到私有 vendor 目录（不污染系统 Python）：

```powershell
python -m pip install --target work/mcgen_hub_vendor -r mcgen_pipeline/requirements-hub.txt
powershell -NoProfile -File work/start_mcgen_services_detached.ps1 -Batch outputs/<batch_name> -SpotAuditEvery 100
```

- 启动后默认 `paused=true`，主控确认连接与校准后再显式切换。
- **推荐开启金丝雀强校验门禁**（强制每个新 owner 通过校准才能领取视觉任务）：
  ```powershell
  python work/mcgen_hub.py set-setting --batch outputs/<batch_name> --key require_canary_calibration --value true
  python work/mcgen_hub.py calibrate --batch outputs/<batch_name> --owner <owner> --canary-report <canary_grade.json>
  python work/mcgen_hub.py resume --batch outputs/<batch_name>
  ```
- **抽检断点**：`mcgen_coordinator.py` 支持 `--spot-audit-every N`，每接收 N 条 `pass_minor` 自动将 Hub 切回 `paused=true`，避免未察觉的系统性偏差悄悄扩散数百条。
- 私有 `hub_runtime/runtime.json` 与 `endpoint.json` 含 capability secret，**严禁随 Skill、Git 或数据包分发**。

## 2. 角色与能力

| stage | capabilities | v2 核心职责与防线 |
| :--- | :--- | :--- |
| `source_review` | `image_view` | **纯 MC 盲标**（4 视角多底色卡 + `mc_sprite_audit` + `alpha_audit`）。定稿诚实名称、12–40 词 MC 实图描述与独立 HD 物理重建意图。 |
| `hd` | `image_view`, `image_gen`, `native_upload` | 看声明的 r16 参考图，独立生成原生方形 `>=1024 RGBA` PNG，保留原字节上传。 |
| `mc` | `image_view`, `pixel_draw`, `native_upload` | 仅 `hd_to_mc` 路线：观察同一 HD 后手绘原生 `16×16 RGBA`（须通过 `mc_sprite_audit`）。 |
| `pair_review` | `image_view` | 看 4 视角 HD/MC 对照卡，写 HD 描述、`style_decision`、`hd_style_notes`、六项 boolean `checks`。**`mc_to_hd` 自动锁定继承盲标 MC 描述**，禁止看着 HD 改写 MC。 |
| `remediation_review` | `image_view` | 对历史存量数据补审连续轮廓与无泄露双语精标，不计入新增生产配对数。 |

## 3. 工作者标准调用顺序

1. `status()`：核对当前 `batch_id` 与 `paused`。
2. `claim_tasks(owner, stage, limit, capabilities, batch_id=...)`：使用固定唯一 `owner` 原子领取（`limit` 建议 1–3）。
3. `get_task_images(owner, task_id, claim_token)`：每次只取 1 项并真实查看 4 视角卡与 `mc_sprite_audit`，读取图中 `VISUAL ID`。
4. `submit_observations` / `submit_native` / `submit_refused`：逐项提交到收件箱，由唯一 `mcgen_coordinator.py` 串行校验并 `accept_inbox`。
5. `count=0` 只表示当前无可领任务（暂停、依赖未就绪、其他 owner 持有或待接收），不代表批次完成。

## 4. 本地视觉工作者快捷命令

本地视觉工作者（无需公网隧道）统一使用 `work/local_visual_review.py`：

```powershell
python work/local_visual_review.py claim --stage source_review --db outputs/<batch>/queue.sqlite3 --owner local-blind-a --work work/local_blind_a --limit 6
python work/local_visual_review.py submit --stage source_review --db outputs/<batch>/queue.sqlite3 --owner local-blind-a --work work/local_blind_a --observations work/local_blind_a/obs.json
```
