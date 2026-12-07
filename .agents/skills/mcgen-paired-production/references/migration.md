# 跨机器安装与队列迁移指引（v2）

## 1. 安装 Skill

- **Antigravity（本机全局）**：解压放入 `~/.gemini/config/skills/mcgen-paired-production/`；
- **Antigravity（随项目共享）**：放入 `<repo>/.agents/skills/mcgen-paired-production/`；
- **Codex**：放入 `~/.codex/skills/mcgen-paired-production/`，重开会话后使用 `$mcgen-paired-production`。

安装 Python 依赖：
```bash
python -m pip install -r assets/toolkit/mcgen_pipeline/requirements.txt
# 如需运行 MCP Shared Hub：
python -m pip install --target work/mcgen_hub_vendor -r assets/toolkit/mcgen_pipeline/requirements-hub.txt
```

## 2. 迁移既有生产队列

将原工作区数据解压到新机器后，运行参数化的 `work/relocate_workspace.py`：

```bash
python work/relocate_workspace.py \
  --batch outputs/<batch_name> \
  --old-root "<旧机器工作区绝对路径>" \
  --root "<新机器工作区绝对路径>"
```

脚本会：
1. 自动备份 `queue.sqlite3` 为 `.before_relocation.sqlite3`；
2. 迁移 `samples`/`tasks` 与工作目录 JSON/JSONL 中的绝对路径并逐文件校验 SHA-256；
3. 完整保留 `task_id`、`claim_token`、`attempt`、`owner` 与 `prompt_sha256`，因此未回传的远端检查点仍可正常导入。

## 3. 安全边界

迁移包与 Skill 严禁包含浏览器配置、登录 Cookie、API Key、代理凭据、`hub_runtime/runtime.json` 或 `endpoint.json`。新机器使用本机已登录工具并重新生成私有 capability secret。
