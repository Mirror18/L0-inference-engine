# L0 推理引擎 · CLI 参考

> 入口：`python cli.py`（仓库根目录），由 `cli.py:main()` 解析子命令。

## 命令总览

| 命令 | 作用 |
|---|---|
| `python cli.py check` | 检查依赖与模型文件齐备 |
| `python cli.py serve` | 启动 OpenAI 兼容 HTTP 服务 |

## `check`

```bash
python cli.py check [--model models/Qwen3-0.6B]
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--model` | `models/Qwen3-0.6B` | 模型目录 |

检查项：`config.json` 可解析且 `model_type="qwen3"`；`model.safetensors` 存在且含 311 个张量；
`tokenizer.json` 可加载且词表 ≤ `vocab_size`；`tokenizer_config.json` 含 `chat_template`；
`torch.cuda.is_available()` 为真；`torch` / `triton` 可 import。
输出模型结构、张量数、版本信息；通过打印 `[OK] P1 依赖与模型就绪`，失败打印 `[FAIL]` 到 stderr。

退出码：`0` 通过，`1` 检查未通过（缺权重、无 CUDA 等）。

## `serve`

```bash
python cli.py serve --host 127.0.0.1 --port 8000 --model models/Qwen3-0.6B
```

| 参数 | 默认 | 必填 | 说明 |
|---|---|---|---|
| `--host` | `127.0.0.1` | 否 | 监听地址 |
| `--port` | `8000` | 否 | 监听端口 |
| `--model` | 无 | **是** | 模型目录路径 |

启动流程：加载模型到 `cuda`（无 CUDA 时回退 `cpu`）→ 加载 tokenizer →
`SchedulerConfig.from_env()` 读取调度配置 → 创建 FastAPI 应用并 `uvicorn.run`。
调度参数由此处的环境变量决定，见 [`config.md`](config.md)；接口见 [`api.md`](api.md)。

退出码：正常退出 `0`（`uvicorn` 收到中断信号后）；参数缺失由 `argparse` 返回 `2`。

## 快速验证

```bash
.venv/bin/python cli.py check
.venv/bin/python cli.py serve --host 127.0.0.1 --port 8000 --model models/Qwen3-0.6B
curl -s http://127.0.0.1:8000/healthz
```
