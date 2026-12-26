# L0 · 控制思考输出（enable_thinking / reasoning_effort）

> 目标：按需关闭或开启 Qwen3 的 `<think>` 思考输出，并获得独立的 `reasoning_content` 字段。
> 协议原理见 [`../explanation/thinking-and-context.md`](../explanation/thinking-and-context.md)。

## 请求字段与优先级

1. `enable_thinking: bool`
2. `chat_template_kwargs: {"enable_thinking": bool}`
3. `reasoning_effort: "none" | "off" | 其它`（`none`/`off` 关闭，其余开启）
4. 都不传：模板默认开启思考

`resolve_enable_thinking()` 按上述顺序取第一个非 `None` 值。

## 关闭思考

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-0.6b","enable_thinking":false,
       "messages":[{"role":"user","content":"用一句话回答：地球围绕什么公转？"}]}'
```

模板在 `add_generation_prompt` 处预填 `<think>\n\n</think>\n\n`，模型直接生成正文，
`choices[0].message.content` 不含思考文本，也不返回 `reasoning_content`。

## 开启思考并拆分两路

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-0.6b","chat_template_kwargs":{"enable_thinking":true},
       "messages":[{"role":"user","content":"12+7 等于多少？"}]}'
```

`api/thinking.py:ThinkTagParser` 把 `<think>...</think>` 拆到 `message.reasoning_content`，
正文留在 `message.content`。流式时标签可跨 token 边界，流结束未闭合的尾部归入 `reasoning_content`。
历史 assistant 消息中的 `<think>…</think>` 会在模板渲染前剥离，避免多轮回放模仿标签。

## Pi 侧控制

Pi 通过 `thinkingLevelMap` 发送 `chat_template_kwargs.enable_thinking`：
`--thinking off` 映射为 `off`（关闭思考），`--thinking medium/high` 映射为对应档位并展示独立 thinking 块。
配置示例见 [`../reference/config.md`](../reference/config.md) 与 [`../how-to/connect-to-pi.md`](connect-to-pi.md)。

## 注意

- 流式 UTF-8 多字节字符跨 token 时暂缓尾部 U+FFFD，避免乱码；
- `stream_options.include_usage=true` 时流式末尾仍会追加 usage chunk，不影响思考拆分。
