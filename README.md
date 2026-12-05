# LLM Gateway — 多上游路由、故障切换与成本审计

一个 OpenAI 兼容的自托管网关：把多个上游与多种协议收在一个入口后面，按顺序路由、失败自动切换，并把每次请求的用量与成本落库。

## 它解决什么问题

- **上游不可靠**：限流、配额耗尽、区域故障是常态；客户端不应该自己实现重试与切换；
- **协议不统一**：Chat Completions、Responses、Anthropic Messages、Images 各有各的形状，接一套就要改一次客户端；
- **成本不透明**：请求打到了哪个上游、用了多少 token、花了多少钱，事后无从核对。

网关把「选哪个上游、失败怎么办、这次花了多少」从应用里抽出来，收敛成一层可以观测、可以动态调整的路由。

## 请求生命周期

```text
client ──► /v1/chat/completions | /v1/responses | /v1/images/* | /v1/messages
              │
              ▼
          ModelRouter          端点（一次 HTTP）+ 路由（有序列表）
              │                 · 时段表：白天/夜间不同首选
              │                 · 变体：reasoning effort
              ▼
        RequestExecutor        逐次尝试 + 错误分类 + 健康冷却
              │
      ┌───────┼────────┐
      ▼       ▼        ▼
  upstream A  B        C
      │
      ▼
  usage / cost / latency ──► 日志与指标
```

一次请求会记录每次尝试的上游、终止原因与状态码；失败不会伪装成一次超时。

## 快速开始

需要 Python ≥ 3.11 与 [uv](https://docs.astral.sh/uv/)。

```bash
uv sync
cp .env.example .env          # 填入一个 OpenAI 兼容上游
uv run uvicorn gateway.app:app --host 127.0.0.1 --port 8002

curl -s http://127.0.0.1:8002/v1/models
curl -s http://127.0.0.1:8002/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"demo","messages":[{"role":"user","content":"hi"}]}'
```

公开版提供「单上游最小配置」：一个 `base_url` + 一个 `api_key` 即可跑通；多上游、时段表与冷却策略是可选增强。Redis 用于健康冷却，MySQL 用于用量日志，均可先不接。

## 架构

| 模块 | 位置 | 职责 | 边界 |
|---|---|---|---|
| HTTP 面 | `gateway/app.py` | 路由、鉴权、请求解析 | 不做上游选择 |
| 路由 | `gateway/router.py`、`modelcfg.py` | 端点/路由/变体/别名解析，时段表 | 不发请求 |
| 执行 | `gateway/request_executor.py` | 逐次尝试、错误分类、failover | 不解析业务响应 |
| 协议适配 | `gateway/providers/` | OpenAI Chat / Responses / Images / Anthropic / WS | 不关心路由 |
| 健康 | `gateway/upstream_health.py` | 冷却窗口、刷新时间、恢复 | 只做减法 |
| 观测 | `gateway/logging/` | usage、成本、逐次尝试、流式日志 | 不改变请求结果 |
| 部署 | `pm2/`、`deploy/` | 蓝绿双实例与切流 | 不参与运行时路由 |

### 端点与路由

- **端点（Endpoint）**：一次真实的 HTTP 请求目标（模型名 + base_url + 协议 + 鉴权）；
- **路由（Route）**：一个有序端点列表，顺序即策略；
- **变体（Variant）**：请求期修饰，例如 reasoning effort；
- **别名（Alias）**：兼容旧客户端名，不新增实体。

选路只做一件事：按顺序取第一个健康端点。没有评分、权重或亲和表——顺序就是策略，健康只负责跳过冷却中的端点。

## 关键决策

1. **顺序即策略，不做加权评分**：权重需要持续调参且难以解释；有序列表可以在配置文件里一眼读懂，故障时的行为也确定。
2. **健康过滤只做减法**：冷却中的端点直接跳过，恢复后自然回到原位；点名一个冷却端点会报错，而不是静默改写用户意图。
3. **错误必须分类**：限流、配额、上游 5xx、协议不兼容与客户端错误分别处理；只有可重试的错误才切换，避免把用户请求重复放大。
4. **输出后不再 failover**：流式响应一旦向前端吐出内容，重试会造成重复文本；此时记录失败并终止，由客户端决定。
5. **双协议兼容**：Chat Completions 与 Responses 共用同一套路由与观测，客户端迁移不需要改网关配置。
6. **蓝绿部署**：standby 通过健康检查后再切流，失败直接切回。

## 指标

当前仓库**尚未提供公开 benchmark**。已具备的观测粒度：

- 请求级：上游端点、逐次尝试、终止原因、状态码、首字延迟、总耗时、TPS；
- 用量级：prompt / completion / cached token，按上游定价换算成本；
- 健康级：冷却开始/结束时间、失败原因、恢复时间。

公开版计划补：网关自身 P50/P95 开销、failover 成功率与切换耗时、成本换算误差。在这些数字补齐前，不宣称性能优势。

## 边界与未做

- 不提供托管服务；上游账号、配额与计费由使用者自己承担；
- 不是负载均衡器：不做跨实例共享状态，多副本需要外部会话粘滞或按实例分流；
- 不替代可观测平台：日志落库，但可视化不在本仓库；
- 部分上游依赖特定协议或 OAuth 刷新，公开版只保留通用适配器。

## 文档

- `docs/architecture.md` — 分层与请求生命周期
- `docs/PROP-090-endpoint-route-architecture.md` — 端点与有序路由的设计与取舍
- `docs/operations.md` — 部署、切流、回滚与排障

## License

TBD（发布前补 LICENSE；先完成依赖许可证审计）。
