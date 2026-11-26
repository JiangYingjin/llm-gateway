"""请求体体积与图片编码策略的共享常量（单一真值）。

背景（2026-11-26 实测）：
- OpenRouter 对**带 Content-Encoding 的请求**，解压后 body 超过 8,388,608 字节即返回
  413 `Request body exceeds the maximum allowed size of 8388608 bytes`；
  未压缩（identity）请求可到约 30 MiB，32 MiB 才被前端基础设施以 HTML 413 拒绝。
- 因此「请求体压缩」只应作为 ≤8 MiB 时的带宽优化；超过 8 MiB 必须走 identity，
  不能靠压缩扩容。

图片策略：
- 4K 永远不进入请求体：长边硬上限 2048。
- 按最后出现轮次分级：hot（当前轮）保质量，warm 次之，history 激进压缩。
"""

from __future__ import annotations

import os


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


# ── 上游请求体上限（OpenRouter 实测边界）────────────────────────────────
OPENROUTER_COMPRESSED_BODY_LIMIT = 8 * 1024 * 1024   # 压缩请求解压后 > 8 MiB → 413
OPENROUTER_RAW_BODY_LIMIT = 30 * 1024 * 1024          # identity 实测 30 MiB 可过；32 MiB 是前端墙

# ── 图片分辨率硬限 ────────────────────────────────────────────────────
MAX_IMAGE_SIDE = _env_int("LLM_IMAGE_MAX_SIDE", 2048)

# ── 图片预算（body 字节）──────────────────────────────────────────────
IMAGE_BUDGET_TRIGGER_BYTES = _env_int("LLM_IMAGE_BUDGET_TRIGGER_BYTES", 5 * 1024 * 1024)
IMAGE_BUDGET_TARGET_BYTES = _env_int("LLM_IMAGE_BUDGET_TARGET_BYTES", 5 * 1024 * 1024)

# 当前轮新图：保 2048/q88，单图上限 2 MiB；总量硬顶 8 MiB（保证还能走压缩通道）。
HOT_IMAGE_MAX_BYTES = _env_int("LLM_IMAGE_HOT_MAX_BYTES", 2 * 1024 * 1024)
HOT_IMAGE_TOTAL_CAP_BYTES = _env_int("LLM_IMAGE_HOT_TOTAL_CAP_BYTES", 8 * 1024 * 1024)

# 上一轮图片：1568/q82，单图上限 800 KiB。
WARM_IMAGE_MAX_BYTES = _env_int("LLM_IMAGE_WARM_MAX_BYTES", 800 * 1024)

# 历史图片：1024/q70 起步，单图上限 250 KiB；预算不足时继续降档。
HISTORY_IMAGE_MAX_BYTES = _env_int("LLM_IMAGE_HISTORY_MAX_BYTES", 250 * 1024)
HISTORY_IMAGE_MIN_CHARS = _env_int("LLM_IMAGE_HISTORY_MIN_CHARS", 16 * 1024)
