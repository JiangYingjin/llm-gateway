import json
import os
import statistics
import sys
import time

import requests

if "pytest" in sys.modules and not os.environ.get("SF_KEY"):
    import pytest
    pytest.skip("SiliconFlow benchmark 需要 SF_KEY", allow_module_level=True)

KEY = os.environ.get("SF_KEY", "")
BASE = "https://api.siliconflow.cn/v1/chat/completions"
MODEL = "deepseek-ai/DeepSeek-V4-Flash"

HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {KEY}",
}

LONG_PROMPT = (
    "请详细解释 Transformer 架构中的多头注意力机制（Multi-Head Attention），"
    "包括其动机、Q/K/V 的计算方式、缩放点积注意力公式、多头拼接与线性投影，"
    "以及它与单头注意力相比的优势。同时说明为什么需要位置编码（Positional "
    "Encoding），并比较绝对位置编码与 RoPE 相对位置编码的异同。请分点阐述，"
    "给出数学公式，并尽量深入和完整。"
    * 6
)


def bench(prompt, max_tokens, rounds=5, enable_thinking=True):
    rows = []
    failures = []
    for i in range(rounds):
        payload = {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "max_tokens": max_tokens,
        }
        if not enable_thinking:
            payload["enable_thinking"] = False

        t0 = time.time()
        try:
            resp = requests.post(
                BASE, headers=HEADERS, json=payload, stream=True, timeout=(10, 45)
            )
            resp.raise_for_status()
        except Exception as e:
            failures.append((i + 1, f"request: {e!r}"))
            time.sleep(2)
            continue

        first_chunk_t = None
        first_content_t = None
        last_chunk_t = None
        content_chars = 0
        reasoning_chars = 0
        usage = None
        n_chunks = 0

        try:
            buf = b""
            done = False
            for chunk in resp.iter_content(chunk_size=None):
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.decode("utf-8", errors="replace").rstrip("\r")
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done = True
                        break
                    obj = json.loads(data)
                    now = time.time()
                    if first_chunk_t is None:
                        first_chunk_t = now
                    last_chunk_t = now
                    n_chunks += 1
                    choices = obj.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        c = delta.get("content")
                        r = delta.get("reasoning_content")
                        if c:
                            if first_content_t is None:
                                first_content_t = now
                            content_chars += len(c)
                        if r:
                            reasoning_chars += len(r)
                    if obj.get("usage"):
                        usage = obj["usage"]
                if done:
                    break
        except Exception as e:
            failures.append((i + 1, f"stream: {e!r}"))
            time.sleep(2)
            continue
        finally:
            resp.close()

        end_t = time.time()

        tot_comp = (usage or {}).get("completion_tokens")
        reasoning_toks = ((usage or {}).get("completion_tokens_details") or {}).get(
            "reasoning_tokens"
        )
        content_toks = (tot_comp - reasoning_toks) if (tot_comp is not None and reasoning_toks is not None) else None

        gen_t = (last_chunk_t - first_chunk_t) if first_chunk_t else None
        tps_total = (tot_comp / gen_t) if (tot_comp and gen_t) else None
        tps_content = (content_toks / gen_t) if (content_toks and gen_t) else None

        rows.append(
            {
                "round": i + 1,
                "ttft_chunk_ms": round((first_chunk_t - t0) * 1000, 1),
                "ttft_content_ms": round((first_content_t - t0) * 1000, 1)
                if first_content_t
                else None,
                "e2e_s": round(end_t - t0, 3),
                "gen_s": round(gen_t, 3) if gen_t else None,
                "comp_toks": tot_comp,
                "reason_toks": reasoning_toks,
                "content_toks": content_toks,
                "tps_total": round(tps_total, 1) if tps_total else None,
                "tps_content": round(tps_content, 1) if tps_content else None,
                "chunks": n_chunks,
            }
        )
        time.sleep(2)
    return rows, failures


def stat(rows, field):
    vals = [r[field] for r in rows if r.get(field) is not None]
    if not vals:
        return "-"
    return f"{statistics.mean(vals):.2f}±{statistics.stdev(vals):.2f} (min {min(vals):.2f}, max {max(vals):.2f})"


def report(name, rows, failures):
    print("=" * 78, flush=True)
    print(f"# {name}  ({len(rows)} rounds)", flush=True)
    print("=" * 78, flush=True)
    for r in rows:
        print(
            f"  r{r['round']}: TTFT(chunk)={r['ttft_chunk_ms']:>7}ms "
            f"TTFT(content)={str(r['ttft_content_ms']):>7}ms "
            f"e2e={r['e2e_s']:>6}s gen={str(r['gen_s']):>6}s "
            f"comp={r['comp_toks']} reason={r['reason_toks']} "
            f"TPS(total)={str(r['tps_total']):>6} TPS(content)={str(r['tps_content']):>6}"
        )
    print("  --- aggregates ---", flush=True)
    print(f"  TTFT(chunk) ms   : {stat(rows, 'ttft_chunk_ms')}", flush=True)
    print(f"  TTFT(content) ms : {stat(rows, 'ttft_content_ms')}", flush=True)
    print(f"  e2e s            : {stat(rows, 'e2e_s')}", flush=True)
    print(f"  gen s            : {stat(rows, 'gen_s')}", flush=True)
    print(f"  comp toks        : {stat(rows, 'comp_toks')}", flush=True)
    print(f"  reason toks      : {stat(rows, 'reason_toks')}", flush=True)
    print(f"  TPS(total)       : {stat(rows, 'tps_total')}", flush=True)
    print(f"  TPS(content)     : {stat(rows, 'tps_content')}", flush=True)
    if failures:
        print(f"  [failures] {failures}", flush=True)
    print(flush=True)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 5

    if which in ("short", "all"):
        rows, fails = bench("你好，请用三句话介绍你自己。", 200, rounds)
        report(f"短 prompt + max_tokens=200（思考开）", rows, fails)
    if which in ("long", "all"):
        rows, fails = bench("你好，请用三句话介绍你自己。", 2000, rounds)
        report(f"短 prompt + max_tokens=2000（思考开，测长输出稳态 TPS）", rows, fails)
    if which in ("bigprompt", "all"):
        rows, fails = bench(LONG_PROMPT, 800, rounds)
        report(f"长 prompt(~{len(LONG_PROMPT)}字) + max_tokens=800（思考开）", rows, fails)
    if which in ("nothink", "all"):
        rows, fails = bench("你好，请用三句话介绍你自己。", 500, rounds, enable_thinking=False)
        report(f"短 prompt + max_tokens=500（enable_thinking=false 对照）", rows, fails)
