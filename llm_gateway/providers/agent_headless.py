"""Agent Headless 提供者：与 CLI 共用 main.log / resp.jsonl / agent_headless_runs，并流式返回 SSE。"""

from __future__ import annotations

import os
import time
from typing import Iterator, Tuple

from proj.agents.headless.events import EventProcessor
from proj.agents.headless.mongo_writer import MongoRunLogger
from proj.agents.headless.stream_runner import (
    compute_run_dir,
    make_run_id,
    stream_agent_events,
)
from proj.agents.headless.writers import TeeWriter


class AgentHeadlessProvider:
    """无头 Cursor Agent：与 run.py 共用同一套写 main.log、resp.jsonl、MongoDB agent_headless_runs。"""

    def __init__(self, prompt: str, resume_chat_id: str | None = None):
        self.prompt = prompt
        self.resume_chat_id = resume_chat_id

    def generate(self, config: dict) -> Iterator[Tuple[str, str, dict | None]]:
        """流式生成：写 main.log / resp.jsonl / agent_headless_runs，同时 yield 相同内容给 SSE。"""
        workspace = config.get("workspace", "/www/django")
        home = config.get("home")
        start_time = time.time()
        run_id = make_run_id()
        log_dir, log_path, resp_path, debug_log_path = compute_run_dir(run_id, None)

        mongo_logger = MongoRunLogger(run_id, self.prompt)
        stream_chunks: list[str] = []
        tee = TeeWriter(
            log_path,
            mongo_logger,
            stream_callback=stream_chunks.append,
        )
        resp_file = open(resp_path, "w", encoding="utf-8")
        debug_file = open(debug_log_path, "w", encoding="utf-8")
        processor = EventProcessor(
            debug_file,
            show_full_json=False,
            start_time=start_time,
            log_dir=log_dir,
            out=tee,
        )
        try:
            # 与 CLI 一致的 main.log 头部
            tee.write(
                f"[日志文件]\n  主日志: {log_path}\n  stream: {resp_path}\n  debug: {debug_log_path}\n\n"
            )
            tee.write("\n[User]\n")
            if len(self.prompt) < 128:
                for line in (self.prompt or "").splitlines():
                    tee.write("  " + line + "\n")
            else:
                prompt_path = os.path.join(log_dir, "prompt.md")
                with open(prompt_path, "w", encoding="utf-8") as f:
                    f.write(self.prompt)
                tee.write(f"  用户输入: {os.path.abspath(prompt_path)}\n")
            tee.write("\n")
            if stream_chunks:
                yield ("".join(stream_chunks), "content", None)
                stream_chunks.clear()

            for line_num, (raw_line, ev) in enumerate(
                stream_agent_events(
                    self.prompt,
                    workspace=workspace,
                    resume_chat_id=self.resume_chat_id,
                    home=home,
                ),
                start=1,
            ):
                resp_file.write(raw_line + "\n")
                resp_file.flush()
                processor.process(ev, line_num)
                if stream_chunks:
                    yield ("".join(stream_chunks), "content", None)
                    stream_chunks.clear()
            if stream_chunks:
                yield ("".join(stream_chunks), "content", None)
        finally:
            tee.close()
            resp_file.close()
            debug_file.close()
            try:
                with open(resp_path, "r", encoding="utf-8") as f:
                    resp_content = f.read()
            except OSError:
                resp_content = ""
            mongo_logger.close(resp_content)
