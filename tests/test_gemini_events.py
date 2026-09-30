"""Gemini provider 事件常量回归测试。"""

from gateway.providers import gemini


def test_gemini_provider_exports_chunk_types_used_by_streaming_paths():
    """流式/非流式分支使用的 CHUNK_* 常量必须在模块导入时可用。"""
    assert gemini.CHUNK_CONTENT == "content"
    assert gemini.CHUNK_REASONING == "reasoning"
    assert gemini.CHUNK_IMAGES == "images"
    assert gemini.CHUNK_TOOL_CALLS == "tool_calls"
