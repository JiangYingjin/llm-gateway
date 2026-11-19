"""PROP-090：score/choose/权重/亲和路由已删除。

有序计划与投影的覆盖见 tests/test_resolver.py。
"""
import pytest

pytest.skip("PROP-090：score/choose/亲和已删除，改由 resolver 有序计划覆盖",
            allow_module_level=True)
