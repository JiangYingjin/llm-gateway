"""PROP-090：旧 provider.order schedule/weights 已删除。

新机制见 gateway/dynamic_config.py 的 cfg:route 与 scripts/route.py。
"""
import pytest

pytest.skip("PROP-090：旧 schedule/weights 覆盖已由 cfg:route 取代",
            allow_module_level=True)
