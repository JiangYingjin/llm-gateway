"""PROP-090：provider.order 覆盖已由 cfg:route 路由覆盖取代。

新机制（含 TTL、投影跟随）的覆盖见 tests/test_resolver.py。
"""
import pytest

pytest.skip("PROP-090：provider.order/weights 覆盖已由 cfg:route 取代",
            allow_module_level=True)
