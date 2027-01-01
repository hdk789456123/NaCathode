"""Keep cold-import checks local to each test module."""

import sys

import pytest


@pytest.fixture(scope="module")
def isolate_backend_imports(request):
    """Keep the cold-import probes from replacing classes in later workflow tests."""
    def affected(name):
        return any(
            name == prefix or name.startswith(f"{prefix}.")
            for prefix in request.module._REBUILT_BACKEND_MODULE_PREFIXES
        )

    original = {name: module for name, module in sys.modules.items() if affected(name)}
    try:
        yield
    finally:
        for name in list(sys.modules):
            if not affected(name):
                continue
            replacement = sys.modules.pop(name)
            parent, _, child = name.rpartition(".")
            package = sys.modules.get(parent)
            if package and vars(package).get(child) is replacement:
                delattr(package, child)
        sys.modules.update(original)
        for name, module in original.items():
            parent, _, child = name.rpartition(".")
            if parent in sys.modules:
                setattr(sys.modules[parent], child, module)
