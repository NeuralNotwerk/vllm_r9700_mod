# SPDX-License-Identifier: Apache-2.0
import pytest


def _rdna4_gpu() -> bool:
    try:
        import torch

        if not (torch.cuda.is_available() and torch.version.hip):
            return False
        arch = torch.cuda.get_device_properties(0).gcnArchName
        return arch.startswith("gfx120")
    except Exception:
        return False


def pytest_configure(config):
    config.addinivalue_line("markers", "cpu: runs without a GPU")


def pytest_collection_modifyitems(config, items):
    if _rdna4_gpu():
        return
    skip = pytest.mark.skip(reason="needs a ROCm RDNA4 (gfx1200/gfx1201) GPU")
    for item in items:
        if item.get_closest_marker("cpu") is None:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def plugins_loaded():
    from vllm.plugins import load_general_plugins

    load_general_plugins()
