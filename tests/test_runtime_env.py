# SPDX-License-Identifier: Apache-2.0
"""Runtime HIP/HSA settings applied at plugin load (no GPU needed)."""

import pytest

from vllm_r9700_mod import _runtime_env

pytestmark = pytest.mark.cpu


def test_replaces_known_bad_and_fills_unset():
    env = {"DEBUG_CLR_DEVICE_ORDERING_EDGE": "2"}
    changed = _runtime_env.apply(env)
    assert env == {"DEBUG_CLR_DEVICE_ORDERING_EDGE": "0", "GPU_MAX_HW_QUEUES": "1",
                   "HSA_ENABLE_IPC_MODE_LEGACY": "0"}
    assert {c[0] for c in changed} == set(_runtime_env.SETTINGS)


def test_keeps_other_explicit_values():
    env = {"DEBUG_CLR_DEVICE_ORDERING_EDGE": "1", "GPU_MAX_HW_QUEUES": "8",
           "HSA_ENABLE_IPC_MODE_LEGACY": "0"}
    before = dict(env)
    assert _runtime_env.apply(env) == []
    assert env == before
