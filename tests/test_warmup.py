# SPDX-License-Identifier: Apache-2.0
"""Warm-up token counts reach every kernel bucket (no GPU needed)."""

import pytest

pytestmark = pytest.mark.cpu


def _bucket(m):
    return 1 << max(0, (m - 1).bit_length())


def test_token_counts_cover_all_buckets():
    from vllm_r9700_mod.warmup import token_counts

    for max_tokens in (1, 7, 2048, 8192, 16384):
        sizes = token_counts(max_tokens)
        assert sizes == sorted(set(sizes)) and sizes[0] >= 1 and sizes[-1] == max_tokens
        # every dense M bucket that can occur is warmed
        assert {_bucket(m) for m in range(1, max_tokens + 1)} <= {_bucket(s) for s in sizes} | {_bucket(max_tokens)}
        # MoE block size changes at rows-per-expert thresholds: 1.5x points cover (2^k, 1.5*2^k]
        for k in range(1, max_tokens.bit_length()):
            if (1 << k) * 3 // 2 <= max_tokens:
                assert (1 << k) * 3 // 2 in sizes


def test_token_counts_include_non_multiples_of_16():
    from vllm_r9700_mod.warmup import token_counts

    sizes = token_counts(8192)
    assert 8191 in sizes and 1023 in sizes and 1024 in sizes
