# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Load GR00T's hub-named Cosmos-Reason2 tokenizer from the local Hugging Face cache when HF_HUB_OFFLINE=1.

transformers 4.57 queries the Hub for every hub-named tokenizer with a large vocabulary to detect Mistral base
models, and that query raises in offline mode even when all files are cached. The Qwen3-VL tokenizer of
Cosmos-Reason2 is not a Mistral tokenizer, so the query is skipped offline.
"""

from __future__ import annotations

import os


def skip_offline_mistral_check() -> None:
    """Make tokenizer loading skip the Hub's Mistral detection for hub-named tokenizers while offline."""
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase

    original = PreTrainedTokenizerBase._patch_mistral_regex.__func__
    if getattr(original, "skips_offline_hub_query", False):
        return

    def patch_mistral_regex(cls, tokenizer, pretrained_model_name_or_path, *args, _is_local=False, **kwargs):
        if os.environ.get("HF_HUB_OFFLINE") == "1" and not _is_local:
            return tokenizer
        return original(cls, tokenizer, pretrained_model_name_or_path, *args, _is_local=_is_local, **kwargs)

    patch_mistral_regex.skips_offline_hub_query = True
    PreTrainedTokenizerBase._patch_mistral_regex = classmethod(patch_mistral_regex)
