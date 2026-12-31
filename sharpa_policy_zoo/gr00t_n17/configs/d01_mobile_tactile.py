# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""GR00T modality config file for the D01 mobile tactile track, passed as --modality-config-path."""

from sharpa_policy_zoo.gr00t_n17.hub_offline import skip_offline_mistral_check
from sharpa_policy_zoo.gr00t_n17.modality import register

# Every training rank imports this file before it builds the model and its tokenizer.
skip_offline_mistral_check()
register("mobile_tactile")
