#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# Check out FTP-1 (ftp1-policy) at the pinned commit into .upstream/, apply the D01 patch below and create .venv from
# the checkout's own uv.lock (Python 3.11, torch 2.7.1 cu126), with openpi installed editable and openpi's
# transformers patch applied. The same environment converts the data, trains and serves.
# FTP1_SOURCE_URL may point at a local clone of ftp1-policy. The upstream lock names the Tsinghua PyPI mirror; this script
# changes it to PyPI. SHARPA_BENCH_LOCK_MIRRORS="<original URL prefix>=<mirror URL prefix> ..." then selects a mirror as
# in sharpa_bench.launch. uv still checks every file against the lock's hashes.
set -euo pipefail
cd "$(dirname "$0")"
ftp1_commit="89fa681d6c014cce28300946b7526db808e0b1c1"
export GIT_LFS_SKIP_SMUDGE=1
if [ ! -d .upstream/.git ]; then
    git clone --quiet --filter=blob:none --no-checkout "${FTP1_SOURCE_URL:-https://github.com/michaelyuancb/ftp1-policy.git}" .upstream
fi
git -C .upstream cat-file -e "${ftp1_commit}^{commit}" 2>/dev/null || git -C .upstream fetch --quiet origin "${ftp1_commit}"
git -C .upstream checkout --quiet --force --detach "${ftp1_commit}"
test "$(git -C .upstream rev-parse HEAD)" = "${ftp1_commit}"

# Patch for D01:
# - src/openpi/dataset_zarr.py: when a zarr holds <side>_arm_joints_action, <side>_hand_joints_action and
#   supplementary_joints_action (commanded targets, row t = a[t+1]; see convert_dataset.py), they replace the future
#   measured states as action targets; relative/absolute handling is unchanged. Datasets without them read as upstream.
# - scripts/zarr_compute_norm_stats.py: call config.finalize_config() as the training script does, so
#   --dataset_config_path reaches the data config.
git -C .upstream apply --whitespace=nowarn - <<'PATCH'
diff --git a/scripts/zarr_compute_norm_stats.py b/scripts/zarr_compute_norm_stats.py
index 8563610..9ba4f20 100644
--- a/scripts/zarr_compute_norm_stats.py
+++ b/scripts/zarr_compute_norm_stats.py
@@ -17,6 +17,8 @@ import openpi.training.data_loader as _data_loader


 def main(config: _config.TrainConfig):
+    if hasattr(config, "finalize_config"):  # d01 patch: as zarr_train_ftp1_pytorch.py, apply CLI overrides to `data`
+        config.finalize_config()
     data_config = config.data.create(config.assets_dirs, config.model)
     action_horizon = config.model.action_horizon
     batch_size = config.norm_batch_size
diff --git a/src/openpi/dataset_zarr.py b/src/openpi/dataset_zarr.py
index 3e1c994..7340de8 100644
--- a/src/openpi/dataset_zarr.py
+++ b/src/openpi/dataset_zarr.py
@@ -55,6 +55,11 @@ from openpi.tactile_identity import canonicalize_tactile_sensor_name

 register_codecs()

+# Patch for D01: zarrs may carry <side>_arm_joints_action, <side>_hand_joints_action and
+# supplementary_joints_action = commanded joint targets aligned so that row t holds a[t+1] (the recording's
+# state row i is measured after action row i). When present they replace the future measured states as
+# action targets; relative/absolute handling (action_joint_rep) is applied to them unchanged.
+
 FTP1_GRIPPER_HAND_SLOT_INDEX = 28
 SPLIT_STRATEGY_VERSION = 4

@@ -1436,6 +1441,8 @@ class ZarrDataset(Dataset):

         if f"{hand_side}_arm_joints" in data_key_set:
             action_arm_key = f"{hand_side}_arm_joints"
+            if f"{action_arm_key}_action" in data_key_set:  # d01: commanded targets, see module note
+                action_arm_key = f"{action_arm_key}_action"
             action_arm_joints = data[action_arm_key][action_idx_slice]  # (Ta, N_joints)
             action_arm_joints = _replace_joint_glitches(action_arm_joints)
             joints_dim = action_arm_joints.shape[-1]
@@ -1456,6 +1463,8 @@ class ZarrDataset(Dataset):

         # ================================ Get Hand & Gripper Action ================================
         action_hand_key = f"{hand_side}_hand_joints"
+        if f"{action_hand_key}_action" in data_key_set:  # d01: commanded targets, see module note
+            action_hand_key = f"{action_hand_key}_action"
         hand_action_joints_raw = data[action_hand_key][action_idx_slice]  # (Ta, N_joints)
         hand_action_joints = hand_action_joints_raw.copy()
         if _action_joint_rep_uses_relative_hand(self.action_joint_rep):
@@ -1861,9 +1870,12 @@ class ZarrDataset(Dataset):
             obs_supp_joints_base = obs_supp_joints[-1]
             if self.proprioception_joint_rep == "relative":
                 obs_supp_joints = obs_supp_joints - obs_supp_joints_base
-            action_supp_joints = supp_joints_read[
-                action_idx_slice - static_check_start
-            ]  # data['supplementary_joints'][action_idx_slice]
+            if "supplementary_joints_action" in data_key_set:  # d01: commanded targets, see module note
+                action_supp_joints = data["supplementary_joints_action"][action_idx_slice]
+            else:
+                action_supp_joints = supp_joints_read[
+                    action_idx_slice - static_check_start
+                ]  # data['supplementary_joints'][action_idx_slice]
             if _action_joint_rep_uses_relative_supplementary(self.action_joint_rep):
                 action_supp_joints = action_supp_joints - obs_supp_joints_base
             supp_states[:, :obs_supp_joints_dim] = obs_supp_joints
PATCH

sed -i 's#https://pypi.tuna.tsinghua.edu.cn/packages/#https://files.pythonhosted.org/packages/#g' .upstream/uv.lock
for entry in ${SHARPA_BENCH_LOCK_MIRRORS:-}; do
    sed -i "s#${entry%%=*}#${entry#*=}#g" .upstream/uv.lock
done
UV_PROJECT_ENVIRONMENT="$(pwd)/.venv" uv sync --frozen --project .upstream --python 3.11
site_packages="$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')"
cp -r .upstream/src/openpi/models_pytorch/transformers_replace/* "${site_packages}/transformers/"
.venv/bin/python -c "
import torch, transformers
from openpi.policies.ftp1_inference_wrapper import FTP1InferenceWrapper
print('ftp1 environment ready; torch', torch.__version__, 'CUDA', torch.version.cuda, 'transformers', transformers.__version__)"
echo "Next: download MJJJJ1064/ftp1_v0426_50kstep and the PaliGemma tokenizer (see README.md)"
