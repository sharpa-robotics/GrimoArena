# Third-party code in `sharpa_policy_zoo/dp`

- `ConditionalUnet1D` and its blocks, the GroupNorm ResNet18 image encoder and the EMA warmup schedule in
  `model.py` and `train.py` come from [Diffusion Policy](https://github.com/real-stanford/diffusion_policy)
  (MIT, see `LICENSE_DIFFUSION_POLICY`).
- They were taken from the DP adapter in [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) (Apache-2.0),
  whose `robot_dp.yaml` settings are the defaults here, and changed as noted at the top of `model.py`.
