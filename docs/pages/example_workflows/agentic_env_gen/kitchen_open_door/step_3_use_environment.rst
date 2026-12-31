Use the Generated Environment
-----------------------------

Once you are satisfied with the environment, you can use it to evaluate a policy on the environment.

The commands below run the environment with the policy runner and the zero-action policy. To
evaluate your own policy, set ``--policy_type`` to its registered name (see
:doc:`Policy <../../../concepts/policy/index>`). They use the
ready-made spec that ships with Arena; to evaluate a spec you generated yourself, point
``--env_spec`` at ``isaaclab_arena_environments/agent_generated/<env_name>.yaml``.

Complete the shared :ref:`agentic-env-gen-prerequisites` before running this command.

.. code-block:: bash

   python isaaclab_arena/evaluation/policy_runner.py \
      --viz kit \
      --policy_type zero_action \
      --enable_cameras \
      --num_envs 1 \
      --num_episodes 2 \
      --env_spec isaaclab_arena_environments/kitchen_bench/kitchen_bench_lightwheel_open_fridge.yaml
