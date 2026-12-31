Use the Generated Environment
-----------------------------

Once you are satisfied with the environment, you can use it to evaluate a policy on the environment.
The base container runs the environment as it was generated. To check whether DROID can reach the target objects,
register a cuRobo configuration for the robot before building the environment.

The commands below run the environment with the policy runner and the zero-action policy. To
evaluate your own policy, set ``--policy_type`` to its registered name (see
:doc:`Policy <../../../concepts/policy/index>`). They use the
ready-made spec that ships with Arena; to evaluate a spec you generated yourself, point
``--env_spec`` at ``isaaclab_arena_environments/agent_generated/<env_name>.yaml``.

.. tab-set::

   .. tab-item:: Policy evaluation (without reachability validation)
      :selected:

      Complete the shared :ref:`agentic-env-gen-prerequisites` before running this command.

      .. code-block:: bash

         python isaaclab_arena/evaluation/policy_runner.py \
            --viz kit \
            --policy_type zero_action \
            --enable_cameras \
            --num_envs 1 \
            --num_episodes 3 \
            --env_spec isaaclab_arena_environments/maple_table_top/simready_droid_pick_place_cans_hammer_maple_table.yaml


   .. tab-item:: Policy evaluation (with cuRobo-based reachability validation)

      .. note::
         This example requires a user-supplied DROID configuration (see :ref:`ik-reachable-check`).
         Reachability validation runs only in the cuRobo-installed Docker container
         (``./docker/run_docker.sh -c``). It is not available with a native ``uv``
         install — see :doc:`../../../quickstart/installation` and
         :ref:`ik-reachable-check`.

      If you want to ensure the robot can reach the target objects (i.e. beverage can, bean can and mini plastic
      basket), you can use this environment in the cuRobo-installed docker container to activate the
      reachability validation.

      **Docker Container**: Curobo-installed Base (see :doc:`../../../quickstart/installation` for more details)

      :docker_run_curobo:

      Now only the layouts the robot can reach are used:

      .. code-block:: bash

         python isaaclab_arena/evaluation/policy_runner.py \
            --viz kit \
            --policy_type zero_action \
            --enable_cameras \
            --num_envs 1 \
            --num_episodes 3 \
            --env_spec isaaclab_arena_environments/maple_table_top/simready_droid_pick_place_cans_hammer_maple_table.yaml

      While the environment builds, every batch of candidate layouts reports how many of them passed each
      check. ``ik_reachable`` is the cuRobo verdict, so its ratio is the rejection rate to watch:

      .. code-block:: text

         [placement] Validated 50 candidate layout(s); passed per check: on_relation=47/50, next_to=39/50, not_next_to=50/50, face_to=50/50, no_overlap=39/50, ik_reachable=6/36

      A low ``ik_reachable`` ratio means most sampled layouts put the beverage can, bean can, or basket outside the
      arm's workspace, and the placer keeps resampling. A composite task rejects more layouts than an atomic
      one, because every pick target and the place target must be reachable in the same layout.
      When an environment finds no reachable layout at all, it falls back to its lowest-loss layout.

      See :ref:`ik-reachable-check` for how this check is registered, what it requires, and how to tune
      or disable it.
