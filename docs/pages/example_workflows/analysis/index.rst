Evaluation
==========

Which tested environment conditions are associated with a policy's success? Arena's evaluation
workflows turn controlled evaluation sweeps into an answer. Vary factors such as camera pose,
lighting, object mass, or table material, record the outcome of each episode, then estimate a joint
posterior that highlights which factor values are associated with success or failure.

- :doc:`Run an Evaluation with Recorded Variations <recorded_variations>` reproduces the same
  sampled conditions across different parallel environment counts.
- :doc:`Sensitivity Analysis <../sensitivity_analysis/sensitivity_analysis>` uses saved episode
  results to show which wrist-camera offsets were associated with success.

.. toctree::
   :maxdepth: 1

   Run an Evaluation with Recorded Variations <recorded_variations>
   Sensitivity Analysis <../sensitivity_analysis/sensitivity_analysis>
