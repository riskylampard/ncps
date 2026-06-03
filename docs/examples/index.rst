:hide-toc:

Examples
##########################

This section contains the narrative example guides published on the docs site.
The repository also ships additional runnable scripts in ``examples/``. See
``examples/README.md`` in the repository root for the full script index,
including legacy and experimental examples.

.. toctree::
    :titlesonly:

    torch_first_steps.rst
    tf_first_steps.rst
    mujoco_pomdp.rst
    atari_bc.rst
    atari_ppo.rst


Repository example summary
==========================

Maintained ``ncps`` scripts
---------------------------

- ``examples/pt_example.py``: PyTorch LTC toy sequence fitting
- ``examples/atari_torch.py``: PyTorch Atari behavior cloning
- ``examples/atari_tf.py``: TensorFlow Atari behavior cloning
- ``examples/atari_ppo.py``: PPO training with a recurrent CfC policy

Legacy or experimental scripts
------------------------------

- ``examples/bidirectional.py``: bidirectional LTC example using ``kerasncp``
- ``examples/infer_states.py``: infer hidden states step by step
- ``examples/save_model.py``: save and restore an LTC model
- ``examples/keras_save.py``: custom Keras RNN-cell serialization reproduction
- ``examples/stacking_ncp.py``: stack convolutional encoders before an LTC head
- ``examples/pt_implicit.py``: implicit parameter-constraint training example
- ``examples/pd_example.py``: PaddlePaddle example
- ``examples/torch_cfc_sinusoidal.py``: experimental CfC comparison script
