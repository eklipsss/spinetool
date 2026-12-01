"""Spine segmentation on dendrite branch meshes, trained on synthetic and real branches (applied task of the generator,
``docs/neuron-model/reviews/applied-tasks-review.md``, direction 1, pilot P1.0-P1.2, 2026-12-01).

- ``samples``: one sample format for synthetic branches (assembly with exact face labels) and real branches (EM branch
  mesh + spine sub-meshes ``spines/`` and ``spines_neurd/``, VORTEX synapse points);
- ``operators``: Laplacian, mass, spectral basis and gradient operators of a mesh (DiffusionNet precomputation);
- ``model``: DiffusionNet (Sharp et al. 2022) written from the paper, no extra dependency;
- ``metrics``: area-weighted IoU, per-spine F1 (Hungarian matching on IoU), synapse-point recall / false rate;
- ``train``: data set, loss, validation on fixed train / val subsets with one estimator (loss curves).
"""
