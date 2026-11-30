"""Parallel and cached morphometrics of generated sets (evaluation/morphometrics.py, evaluate_generators.py)."""

import os

import numpy as np
import pandas as pd
import trimesh

from src.neuron_model.spine_generation.evaluation.attachment import DownFacingCapFinder
from src.neuron_model.spine_generation.evaluation.inputs import load_generated_set
from src.neuron_model.spine_generation.evaluation.morphometrics import cached_generated_morphometrics, generated_morphometrics


def _set(tmp_path, n=3):
    seed_dir = tmp_path / "seed_1"
    for i in range(n):
        d = seed_dir / f"sample_{i:03d}"
        d.mkdir(parents=True)
        m = trimesh.creation.icosphere(subdivisions=2, radius=300.0 + 50 * i)
        m.apply_translation([0, 300.0 + 50 * i, 0])
        m.export(d / "generated_mesh_postprocessed.off")
    return seed_dir


def test_parallel_rows_equal_serial(tmp_path):
    meshes, _, ids = load_generated_set(_set(tmp_path), "postprocessed")
    finder = DownFacingCapFinder()
    a = generated_morphometrics(meshes, attachment_finder=finder, compute_chords=False, sample_ids=ids)
    b = generated_morphometrics(meshes, attachment_finder=finder, compute_chords=False, sample_ids=ids, workers=2)
    pd.testing.assert_frame_equal(a, b)


def test_cache_is_reused_and_invalidated(tmp_path, capsys):
    seed_dir = _set(tmp_path)
    meshes, _, ids = load_generated_set(seed_dir, "postprocessed")
    finder = DownFacingCapFinder()
    first = cached_generated_morphometrics(seed_dir, "postprocessed", meshes, ids, attachment_finder=finder, compute_chords=False)
    assert (seed_dir / "morphometrics_postprocessed.cache.parquet").exists()
    second = cached_generated_morphometrics(seed_dir, "postprocessed", meshes, ids, attachment_finder=finder, compute_chords=False)
    assert "from cache" in capsys.readouterr().out
    pd.testing.assert_frame_equal(first, second)
    # another finder setting -> recomputed
    cached_generated_morphometrics(seed_dir, "postprocessed", meshes, ids, attachment_finder=DownFacingCapFinder(max_tilt_deg=45.0), compute_chords=False)
    assert "from cache" not in capsys.readouterr().out
    # a changed mesh -> recomputed with the new value
    path = seed_dir / "sample_000" / "generated_mesh_postprocessed.off"
    trimesh.creation.icosphere(subdivisions=2, radius=500.0).apply_translation([0, 500.0, 0]).export(path)
    os.utime(path, ns=(1, 1))
    meshes, _, ids = load_generated_set(seed_dir, "postprocessed")
    third = cached_generated_morphometrics(seed_dir, "postprocessed", meshes, ids, attachment_finder=DownFacingCapFinder(max_tilt_deg=45.0), compute_chords=False)
    assert "from cache" not in capsys.readouterr().out
    assert not np.isclose(third.loc[0, "Volume"], first.loc[0, "Volume"])
