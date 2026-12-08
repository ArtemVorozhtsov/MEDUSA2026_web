"""Inference-time masking of training-absent element classes (2026-12-08).

The transformer's training loss zeroed 35 classes absent from the training
set (the checkpoint's `mask` buffer); their untrained outputs are noise
(actinides/superactinides at p~0.6-0.8) that pollutes element views and the
knee geometry. The pipeline masks them at inference (NaN), same convention as
MEDUSA-MCP (engine/elements.py), and rejects masked elements with a clear 400.
"""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from app.engine.pipeline import (
    N_ELEMENTS,
    DeisotopeParams,
    ElementsParams,
    ThresholdParams,
    apply_threshold,
    classify_elements,
    deisotope,
    knee,
    trained_mask,
)
from app.errors import PipelineError
from app.state import SessionStore
from mass_automation.deisotoping.process import MlDeisotoper
from mass_automation.experiment import Spectrum

# Masked in the shipped checkpoint: Z = 43, 61, 84-89, 93-119 (35 classes)
MASKED_Z_SPOT = [43, 61, 84, 96, 111]        # Tc, Pm, Po, Cm, Rg
TRAINED_Z_SPOT = [6, 1, 77, 8]               # C, H, Ir, O


def test_trained_mask_numpy_stub():
    class Stub:
        pass

    s = Stub()
    m = np.ones(N_ELEMENTS, dtype=bool)
    m[[0, 42, N_ELEMENTS - 1]] = False
    s.mask = m
    out = trained_mask(s)
    assert out is not None and out.dtype == bool
    assert not out[0] and not out[42] and not out[N_ELEMENTS - 1]
    assert out[5]


def test_trained_mask_torch_stub():
    class Stub:
        pass

    s = Stub()
    m = torch.ones(N_ELEMENTS, dtype=torch.bool)
    m[42] = False
    s.mask = m
    out = trained_mask(s)
    assert out is not None and not out[42] and out[41]


def test_trained_mask_missing_or_bad_shape():
    class NoMask:
        pass

    assert trained_mask(NoMask()) is None

    class BadShape:
        pass

    b = BadShape()
    b.mask = np.ones(10, dtype=bool)
    assert trained_mask(b) is None


@pytest.fixture(scope="module")
def transformer():
    from mass_automation.formula.Transformer import TransformerModel
    model = TransformerModel.load_from_checkpoint(
        os.environ["TRANSFORMER_CKPT"], map_location="cpu")
    model.eval()
    return model


@pytest.fixture(scope="module")
def deisotoper():
    return MlDeisotoper().load(os.environ["CGB_MODEL"])


@pytest.fixture(scope="module")
def prepared(small_spectrum, transformer, deisotoper):
    """Session deisotoped + classified with a trained element (Ir)."""
    masses, ints = small_spectrum
    store = SessionStore(max_active_sessions=4)
    sess = store.create("mask_test", "test", "mask_test")
    sess.mark_loaded({
        "masses": masses,
        "ints": ints,
        "spectrum": Spectrum(masses, ints),
        "n_points": int(masses.size),
        "mz_min": float(masses.min()),
        "mz_max": float(masses.max()),
        "n_scans": 1,
        "load_time_s": 0.0,
    })
    deisotope(store, sess.id, DeisotopeParams(), deisotoper)
    r = classify_elements(store, sess.id, ElementsParams(element="Ir"), transformer)
    return store, sess, r


def test_real_checkpoint_mask(prepared, transformer):
    store, sess, r = prepared
    mask = trained_mask(transformer)
    assert mask is not None, "shipped checkpoint must carry the mask buffer"
    assert int((~mask).sum()) == 35
    assert np.array_equal(sess.trained_mask, mask)


def test_masked_columns_are_nan(prepared):
    store, sess, r = prepared
    probs = sess.ion_probs
    for z in MASKED_Z_SPOT:
        assert np.isnan(probs[:, z - 1]).all(), f"Z={z} should be masked"
    classified = np.isfinite(probs).any(axis=1)
    assert classified.any(), "at least one ion should be classified"
    for z in TRAINED_Z_SPOT:
        col = probs[:, z - 1]
        assert np.isfinite(col[classified]).any(), f"Z={z} should have real probabilities"


def test_masked_element_rejected(prepared, transformer):
    store, sess, r = prepared
    with pytest.raises(PipelineError) as ei:
        classify_elements(store, sess.id, ElementsParams(element="Tc"), transformer)
    assert "masked at inference" in str(ei.value)
    with pytest.raises(PipelineError) as ek:
        knee(store, sess.id, "Tc")
    assert "masked at inference" in str(ek.value)
    with pytest.raises(PipelineError) as et:
        apply_threshold(store, sess.id, ThresholdParams(element="Tc", source="auto"))
    assert "masked at inference" in str(et.value)


def test_trained_element_flow_intact(prepared):
    store, sess, r = prepared
    rc = classify_elements(store, sess.id, ElementsParams(element="C"), transformer)
    assert any(row["prob"] is not None for row in rc["rows"])
    rk = knee(store, sess.id, "C")
    assert 0.0 < rk["threshold"] <= 1.0
    assert rk["n_ions"] >= 1
    assert rk["probs"] == sorted(rk["probs"], reverse=True)
    assert all(np.isfinite(rk["probs"]))
