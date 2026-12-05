"""Tests for EA and CORAL (pure math). Run: python -m pytest tests/test_adaptation.py -q"""

from __future__ import annotations

import numpy as np
import pytest

from src import adaptation as ad


def random_trials(seed, n=30, c=6, s=200, scale=1.0):
    rng = np.random.default_rng(seed)
    mix = rng.normal(size=(c, c)) + 3 * np.eye(c)
    return (scale * np.einsum("cd,tds->tcs", mix, rng.normal(size=(n, c, s)))).astype(np.float32)


def test_ea_makes_mean_covariance_identity():
    X = random_trials(0)
    aligned = ad.euclidean_align(X, ad.euclidean_reference(X))
    mean_cov = ad.euclidean_reference(aligned)
    assert np.allclose(mean_cov, np.eye(6), atol=1e-4)


def test_ea_is_invariant_to_global_scale():
    X = random_trials(1)
    a = ad.euclidean_align(X, ad.euclidean_reference(X))
    b = ad.euclidean_align(3.0 * X, ad.euclidean_reference(3.0 * X))
    assert np.allclose(a, b, atol=1e-4)


def test_ea_reference_from_one_set_applied_to_another_is_fixed():
    # Target-style use: reference from set 1, applied unchanged to set 2.
    X1, X2 = random_trials(2), random_trials(3)
    ref = ad.euclidean_reference(X1)
    out = ad.euclidean_align(X2, ref)
    assert out.shape == X2.shape and out.dtype == np.float32
    # The reference was NOT re-estimated from X2, so X2 is not exactly white.
    assert not np.allclose(ad.euclidean_reference(out), np.eye(6), atol=1e-2)


def test_ea_rejects_bad_shapes_and_nan():
    with pytest.raises(ValueError):
        ad.euclidean_reference(np.zeros((5, 10)))
    X = random_trials(4)
    X[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        ad.euclidean_reference(X)


def test_symmetric_power_survives_singular_matrix():
    m = np.diag([1.0, 1.0, 0.0])
    out = ad._symmetric_power(m, -0.5, 1e-10)
    assert np.isfinite(out).all()


def test_coral_matches_target_covariance_without_shrinkage():
    rng = np.random.default_rng(5)
    Fs = rng.normal(size=(500, 4)) @ rng.normal(size=(4, 4))
    Ft = rng.normal(size=(400, 4)) @ rng.normal(size=(4, 4))
    A = ad.coral_matrix(Fs, Ft, reg=0.0)
    assert np.allclose(np.cov(Fs @ A, rowvar=False), np.cov(Ft, rowvar=False), atol=1e-8)


def test_coral_is_identity_when_distributions_match():
    rng = np.random.default_rng(6)
    F = rng.normal(size=(300, 3))
    assert np.allclose(ad.coral_matrix(F, F, reg=0.1), np.eye(3), atol=1e-8)


def test_coral_validates_inputs():
    with pytest.raises(ValueError):
        ad.coral_matrix(np.zeros((5, 3)), np.zeros((5, 4)))
    with pytest.raises(ValueError):
        ad.coral_matrix(np.zeros((1, 3)), np.zeros((5, 3)))
    with pytest.raises(ValueError):
        ad.coral_matrix(np.zeros((5, 3)), np.zeros((5, 3)), reg=-1)
