"""Cosmic-shear xi+/- (CCL ``GG+`` / ``GG-``) through the JAX FFTLog port, against pyccl."""
import numpy as np
import pytest

pyccl = pytest.importorskip("pyccl")
jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from gpucosmo.jax.ccl.correlations import correlation  # noqa: E402
from gpucosmo.jax.fftlog import GGFFTLogTransform, xi_gg_fftlog_jax, xi_gg_fftlog_numpy  # noqa: E402


@pytest.fixture(scope="module")
def shear_cl():
    cosmo = pyccl.Cosmology(Omega_c=0.25, Omega_b=0.05, h=0.7, sigma8=0.8, n_s=0.96,
                            transfer_function="eisenstein_hu", matter_power_spectrum="halofit")
    z = np.linspace(0.01, 3.0, 300)
    nz = np.exp(-0.5 * ((z - 0.8) / 0.25) ** 2)
    t = pyccl.WeakLensingTracer(cosmo, dndz=(z, nz))
    ell = np.unique(np.geomspace(2, 6e4, 400).astype(int)).astype(float)
    return cosmo, ell, pyccl.angular_cl(cosmo, t, t, ell)


THETA = np.geomspace(2.5 / 60, 300 / 60, 17)      # deg, the HSC Y3 range


@pytest.mark.parametrize("kind", ["GG+", "GG-"])
def test_matches_pyccl(shear_cl, kind):
    cosmo, ell, cl = shear_cl
    ref = pyccl.correlation(cosmo, ell=ell, C_ell=cl, theta=THETA, type=kind, method="fftlog")
    # NumPy port: CCL's FFTLog step for step (GSL splines) -> 1e-6, as the NN / NG paths
    num = xi_gg_fftlog_numpy(ell, cl, THETA, minus=(kind == "GG-"))
    np.testing.assert_allclose(num, ref, rtol=1e-5)
    # JAX path: the JAX C_ell resampling spline differs from GSL's at the 1e-4 level (same as NN / NG)
    got = np.asarray(correlation(None, ell=ell, C_ell=cl, theta=THETA, type=kind))
    np.testing.assert_allclose(got, ref, rtol=1e-3)


def test_transform_object_jit_grad(shear_cl):
    _, ell, cl = shear_cl
    tr = GGFFTLogTransform(ell, THETA)
    xp, xm = jax.jit(tr.xi_pm_jax)(jnp.asarray(cl))
    np.testing.assert_allclose(np.asarray(xp), np.asarray(xi_gg_fftlog_jax(ell, cl, THETA)), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(xm), np.asarray(xi_gg_fftlog_jax(ell, cl, THETA, minus=True)), rtol=1e-12)
    # linear in C_ell: d xi / d amplitude = xi
    g = jax.grad(lambda a: jnp.sum(tr.xi_jax(a * jnp.asarray(cl))))(1.0)
    np.testing.assert_allclose(float(g), float(np.sum(xp)), rtol=1e-10)
    vm = jax.vmap(lambda c: tr.xi_jax(c, minus=True))(jnp.stack([jnp.asarray(cl), 2 * jnp.asarray(cl)]))
    np.testing.assert_allclose(np.asarray(vm[1]), 2 * np.asarray(xm), rtol=1e-12)


def test_rejects_unknown_type(shear_cl):
    _, ell, cl = shear_cl
    with pytest.raises(NotImplementedError):
        correlation(None, ell=ell, C_ell=cl, theta=THETA, type="GG")
