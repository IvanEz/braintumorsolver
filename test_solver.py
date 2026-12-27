"""Checks of tumor_mass_effect.py against cases with known answers.

Run with:  pytest test_solver.py      (CPU is enough, takes about a minute)
"""
import math
import numpy as np
import pytest
import torch
from tumor_mass_effect import semi_implicit_solver

DX = 0.002
E = np.float32([2100, 2100, 100, 8000])
NU = np.float32([0.4, 0.4, 0.1, 0.45])
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make(Dw=1.52e-6, rho=0.3, dt=5.0, gamma=16000.0, MaxIter=20, **kw):
    return semi_implicit_solver(Dw, rho, DX, dt, E, NU, gamma, MaxIter, 0.9, **kw)


def tissue(n, wm=1.0, gm=0.0, csf=0.0):
    m = torch.zeros(1, 3, n, n, n, device=DEV)
    m[:, 0], m[:, 1], m[:, 2] = wm, gm, csf
    return m


def run(s, c, m0, steps):
    u = torch.zeros_like(m0); v = torch.zeros_like(m0); m = m0.clone()
    phi = m0.sum(1, keepdim=True)
    for _ in range(steps):
        c, m, u, v = s.solver_step(c, m, u, v, phi, m0)
    return c, m, u, v


def grid(n):
    x = torch.arange(n, device=DEV) - n/2 + 0.5
    return torch.stack(torch.meshgrid(x, x, x, indexing="ij"))


@pytest.mark.parametrize("axis,expected", [(-2, 750.0), (-1, 4500.0)])
def test_shear_and_compression_modulus(axis, expected):
    """A shear wave must see mu, a compression wave lambda + 2*mu."""
    n = 40; s = make(); m = tissue(n); c = torch.zeros(1, 1, n, n, n, device=DEV)
    phi = torch.ones_like(c)
    s.update_lame_coeff(m, c, phi)
    s.mu_faces = [0.5*(s.mu + a)/s.h**2 for a in s.neighbours(s.mu)]
    k = 2*math.pi/(n*DX); shape = [1]*5; shape[axis] = n
    u = torch.zeros(1, 3, n, n, n, device=DEV)
    u[:, 0:1] = torch.sin(k*torch.arange(n, device=DEV)*DX).view(shape).expand(1, 1, n, n, n)
    i = (0, 0) + (slice(12, 28),)*3
    modulus = float(-(s.elastic_op(u)[i]*u[i]).sum()/(u[i]**2).sum()/k**2)
    assert modulus == pytest.approx(expected, rel=0.02)


def test_displacement_of_spherical_tumor():
    """Radial solution for a stiff sphere (radius 16 mm) that replaces white matter: max |u| = 3.10 mm."""
    n = 64; g = grid(n); r = (g**2).sum(0).sqrt()
    c = (0.5*(1 - torch.tanh((r - 8)/1.5)))[None, None]; m = tissue(n)*(1 - c); s = make(u_tol=1e-4)
    s.update_lame_coeff(m, c, torch.ones_like(c))
    u = s.solve_u(torch.zeros_like(m), c, torch.ones_like(c))
    assert float(u.norm(dim=1).max())*1e3 == pytest.approx(3.10, rel=0.05)


@pytest.mark.parametrize("dt", [5.0, 0.5])
def test_uniform_tumor_in_partial_volume_tissue_is_stationary(dt):
    n = 20; c = torch.full((1, 1, n, n, n), 0.5, device=DEV)
    c, *_ = run(make(Dw=0.0, rho=0.0, gamma=0.0, dt=dt), c, tissue(n, 0.9, 0.0, 0.1), int(50/dt))
    assert float(c[0, 0, 10, 10, 10]) == pytest.approx(0.5, abs=1e-5)


def test_tissue_without_motion_is_unchanged():
    n = 12; m0 = tissue(n, 0.3, 0.2, 0.0); c = torch.zeros(1, 1, n, n, n, device=DEV)
    _, m, _, _ = run(make(), c, m0, 3)
    i = (slice(None), slice(None)) + (slice(2, -2),)*3
    assert torch.allclose(m[i], m0[i], atol=1e-6)


@pytest.mark.parametrize("dt", [5.0, 1.0])
def test_logistic_growth(dt):
    n = 8; c = torch.full((1, 1, n, n, n), 0.01, device=DEV); T = 20.0
    c, *_ = run(make(Dw=0.0, gamma=0.0, dt=dt), c, tissue(n), int(T/dt))
    exact = 0.01*math.exp(0.3*T)/(0.99 + 0.01*math.exp(0.3*T))
    assert float(c[0, 0, 4, 4, 4]) == pytest.approx(exact, rel=1e-4)


@pytest.mark.parametrize("name", ["white", "white|grey", "white|grey ribbon|csf", "white|csf"])
def test_diffusion_conserves_mass(name):
    n = 40; g = grid(n); z = g[2]; one = torch.ones_like(z); r2 = (g**2).sum(0)
    wm = (one if name == "white" else (z < 2).float())
    gm = {"white|grey": (z >= 2).float(), "white|grey ribbon|csf": ((z > 2) & (z < 3)).float()}.get(name, 0*one)
    m = torch.stack([wm, gm, one - wm - gm])[None]
    c = (torch.exp(-r2/9)*((wm + gm) > 0))[None, None]
    out, *_ = run(make(rho=0.0, gamma=0.0, MaxIter=40), c.clone(), m, 4)
    assert float(out.sum()/c.sum()) == pytest.approx(1.0, abs=0.005)
    assert float(out.min()) >= 0.0


def test_grey_matter_diffusivity_is_used():
    n = 24; c0 = torch.zeros(1, 1, n, n, n, device=DEV); c0[..., 12, 12, 12] = 1.0
    a, *_ = run(make(rho=0.0, gamma=0.0), c0.clone(), tissue(n, 0.0, 1.0), 2)
    b, *_ = run(make(rho=0.0, gamma=0.0, Dg=1.52e-6), c0.clone(), tissue(n, 0.0, 1.0), 2)
    assert float(b.max()) < float(a.max())


def ball(n, radius_vox, height=1.0):
    r = (grid(n)**2).sum(0).sqrt()
    return (height*0.5*(1 - torch.tanh((r - radius_vox)/1.5)))[None, None]


def test_stretched_tissue_is_not_softer():
    n = 8; s = make(); c = torch.zeros(1, 1, n, n, n, device=DEV); phi = torch.ones_like(c)
    s.update_lame_coeff(tissue(n, 0.7, 0.3), c, phi); full = s.mu.clone()
    s.update_lame_coeff(0.5*tissue(n, 0.7, 0.3), c, phi)
    assert torch.allclose(s.mu, full, rtol=5e-3)


def with_empty_border(m):
    m = m.clone(); keep = torch.zeros_like(m); keep[:, :, 2:-2, 2:-2, 2:-2] = 1.0
    return m*keep


def test_weights_add_up_when_tumor_replaces_tissue():
    """No motion: white + grey + CSF + tumor volume stays phi_brain in every voxel."""
    n = 24; m0 = tissue(n, 0.5, 0.3, 0.2); m0[..., :12] = tissue(n, 0.7, 0.3, 0.0)[..., :12]
    phi = m0.sum(1, keepdim=True); s = make(gamma=0.0, dt=1.0)
    c, m, _, _ = run(s, ball(n, 4, 0.2), m0, 15)
    total = m.sum(1, keepdim=True) + s.tissue_domain(m, phi)*c
    i = (0, 0) + (slice(2, -2),)*3
    assert float(c.max()) > 0.8                                   # the tumor did grow
    assert torch.allclose(total[i], phi[i], atol=1e-5)
    ratio = (m[:, 0:1]/m[:, 1:2])[i]                              # conversion keeps white:grey
    assert torch.allclose(ratio, (m0[:, 0:1]/m0[:, 1:2])[i], rtol=1e-3)


@pytest.mark.parametrize("model", ["transport", "conversion"])
def test_tissue_budget_with_motion(model):
    """Moving tissue is conserved: white matter alone, or white matter + tumor."""
    n = 40; m0 = with_empty_border(tissue(n)); c0 = ball(n, 5, 0.2)
    s = make(dt=1.0, rho=0.1, tissue_model=model); s.phi_min = 0.0
    c, m, u, _ = run(s, c0.clone(), m0, 8)
    assert float(u.norm(dim=1).max()) > 0.2e-3                     # it did move
    if model == "transport":
        assert float(m[:, 0].sum()/m0[:, 0].sum()) == pytest.approx(1.0, abs=1e-4)
    else:
        used_up = float(m0[:, 0].sum() - m[:, 0].sum())
        assert used_up == pytest.approx(float(c.sum()), rel=0.02)


def test_conversion_does_not_change_spreading_in_grey_matter():
    """Without motion both tissue models must give the same tumor."""
    n = 30; m0 = tissue(n, 0.0, 1.0, 0.0)
    a, *_ = run(make(gamma=0.0, dt=1.0), ball(n, 3), m0, 15)
    b, *_ = run(make(gamma=0.0, dt=1.0, tissue_model="transport"), ball(n, 3), m0, 15)
    assert torch.allclose(a, b, atol=2e-3)


@pytest.mark.parametrize("cfl", [0.5, 4.0])
def test_transport_sweeps_converge_for_any_velocity(cfl):
    n = 32; s = make(dt=1.0, tissue_model="transport")
    m = torch.cat([ball(n, 6), 0.5*ball(n, 6), 0*ball(n, 6)], 1)
    window = ball(n, 10)*(ball(n, 10) > 1e-3)
    v = window*torch.ones_like(m)*cfl*DX/s.dt/3**0.5
    relax = 1/(1 + 3*(s.epsilon*cfl)**2); x = m.clone()
    for _ in range(600):
        x = x + relax*(m + s.epsilon*s.dt*s.transport_rhs(x, v) - x)
    residual = m + s.epsilon*s.dt*s.transport_rhs(x, v) - x
    assert float(residual.abs().max()) < 1e-3


def test_warning_when_tissue_moves_too_fast():
    n = 32; c = ball(n, 6)
    with pytest.warns(UserWarning, match="reduce dt"):
        run(make(dt=0.5, gamma=60000.0), c, tissue(n), 1)


def test_unknown_tissue_model_is_rejected():
    with pytest.raises(ValueError):
        make(tissue_model="rescale")


def test_float64_material_parameters_are_accepted():
    n = 12; c = torch.zeros(1, 1, n, n, n, device=DEV); c[..., 6, 6, 6] = 1.0
    s = semi_implicit_solver(1.52e-6, 0.3, DX, 1.0, E.astype("float64"), NU.astype("float64"), 16000.0, 5, 0.9)
    run(s, c, tissue(n), 1)


def test_nan_is_not_hidden():
    n = 16; c = torch.zeros(1, 1, n, n, n, device=DEV); c[..., 8, 8, 8] = float("nan")
    with pytest.raises(FloatingPointError):
        run(make(MaxIter=1), c, tissue(n), 1)
