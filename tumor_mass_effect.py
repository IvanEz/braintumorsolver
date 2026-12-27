#!/usr/bin/env python
# coding: utf-8
import numpy as np
import os
import copy
import random
import warnings
import torch
from torch import nn
import torch.nn.functional as F
from torch.autograd import Variable

# ## Auxiliary functions
def get_diff_operator(dx, device=None):
    """[summary]

    Args:
        dx ([type]): [description]

    Returns:
        [type]: [description]
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # filter for #dx
    filter_1 = np.expand_dims(np.expand_dims(np.array([ 
    [[0, 0, 0],[0, 0, 0], [0, 0, 0]],
    [[0, 0, 0],[-0.5, 0, 0.5], [0, 0, 0]],
    [[0, 0, 0],[0, 0, 0], [0, 0, 0]]
    ]), 0), 0)
    
    # filter for #dy
    filter_2 = np.expand_dims(np.expand_dims(np.array([ 
    [[0, 0, 0],[0, 0, 0], [0, 0, 0]],
    [[0, -0.5, 0],[0, 0, 0], [0, 0.5, 0]],
    [[0, 0, 0],[0, 0, 0], [0, 0, 0]]
    ]), 0), 0)
    
    # filter for #dz
    filter_3 = np.expand_dims(np.expand_dims(np.array([ 
    [[0, 0, 0],[0, -0.5, 0], [0, 0, 0]],
    [[0, 0, 0],[0, 0, 0], [0, 0, 0]],
    [[0, 0, 0],[0, 0.5, 0], [0, 0, 0]]
    ]), 0), 0)
    
    # filter for #dxx
    filter_4 = np.expand_dims(np.expand_dims(np.array([ 
    [[0, 0, 0],[0, 0, 0], [0, 0, 0]],
    [[0, 0, 0],[1., -2, 1.], [0, 0, 0]],
    [[0, 0, 0],[0, 0, 0], [0, 0, 0]]
    ]), 0), 0)
    
    # filter for #dyy
    filter_5 = np.expand_dims(np.expand_dims(np.array([ 
    [[0, 0, 0],[0, 0, 0], [0, 0, 0]],
    [[0, 1., 0],[0, -2., 0], [0, 1., 0]],
    [[0, 0, 0],[0, 0, 0], [0, 0, 0]]
    ]), 0), 0)
    
    # filter for #dzz
    filter_6 = np.expand_dims(np.expand_dims(np.array([ 
    [[0, 0, 0],[0, 1., 0], [0, 0, 0]],
    [[0, 0, 0],[0, -2., 0], [0, 0, 0]],
    [[0, 0, 0],[0, 1., 0], [0, 0, 0]]
    ]), 0), 0)
    
    # all filters combined
    Filter_var = np.concatenate([filter_1, filter_2, filter_3, filter_4, filter_5, filter_6], axis=0)
    
    Filter_var = torch.as_tensor(Filter_var, dtype=torch.float32, device=device)
    
    # filter for #dxx -d_1
    filter_7 = np.expand_dims(np.expand_dims(np.array([ 
    [[0, 0, 0],[0, 0, 0], [0, 0, 0]],
    [[0, 0, 0],[1., 0, 1.], [0, 0, 0]],
    [[0, 0, 0],[0, 0, 0], [0, 0, 0]]
    ]), 0), 0)
    
    # filter for #dyy -d_1
    filter_8 = np.expand_dims(np.expand_dims(np.array([ 
    [[0, 0, 0],[0, 0, 0], [0, 0, 0]],
    [[0, 1., 0],[0, 0, 0], [0, 1., 0]],
    [[0, 0, 0],[0, 0, 0], [0, 0, 0]]
    ]), 0), 0)
    
    # filter for #dzz -d_1
    filter_9 = np.expand_dims(np.expand_dims(np.array([ 
    [[0, 0, 0],[0, 1., 0], [0, 0, 0]],
    [[0, 0, 0],[0, 0, 0], [0, 0, 0]],
    [[0, 0, 0],[0, 1., 0], [0, 0, 0]]
    ]), 0), 0)

    # all filters combined #w/o d_1
    Filter_var_d = np.concatenate([filter_1, filter_2, filter_3, filter_7, filter_8, filter_9], axis=0)
    
    Filter_var_d = torch.as_tensor(Filter_var_d, dtype=torch.float32, device=device)

    delz = dx #19.3 / 128
    dely = dx #19.3 / 128
    delx = dx #22.9 / 128

    d_ = torch.tensor(
        [0.0 / delx, 0.0 / dely, 0.0 / delz, -2. / (delx ** 2), -2. / (dely ** 2), -2. / (delz ** 2)],
        dtype=torch.float32, device=device)
    dx_ = torch.tensor(
        [1.0 / delx, 1.0 / dely, 1.0 / delz, 1.0 / (delx ** 2), 1.0 / (dely ** 2), 1.0 / (delz ** 2)],
        dtype=torch.float32, device=device)

    return Filter_var, Filter_var_d, dx_.view(1, -1, 1, 1, 1), d_.view(1, -1, 1, 1, 1)


class semi_implicit_solver():
    def __init__(self, Dw, rho, dx, dt, E, nu, gamma, MaxIter, epsilon,
                 Dg=None, device=None, phi_min=0.1,
                 u_tol=1e-3, u_maxiter=1000, c_tol=1e-4, tissue_model='conversion'):
        """Same positional arguments as before. New optional ones:

            Dg: grey matter diffusivity, default 0.1*Dw (previously hard-coded)
            device: torch device, default cuda if available, else cpu
            phi_min: voxels in which less than this fraction is tissue (not CSF, not
                background) hold no tumor
            u_tol, u_maxiter: relative residual / iteration cap of the elasticity solve
            c_tol: a time step is done when max|change of c| between outer iterations is below
                this; MaxIter is the cap
            tissue_model:
                'conversion' (default): tissue moves with v, and growing tumor uses up white and
                    grey matter in proportion to their local share. CSF is only carried along.
                    Subramanian et al. 2019, J. Math. Biol. 79, Eqs. 4d-4f.
                'transport': dm/dt + div(m*v) = 0 for all three tissues and nothing else.
        """
        if tissue_model not in ('conversion', 'transport'):
            raise ValueError("tissue_model must be 'conversion' or 'transport', got %r" % (tissue_model,))
        self.tissue_model = tissue_model
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.Dw = Dw
        self.Dg = 0.1*Dw if Dg is None else Dg
        self.rho = rho
        self.dt = dt
        self.h = dx
        self.Filter_var, self.Filter_var_d, self.dx, self.d_ = get_diff_operator(dx, device)
        self.E = torch.as_tensor(E, dtype=torch.float32, device=device).view(1, -1, 1, 1, 1)
        self.nu = torch.as_tensor(nu, dtype=torch.float32, device=device).view(1, -1, 1, 1, 1)
        self.gamma = float(gamma)
        self.MaxIter = MaxIter
        self.epsilon = epsilon
        self.phi_min = phi_min
        self.u_tol = u_tol
        self.u_maxiter = u_maxiter
        self.c_tol = c_tol


    def compute_grad_lap(self, x):
        """[summary]

        Args:
            x ([type]): [description]

        Returns:
            [type]: [description]
        """
        x = F.pad(x, (1,1,1,1,1,1), mode='constant')
        x = F.conv3d(x, self.Filter_var, padding=0)
        
        return torch.mul(x, self.dx)


    def compute_lap_grad_wo_d(self, x):
        """[summary]

        Args:
            x ([type]): [description]

        Returns:
            [type]: [description]
        """
        x = F.pad(x, (1,1,1,1,1,1), mode='constant')
        x = F.conv3d(x, self.Filter_var_d, padding=0)
        
        return torch.mul(x, self.dx)


    def compute_grad(self, x):
        """[summary]

        Args:
            x ([type]): [description]

        Returns:
            [type]: [description]
        """
        x = F.pad(x, (1,1,1,1,1,1), mode='constant')
        x = F.conv3d(x, self.Filter_var[:3,...], padding=0)

        return torch.mul(x, self.dx[:,:3,...])


    def compute_lap(self, x, sum_=True):
        """[summary]

        Args:
            x ([type]): [description]

        Returns:
            [type]: [description]
        """
        x = F.pad(x, (1,1,1,1,1,1), mode='constant')
        x = F.conv3d(x, self.Filter_var[3:,...], padding=0)
        
        if sum_:
            return torch.sum(torch.mul(x, self.dx[:,3:,...]), 1, keepdim=True)
        else:
            return torch.mul(x, self.dx[:,3:,...])
    
    
    def compute_lap_wo_d(self, x, sum_=True):
        """[summary]

        Args:
            x ([type]): [description]

        Returns:
            [type]: [description]
        """
        x = F.pad(x, (1,1,1,1,1,1), mode='constant')
        x = F.conv3d(x, self.Filter_var_d[3:,...], padding=0)
        
        if sum_:
            return torch.sum(torch.mul(x, self.dx[:,3:,...]), 1, keepdim=True)
        else:
            return torch.mul(x, self.dx[:,3:,...])


    def compute_div(self, x):
        """[summary]

        Args:
            x ([type]): [description]

        Returns:
            [type]: [description]
        """
        # groups=3: component i is differentiated along direction i only
        x = F.pad(x, (1,1,1,1,1,1), mode='constant')
        x = F.conv3d(x, self.Filter_var[:3,...], padding=0, groups=3)

        return torch.sum(torch.mul(x, self.dx[:,:3,...]), 1, keepdim=True)


    # ## Dirichlet Boundary Condition
    def apply_boundary(self, x):
        """[summary]

        Args:
            x ([type]): [description]

        Returns:
            [type]: [description]
        """
        x.data[:,:,0,:,:] = 0.0
        x.data[:,:,:,0,:] = 0.0
        x.data[:,:,:,:,0] = 0.0
        x.data[:,:,-1,:,:] = 0.0
        x.data[:,:,:,-1,:] = 0.0
        x.data[:,:,:,:,-1] = 0.0
        
        return x
    
    
    def tissue_domain(self, m, phi_brain):
        """Fraction of each voxel in which tumor can live: brain that is not CSF.

        Defined by the absence of CSF, not by the presence of white and grey matter, because
        the tumor uses those up in its own core.
        """
        csf = m[:,2:3,...]
        if self.tissue_model == 'transport':
            # CSF density changes where the flow expands or compresses, so use its share
            healthy = m[:,0:1,...] + m[:,1:2,...]
            phi_tumor = phi_brain*healthy/(healthy + csf).clamp(min=1e-6)
        else:
            phi_tumor = phi_brain - csf

        return phi_tumor.clamp(min=0.0, max=1.0)


    def update_lame_coeff(self, m, c, phi_brain):
        """Lame coefficients averaged over the materials in a voxel, by volume fraction.

        c is the tumor density within the tissue part of a voxel, so its volume fraction is
        phi_tumor*c. Dividing by the sum of the fractions matters where the flow has thinned out
        or compressed the tissue: a plain sum makes stretched voxels softer, so they stretch more.
        """
        weights = torch.cat((m, self.tissue_domain(m, phi_brain)*c), 1)
        # a trace of CSF keeps voxels defined that are outside the brain or have been emptied
        weights[:,2:3,...] += 1e-3
        weights = weights/torch.sum(weights, 1, keepdim=True)
        self.lamda = torch.sum(weights*self.E*self.nu/((1.+self.nu)*(1.-2.*self.nu)), 1, keepdim=True)
        self.mu = torch.sum(weights*self.E/(2.*(1. + self.nu)), 1, keepdim=True)


    @staticmethod
    def neighbours(x):
        """The 6 face neighbours of every voxel (zero outside the box)."""
        p = F.pad(x, (1,1,1,1,1,1), mode='constant')
        return (p[:,:,1:-1,1:-1,2:], p[:,:,1:-1,1:-1,:-2],
                p[:,:,1:-1,2:,1:-1], p[:,:,1:-1,:-2,1:-1],
                p[:,:,2:,1:-1,1:-1], p[:,:,:-2,1:-1,1:-1])


    def precompute_c(self, c, m, v, phi_brain):
        """Explicit part of   phi*dc/dt = div(phi*D*grad(c)) + phi*(-div(c*v) + rho*c*(1-c))

        Diffusion is in flux form with one coefficient per voxel face, so what leaves a voxel
        enters its neighbour. The harmonic mean makes a face coefficient zero as soon as one
        side is not tissue, which is the no-flux condition.
        """
        # soft domain, and mean diffusivity of the tissue in it
        pw, pg = m[:,0:1,...], m[:,1:2,...]
        phi_tumor = self.tissue_domain(m, phi_brain)
        D = (pw*self.Dw + pg*self.Dg + 1e-8*self.Dw)/(pw + pg + 1e-8)
        tissue = (phi_tumor > self.phi_min).to(c.dtype)
        c = c*tissue

        # face coefficients phi*D/(phi_i*dx^2)
        w = phi_tumor*(phi_tumor*D)*tissue
        scale = tissue/(phi_tumor.clamp(min=max(self.phi_min, 1e-6))*self.h**2)
        faces = [2.0*w*wn/(w + wn).clamp(min=1e-30)*scale for wn in self.neighbours(w)]

        # diffusion term
        diff = sum(f*(cn - c) for f, cn in zip(faces, self.neighbours(c)))

        # advection term
        adv = -c*self.compute_div(v) - (1.0-self.epsilon)*torch.sum(v*self.compute_grad(c), 1, keepdim=True)

        # reaction term: exact solution of dc/dt = rho*c*(1-c) over dt, never overshoots 1
        growth = float(np.exp(self.rho*self.dt))
        reac = (c*growth/(1.0 + c*(growth - 1.0)) - c)/self.dt

        # total term irrespective of c_new
        const_c = c + self.dt*((1.0-self.epsilon)*diff + adv + reac)

        return const_c, faces, tissue, phi_tumor, adv


    def transport_rhs(self, m, v):
        """Minus the transport term of every tissue."""
        div = torch.cat([self.compute_div(m[:,i:i+1,...]*v) for i in range(3)], 1)
        if self.tissue_model == 'conversion':
            # CSF is carried along without compression: df/dt + v*grad(f) = 0
            div[:,2:3,...] = torch.sum(v*self.compute_grad(m[:,2:3,...]), 1, keepdim=True)

        return -div


    def update_c(self, c, v, const_c, faces, tissue):
        """One Jacobi sweep of the implicit part of the c equation."""
        # derivatives without central element in diff operator
        diff = sum(f*cn for f, cn in zip(faces, self.neighbours(c)))
        adv = -torch.sum(v*self.compute_grad(c), 1, keepdim=True)

        # denominator for update
        den_c = (1.0 + self.dt*self.epsilon*sum(faces)).pow_(-1)

        c = (const_c + self.dt*self.epsilon*(diff + adv))*den_c*tissue
        c = self.apply_boundary(c)
        c = c.clamp(min=0.0, max=1.0)

        return c


    def update_m(self, m, v, const_m, relax):
        """One relaxed sweep of the implicit part of the tissue transport."""
        m = m + relax*(const_m + self.epsilon*self.dt*self.transport_rhs(m, v) - m)

        return self.apply_boundary(m).clamp(min=0.0)


    def convert_tissue(self, m, growth):
        """Take the volume of new tumor cells out of white and grey matter, by local share.

        A trace (1e-4) of tissue is always left, so that the white/grey ratio, and with it the
        diffusivity, stays defined in the tumor core.
        """
        healthy = m[:,0:1,...] + m[:,1:2,...]
        left = torch.maximum(healthy - growth, healthy.clamp(max=1e-4))
        factor = left/healthy.clamp(min=1e-12)

        return torch.cat((m[:,0:2,...]*factor, m[:,2:3,...]), 1)


    def elastic_op(self, u):
        """Navier-Lame operator  div(mu*(grad(u) + grad(u)^T)) + grad(lambda*div(u))

        lambda and mu vary in space and stay inside the outer derivative. For constant
        coefficients this is mu*lap(u) + (lambda+mu)*grad(div(u)).
        """
        grads = [self.compute_grad(u[:,j:j+1,...]) for j in range(3)]    # grads[j][:,i] = d_i u_j
        div_u = grads[0][:,0:1,...] + grads[1][:,1:2,...] + grads[2][:,2:3,...]
        out = self.compute_grad(self.lamda*div_u)

        rows = []
        for i in range(3):
            ui = u[:,i:i+1,...]
            lap = sum(f*(un - ui) for f, un in zip(self.mu_faces, self.neighbours(ui)))
            transposed = torch.cat([grads[j][:,i:i+1,...] for j in range(3)], 1)
            rows.append(lap + self.compute_div(self.mu*transposed))

        return out + torch.cat(rows, 1)


    def solve_u(self, u, c, phi_brain):
        """Solve elastic_op(u) = gamma*grad(c), u = 0 outside the brain, to a relative residual u_tol.

        The operator is symmetric and negative definite, so this is conjugate gradients with a
        diagonal preconditioner, started from the previous u.
        """
        mask = self.apply_boundary((phi_brain > 0.9).to(u.dtype))

        self.mu_faces = [0.5*(self.mu + mn)/self.h**2 for mn in self.neighbours(self.mu)]
        nb = self.neighbours(self.lamda + self.mu)
        diag = sum(self.mu_faces) + torch.cat((nb[0]+nb[1], nb[2]+nb[3], nb[4]+nb[5]), 1)/(4*self.h**2)
        inv_diag = mask/diag.clamp(min=1e-30)

        b = -self.gamma*self.compute_grad(c)*mask
        b_norm = float((b*b*inv_diag).sum())**0.5
        u = u*mask
        if not np.isfinite(b_norm):
            raise FloatingPointError("NaN or inf in c or in the tissue maps")
        if b_norm == 0.0:
            return torch.zeros_like(u)

        r = b + self.elastic_op(u)*mask
        z = r*inv_diag
        p = z.clone()
        rz = (r*z).sum()
        self.u_iterations = 0
        while float(rz)**0.5 > self.u_tol*b_norm and self.u_iterations < self.u_maxiter:
            q = -self.elastic_op(p)*mask
            alpha = rz/(p*q).sum()
            u = u + alpha*p
            r = r - alpha*q
            z = r*inv_diag
            rz_new = (r*z).sum()
            p = z + (rz_new/rz)*p
            rz = rz_new
            self.u_iterations += 1
        self.u_residual = float(rz)**0.5/b_norm
        if not self.u_residual <= self.u_tol:
            warnings.warn("elasticity solve stopped at relative residual %.1e" % self.u_residual)

        return u


    def solver_step(self, c, m, u, v, phi_brain, m_0, iter_=2):
        """Advance tumor, tissue, displacement and velocity by one time step dt.

        Args:
            c: tumor density, (1, 1, X, Y, Z)
            m: white matter, grey matter, CSF fractions, (1, 3, X, Y, Z)
            u: displacement [m], (1, 3, X, Y, Z)
            v: velocity [m/day] of the previous step, (1, 3, X, Y, Z)
            phi_brain: sum of the initial tissue fractions, (1, 1, X, Y, Z)
            m_0: initial tissue fractions, the same tensor values as m in the first call
            iter_: no longer used, kept so that existing calls work

        Returns:
            c, m, u, v at the new time. self.cfl is the largest motion of tissue in
            this step, in voxels.
        """
        # limit value between [0, 1]
        c = c.clamp(min=0.0, max=1.0)
        c_init = copy.deepcopy(c)
        m_init = copy.deepcopy(m)
        u_init = copy.deepcopy(u)
        # print('M:', torch.amin(m),torch.amax(m))

        if self.tissue_model == 'conversion' and torch.equal(m, m_0):
            # first time step: the initial tumor takes its volume from the tissue as well
            m_init = self.convert_tissue(m_init, self.tissue_domain(m_init, phi_brain)*c_init)
            m = m_init

        # redoing everything to properly time it
        const_m = m_init + (1.0-self.epsilon)*self.dt*self.transport_rhs(m_init, v)
        const_c, faces, tissue, phi_tumor, adv_old = self.precompute_c(c_init, m_init, v, phi_brain)
        m_moved = m_init

        for self.outer_iterations in range(1, self.MaxIter + 1):
            c_prev = c

            self.update_lame_coeff(m, c, phi_brain)

            # compute the update of u
            u_old, u = u, self.solve_u(u, c, phi_brain)
            if self.outer_iterations > 4:
                # averaging stops soft voxels at the CSF border from cycling between two states
                u = 0.5*(u + u_old)
            v = (u-u_init)/self.dt
            speed = v.norm(dim=1, keepdim=True)*self.dt/self.h      # in voxels per time step

            # Transport has imaginary eigenvalues of up to sqrt(3)*epsilon*speed. With this
            # relaxation the sweeps converge for any velocity; without it only for small ones.
            relax = 1.0/(1.0 + 3.0*(self.epsilon*float(speed.max()))**2)
            sweep_tol = 0.05*self.c_tol*relax

            # compute the update of c
            for _ in range(300):
                c_old = c
                c = c + relax*(self.update_c(c, v, const_c, faces, tissue) - c)
                if float((c - c_old).abs().max()) < sweep_tol:
                    break

            # compute the update of m
            for _ in range(300):
                m_old = m_moved
                m_moved = self.update_m(m_moved, v, const_m, relax)
                if float((m_moved - m_old).abs().max()) < sweep_tol:
                    break
            m = m_moved
            if self.tissue_model == 'conversion':
                # change of c that is not transport, i.e. diffusion and growth
                adv_new = -torch.sum(v*self.compute_grad(c), 1, keepdim=True)
                growth = c - c_init - self.dt*(adv_old + self.epsilon*adv_new)
                m = self.convert_tissue(m, phi_tumor*tissue*growth)

            change = float((c - c_prev).abs().max())
            if change < self.c_tol:
                break

        if self.MaxIter > 1 and change > 0.01:
            warnings.warn("tumor density still changes by more than 0.01 after MaxIter outer iterations, reduce dt")

        # Judged on tissue only: single CSF voxels next to the tumor are so soft that they can
        # jump by more than this at any dt.
        self.cfl = float((speed*(self.tissue_domain(m, phi_brain) > 0.5)).max())
        if self.cfl > 1.0:
            warnings.warn("tissue moves more than one voxel per time step, reduce dt")

        return c, m, u, v
