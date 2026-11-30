#!/usr/bin/env python
# -*- Mode: python; tab-width: 4; indent-tabs-mode:nil; coding:utf-8 -*-

#    rowlbfgs.py
#
#    A batched L-BFGS minimizing every row of a tensor on its own.
#
#    Copyright (C) 2026 Valentina Sora
#                       <sora.valentina1@gmail.com>
#
#    This program is free software: you can redistribute it and/or
#    modify it under the terms of the GNU General Public License as
#    published by the Free Software Foundation, either version 3 of
#    the License, or (at your option) any later version.
#
#    This program is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
#    GNU General Public License for more details.
#
#    You should have received a copy of the GNU General Public
#    License along with this program.
#    If not, see <http://www.gnu.org/licenses/>.


#######################################################################


# Set the module's description.
__doc__ = \
    "A batched L-BFGS minimizing every row of a tensor on its own, " \
    "with its own curvature history and backtracking (Armijo) line " \
    "search."


#######################################################################


# Import from the standard library.
import logging as log
import time
from typing import Callable

# Import from third-party libraries.
import torch


#######################################################################


# Get the module's logger.
logger = log.getLogger(__name__)


#######################################################################


def _dot(a: torch.Tensor,
         b: torch.Tensor) -> torch.Tensor:
    """Sum the product of two tensors over the last dimension, adding
    the coordinates in a fixed order.

    Parameters
    ----------
    a : :class:`torch.Tensor`
        The first tensor.

    b : :class:`torch.Tensor`
        The second tensor, shaped as the first.

    Returns
    -------
    dot : :class:`torch.Tensor`
        The sums, shaped as the tensors without the last dimension.
    """

    # Start with the first coordinate.
    out = a[..., 0] * b[..., 0]

    # For each other coordinate (no reduction kernel, so a row's sum
    # does not depend on the number of rows)
    for j in range(1,
                   a.shape[-1]):

        # Add it.
        out = out + a[..., j] * b[..., j]

    # Return the sums.
    return out


#######################################################################


def _direction(g: torch.Tensor,
               s: torch.Tensor,
               y: torch.Tensor,
               rho: torch.Tensor,
               k: torch.Tensor) -> torch.Tensor:
    """Get each row's L-BFGS direction by the two-loop recursion.

    Parameters
    ----------
    g : :class:`torch.Tensor`
        The rows' gradients, shaped (rows, dim).

    s : :class:`torch.Tensor`
        The rows' past steps, newest last, shaped (rows, history,
        dim).

    y : :class:`torch.Tensor`
        The rows' past gradient changes, shaped as ``s``.

    rho : :class:`torch.Tensor`
        The inverse curvatures (1 / s.y), shaped (rows, history).

    k : :class:`torch.Tensor`
        The number of stored pairs per row.

    Returns
    -------
    d : :class:`torch.Tensor`
        The directions, shaped (rows, dim).
    """

    # Get the history's length.
    m = s.shape[1]

    # Get which stored pairs are valid (the newest 'k' of each row).
    valid = torch.arange(m,
                         device = g.device)[None, :] \
        >= (m - k)[:, None]

    # Start the first loop from the gradient.
    q = g.clone()

    # Initialize the first loop's coefficients.
    alpha = torch.zeros(rho.shape,
                        dtype = g.dtype,
                        device = g.device)

    # For each pair, newest first
    for i in reversed(range(m)):

        # Get its coefficient (zero if the pair is not stored).
        alpha_i = torch.where(valid[:, i],
                              rho[:, i] * _dot(a = s[:, i],
                                               b = q),
                              0.0)

        # Keep it.
        alpha[:, i] = alpha_i

        # Remove its component.
        q = q - alpha_i[:, None] * y[:, i]

    # Get the newest pair's curvatures.
    sy = _dot(a = s[:, -1],
              b = y[:, -1])
    yy = _dot(a = y[:, -1],
              b = y[:, -1])

    # Get the scale s.y / y.y (1 for the rows without history).
    gamma = torch.where(k > 0,
                        sy / torch.where(yy > 0,
                                         yy,
                                         1.0),
                        1.0)

    # Start the second loop.
    r = gamma[:, None] * q

    # For each pair, oldest first
    for i in range(m):

        # Get its second coefficient.
        beta_i = rho[:, i] * _dot(a = y[:, i],
                                  b = r)

        # Add its component (zero if the pair is not stored).
        r = r + torch.where(valid[:, i],
                            alpha[:, i] - beta_i,
                            0.0)[:, None] * s[:, i]

    # Return the descent directions.
    return -r


#######################################################################


def minimize_rows(fun: Callable,
                  x0: torch.Tensor,
                  iterations: int,
                  history_size: int,
                  lr: float,
                  c1: float,
                  shrink: float,
                  max_ls: int,
                  tolerance_grad: float,
                  tolerance_change: float) -> \
                    tuple[torch.Tensor, torch.Tensor,
                          torch.Tensor, list[tuple]]:
    """Minimize every row of a tensor with its own L-BFGS.

    Parameters
    ----------
    fun : :class:`collections.abc.Callable`
        A function taking points (rows, dim) and their rows' indexes
        and returning each point's value (rows,) and gradient (rows,
        dim); a row's result must depend only on that row.

    x0 : :class:`torch.Tensor`
        The starting points, shaped (rows, dim).

    iterations : :class:`int`
        The maximum number of iterations.

    history_size : :class:`int`
        The number of past pairs each row keeps.

    lr : :class:`float`
        The step size tried first (times 1 / the gradient's L1 norm,
        at most 1, for a row without history).

    c1 : :class:`float`
        The Armijo condition's constant.

    shrink : :class:`float`
        The factor a rejected step size is multiplied by.

    max_ls : :class:`int`
        The maximum number of step sizes tried per iteration (a row
        with none accepted stops).

    tolerance_grad : :class:`float`
        The largest gradient entry below which a row stops.

    tolerance_change : :class:`float`
        The fall of the value below which a row stops.

    Returns
    -------
    x : :class:`torch.Tensor`
        The final points, shaped (rows, dim).

    f : :class:`torch.Tensor`
        Their values, shaped (rows,).

    steps : :class:`torch.Tensor`
        The steps each row took.

    record : :class:`list`
        Per iteration: the iteration, the active rows, the
        function's evaluations of rows, and the CPU and wall clock
        times (s).
    """

    # Copy the starting points.
    x = x0.detach().clone()

    # Get the number of rows, the dimension, the device and the type.
    n, dim = x.shape
    dev, dt = x.device, x.dtype

    # Evaluate the starting points.
    f, g = fun(x,
               torch.arange(n,
                            device = dev))

    # Initialize the histories and the counts of stored pairs.
    s_hist = torch.zeros((n, history_size, dim),
                         dtype = dt,
                         device = dev)
    y_hist = torch.zeros_like(s_hist)
    rho = torch.zeros((n, history_size),
                      dtype = dt,
                      device = dev)
    k = torch.zeros(n,
                    dtype = torch.long,
                    device = dev)

    # Initialize the active rows, the steps and the record.
    active = torch.ones(n,
                        dtype = torch.bool,
                        device = dev)
    steps = torch.zeros(n,
                        dtype = torch.long,
                        device = dev)
    record = []

    #-----------------------------------------------------------------#

    # For each iteration
    for it in range(1,
                    iterations + 1):

        # Mark the CPU and wall clock start times of the iteration.
        time_cpu, time_wall = time.process_time(), time.time()

        # Get the active rows.
        rows = active.nonzero(as_tuple = True)[0]

        # If none is left
        if len(rows) == 0:

            # Stop.
            break

        # Get their points, values and gradients.
        xa, fa, ga = x[rows], f[rows], g[rows]

        # Get their directions and slopes.
        d = _direction(g = ga,
                       s = s_hist[rows],
                       y = y_hist[rows],
                       rho = rho[rows],
                       k = k[rows])
        gd = _dot(a = ga,
                  b = d)

        # Get the rows whose direction is not a descent one.
        bad = ~(gd < 0)

        # Send them down the gradient instead.
        d = torch.where(bad[:, None],
                        -ga,
                        d)
        gd = torch.where(bad,
                         -_dot(a = ga,
                               b = ga),
                         gd)

        # Get the rows starting afresh (no history, or a reset).
        fresh = (k[rows] == 0) | bad

        # Clear the reset rows' histories.
        k[rows[bad]] = 0

        # Get the first step sizes: 'lr', or 'lr' over the gradient's
        # L1 norm (at most 'lr') for the fresh rows.
        l1 = _dot(a = ga.abs(),
                  b = torch.ones_like(ga))
        t = torch.where(fresh,
                        torch.clamp(1.0 / l1,
                                    max = 1.0) * lr,
                        torch.full_like(l1,
                                        lr))

        #-------------------------------------------------------------#

        # Initialize the accepted points, values, gradients and flags.
        x_new, f_new, g_new = xa.clone(), fa.clone(), ga.clone()
        accepted = torch.zeros(len(rows),
                               dtype = torch.bool,
                               device = dev)

        # Start with every row searching, and no evaluations.
        pending = torch.arange(len(rows),
                               device = dev)
        evaluations = 0

        # For each step size tried
        for _ in range(max_ls):

            # Get the trial points.
            xt = xa[pending] + t[pending, None] * d[pending]

            # Evaluate them.
            ft, gt = fun(xt,
                         rows[pending])
            evaluations += len(pending)

            # Get those meeting the Armijo condition.
            ok = torch.isfinite(ft) \
                & (ft <= fa[pending] + c1 * t[pending] * gd[pending])

            # Accept them.
            done = pending[ok]
            x_new[done] = xt[ok]
            f_new[done] = ft[ok]
            g_new[done] = gt[ok]
            accepted[done] = True

            # Keep the others searching, with smaller steps.
            pending = pending[~ok]
            t[pending] = t[pending] * shrink

            # If no row is searching
            if len(pending) == 0:

                # Stop the line search.
                break

        #-------------------------------------------------------------#

        # Get the steps, the gradients' changes and their products.
        s = x_new - xa
        y = g_new - ga
        sy = _dot(a = s,
                  b = y)

        # Get the rows whose pair has positive curvature.
        keep = accepted & (sy > 1e-10)
        upd = rows[keep]

        # Push their pairs into their histories, newest last.
        s_hist[upd] = torch.cat([s_hist[upd, 1:], s[keep, None]],
                                1)
        y_hist[upd] = torch.cat([y_hist[upd, 1:], y[keep, None]],
                                1)
        rho[upd] = torch.cat([rho[upd, 1:],
                              (1.0 / sy[keep])[:, None]],
                             1)
        k[upd] = torch.clamp(k[upd] + 1,
                             max = history_size)

        # Get the rows that stop: no step accepted, a small gradient
        # or a small fall.
        stop = (~accepted) \
            | (g_new.abs().amax(1) <= tolerance_grad) \
            | ((fa - f_new).abs() <= tolerance_change)

        # Update the rows' points, values, gradients and steps.
        x[rows], f[rows], g[rows] = x_new, f_new, g_new
        steps[rows[accepted]] += 1

        # Retire the stopping rows.
        active[rows[stop]] = False

        # Record the iteration and its CPU and wall clock times.
        record.append((it, len(rows), evaluations,
                       time.process_time() - time_cpu,
                       time.time() - time_wall))

        # Inform the user.
        logger.info(
            f"Iteration {it}: {len(rows)} active rows, "
            f"{evaluations} evaluations, mean value "
            f"{float(f.mean()):.3f}.")

    #-----------------------------------------------------------------#

    # Return the points, their values, the steps and the record.
    return x, f, steps, record
