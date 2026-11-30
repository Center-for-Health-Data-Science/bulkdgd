# Import from third-party libraries.
import torch

# Import from bulkdgd.
from bulkdgd.core import rowlbfgs


def _quadratic_rows(n,
                    dim,
                    seed = 3):
    """Build one convex quadratic per row, with a known minimum.

    Parameters
    ----------
    n : :class:`int`
        The number of rows.

    dim : :class:`int`
        The dimension of each row.

    seed : :class:`int`, ``3``
        The seed of the quadratics' draw.

    Returns
    -------
    fun : :class:`collections.abc.Callable`
        The rows' function (values and gradients).

    centres : :class:`torch.Tensor`
        The rows' minima, shaped (n, dim).
    """

    # Get a seeded generator.
    gen = torch.Generator().manual_seed(seed)

    # Draw the minima.
    centres = torch.randn(n,
                          dim,
                          generator = gen,
                          dtype = torch.float64)

    # Draw the curvatures' roots.
    roots = torch.randn(n,
                        dim,
                        dim,
                        generator = gen,
                        dtype = torch.float64)

    # Get positive definite curvatures.
    curvatures = roots @ roots.transpose(1,
                                         2) \
        + 0.5 * torch.eye(dim,
                          dtype = torch.float64)

    # Define the rows' function.
    def fun(x,
            rows):
        """Get some rows' values and gradients.

        Parameters
        ----------
        x : :class:`torch.Tensor`
            The rows' points.

        rows : :class:`torch.Tensor`
            Their indexes.

        Returns
        -------
        value : :class:`torch.Tensor`
            Their values.

        grad : :class:`torch.Tensor`
            Their gradients.
        """

        # Get the points' offsets from their minima.
        diff = x - centres[rows]

        # Get the gradients.
        grad = (curvatures[rows] @ diff.unsqueeze(-1)).squeeze(-1)

        # Return the values and the gradients.
        return 0.5 * (diff * grad).sum(-1), grad

    # Return the function and the minima.
    return fun, centres


def _minimize(fun,
              x0,
              iterations = 200):
    """Minimize the rows with fixed L-BFGS settings.

    Parameters
    ----------
    fun : :class:`collections.abc.Callable`
        The rows' function.

    x0 : :class:`torch.Tensor`
        The starting points.

    iterations : :class:`int`, ``200``
        The maximum number of iterations.

    Returns
    -------
    result : :class:`tuple`
        The points, values, steps and record.
    """

    # Return the minimization's result.
    return rowlbfgs.minimize_rows(fun = fun,
                                  x0 = x0,
                                  iterations = iterations,
                                  history_size = 10,
                                  lr = 1.0,
                                  c1 = 1e-4,
                                  shrink = 0.5,
                                  max_ls = 30,
                                  tolerance_grad = 1e-10,
                                  tolerance_change = 0.0)


def test_rows_reach_their_own_minima():
    """Check that every row reaches its own minimum.

    Returns
    -------
    None
    """

    # Get the quadratics.
    fun, centres = _quadratic_rows(n = 12,
                                   dim = 5)

    # Minimize them from the origin.
    x, f, steps, _ = _minimize(fun = fun,
                               x0 = torch.zeros(12,
                                                5,
                                                dtype = torch.float64))

    # Check the points, the values and the steps.
    assert torch.allclose(x,
                          centres,
                          atol = 1e-6)
    assert bool((f < 1e-10).all())
    assert bool((steps > 0).all())


def test_rows_do_not_depend_on_each_other():
    """Check that a row's path is the same alone or with others.

    Returns
    -------
    None
    """

    # Get the quadratics and the starting points.
    fun, _ = _quadratic_rows(n = 12,
                             dim = 5)
    x0 = torch.zeros(12,
                     5,
                     dtype = torch.float64)

    # Minimize every row together.
    x_all, f_all, _, _ = _minimize(fun = fun,
                                   x0 = x0,
                                   iterations = 7)

    # Minimize the first five rows alone.
    x_first, f_first, _, _ = _minimize(fun = fun,
                                       x0 = x0[:5],
                                       iterations = 7)

    # Minimize the other rows alone (their indexes shifted by five).
    x_last, f_last, _, _ = \
        _minimize(fun = lambda x, rows: fun(x,
                                            rows + 5),
                  x0 = x0[5:],
                  iterations = 7)

    # Check that the paths match bit for bit.
    assert torch.equal(x_all,
                       torch.cat([x_first, x_last]))
    assert torch.equal(f_all,
                       torch.cat([f_first, f_last]))


def test_fixed_order_dot_matches_a_sum():
    """Check the fixed-order dot product against a plain sum.

    Returns
    -------
    None
    """

    # Get a seeded generator.
    gen = torch.Generator().manual_seed(11)

    # Draw two tensors.
    a = torch.randn(4,
                    3,
                    7,
                    generator = gen,
                    dtype = torch.float64)
    b = torch.randn(4,
                    3,
                    7,
                    generator = gen,
                    dtype = torch.float64)

    # Check the dot product.
    assert torch.allclose(rowlbfgs._dot(a = a,
                                        b = b),
                          (a * b).sum(-1))
