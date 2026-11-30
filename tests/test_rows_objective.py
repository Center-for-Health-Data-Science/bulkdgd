# Import from the standard library.
from types import SimpleNamespace

# Import from third-party libraries.
import torch

# Import from bulkdgd.
from bulkdgd.core.models import BulkDGD


class _Stub:

    """A linear stand-in for a model, recording its batch sizes.
    """

    def __init__(self):
        """Initialize the stand-in.

        Returns
        -------
        None
        """

        # Get a seeded generator.
        gen = torch.Generator().manual_seed(5)

        # Draw the linear decoder's weights.
        self.weight = torch.randn(3,
                                  4,
                                  generator = gen,
                                  dtype = torch.float64)

        # Set the device.
        self.device = torch.device("cpu")

        # Initialize the batch sizes seen.
        self.sizes = []

        # Set an output module without dispersion regularization.
        self.decoder = SimpleNamespace(nb = SimpleNamespace(
            dispersion_regularization = lambda **kwargs: 0.0))

    def _get_candidates_recon_loss(self,
                                   spec,
                                   batch,
                                   z):
        """Get a batch's squared errors per gene.

        Parameters
        ----------
        spec : :class:`types.SimpleNamespace`
            The search's shared settings.

        batch : :class:`types.SimpleNamespace`
            The batch.

        z : :class:`torch.Tensor`
            The batch's candidates.

        Returns
        -------
        loss : :class:`torch.Tensor`
            The errors, shaped (batch, 1, 1, genes).

        pred : :class:`torch.Tensor`
            The predictions.

        pred_log_r_values : :obj:`None`
            No r-values.
        """

        # Record the batch's size.
        self.sizes.append(batch.n)

        # Get the predictions.
        pred = z @ self.weight

        # Get the squared errors.
        loss = ((pred - batch.exp) ** 2).view(batch.n,
                                              1,
                                              1,
                                              -1)

        # Return the errors and the predictions.
        return loss, pred, None

    def _get_latent_loss(self,
                         z,
                         reduction,
                         latent_lambda):
        """Get each candidate's latent loss (half its squared norm).

        Parameters
        ----------
        z : :class:`torch.Tensor`
            The candidates.

        reduction : :obj:`None`
            No reduction.

        latent_lambda : :class:`float`
            The weight of the latent loss (unused).

        Returns
        -------
        loss : :class:`torch.Tensor`
            The losses.
        """

        # Return the losses.
        return 0.5 * (z ** 2).sum(-1)


def _evaluate(stub,
              z,
              row_samples,
              rows_per_batch,
              loss_reduction_type = "sum"):
    """Get every row's loss and gradient from the stand-in.

    Parameters
    ----------
    stub : :class:`_Stub`
        The stand-in.

    z : :class:`torch.Tensor`
        The rows' candidates.

    row_samples : :class:`torch.Tensor`
        Every row's sample.

    rows_per_batch : :class:`int`
        The rows decoded together.

    loss_reduction_type : :class:`str`, ``"sum"``
        The method to reduce the loss over the genes.

    Returns
    -------
    loss : :class:`torch.Tensor`
        The rows' losses.

    grad : :class:`torch.Tensor`
        Their gradients.
    """

    # Get a seeded generator.
    gen = torch.Generator().manual_seed(9)

    # Draw the samples' counts.
    data = SimpleNamespace(
        exp = torch.randn(4,
                          4,
                          generator = gen,
                          dtype = torch.float64),
        mean_exp = torch.ones(4,
                              dtype = torch.float64))

    # Set the search's settings.
    spec = SimpleNamespace(genes_mask = None,
                           latent_lambda = 1.0,
                           loss_reduction_type = loss_reduction_type)

    # Return the rows' losses and gradients.
    return BulkDGD._rows_objective(stub,
                                   z = z,
                                   rows = torch.arange(len(z)),
                                   data = data,
                                   spec = spec,
                                   row_samples = row_samples,
                                   rows_per_batch = rows_per_batch)


def _rows_fixture():
    """Draw seven rows' candidates and their samples.

    Returns
    -------
    z : :class:`torch.Tensor`
        The candidates, shaped (7, 3).

    row_samples : :class:`torch.Tensor`
        Every row's sample.
    """

    # Get a seeded generator.
    gen = torch.Generator().manual_seed(13)

    # Draw the candidates.
    z = torch.randn(7,
                    3,
                    generator = gen,
                    dtype = torch.float64)

    # Set their samples.
    row_samples = torch.tensor([0, 0, 1, 1, 2, 3, 3])

    # Return the candidates and their samples.
    return z, row_samples


def test_short_batches_are_padded_to_whole_batches():
    """Check that every decoded batch has the same size.

    Returns
    -------
    None
    """

    # Get the stand-in and the rows.
    stub = _Stub()
    z, row_samples = _rows_fixture()

    # Get the rows' losses and gradients.
    loss, grad = _evaluate(stub = stub,
                           z = z,
                           row_samples = row_samples,
                           rows_per_batch = 5)

    # Check the batch sizes and the outputs' shapes.
    assert stub.sizes == [5, 5]
    assert loss.shape == (7,)
    assert grad.shape == (7, 3)


def test_rows_do_not_depend_on_the_rows_beside_them():
    """Check that a row's loss and gradient do not depend on its batch.

    Returns
    -------
    None
    """

    # Get the rows.
    z, row_samples = _rows_fixture()

    # Get every row's loss and gradient.
    loss, grad = _evaluate(stub = _Stub(),
                           z = z,
                           row_samples = row_samples,
                           rows_per_batch = 5)

    # Get two of the rows' losses and gradients alone.
    loss_sub, grad_sub = _evaluate(stub = _Stub(),
                                   z = z[2:4],
                                   row_samples = row_samples[2:4],
                                   rows_per_batch = 5)

    # Check that they match bit for bit.
    assert torch.equal(loss_sub,
                       loss[2:4])
    assert torch.equal(grad_sub,
                       grad[2:4])


def test_mean_reduction_averages_over_the_genes():
    """Check that the 'mean' reduction averages the genes' losses.

    Returns
    -------
    None
    """

    # Get the rows.
    z, row_samples = _rows_fixture()

    # Get the rows' losses under both reductions.
    loss_sum, _ = _evaluate(stub = _Stub(),
                            z = z,
                            row_samples = row_samples,
                            rows_per_batch = 5)
    loss_mean, _ = _evaluate(stub = _Stub(),
                             z = z,
                             row_samples = row_samples,
                             rows_per_batch = 5,
                             loss_reduction_type = "mean")

    # Get the latent part, shared by both.
    latent = 0.5 * (z ** 2).sum(-1)

    # Check the reconstruction parts (four genes).
    assert torch.allclose((loss_sum - latent) / 4,
                          loss_mean - latent)
