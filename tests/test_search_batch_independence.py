#    test_search_batch_independence.py
#
#    Check that a sample's search results do not depend on the other
#    samples searched with it.


#######################################################################


# Import from the standard library.
import copy
import pathlib

# Import from third-party libraries.
import numpy as np
import pandas as pd
import pytest
import torch

# Import from bulkdgd.
from bulkdgd.core import outputmodules
from bulkdgd.core.models import BulkDGD


#######################################################################


# Set the devices tested (the GPU's, if any).
DEVICES = \
    ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

# Skip a search's test without a GPU (the CPU's matrix products
# depend on the batch's shape).
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(),
                               reason = "no GPU")

# Set the training's options (short).
CONFIG_TRAIN = {
    "n_epochs" : 3,
    "latent_type" : "tgmm",
    "loss_reduction_type" : "sum",
    "data_loader_options" : {
        "train" : {"batch_size" : 4, "shuffle" : True},
        "test" : {"batch_size" : 4, "shuffle" : False}},
    "reporting_options" : {
        "metrics" : {"latent" : ["bic"]},
        "loss" : {"latent" : {"norm_type" : "n_samples"},
                  "decoder" : {"norm_type" : "n_samples"},
                  "total" : {"norm_type" : "n_samples"}},
        "optional_outputs" : {
            "model_epoch" : {"enabled" : False, "stride" : 1,
                             "dir" : "model_epoch"},
            "representations_epoch" : {"enabled" : False,
                                       "stride" : 1,
                                       "dir" : "representations"},
            "latent_probs_epoch" : {"enabled" : False, "stride" : 1,
                                    "dir" : "latent_probs"},
            "latent_means_epoch" : {"enabled" : False, "stride" : 1,
                                    "dir" : "latent_means"}}},
    "latent_training_options" : {
        "loss_calculation" : {"lambda" : 1.0},
        "fitting" : {"first_epoch" : 1, "refit_final" : True,
                     "refit_interval" : 0,
                     "max_iter_first_epoch" : 50,
                     "max_iter_full_refit" : 20,
                     "max_iter_warm_refit" : 20,
                     "max_iter_final_refit" : 50},
        "components_removal_type" : None},
    "decoder_training_options" : {
        "optimizer_type" : "adamw",
        "optimizer_options" : {"lr" : 0.01, "weight_decay" : 0.1,
                               "betas" : [0.9, 0.999]},
        "grad_clipping_max_norm" : 1.0e8,
        "lr_scheduler_type" : None},
    "representations_training_options" : {
        "test_noise_type" : "none",
        "train_noise_type" : "none",
        "optimizer_type" : "adamw",
        "optimizer_options" : {"lr" : 0.01, "weight_decay" : 0.0,
                               "betas" : [0.9, 0.999]},
        "grad_clipping_max_norm" : 1.0e8,
        "lr_scheduler_type" : None},
    "early_stopping_type" : None,
    "early_stopping_options" : {"patience" : 10},
    "gmm_final_training_options" : {"fit" : "covariance_only"}}

# Set the search's options (the rerun's, shortened; the second
# optimization's last batch is a short one).
CONFIG_REP = {
    "scheme_type" : "two_opt",
    "use_batch_size_padding" : True,
    "latent_type" : "tgmm",
    "n_rep_per_comp" : 1,
    "data_loader_options" : {"batch_size" : 4, "shuffle" : False},
    "reporting_options" : {
        "loss" : {"reduction_type" : "sum",
                  "latent" : {"norm_type" : "n_samples",
                              "lambda" : 1.0},
                  "decoder" : {"norm_type" : "n_samples"},
                  "total" : {"norm_type" : "n_samples"}}},
    "scheme_options" : {
        "loss_reduction_type" : "sum",
        "latent_loss_calculation" : {"lambda" : 1.0},
        "initialization" : {"seed" : 7, "mode" : "count_keyed"},
        "optimization_1" : {
            "epochs" : 3,
            "auto_lr" : False,
            "optimizer_type" : "adamw",
            "optimizer_options" : {"lr" : 0.01, "weight_decay" : 0.0,
                                   "betas" : [0.9, 0.999]},
            "candidate_lbfgs" : {"iterations" : 5,
                                 "history_size" : 10,
                                 "rows_per_batch" : 10}},
        "optimization_2" : {
            "epochs" : 4,
            "auto_lr" : False,
            "optimizer_type" : "adamw",
            "optimizer_options" : {"lr" : 0.01, "weight_decay" : 0.0,
                                   "betas" : [0.9, 0.999]},
            "rows_per_batch" : 8}}}

# Set the number of genes (odd, so the rows' starts differ in
# alignment) and of samples.
N_GENES = 1001
N_SAMPLES = 10


#######################################################################


def _get_model(tmp_path: pathlib.Path,
               scaling_factor: str,
               device: str) -> tuple[BulkDGD, pd.DataFrame]:
    """Get a small model, trained briefly, and some samples.

    Parameters
    ----------
    tmp_path : :class:`pathlib.Path`
        The test's folder.

    scaling_factor : :class:`str`
        The model's scaling factor.

    device : :class:`str`
        The model's device.

    Returns
    -------
    model : :class:`bulkdgd.core.models.BulkDGD`
        The model.

    df : :class:`pandas.DataFrame`
        The samples searched, one a row.
    """

    # Set the genes.
    genes = [f"ENSG{i:011d}" for i in range(1, N_GENES + 1)]

    # Write the genes' file.
    genes_file = tmp_path / "genes.txt"
    genes_file.write_text("\n".join(genes) + "\n")

    # Draw the counts (at least one read a gene).
    rng = np.random.default_rng(3)
    counts = rng.negative_binomial(2,
                                   rng.uniform(0.01, 0.5,
                                               size = (24, N_GENES)))
    df = pd.DataFrame(counts + 1.0,
                      index = [f"sample_{i}" for i in range(24)],
                      columns = genes)

    # Seed the decoder's initial weights.
    torch.manual_seed(11)

    # Get the model.
    model = BulkDGD(
        latent_dim = 3,
        latent_type = "tgmm",
        latent_options = {"n_components" : 5,
                          "covariance_type" : "tied_spherical",
                          "random_state" : 0},
        decoder_options = {
            "n_units_hidden_layers" : [8, 16],
            "activations" : ["relu", "relu"],
            "output_module_name" : "nb_full_dispersion",
            "output_module_options" : {"activation" : "softplus"}},
        genes_txt_file = str(genes_file),
        scaling_factor = scaling_factor,
        dtype = "float64",
        device = device)

    # Train it.
    model.train(df_samples = df,
                names_train = list(df.index[:14]),
                names_test = list(df.index[14:]),
                config_train = copy.deepcopy(CONFIG_TRAIN),
                gmm_pth_file = str(tmp_path / "gmm.pth"),
                dec_pth_file = str(tmp_path / "dec.pth"))

    # Return it and the test samples.
    return model, df.iloc[14:14 + N_SAMPLES]


def _search(model: BulkDGD,
            df: pd.DataFrame,
            contamination: float) -> pd.DataFrame:
    """Search some samples.

    Parameters
    ----------
    model : :class:`bulkdgd.core.models.BulkDGD`
        The model.

    df : :class:`pandas.DataFrame`
        The samples.

    contamination : :class:`float`
        The likelihood's contamination.

    Returns
    -------
    df_out : :class:`pandas.DataFrame`
        The representations, means and r-values side by side, one
        sample a row.
    """

    # Set the contamination.
    config = copy.deepcopy(CONFIG_REP)
    config["scheme_options"]["contamination"] = contamination

    # Search the samples.
    df_rep, df_means, df_r, _ = \
        model.get_representations(df_samples = df,
                                  config_rep = config)

    # Return the outputs side by side.
    return pd.concat([df_rep, df_means, df_r],
                     axis = 1)


def _assert_rows_equal(df_a: pd.DataFrame,
                       df_b: pd.DataFrame) -> None:
    """Check that two tables' rows are equal bit for bit, in the
    second table's order.

    Parameters
    ----------
    df_a : :class:`pandas.DataFrame`
        The first table.

    df_b : :class:`pandas.DataFrame`
        The second table, its rows (by position) the first's ones
        named by its index.

    Returns
    -------
    None
    """

    # Get both tables' values as bits.
    a = df_a.to_numpy(dtype = np.float64).view(np.uint64)
    b = df_b.to_numpy(dtype = np.float64).view(np.uint64)

    # Check them.
    assert np.array_equal(a, b)


#######################################################################


@pytest.mark.parametrize("device", DEVICES)
def test_row_sums_do_not_depend_on_the_row_place(device):
    """Check that a row's fixed-order sum is the same, bit for bit,
    wherever the row sits and however many rows there are.
    """

    # Draw the rows.
    gen = torch.Generator().manual_seed(1)
    x = torch.rand((65, N_GENES * 16 + 1),
                   generator = gen,
                   dtype = torch.float64).to(device)

    # Sum the first 64 rows in place.
    ref = outputmodules.sum_rows(x[:64].clone())

    # For each shift
    for shift in (1, 2, 3, 5):

        # Sum the rows moved down by it.
        y = torch.cat([x[64 - shift:64], x[:64 - shift]]).clone()
        assert torch.equal(outputmodules.sum_rows(y)[shift:],
                           ref[:64 - shift])

    # Sum each row alone.
    assert torch.equal(
        torch.cat([outputmodules.sum_rows(x[i:i + 1].clone())
                   for i in range(64)]),
        ref)


@needs_gpu
@pytest.mark.parametrize("scaling_factor, contamination",
                         [("median", 0.0), ("ml", 0.03)])
def test_search_does_not_depend_on_the_other_samples(tmp_path,
                                                     scaling_factor,
                                                     contamination):
    """Check that a sample's representation, means and r-values are
    the same, bit for bit, on the GPU, whatever its name, its
    companions and its place among them.
    """

    # Get the model and the samples, on the GPU.
    model, df = _get_model(tmp_path = tmp_path,
                           scaling_factor = scaling_factor,
                           device = "cuda")

    # Search them all together.
    ref = _search(model, df, contamination)

    # Search them in reverse.
    out = _search(model, df.iloc[::-1], contamination)
    _assert_rows_equal(ref.loc[out.index], out)

    # Search each alone.
    for name in df.index[:3]:
        out = _search(model, df.loc[[name]], contamination)
        _assert_rows_equal(ref.loc[[name]], out)

    # Search the first samples with a copy of the last one, under
    # another name, between them.
    df_copy = df.iloc[[-1]].rename(index = lambda n: f"{n}_copy")
    out = _search(model,
                  pd.concat([df.iloc[:2], df_copy, df.iloc[2:5]]),
                  contamination)
    _assert_rows_equal(ref.loc[[df.index[0], df.index[1],
                                df.index[-1], *df.index[2:5]]],
                       out)
