#!/usr/bin/env python
# -*- Mode: python; tab-width: 4; indent-tabs-mode:nil; coding:utf-8 -*-

#    test_ml_scaling_factors.py
#
#    Tests of the maximum-likelihood scaling factors.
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
__doc__ = "Tests of the maximum-likelihood scaling factors."


#######################################################################


# Import from the standard library.
import copy
import pathlib

# Import from third-party libraries.
import numpy as np
import pandas as pd
import pytest
import torch

# Import from 'bulkdgd'.
from bulkdgd.analysis import dea
from bulkdgd.core import dataclasses
from bulkdgd.core import outputmodules
from bulkdgd.core.models import BulkDGD


#######################################################################


# Set the training's options (the paper's, shortened).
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

# Set the search's options (the rerun's, shortened).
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
        "contamination" : 0.03,
        "contamination_r" : 0.05,
        "latent_loss_calculation" : {"lambda" : 1.0},
        "initialization" : {"seed" : 7, "mode" : "count_keyed"},
        "optimization_1" : {
            "epochs" : 3,
            "auto_lr" : False,
            "optimizer_type" : "adamw",
            "optimizer_options" : {"lr" : 0.01, "weight_decay" : 0.0,
                                   "betas" : [0.9, 0.999]},
            "candidate_lbfgs" : {"iterations" : 3,
                                 "history_size" : 10,
                                 "rows_per_batch" : 12}},
        "optimization_2" : {
            "epochs" : 3,
            "auto_lr" : False,
            "optimizer_type" : "adamw",
            "optimizer_options" : {"lr" : 0.01, "weight_decay" : 0.0,
                                   "betas" : [0.9, 0.999]},
            "rows_per_batch" : 4}}}


#######################################################################


def _get_nb_data(n_samples: int,
                 n_genes: int,
                 seed: int) -> tuple[torch.Tensor,
                                     torch.Tensor,
                                     torch.Tensor]:
    """Get negative binomial counts with known means and r-values.

    Parameters
    ----------
    n_samples : :class:`int`
        The number of samples.

    n_genes : :class:`int`
        The number of genes.

    seed : :class:`int`
        The generator's seed.

    Returns
    -------
    counts : :class:`torch.Tensor`
        The counts, samples by genes.

    means : :class:`torch.Tensor`
        The unscaled means, same shape.

    r_values : :class:`torch.Tensor`
        The r-values, same shape.
    """

    # Get a seeded generator.
    gen = torch.Generator().manual_seed(seed)

    # Draw the unscaled means, spread over orders of magnitude.
    means = torch.exp(2.0 * torch.randn(n_samples,
                                        n_genes,
                                        generator = gen,
                                        dtype = torch.float64))

    # Draw the r-values.
    r_values = torch.exp(torch.randn(n_samples,
                                     n_genes,
                                     generator = gen,
                                     dtype = torch.float64))

    # Draw the samples' true scales.
    scales = torch.exp(torch.randn(n_samples,
                                   1,
                                   generator = gen,
                                   dtype = torch.float64)) * 20.0

    # Draw the counts from the gamma-Poisson mixture.
    rates = torch._standard_gamma(r_values.expand(n_samples,
                                                  n_genes),
                                  generator = gen) \
        * scales * means / r_values
    counts = torch.poisson(rates,
                           generator = gen)

    # Return the counts, the means and the r-values.
    return counts, means, r_values


def _get_log_lik(counts: torch.Tensor,
                 means: torch.Tensor,
                 r_values: torch.Tensor,
                 scales: torch.Tensor) -> torch.Tensor:
    """Get each sample's negative binomial log-likelihood.

    Parameters
    ----------
    counts : :class:`torch.Tensor`
        The counts.

    means : :class:`torch.Tensor`
        The unscaled means.

    r_values : :class:`torch.Tensor`
        The r-values.

    scales : :class:`torch.Tensor`
        The scaling factors, one a sample.

    Returns
    -------
    log_lik : :class:`torch.Tensor`
        The log-likelihoods, one a sample.
    """

    # Return the summed log-probability masses.
    return outputmodules.OutputModuleNB.log_prob_mass(
        k = counts,
        m = means * scales,
        r = r_values).sum(dim = -1)


def _get_model(genes_file: pathlib.Path,
               scaling_factor: str) -> BulkDGD:
    """Get a small model.

    Parameters
    ----------
    genes_file : :class:`pathlib.Path`
        The genes' file.

    scaling_factor : :class:`str`
        The model's scaling factor.

    Returns
    -------
    model : :class:`bulkdgd.core.models.BulkDGD`
        The model, with a seeded decoder.
    """

    # Seed the decoder's initial weights.
    torch.manual_seed(11)

    # Return the model.
    return BulkDGD(
        latent_dim = 2,
        latent_type = "tgmm",
        latent_options = {"n_components" : 3,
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
        device = "cpu")


def _get_samples(tmp_path: pathlib.Path) -> tuple[pathlib.Path,
                                                   pd.DataFrame]:
    """Write a small genes' file and get counts for its genes.

    Parameters
    ----------
    tmp_path : :class:`pathlib.Path`
        The test's folder.

    Returns
    -------
    genes_file : :class:`pathlib.Path`
        The genes' file.

    df : :class:`pandas.DataFrame`
        The counts, one sample a row.
    """

    # Set the genes.
    genes = [f"ENSG{i:011d}" for i in range(1, 31)]

    # Write the genes' file.
    genes_file = tmp_path / "genes.txt"
    genes_file.write_text("\n".join(genes) + "\n")

    # Get the counts.
    counts, _, _ = _get_nb_data(n_samples = 18,
                                n_genes = len(genes),
                                seed = 3)

    # Return the file and the counts, with at least one read a gene
    # sample.
    return genes_file, pd.DataFrame(
        counts.numpy() + 1.0,
        index = [f"sample_{i}" for i in range(18)],
        columns = genes)


def _train_and_search(tmp_path: pathlib.Path,
                      scaling_factor: str) -> tuple[BulkDGD,
                                                    tuple,
                                                    tuple]:
    """Train a small model briefly and search the test samples.

    Parameters
    ----------
    tmp_path : :class:`pathlib.Path`
        The test's folder.

    scaling_factor : :class:`str`
        The model's scaling factor.

    Returns
    -------
    model : :class:`bulkdgd.core.models.BulkDGD`
        The trained model.

    trained : :class:`tuple`
        The training's representations, means and r-values.

    searched : :class:`tuple`
        The search's representations, means and r-values.
    """

    # Get the genes' file and the counts.
    genes_file, df = _get_samples(tmp_path = tmp_path)

    # Get the model.
    model = _get_model(genes_file = genes_file,
                       scaling_factor = scaling_factor)

    # Train it.
    dfs_rep, dfs_means, dfs_r, _, _, _ = \
        model.train(df_samples = df,
                    names_train = list(df.index[:12]),
                    names_test = list(df.index[12:]),
                    config_train = copy.deepcopy(CONFIG_TRAIN),
                    gmm_pth_file = str(tmp_path / "gmm.pth"),
                    dec_pth_file = str(tmp_path / "dec.pth"))

    # Search the test samples.
    df_rep, df_means, df_r, _ = \
        model.get_representations(
            df_samples = df.iloc[12:],
            config_rep = copy.deepcopy(CONFIG_REP))

    # Return the model and the outputs.
    return model, (dfs_rep, dfs_means, dfs_r), (df_rep, df_means, df_r)


#######################################################################


def test_factors_maximize_the_likelihood():
    """Check that the factors zero the likelihood's slope and beat
    nearby factors.
    """

    # Get the data.
    counts, means, r_values = _get_nb_data(n_samples = 6,
                                           n_genes = 500,
                                           seed = 1)

    # Get the factors.
    scales = outputmodules.get_ml_scaling_factors(
        obs_counts = counts,
        pred_means = means,
        r_values = r_values)

    # Get the slope in the log factor at them.
    mu = scales * means
    slope = torch.sum(counts - (counts + r_values) * mu
                      / (r_values + mu),
                      dim = -1)

    # Check it is zero, relative to the counts.
    assert torch.all(slope.abs() <= 1e-9 * counts.sum(dim = -1))

    # Get the log-likelihoods at the factors.
    best = _get_log_lik(counts = counts,
                        means = means,
                        r_values = r_values,
                        scales = scales)

    # For factors slightly below and above
    for c in (1.0 - 1e-4, 1.0 + 1e-4):

        # Check they are less likely.
        assert torch.all(
            _get_log_lik(counts = counts,
                         means = means,
                         r_values = r_values,
                         scales = scales * c) < best)


def test_poisson_factors_are_the_ratio_of_the_totals():
    """Check the Poisson factors' closed form.
    """

    # Get the data.
    counts, means, _ = _get_nb_data(n_samples = 4,
                                    n_genes = 50,
                                    seed = 2)

    # Get the factors without r-values.
    scales = outputmodules.get_ml_scaling_factors(
        obs_counts = counts,
        pred_means = means)

    # Check them.
    assert torch.allclose(scales,
                          counts.sum(-1, keepdim = True)
                          / means.sum(-1, keepdim = True),
                          rtol = 1e-14,
                          atol = 0.0)


def test_masked_factors_use_only_the_measured_genes():
    """Check that masked factors equal those of the measured genes
    alone.
    """

    # Get the data.
    counts, means, r_values = _get_nb_data(n_samples = 3,
                                           n_genes = 200,
                                           seed = 4)

    # Measure every other gene.
    mask = torch.zeros_like(counts)
    mask[:, ::2] = 1.0

    # Get the masked factors.
    masked = outputmodules.get_ml_scaling_factors(
        obs_counts = counts,
        pred_means = means,
        r_values = r_values,
        mask = mask)

    # Get those of the measured genes alone.
    alone = outputmodules.get_ml_scaling_factors(
        obs_counts = counts[:, ::2],
        pred_means = means[:, ::2],
        r_values = r_values[:, ::2])

    # Check them.
    assert torch.allclose(masked,
                          alone,
                          rtol = 1e-12,
                          atol = 0.0)


def test_factors_do_not_depend_on_the_other_samples():
    """Check that a sample's factor is the same, bit for bit, whatever
    samples share its batch.
    """

    # Get two sets of data.
    counts, means, r_values = _get_nb_data(n_samples = 4,
                                           n_genes = 300,
                                           seed = 5)
    other, other_means, other_r = _get_nb_data(n_samples = 4,
                                               n_genes = 300,
                                               seed = 6)

    # Swap the last three samples for others.
    counts_b = torch.cat([counts[:1], other[1:]])
    means_b = torch.cat([means[:1], other_means[1:]])
    r_b = torch.cat([r_values[:1], other_r[1:]])

    # Get both batches' factors.
    scales_a = outputmodules.get_ml_scaling_factors(
        obs_counts = counts,
        pred_means = means,
        r_values = r_values)
    scales_b = outputmodules.get_ml_scaling_factors(
        obs_counts = counts_b,
        pred_means = means_b,
        r_values = r_b)

    # Check the first sample's factor.
    assert torch.equal(scales_a[0],
                       scales_b[0])


def test_factors_follow_the_means_scale():
    """Check that rescaling the means divides the factors, leaving the
    scaled means unchanged.
    """

    # Get the data.
    counts, means, r_values = _get_nb_data(n_samples = 3,
                                           n_genes = 300,
                                           seed = 7)

    # Get the factors for the means and for 37 times the means.
    scales = outputmodules.get_ml_scaling_factors(
        obs_counts = counts,
        pred_means = means,
        r_values = r_values)
    scales_37 = outputmodules.get_ml_scaling_factors(
        obs_counts = counts,
        pred_means = means * 37.0,
        r_values = r_values)

    # Check the scaled means agree.
    assert torch.allclose(scales_37 * 37.0,
                          scales,
                          rtol = 1e-12,
                          atol = 0.0)


def test_search_gradient_is_the_profile_likelihood_gradient(
        tmp_path: pathlib.Path):
    """Check that the loss with the factors held fixed has the
    gradient of the loss with the factors maximized out.

    Parameters
    ----------
    tmp_path : :class:`pathlib.Path`
        The test's folder.
    """

    # Get the genes' file and the counts.
    genes_file, df = _get_samples(tmp_path = tmp_path)

    # Get a model with maximum-likelihood factors.
    model = _get_model(genes_file = genes_file,
                       scaling_factor = "ml")

    # Get the counts of two samples.
    x = torch.tensor(df.values[:2])

    # Define the loss with the factors maximized out.
    def profile_loss(z):
        """Get the loss at the samples' best factors.

        Parameters
        ----------
        z : :class:`torch.Tensor`
            The representations.

        Returns
        -------
        loss : :class:`torch.Tensor`
            The summed loss.
        """

        # Decode the representations.
        means, log_r = model.decoder(z = z)

        # Get the factors, held fixed.
        scales = model._get_ml_scaling_factors(
            obs_counts = x,
            pred_means = means,
            pred_log_r_values = log_r)

        # Return the loss.
        return model.decoder.nb.loss(obs_counts = x,
                                     pred_means = means,
                                     pred_log_r_values = log_r,
                                     scaling_factors = scales).sum()

    # Get representations and a direction.
    gen = torch.Generator().manual_seed(9)
    z = torch.randn(2,
                    2,
                    generator = gen,
                    dtype = torch.float64).requires_grad_(True)
    v = torch.randn(2,
                    2,
                    generator = gen,
                    dtype = torch.float64)

    # Get the gradient along the direction.
    grad, = torch.autograd.grad(profile_loss(z),
                                z)
    slope = float((grad * v).sum())

    # Get the central difference along it.
    eps = 1e-5
    with torch.no_grad():
        diff = (float(profile_loss(z + eps * v))
                - float(profile_loss(z - eps * v))) / (2.0 * eps)

    # Check they agree.
    assert diff == pytest.approx(slope,
                                 rel = 1e-6)


def test_median_model_never_gets_ml_factors(
        tmp_path: pathlib.Path,
        monkeypatch: pytest.MonkeyPatch):
    """Check that a median-scaled model trains and searches without
    the maximum-likelihood factors.

    Parameters
    ----------
    tmp_path : :class:`pathlib.Path`
        The test's folder.

    monkeypatch : :class:`pytest.MonkeyPatch`
        The patcher.
    """

    # Define a stand-in that fails when called.
    def fail(**kwargs):
        """Fail.

        Parameters
        ----------
        **kwargs
            The call's arguments.

        Returns
        -------
        None
        """

        # Fail.
        raise AssertionError("maximum-likelihood factors used")

    # Put it in place of the factors.
    monkeypatch.setattr(outputmodules,
                        "get_ml_scaling_factors",
                        fail)

    # Train and search.
    model, trained, searched = \
        _train_and_search(tmp_path = tmp_path,
                          scaling_factor = "median")

    # Check the model's scaling factor.
    assert model.scaling_factor == "median"


def test_ml_model_pins_the_profiles_and_records_its_factor(
        tmp_path: pathlib.Path):
    """Check that a model with maximum-likelihood factors trains and
    searches, gives profiles with median 1, and records its factor.

    Parameters
    ----------
    tmp_path : :class:`pathlib.Path`
        The test's folder.
    """

    # Train and search.
    model, trained, searched = \
        _train_and_search(tmp_path = tmp_path,
                          scaling_factor = "ml")

    # Get the genes.
    genes = list(model.genes)

    # For the training's means (train, test) and the search's
    for df in (*trained[1], searched[1]):

        # Get the profiles.
        means = df[genes].to_numpy(dtype = "float64")

        # Check they are finite, with (lower) median 1.
        assert np.isfinite(means).all()
        assert np.array_equal(
            np.sort(means, axis = 1)[:, (len(genes) - 1) // 2],
            np.ones(len(means)))

    # Check the configuration records the factor.
    assert model._get_config_for_rebuilding()["scaling_factor"] == "ml"


def test_dea_uses_the_ml_factor():
    """Check that the DEA's fold changes and p-values use the
    maximum-likelihood factor.
    """

    # Get one sample's data.
    counts, means, r_values = _get_nb_data(n_samples = 1,
                                           n_genes = 100,
                                           seed = 8)

    # Get the genes.
    genes = [f"ENSG{i:011d}" for i in range(1, 101)]

    # Get the factor.
    scale = float(outputmodules.get_ml_scaling_factors(
        obs_counts = counts,
        pred_means = means,
        r_values = r_values))

    # Get the inputs as series.
    obs = pd.Series(counts[0].numpy(), index = genes)
    pred = pd.Series(means[0].numpy(), index = genes)
    r = pd.Series(r_values[0].numpy(), index = genes)

    # Get the statistics with the factor.
    df_stats, _ = dea.get_statistics(obs_counts = obs,
                                     pred_means = pred,
                                     r_values = r,
                                     scaling_factor = "ml")

    # Get those with the means scaled by hand.
    df_hand, _ = dea.get_statistics(obs_counts = obs,
                                    pred_means = pred * scale,
                                    r_values = r,
                                    scaling_factor = "ml")

    # Check the fold changes.
    assert np.allclose(df_stats["log2_fold_change"],
                       np.log2((obs + 1.0) / (pred * scale + 1.0)),
                       rtol = 1e-12,
                       atol = 1e-12)

    # Check the scaled means give the same statistics.
    assert np.allclose(df_stats["p_value"],
                       df_hand["p_value"],
                       rtol = 1e-10,
                       atol = 0.0)


def test_dea_median_factor_is_the_datasets():
    """Check that the DEA's median factor is the dataset's lower
    median, in double precision.
    """

    # Get one sample's counts, with two different middle values.
    counts = np.array([[0.0, 3.0, 5.0, 8.0, 13.0, 21.0]])

    # Get the genes.
    genes = [f"ENSG{i:011d}" for i in range(1, 7)]

    # Get the dataset.
    dataset = dataclasses.GeneExpressionDataset(
        df = pd.DataFrame(counts,
                          index = ["sample"],
                          columns = genes),
        scaling_factor = "median")

    # Get the DEA's factor.
    scale = dea._get_scaling_factor(obs_counts = counts[0],
                                    scaling_factor = "median")

    # Check the dataset's precision.
    assert dataset.data_exp.dtype == torch.float64

    # Check both are the lower median.
    assert scale == float(dataset.mean_exp[0, 0]) == 5.0
