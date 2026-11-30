#!/usr/bin/env python
# -*- Mode: python; tab-width: 4; indent-tabs-mode:nil; coding:utf-8 -*-

#    test_pthio.py
#
#    Tests of saving and loading state dictionaries as shards.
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
__doc__ = "Tests of saving and loading state dictionaries as shards."


#######################################################################


# Import from the standard library.
import collections
import hashlib
import pathlib
from typing import Optional

# Import from third-party libraries.
import pytest
import torch
import yaml

# Import from 'bulkdgd'.
from bulkdgd.core import _util, pthio
from bulkdgd.core.models import BulkDGD
from bulkdgd.execs import bulkdgd_shard_parameters


#######################################################################


def _get_state() -> collections.OrderedDict:
    """Get a small state with tensors of several data types and
    shapes, entries that are not tensors, and modules' metadata.

    Returns
    -------
    state_dict : :class:`collections.OrderedDict`
        The state.
    """

    # Get a seeded generator.
    generator = torch.Generator().manual_seed(7)

    # Start the state.
    state_dict = collections.OrderedDict()

    # Add a matrix and a vector (1,480 and 296 bytes).
    state_dict["weight"] = torch.randn(37,
                                       5,
                                       dtype = torch.float64,
                                       generator = generator)
    state_dict["bias"] = torch.randn(37,
                                     dtype = torch.float64,
                                     generator = generator)

    # Add a scalar, integers, booleans and an empty tensor.
    state_dict["scale"] = torch.tensor(0.25,
                                       dtype = torch.float64)
    state_dict["counts"] = torch.arange(12).view(3, 4)
    state_dict["mask"] = torch.tensor([True, False, True])
    state_dict["empty"] = torch.empty(0,
                                      3,
                                      dtype = torch.float64)

    # Add entries that are not tensors.
    state_dict["n_components"] = 3
    state_dict["covariance_type"] = "tied_spherical"
    state_dict["random_state"] = None
    state_dict["frozen_components"] = [0, 2]
    state_dict["lower_bound_"] = -1.5

    # Add the modules' metadata.
    state_dict._metadata = \
        collections.OrderedDict({"" : {"version" : 1},
                                 "layer" : {"version" : 2}})

    # Return the state.
    return state_dict


def _assert_identical(loaded: dict[str, object],
                      original: dict[str, object]) -> None:
    """Assert that two states hold the same entries, in the same
    order, bit for bit.

    Parameters
    ----------
    loaded : :class:`dict`
        The state loaded.

    original : :class:`dict`
        The state saved.
    """

    # Check the entries' names and order.
    assert list(loaded) == list(original)

    # For each entry
    for name, value in original.items():

        # If it is a tensor
        if isinstance(value, torch.Tensor):

            # Check its data type, shape and bits.
            assert loaded[name].dtype == value.dtype
            assert loaded[name].shape == value.shape
            assert torch.equal(loaded[name], value)

        # Otherwise
        else:

            # Check its type and value.
            assert type(loaded[name]) is type(value)
            assert loaded[name] == value

    # Check the modules' metadata.
    assert getattr(loaded, "_metadata", None) == \
        getattr(original, "_metadata", None)


def _save_sharded(tmp_path: pathlib.Path,
                  max_shard_size: int) -> tuple[str, dict]:
    """Save the small state as shards and load its index.

    Parameters
    ----------
    tmp_path : :class:`pathlib.Path`
        The folder to save the state in.

    max_shard_size : :class:`int`
        The largest size, in bytes, of the tensors in one shard.

    Returns
    -------
    file : :class:`str`
        The index.

    index : :class:`dict`
        The index's contents.
    """

    # Set the index's path.
    file = str(tmp_path / "state.pth")

    # Save the state.
    pthio.save_state_dict(state_dict = _get_state(),
                          file = file,
                          max_shard_size = max_shard_size)

    # Load the index.
    with open(file, "r") as handle:
        index = yaml.safe_load(handle)

    # Return the index's path and contents.
    return file, index


#######################################################################


@pytest.mark.parametrize("max_shard_size",
                         [None, 1883, 1884, 10**9])
def test_single_file_matches_torch_save(
        tmp_path: pathlib.Path,
        max_shard_size: Optional[int]) -> None:
    """Check that a state within the limit is saved byte for byte as
    :func:`torch.save` saves it.

    Parameters
    ----------
    tmp_path : :class:`pathlib.Path`
        The test's folder.

    max_shard_size : :class:`int` or :obj:`None`
        The largest size, in bytes, of the tensors in one file.
    """

    # Make a folder for each way of saving (same file name).
    (tmp_path / "pthio").mkdir()
    (tmp_path / "torch").mkdir()

    # Save the state both ways.
    pthio.save_state_dict(state_dict = _get_state(),
                          file = str(tmp_path / "pthio" / "state.pth"),
                          max_shard_size = max_shard_size)
    torch.save(_get_state(),
               str(tmp_path / "torch" / "state.pth"))

    # Check that the files are the same.
    assert (tmp_path / "pthio" / "state.pth").read_bytes() == \
        (tmp_path / "torch" / "state.pth").read_bytes()

    # Check that no shard was written.
    assert sorted(p.name for p in (tmp_path / "pthio").iterdir()) == \
        ["state.pth"]

    # Check the round trip.
    _assert_identical(
        loaded = pthio.load_state_dict(
            file = str(tmp_path / "pthio" / "state.pth")),
        original = _get_state())


@pytest.mark.parametrize("max_shard_size",
                         [1, 40, 200, 500, 1480, 1500, 1882])
def test_round_trip_is_bitwise(tmp_path: pathlib.Path,
                               max_shard_size: int) -> None:
    """Check that a sharded state loads back bit for bit.

    Parameters
    ----------
    tmp_path : :class:`pathlib.Path`
        The test's folder.

    max_shard_size : :class:`int`
        The largest size, in bytes, of the tensors in one shard.
    """

    # Save the state as shards.
    file, index = _save_sharded(tmp_path = tmp_path,
                                max_shard_size = max_shard_size)

    # Check that the file is an index.
    assert index["format"] == "sharded_state_dict"

    # Check the round trip.
    _assert_identical(loaded = pthio.load_state_dict(file = file),
                      original = _get_state())


def test_shards_respect_the_limit(tmp_path: pathlib.Path) -> None:
    """Check the shards' names, checksums and sizes, and that only the
    tensors larger than the limit are split, into contiguous blocks.

    Parameters
    ----------
    tmp_path : :class:`pathlib.Path`
        The test's folder.
    """

    # Save the state as shards.
    _, index = _save_sharded(tmp_path = tmp_path,
                             max_shard_size = 200)

    # Get the shards' names.
    shards = list(index["shards"])

    # Check them.
    assert shards == \
        [f"state-{i:05d}-of-{len(shards):05d}.pth"
         for i in range(1, len(shards) + 1)]

    # For each shard
    for shard, sha256 in index["shards"].items():

        # Read it.
        data = (tmp_path / shard).read_bytes()

        # Check its checksum.
        assert hashlib.sha256(data).hexdigest() == sha256

        # Get its tensors' size.
        n_bytes = sum(
            value.nbytes
            for value in torch.load(str(tmp_path / shard),
                                    weights_only = True).values()
            if isinstance(value, torch.Tensor))

        # Check it.
        assert n_bytes <= 200

    # For each tensor in the state
    for name, value in _get_state().items():

        # Skip the entries that are not tensors.
        if not isinstance(value, torch.Tensor):
            continue

        # Get its record.
        record = index["entries"][name]

        # Check whether it is split.
        assert ("pieces" in record) == (value.nbytes > 200)

        # If it is split
        if "pieces" in record:

            # Get its blocks' rows.
            rows = [piece["rows"] for piece in record["pieces"]]

            # Check that they are contiguous and cover the tensor.
            assert rows[0][0] == 0
            assert rows[-1][1] == value.shape[0]
            assert all(a[1] == b[0] for a, b in zip(rows, rows[1:]))


def test_corrupted_or_missing_shard_is_caught(
        tmp_path: pathlib.Path) -> None:
    """Check that a shard whose bytes changed, or a missing one, is
    caught.

    Parameters
    ----------
    tmp_path : :class:`pathlib.Path`
        The test's folder.
    """

    # Save the state as shards.
    file, index = _save_sharded(tmp_path = tmp_path,
                                max_shard_size = 200)

    # Get the second shard.
    shard = tmp_path / list(index["shards"])[1]

    # Read it.
    data = shard.read_bytes()

    # Flip one bit in the middle.
    shard.write_bytes(data[:len(data) // 2] \
                      + bytes([data[len(data) // 2] ^ 1]) \
                      + data[len(data) // 2 + 1:])

    # Check that the change is caught.
    with pytest.raises(ValueError,
                       match = "checksum"):
        pthio.load_state_dict(file = file)

    # Remove the shard.
    shard.unlink()

    # Check that the missing shard is caught.
    with pytest.raises(FileNotFoundError):
        pthio.load_state_dict(file = file)


@pytest.mark.parametrize("field",
                         ["dtype", "shape", "pieces"])
def test_index_mismatch_is_caught(tmp_path: pathlib.Path,
                                  field: str) -> None:
    """Check that a tensor whose data type, shape or blocks differ
    from the index is caught.

    Parameters
    ----------
    tmp_path : :class:`pathlib.Path`
        The test's folder.

    field : :class:`str`
        The field of the index changed.
    """

    # Save the state as shards.
    file, index = _save_sharded(tmp_path = tmp_path,
                                max_shard_size = 200)

    # Get the record of the split matrix.
    record = index["entries"]["weight"]

    # Set the changed fields.
    changes = {"dtype" : "float32",
               "shape" : [36, 5],
               "pieces" : record["pieces"][:-1]}

    # Change the field.
    record[field] = changes[field]

    # Write the changed index.
    with open(file, "w") as handle:
        yaml.safe_dump(index,
                       handle,
                       sort_keys = False)

    # Check that the mismatch is caught.
    with pytest.raises(ValueError,
                       match = "does not match"):
        pthio.load_state_dict(file = file)


def test_training_configuration_has_max_shard_size() -> None:
    """Check the training configuration's default and check of
    ``max_shard_size``.
    """

    # Parse a configuration that does not set it.
    config, errors, _ = _util.parse_config_train({})

    # Check the default.
    assert config["max_shard_size"] is None

    # Parse a configuration setting it to zero.
    _, errors, _ = _util.parse_config_train({"max_shard_size" : 0})

    # Check that it is rejected.
    assert any("max_shard_size" in error for error in errors)


def test_model_loads_sharded_parameters(
        tmp_path: pathlib.Path) -> None:
    """Check that a model built from sharded parameters matches one
    built from single files, bit for bit.

    Parameters
    ----------
    tmp_path : :class:`pathlib.Path`
        The test's folder.
    """

    # Write the genes' file.
    genes_file = tmp_path / "genes.txt"
    genes_file.write_text(
        "\n".join(f"ENSG{i:011d}" for i in range(1, 8)) + "\n")

    # Set the model's architecture.
    config = \
        {"latent_dim" : 2,
         "latent_type" : "tgmm",
         "latent_options" : {"n_components" : 3,
                             "covariance_type" : "tied_spherical",
                             "random_state" : 0},
         "decoder_options" : \
            {"n_units_hidden_layers" : [4, 6],
             "activations" : ["relu", "relu"],
             "output_module_name" : "nb_full_dispersion",
             "output_module_options" : {"activation" : "softplus"}},
         "genes_txt_file" : str(genes_file),
         "dtype" : "float64"}

    # Seed the decoder's initial weights.
    torch.manual_seed(11)

    # Build the model.
    model = BulkDGD(**config,
                    device = "cpu")

    # Fit the mixture to random points.
    model.latent.fit(torch.randn(40,
                                 2,
                                 dtype = torch.float64))

    #-----------------------------------------------------------------#

    # Set the files' prefixes, and the limits (single file, shards).
    runs = {"single" : None,
            "sharded" : 64}

    # Start the models built from the files.
    models = {}

    # For each way of saving
    for prefix, max_shard_size in runs.items():

        # Save the decoder's parameters.
        pthio.save_state_dict(
            state_dict = model.decoder.state_dict(),
            file = str(tmp_path / f"{prefix}_dec.pth"),
            max_shard_size = max_shard_size)

        # Save the mixture's parameters.
        model.latent.save(file = str(tmp_path / f"{prefix}_gmm.pth"),
                          max_shard_size = max_shard_size)

        # Point a copy of the configuration at the files.
        config_trained = \
            {**config,
             "latent_options" : \
                {**config["latent_options"],
                 "latent_pth_file" : \
                    str(tmp_path / f"{prefix}_gmm.pth")},
             "decoder_options" : \
                {**config["decoder_options"],
                 "decoder_pth_file" : \
                    str(tmp_path / f"{prefix}_dec.pth")}}

        # Build a model from the files.
        models[prefix] = BulkDGD(**config_trained,
                                 device = "cpu")

    #-----------------------------------------------------------------#

    # Check that only the sharded files have shards.
    assert len(list(tmp_path.glob("sharded_dec-*-of-*.pth"))) > 1
    assert len(list(tmp_path.glob("sharded_gmm-*-of-*.pth"))) > 1
    assert not list(tmp_path.glob("single_*-of-*.pth"))

    # Check the decoders' parameters.
    _assert_identical(
        loaded = models["sharded"].decoder.state_dict(),
        original = models["single"].decoder.state_dict())

    # Check the mixtures' parameters.
    _assert_identical(
        loaded = models["sharded"].latent.state_dict(),
        original = models["single"].latent.state_dict())

    # Get some representations.
    z = torch.randn(5,
                    2,
                    dtype = torch.float64)

    # Get both models' predicted means and r-values.
    means_single, r_single = models["single"]._decode(z = z)
    means_sharded, r_sharded = models["sharded"]._decode(z = z)

    # Check them.
    assert torch.equal(means_sharded, means_single)
    assert torch.equal(r_sharded, r_single)


def test_conversion_command_round_trip(
        tmp_path: pathlib.Path) -> None:
    """Check that the conversion command writes shards and back
    without changing the parameters.

    Parameters
    ----------
    tmp_path : :class:`pathlib.Path`
        The test's folder.
    """

    # Save the state in a single file.
    torch.save(_get_state(),
               str(tmp_path / "state.pth"))

    # Get the command's parser.
    parser = bulkdgd_shard_parameters.set_parser()

    # Write the state as shards.
    bulkdgd_shard_parameters.main(
        args = parser.parse_args(
            ["-ip", str(tmp_path / "state.pth"),
             "-op", "sharded/state.pth",
             "-ms", "200",
             "-d", str(tmp_path)]))

    # Write the shards back as a single file.
    bulkdgd_shard_parameters.main(
        args = parser.parse_args(
            ["-ip", str(tmp_path / "sharded" / "state.pth"),
             "-op", "joined.pth",
             "-d", str(tmp_path)]))

    # Check that the shards were written.
    assert len(list(
        (tmp_path / "sharded").glob("state-*-of-*.pth"))) > 1

    # Check both round trips.
    for file in ("sharded/state.pth", "joined.pth"):
        _assert_identical(
            loaded = pthio.load_state_dict(file = str(tmp_path / file)),
            original = _get_state())
