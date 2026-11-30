#!/usr/bin/env python
# -*- Mode: python; tab-width: 4; indent-tabs-mode:nil; coding:utf-8 -*-

#    pthio.py
#
#    Save and load state dictionaries as one .pth file or as shards.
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
    "Save and load state dictionaries as one .pth file or as " \
    "shards listed in a YAML index."


#######################################################################


# Import from the standard library.
import collections
import hashlib
import io
import logging as log
import os
from typing import Optional

# Import from third-party libraries.
import torch
import yaml


#######################################################################


# Get the module's logger.
logger = log.getLogger(__name__)


#######################################################################


# Set the format recorded in an index.
_INDEX_FORMAT = "sharded_state_dict"

# Set the bytes an index starts with.
_INDEX_HEAD = f"format: {_INDEX_FORMAT}\n".encode()


########################## PRIVATE FUNCTIONS ##########################


def _get_shards(state_dict: dict[str, object],
                max_shard_size: int) -> \
                    list[list[tuple[str, Optional[tuple[int, int]]]]]:
    """Assign a state dictionary's entries to shards, splitting the
    tensors larger than a shard along their first dimension.

    Parameters
    ----------
    state_dict : :class:`dict`
        The state dictionary.

    max_shard_size : :class:`int`
        The largest size, in bytes, of the tensors in one shard.

    Returns
    -------
    shards : :class:`list`
        For each shard, its ``(name, rows)`` pairs: ``rows`` is the
        ``(start, stop)`` range of a block of a tensor's rows, or
        :obj:`None` for an entry stored whole.
    """

    # Start the first shard.
    shards = [[]]

    # Start the current shard's size.
    size = 0

    #-----------------------------------------------------------------#

    # For each entry
    for name, value in state_dict.items():

        # Get its size in bytes (zero if it is not a tensor).
        n_bytes = \
            value.nbytes if isinstance(value, torch.Tensor) else 0

        # If the entry is stored whole
        if n_bytes <= max_shard_size or value.dim() == 0:

            # If the current shard has entries and no room for it
            if shards[-1] and size + n_bytes > max_shard_size:

                # Start a new shard.
                shards.append([])

                # Reset the shard's size.
                size = 0

            # Add the entry.
            shards[-1].append((name, None))

            # Add its size.
            size += n_bytes

            # Go to the next entry.
            continue

        #-------------------------------------------------------------#

        # Get the size of one row.
        row_bytes = n_bytes // value.shape[0]

        # Get the number of rows in a block (at least one).
        block_rows = max(1, max_shard_size // row_bytes)

        # For each block's first row
        for start in range(0, value.shape[0], block_rows):

            # Get the row after the block's last.
            stop = min(start + block_rows, value.shape[0])

            # If the current shard has entries
            if shards[-1]:

                # Start a new shard.
                shards.append([])

            # Add the block.
            shards[-1].append((name, (start, stop)))

            # Set the shard's size.
            size = (stop - start) * row_bytes

    #-----------------------------------------------------------------#

    # Return the shards.
    return shards


def _load_shard(file: str,
                sha256: str,
                map_location: Optional[str | torch.device]) -> \
                    dict[str, object]:
    """Load a shard after checking its SHA-256 checksum.

    Parameters
    ----------
    file : :class:`str`
        The shard.

    sha256 : :class:`str`
        The shard's checksum in the index.

    map_location : :class:`str` or :class:`torch.device`, optional
        The device to load the tensors onto.

    Returns
    -------
    contents : :class:`dict`
        The shard's entries.
    """

    # Read the shard.
    with open(file, "rb") as handle:
        data = handle.read()

    # If its checksum differs from the index's
    if hashlib.sha256(data).hexdigest() != sha256:

        # Raise an error.
        errstr = f"The checksum of '{file}' does not match the index."
        raise ValueError(errstr)

    # Return the shard's entries.
    return torch.load(io.BytesIO(data),
                      weights_only = True,
                      map_location = map_location)


########################## PUBLIC FUNCTIONS ###########################


def save_state_dict(state_dict: dict[str, object],
                    file: str,
                    max_shard_size: Optional[int] = None) -> None:
    """Save a state dictionary to a .pth file or, if its tensors take
    more than ``max_shard_size`` bytes, to shards and a YAML index.

    Parameters
    ----------
    state_dict : :class:`dict`
        The state dictionary.

    file : :class:`str`
        The .pth file. For a sharded state, it is the index, and the
        shards are ``<name>-00001-of-<n>.pth`` beside it.

    max_shard_size : :class:`int`, optional
        The largest size, in bytes, of the tensors in one shard. A
        tensor larger than this is split along its first dimension.
        If not given, the state is saved in a single file.
    """

    # Get the size of the state's tensors, in bytes.
    n_bytes = sum(value.nbytes for value in state_dict.values()
                  if isinstance(value, torch.Tensor))

    # If the state goes in a single file
    if max_shard_size is None or n_bytes <= max_shard_size:

        # Save it.
        torch.save(state_dict, file)

        # Stop here.
        return

    #-----------------------------------------------------------------#

    # Assign the state's entries to shards.
    shards = _get_shards(state_dict = state_dict,
                         max_shard_size = max_shard_size)

    # Get the index's directory and name.
    shards_dir, index_name = os.path.split(file)

    # Get the name's stem and extension.
    stem, ext = os.path.splitext(index_name)

    # Start the index (its first line identifies it).
    index = {"format" : _INDEX_FORMAT,
             "shards" : {},
             "entries" : {}}

    #-----------------------------------------------------------------#

    # For each shard
    for i, shard_entries in enumerate(shards, start = 1):

        # Get the shard's name.
        shard = f"{stem}-{i:05d}-of-{len(shards):05d}{ext}"

        # Start the shard's contents.
        contents = {}

        # For each entry, or block of an entry, in the shard
        for name, rows in shard_entries:

            # Get the entry.
            value = state_dict[name]

            # If the entry is not a tensor
            if not isinstance(value, torch.Tensor):

                # Store it as it is.
                contents[name] = value

                # Record its shard.
                index["entries"][name] = {"shard" : shard}

                # Go to the next entry.
                continue

            # Get the tensor's record, recording its data type and
            # shape the first time.
            record = index["entries"].setdefault(
                name,
                {"dtype" : str(value.dtype).removeprefix("torch."),
                 "shape" : list(value.shape)})

            # If the tensor is stored whole
            if rows is None:

                # Store a copy holding only its own data.
                contents[name] = value.clone()

                # Record its shard.
                record["shard"] = shard

            # Otherwise
            else:

                # Store a copy of the block.
                contents[name] = value[rows[0]:rows[1]].clone()

                # Record the block's shard and rows.
                record.setdefault("pieces", []).append(
                    {"shard" : shard,
                     "rows" : list(rows)})

        #-------------------------------------------------------------#

        # Serialize the shard.
        buffer = io.BytesIO()
        torch.save(contents, buffer)

        # Get the serialized bytes.
        data = buffer.getbuffer()

        # Record the shard's checksum.
        index["shards"][shard] = hashlib.sha256(data).hexdigest()

        # Write the shard.
        with open(os.path.join(shards_dir, shard), "wb") as handle:
            handle.write(data)

    #-----------------------------------------------------------------#

    # If the state has the modules' metadata
    if hasattr(state_dict, "_metadata"):

        # Record it.
        index["metadata"] = \
            {key : dict(value)
             for key, value in state_dict._metadata.items()}

    # Write the index.
    with open(file, "w") as handle:
        yaml.safe_dump(index,
                       handle,
                       sort_keys = False,
                       default_flow_style = None)

    # Inform the user.
    logger.info(
        f"The state was saved in {len(shards)} shards indexed in "
        f"'{file}'.")


def load_state_dict(
        file: str,
        map_location: Optional[str | torch.device] = None) -> \
            dict[str, object]:
    """Load a state dictionary from a .pth file or from the index of
    a sharded one, checking each shard's SHA-256 checksum.

    Parameters
    ----------
    file : :class:`str`
        The .pth file, or the index of a sharded state.

    map_location : :class:`str` or :class:`torch.device`, optional
        The device to load the tensors onto.

    Returns
    -------
    state_dict : :class:`dict`
        The state dictionary.
    """

    # Read the file's first bytes.
    with open(file, "rb") as handle:
        head = handle.read(len(_INDEX_HEAD))

    # If the file is not an index
    if head != _INDEX_HEAD:

        # Load it as a single .pth file.
        return torch.load(file,
                          weights_only = True,
                          map_location = map_location)

    #-----------------------------------------------------------------#

    # Load the index.
    with open(file, "r") as handle:
        index = yaml.safe_load(handle)

    # Get the shards' directory.
    shards_dir = os.path.dirname(file)

    # Start the shards loaded and not used up.
    shards = {}

    # Start the state dictionary.
    state_dict = collections.OrderedDict()

    #-----------------------------------------------------------------#

    # For each entry
    for name, entry in index["entries"].items():

        # Get its pieces (an entry stored whole is its own piece).
        pieces = entry.get("pieces", [entry])

        # Start the number of rows filled.
        n_rows = 0

        # For each piece
        for piece in pieces:

            # Get the piece's shard.
            shard = piece["shard"]

            # If the shard is not loaded
            if shard not in shards:

                # Load it.
                shards[shard] = \
                    _load_shard(file = os.path.join(shards_dir, shard),
                                sha256 = index["shards"][shard],
                                map_location = map_location)

            # Take the piece out of the shard.
            value = shards[shard].pop(name)

            # If the shard is used up
            if not shards[shard]:

                # Drop it.
                del shards[shard]

            # If the piece is the whole entry
            if "rows" not in piece:

                # Keep it.
                state_dict[name] = value

                # Go to the next piece.
                continue

            #---------------------------------------------------------#

            # If it is the tensor's first block
            if n_rows == 0:

                # Allocate the tensor.
                state_dict[name] = value.new_empty(entry["shape"])

            # Get the tensor's rows the block fills.
            rows = state_dict[name][n_rows:n_rows + len(value)]

            # If the block does not match them or the index
            if piece["rows"] != [n_rows, n_rows + len(value)] \
                    or value.dtype != rows.dtype \
                    or value.shape != rows.shape:

                # Raise an error.
                errstr = \
                    f"A block of '{name}' does not match the index " \
                    f"'{file}'."
                raise ValueError(errstr)

            # Copy the block in.
            rows.copy_(value)

            # Count its rows.
            n_rows += len(value)

        #-------------------------------------------------------------#

        # If the entry is not a tensor
        if "dtype" not in entry:

            # Go to the next entry.
            continue

        # Get the tensor.
        tensor = state_dict[name]

        # If its data type, shape or rows filled differ from the index
        if str(tensor.dtype) != f"torch.{entry['dtype']}" \
                or list(tensor.shape) != entry["shape"] \
                or ("pieces" in entry
                    and n_rows != entry["shape"][0]):

            # Raise an error.
            errstr = \
                f"'{name}' does not match the index '{file}'."
            raise ValueError(errstr)

    #-----------------------------------------------------------------#

    # If the index has the modules' metadata
    if "metadata" in index:

        # Attach it to the state.
        state_dict._metadata = \
            collections.OrderedDict(index["metadata"])

    # Return the state.
    return state_dict
