#!/usr/bin/env python
# -*- Mode: python; tab-width: 4; indent-tabs-mode:nil; coding:utf-8 -*-

#    bulkdgd_shard_parameters.py
#
#    Write a model's parameters as shards and an index, or as a
#    single .pth file.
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
    "Write a model's parameters (a .pth file, or the index of a " \
    "sharded one) as shards and an index, or as a single .pth file."


#######################################################################


# Import from the standard library.
import argparse
import logging as log
import os
import sys

# Import from 'bulkdgd'.
from bulkdgd.core import pthio
from . import util


#######################################################################


# Get the module's logger.
logger = log.getLogger(__name__)


#######################################################################


# Define a function to set up the parser.
def set_parser() -> argparse.ArgumentParser:
    """Set up the argument parser.

    Returns
    -------
    parser : :class:`argparse.ArgumentParser`
        The argument parser.
    """

    # Create the argument parser.
    parser = \
        argparse.ArgumentParser(\
            description = __doc__,
            formatter_class = util.CustomHelpFormatter)

    #-----------------------------------------------------------------#

    # Create a group of arguments for the input files.
    input_group = \
        parser.add_argument_group(title = "Input files")

    # Create a group of arguments for the output files.
    output_group = \
        parser.add_argument_group(title = "Output files")

    # Create a group of arguments for the run options.
    run_group = \
        parser.add_argument_group(title = "Run options")

    #-----------------------------------------------------------------#

    # Set a help message.
    ip_help = \
        "The input .pth file with the parameters, or the index of a " \
        "sharded one."

    # Add the argument to the group.
    input_group.add_argument("-ip", "--input-parameters",
                             type = str,
                             required = True,
                             help = ip_help)

    #-----------------------------------------------------------------#

    # Set a help message.
    op_help = \
        "The output .pth file with the parameters (the index, if " \
        "they are sharded)."

    # Add the argument to the group.
    output_group.add_argument("-op", "--output-parameters",
                              type = str,
                              required = True,
                              help = op_help)

    #-----------------------------------------------------------------#

    # Set a help message.
    ms_help = \
        "The largest size, in bytes, of the tensors in one output " \
        "file. Larger parameters are written as shards and an " \
        "index. If not passed, they are written as a single file."

    # Add the argument to the group.
    run_group.add_argument("-ms", "--max-shard-size",
                           type = int,
                           help = ms_help)

    #-----------------------------------------------------------------#

    # Add the working directory and logging arguments.
    util.add_wd_and_logging_arguments(\
        parser = parser,
        command_name = "bulkdgd_shard_parameters")

    #-----------------------------------------------------------------#

    # Return the parser.
    return parser


#######################################################################


# Define the 'main' function.
def main(args: argparse.Namespace) -> None:
    """Write the parameters.

    Parameters
    ----------
    args : :class:`argparse.Namespace`
        The parsed arguments.
    """

    # Get the argument corresponding to the working directory.
    wd = args.work_dir

    # Get the argument corresponding to the input file.
    input_parameters = args.input_parameters

    # Get the argument corresponding to the output file.
    output_parameters = os.path.join(wd, args.output_parameters)

    # Get the largest size of the tensors in one output file.
    max_shard_size = args.max_shard_size

    #-----------------------------------------------------------------#

    # Try to load the parameters.
    try:

        # Load them onto the CPU.
        state_dict = \
            pthio.load_state_dict(file = input_parameters,
                                  map_location = "cpu")

    # If something went wrong
    except Exception as e:

        # Warn the user and exit.
        errstr = \
            "It was not possible to load the parameters from " \
            f"'{input_parameters}'. Error: {e}"
        logger.exception(errstr)
        sys.exit(errstr)

    # Inform the user that the parameters were loaded.
    infostr = \
        "The parameters were successfully loaded from " \
        f"'{input_parameters}'."
    logger.info(infostr)

    #-----------------------------------------------------------------#

    # Try to write the parameters.
    try:

        # Create the output file's directory, if needed.
        os.makedirs(os.path.dirname(os.path.abspath(output_parameters)),
                    exist_ok = True)

        # Write the parameters.
        pthio.save_state_dict(state_dict = state_dict,
                              file = output_parameters,
                              max_shard_size = max_shard_size)

    # If something went wrong
    except Exception as e:

        # Warn the user and exit.
        errstr = \
            "It was not possible to write the parameters in " \
            f"'{output_parameters}'. Error: {e}"
        logger.exception(errstr)
        sys.exit(errstr)

    # Inform the user that the parameters were written.
    infostr = \
        "The parameters were successfully written in " \
        f"'{output_parameters}'."
    logger.info(infostr)


#######################################################################


# Define the entry point for the standalone executable.
def entry_point() -> None:
    """Run the executable."""

    # Build the parser.
    parser = set_parser()

    # Parse the arguments.
    args = parser.parse_args()

    # Set up the logging.
    util.set_main_logging(args = args)

    # If the execution should be parallelized
    if getattr(args,
               "parallelize",
               False):

        # Run with parallelization.
        util.run_with_parallelization(\
            executable = "bulkdgd_shard_parameters",
            args = args,
            parser = parser)

    # Otherwise
    else:

        # Run the main function.
        main(args = args)
