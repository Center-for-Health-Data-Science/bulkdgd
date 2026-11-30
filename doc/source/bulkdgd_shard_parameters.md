# `bulkdgd_shard_parameters`

This command writes a model's parameters (the `.pth` file of a decoder or of a Gaussian mixture) as shards and an index, or as a single `.pth` file, without retraining.

The input is a single `.pth` file or the index of a sharded one.

With `-ms`, `--max-shard-size`, parameters whose tensors take more than that many bytes are written as a YAML index under the output's name and shards named `<name>-00001-of-<n>.pth` beside it. A tensor larger than the limit is split along its first dimension. The index records each tensor's data type and shape, the shard and rows of each of its pieces, and each shard's SHA-256 checksum. Without `-ms`, or if the tensors take no more than `-ms` bytes, the parameters are written as a single `.pth` file.

A model built from an index checks each shard's checksum and each tensor's data type and shape before loading the parameters.

## Parallelization

The command can be run in parallel over different inputs in different directories by using the `-ds`, `--dirs` option. The directories may be specified either by name (if they are in the current working directory) or their absolute or relative path.

* If `-ds dir1 path/to/dir2`, the program will be run in parallel in each directory using the input file in it. The name of the input file may be provided using the `-ip`/`--input-parameters` option. The output files and the log file for each run will be saved in the corresponding directory and named according to the file names provided in the `-op`/`--output-parameters` and `-lf`/`--log-file` options.

* If `-ds file.txt`, `file.txt` is expected to contain a newline-separated list of either names of directories in the working directory or absolute/relative paths to directories. The name of the input file may be provided using the `-ip`/`--input-parameters` option. The output files and the log file for each run will be saved in the corresponding directory and named according to the file names provided in the `-op`/`--output-parameters` and `-lf`/`--log-file` options. `file.txt` can, for instance, look like this:

    .. code-block::

       dir1
       dir2
       absolute/path/to/dir3
       ..relative/path/to/dir4
       ...

## Command line

```
bulkdgd_shard_parameters [-h] -ip INPUT_PARAMETERS -op OUTPUT_PARAMETERS [-ms MAX_SHARD_SIZE] [-d WORK_DIR] [-lf LOG_FILE] [-lc] [-v] [-vv] [-p] [-n N_PROC] [-ds DIRS [DIRS ...]]
```

## Options

### Help options

| Option         | Description                     |
| -------------- | ------------------------------- |
| `-h`, `--help` | Show the help message and exit. |

### Input files

| Option                      | Description                                                  |
| --------------------------- | ------------------------------------------------------------ |
| `-ip`, `--input-parameters` | The input .pth file with the parameters, or the index of a sharded one. |

### Output files

| Option                       | Description                                                  |
| ---------------------------- | ------------------------------------------------------------ |
| `-op`, `--output-parameters` | The output .pth file with the parameters (the index, if they are sharded). |

### Run options

| Option                    | Description                                                  |
| ------------------------- | ------------------------------------------------------------ |
| `-ms`, `--max-shard-size` | The largest size, in bytes, of the tensors in one output file. Larger parameters are written as shards and an index. If not passed, they are written as a single file. |

### Working directory options

| Option             | Description                                                  |
| ------------------ | ------------------------------------------------------------ |
| `-d`, `--work-dir` | The working directory. The default is the current working directory. |

### Logging options

| Option                 | Description                                                  |
| ---------------------- | ------------------------------------------------------------ |
| `-lf`, `--log-file`    | The name of the log file. The default file name is `bulkdgd_shard_parameters.log`. |
| `-lc`, `--log-console` | Show log messages also on the console.                       |
| `-v`, `--log-verbose`  | Enable verbose logging (INFO level).                         |
| `-vv`, `--log-debug`   | Enable maximally verbose logging for debugging purposes (DEBUG level). |

### Parallelization options

| Option                | Description                                                  |
| --------------------- | ------------------------------------------------------------ |
| `-p`, `--parallelize` | Whether to run the command in parallel.                      |
| `-n`, `--n-proc`      | The number of processes to start. The default number of processes started is 1. |
| `-ds`, `--dirs`       | The directories containing the input files. It can be either a list of names or paths, a pattern that the names or paths match, or a plain text file containing the names of or the paths to the directories. If names are given, the directories are assumed to be inside the working directory. If paths are given, they are assumed to be relative to the working directory. |

## Example

```
bulkdgd_shard_parameters -ip dec.pth -op sharded/dec.pth -ms 95000000
```

This writes the decoder's parameters in `dec.pth` as the index `sharded/dec.pth` and the shards `sharded/dec-00001-of-<n>.pth` to `sharded/dec-<n>-of-<n>.pth`, each holding at most 95,000,000 bytes of tensors.

```
bulkdgd_shard_parameters -ip sharded/dec.pth -op dec_single.pth
```

This writes them back as the single file `dec_single.pth`.
