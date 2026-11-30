# Import from the standard library.
import copy
from pathlib import Path

# Import from third-party libraries.
import yaml

# Import from bulkdgd.
from bulkdgd.core import _util


def _config_fixture():
    """Load the packaged 'two_opt' search configuration.

    Returns
    -------
    config : :class:`dict`
        The configuration.
    """

    # Get the configuration's file.
    config_path = Path(__file__).parents[1] / \
        "bulkdgd/configs/representations/two_opt.yaml"

    # Return the configuration.
    return yaml.safe_load(config_path.read_text())


def test_candidate_lbfgs_and_rows_per_batch_are_off_by_default():
    """Check that the packaged configuration leaves both options off.

    Returns
    -------
    None
    """

    # Check the packaged configuration.
    validated, errors, _ = _util.parse_config_rep(_config_fixture())

    # Get the two optimizations' options.
    opts = validated["scheme_options"]

    # Check that neither option is on.
    assert not errors
    assert "candidate_lbfgs" not in opts["optimization_1"]
    assert opts["optimization_2"]["rows_per_batch"] is None


def test_candidate_lbfgs_gets_its_defaults_and_checks_its_values():
    """Check the defaults and the value checks of the options.

    Returns
    -------
    None
    """

    # Turn both options on.
    config = _config_fixture()
    config["scheme_options"]["optimization_1"]["candidate_lbfgs"] = \
        {"iterations" : 100,
         "history_size" : 10,
         "rows_per_batch" : 600}
    config["scheme_options"]["optimization_2"]["rows_per_batch"] = 500

    # Check the configuration.
    validated, errors, _ = _util.parse_config_rep(config)

    # Get the two optimizations' options.
    opts = validated["scheme_options"]

    # Check the values given and the defaults filled in.
    assert not errors
    assert opts["optimization_1"]["candidate_lbfgs"] == \
        {"iterations" : 100,
         "history_size" : 10,
         "lr" : 1.0,
         "c1" : 1e-4,
         "shrink" : 0.5,
         "max_ls" : 20,
         "tolerance_grad" : 1e-7,
         "tolerance_change" : 1e-9,
         "rows_per_batch" : 600}
    assert opts["optimization_2"]["rows_per_batch"] == 500

    # Set an Armijo constant out of (0, 1) and no rows per batch.
    bad = copy.deepcopy(config)
    bad["scheme_options"]["optimization_1"]["candidate_lbfgs"][
        "c1"] = 1.5
    bad["scheme_options"]["optimization_2"]["rows_per_batch"] = 0

    # Check that both are reported.
    _, errors, _ = _util.parse_config_rep(bad)
    assert any("'c1'" in error for error in errors)
    assert any("'rows_per_batch'" in error for error in errors)
