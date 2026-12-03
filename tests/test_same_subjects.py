#!/usr/bin/env python
# -*- Mode: python; tab-width: 4; indent-tabs-mode:nil; coding:utf-8 -*-

#    test_same_subjects.py
#
#    Tests of the runs linked across SRA studies as coming from the
#    same subjects, and of the library description columns.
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
    "Tests of the runs linked across SRA studies as coming from the " \
    "same subjects, and of the library description columns."


#######################################################################


# Import from the standard library.
import pathlib

# Import from third-party libraries.
import pandas as pd
import pytest
import yaml

# Import from 'bulkdgd'.
from bulkdgd import ioutil
from bulkdgd.recount3 import datasets, defaults


#######################################################################


# Set the column of the same-subject runs.
_COL = defaults.SRA_SAME_SUBJECT_COLUMN


#######################################################################


def _write_study(wd: pathlib.Path,
                 code: str,
                 rows: dict[str, dict[str, str]]) -> None:
    """Write a study's Recount3 metadata and an empty ENA report.

    Parameters
    ----------
    wd : :class:`pathlib.Path`
        The folder of the metadata files.

    code : :class:`str`
        The study's code.

    rows : :class:`dict`
        Each run mapped to its columns' values.
    """

    # Get the runs' values, indexed by run.
    df = pd.DataFrame.from_dict(rows,
                                orient = "index")

    # Name the index as Recount3 does.
    df.index.name = "external_id"

    # Add the project and the study.
    df.insert(0, "recount3_project_name", "sra")
    df.insert(1, "recount3_samples_category", code)

    # Add the library columns.
    for col in list(defaults.SRA_LIBRARY_COLUMNS) + \
               list(defaults.SRA_LIBRARY_TEXT_COLUMNS):
        df[col] = f"{col} of {code}"

    # Write the metadata.
    df.to_csv(wd / f"sra_{code}_metadata.gz",
              sep = "\t",
              compression = "gzip")

    # Write an empty ENA report.
    (wd / f"{code}_ena_filereport.tsv").write_text("")


def _get_metadata(wd: pathlib.Path,
                  config: dict[str, object]) -> pd.DataFrame:
    """Get the harmonized metadata of the SRA studies written.

    Parameters
    ----------
    wd : :class:`pathlib.Path`
        The folder of the metadata files.

    config : :class:`dict`
        The studies' options.

    Returns
    -------
    df : :class:`pandas.DataFrame`
        The harmonized metadata.
    """

    # Return the metadata.
    return datasets.get_dataset_metadata(config = config,
                                         project_name = "SRA",
                                         wd_metadata = str(wd))


#######################################################################


def test_column_link_both_ways(tmp_path: pathlib.Path) -> None:
    """Check that a column links the runs of two studies both ways,
    on its values before ``"serial_mapping"``.

    Parameters
    ----------
    tmp_path : :class:`pathlib.Path`
        The test's folder.
    """

    # Write two studies sharing the subject 'x'.
    _write_study(tmp_path,
                 "SRP000001",
                 {"A1" : {"donor" : "x"},
                  "A2" : {"donor" : "y"}})
    _write_study(tmp_path,
                 "SRP000002",
                 {"B1" : {"donor" : "x"},
                  "B2" : {"donor" : "x"},
                  "B3" : {"donor" : "z"}})

    # Link them in the first study only, numbering its subjects.
    config = \
        {"SRP000001" : \
            {"metadata_to_keep" : \
                {"donor" : "subject_identifier_numeric_id"},
             "serial_mapping" : {"donor" : ["y", "x"]},
             "same_subjects" : {"SRP000002" : "donor"}},
         "SRP000002" : {}}

    # Get the metadata.
    df = _get_metadata(tmp_path, config)

    # Check the links, both ways.
    assert df.at["A1", _COL] == \
        "B1 (SRP000002)|B2 (SRP000002)"
    assert df.at["B1", _COL] == "A1 (SRP000001)"
    assert df.at["B2", _COL] == "A1 (SRP000001)"

    # Check the runs without a link.
    assert df.loc[["A2", "B3"], _COL].isna().all()


def test_pattern_links_across_three_studies(
        tmp_path: pathlib.Path) -> None:
    """Check that a pattern links runs across several studies, each
    run listing all of them.

    Parameters
    ----------
    tmp_path : :class:`pathlib.Path`
        The test's folder.
    """

    # Write three studies with numbered subjects.
    _write_study(tmp_path,
                 "SRP000003",
                 {"C1" : {"sid" : "4T1"},
                  "C2" : {"sid" : "7U1"}})
    _write_study(tmp_path,
                 "SRP000004",
                 {"D1" : {"sid" : "4T2"},
                  "D2" : {"sid" : "12T2"}})
    _write_study(tmp_path,
                 "SRP000005",
                 {"E1" : {"sid" : "4U2"},
                  "E2" : {"sid" : "7T3"},
                  "E3" : {"sid" : "other"}})

    # Set the link on the subject's number.
    link = {"column" : "sid",
            "pattern" : r"^(\d+)[TU]\d+$"}

    # Link the first study to both others, and the second to the
    # third.
    config = \
        {"SRP000003" : \
            {"same_subjects" : {"SRP000004" : link,
                                "SRP000005" : link}},
         "SRP000004" : {"same_subjects" : {"SRP000005" : link}},
         "SRP000005" : {}}

    # Get the metadata.
    df = _get_metadata(tmp_path, config)

    # Check the runs of subject 4, linked across the three studies.
    assert df.at["C1", _COL] == \
        "D1 (SRP000004)|E1 (SRP000005)"
    assert df.at["D1", _COL] == \
        "C1 (SRP000003)|E1 (SRP000005)"
    assert df.at["E1", _COL] == \
        "C1 (SRP000003)|D1 (SRP000004)"

    # Check the runs of subject 7, in two studies.
    assert df.at["C2", _COL] == "E2 (SRP000005)"
    assert df.at["E2", _COL] == "C2 (SRP000003)"

    # Check the runs without a link.
    assert df.loc[["D2", "E3"], _COL].isna().all()


def test_pairs_link_kept_runs_only(tmp_path: pathlib.Path) -> None:
    """Check that explicit pairs link runs both ways, skipping the
    runs dropped from the metadata.

    Parameters
    ----------
    tmp_path : :class:`pathlib.Path`
        The test's folder.
    """

    # Write two studies.
    _write_study(tmp_path,
                 "SRP000006",
                 {"F1" : {"title" : "f1"},
                  "F2" : {"title" : "f2"}})
    _write_study(tmp_path,
                 "SRP000007",
                 {"G1" : {"title" : "g1"},
                  "G2" : {"title" : "g2"},
                  "G3" : {"title" : "g3"}})

    # Pair F1 with G1 and G2, and F2 with G3, which is dropped.
    config = \
        {"SRP000006" : \
            {"same_subjects" : \
                {"SRP000007" : \
                    {"pairs" : {"F1" : ["G1", "G2"],
                                "F2" : ["G3"]}}}},
         "SRP000007" : {"samples_to_drop" : ["G3"]}}

    # Get the metadata.
    df = _get_metadata(tmp_path, config)

    # Check the links, both ways.
    assert df.at["F1", _COL] == \
        "G1 (SRP000007)|G2 (SRP000007)"
    assert df.at["G2", _COL] == "F1 (SRP000006)"

    # Check that the dropped run links nothing.
    assert pd.isna(df.at["F2", _COL])
    assert "G3" not in df.index


def test_no_links_no_column(tmp_path: pathlib.Path) -> None:
    """Check that the column is not added without links.

    Parameters
    ----------
    tmp_path : :class:`pathlib.Path`
        The test's folder.
    """

    # Write a study.
    _write_study(tmp_path,
                 "SRP000008",
                 {"H1" : {"title" : "h1"}})

    # Get the metadata.
    df = _get_metadata(tmp_path, {"SRP000008" : {}})

    # Check that the column is not there.
    assert _COL not in df.columns


def test_fill_subject_values(tmp_path: pathlib.Path) -> None:
    """Check that a missing subject-level value is filled only where
    the linked runs have it and agree, and an age only from runs of
    the same time point.

    Parameters
    ----------
    tmp_path : :class:`pathlib.Path`
        The test's folder.
    """

    # Write a study with missing sexes and ages.
    _write_study(tmp_path,
                 "SRP000009",
                 {"K1" : {"donor" : "a", "sex" : "nan",
                          "age" : "nan", "tp" : "baseline"},
                  "K2" : {"donor" : "b", "sex" : "nan",
                          "age" : "nan", "tp" : "baseline"},
                  "K3" : {"donor" : "c", "sex" : "female",
                          "age" : "nan", "tp" : "nan"},
                  "K4" : {"donor" : "d", "sex" : "nan",
                          "age" : "nan", "tp" : "baseline"}})

    # Write a study with the same subjects.
    _write_study(tmp_path,
                 "SRP000010",
                 {"L1" : {"donor" : "a", "sex" : "male",
                          "age" : "30", "tp" : "baseline"},
                  "L2" : {"donor" : "a", "sex" : "male",
                          "age" : "31", "tp" : "week 12"},
                  "L3" : {"donor" : "b", "sex" : "male",
                          "age" : "40", "tp" : "week 12"},
                  "L4" : {"donor" : "b", "sex" : "female",
                          "age" : "nan", "tp" : "nan"},
                  "L5" : {"donor" : "c", "sex" : "male",
                          "age" : "50", "tp" : "nan"},
                  "L6" : {"donor" : "d", "sex" : "nan",
                          "age" : "nan", "tp" : "nan"}})

    # Set the options of both studies.
    options = \
        {"metadata_to_keep" : \
            {"sex" : "subject_demographics_sex",
             "age" : "subject_demographics_age_years",
             "tp" : "subject_treatment_collection_time_point"}}

    # Link the studies on the donors.
    config = \
        {"SRP000009" : \
            {**options,
             "same_subjects" : {"SRP000010" : "donor"}},
         "SRP000010" : options}

    # Get the metadata.
    df = _get_metadata(tmp_path, config)

    # Get the sexes and ages.
    sex = df["subject_demographics_sex"]
    age = df["subject_demographics_age_years"]

    # Check the sex filled from agreeing runs.
    assert sex["K1"] == "male"

    # Check the sexes left missing: runs disagreeing, or none.
    assert pd.isna(sex["K2"])
    assert pd.isna(sex["K4"])

    # Check that a present sex is kept.
    assert sex["K3"] == "female"

    # Check the age filled from the run of the same time point.
    assert str(age["K1"]) == "30"

    # Check the ages left missing: no shared time point.
    assert pd.isna(age["K2"])
    assert pd.isna(age["K3"])

    # Check that the linked study's values are kept.
    assert pd.isna(sex["L6"])
    assert sex["L4"] == "female"


def test_library_text_columns(tmp_path: pathlib.Path) -> None:
    """Check that the library description columns are kept by
    default, unless the study keeps them under its own names.

    Parameters
    ----------
    tmp_path : :class:`pathlib.Path`
        The test's folder.
    """

    # Write two studies.
    _write_study(tmp_path,
                 "SRP000011",
                 {"M1" : {"title" : "m1"}})
    _write_study(tmp_path,
                 "SRP000012",
                 {"N1" : {"title" : "n1"}})

    # Keep the second study's protocol under another name.
    config = \
        {"SRP000011" : {},
         "SRP000012" : \
            {"metadata_to_keep" : \
                {"library_construction_protocol" : \
                    "sample_collection_and_processing_and_storage_" \
                    "procedure"}}}

    # Get the metadata.
    df = _get_metadata(tmp_path, config)

    # Set the new names.
    protocol, design = \
        (defaults.SRA_LIBRARY_TEXT_COLUMNS[col] \
         for col in ("library_construction_protocol",
                     "design_description"))

    # Check the first study's columns, verbatim.
    assert df.at["M1", protocol] == \
        "library_construction_protocol of SRP000011"
    assert df.at["M1", design] == \
        "design_description of SRP000011"

    # Check that the second study's own name wins.
    assert pd.isna(df.at["N1", protocol])
    assert df.at["N1",
                 "sample_collection_and_processing_and_storage_"
                 "procedure"] == \
        "library_construction_protocol of SRP000012"
    assert df.at["N1", design] == \
        "design_description of SRP000012"


def test_config_accepts_same_subjects(tmp_path: pathlib.Path) -> None:
    """Check that the configuration accepts the three forms of a
    link and rejects an unknown key in one.

    Parameters
    ----------
    tmp_path : :class:`pathlib.Path`
        The test's folder.
    """

    # Set a configuration with the three forms.
    config = \
        {"SRP000013" : \
            {"same_subjects" : \
                {"SRP000014" : "submitted_subject_id",
                 "SRP000015" : {"column" : "original_sample_id",
                                "pattern" : r"^(\d+)[TU]\d+$"},
                 "SRP000016" : {"pairs" : {"SRR1" : ["SRR2"]}}}}}

    # Write it.
    (tmp_path / "ok.yaml").write_text(yaml.safe_dump(config))

    # Check that it loads.
    loaded = \
        ioutil.load_config_recount3(\
            config_file = str(tmp_path / "ok.yaml"),
            project_name = "SRA")
    assert loaded["SRP000013"]["same_subjects"] == \
        config["SRP000013"]["same_subjects"]

    # Add an unknown key to a link.
    config["SRP000013"]["same_subjects"]["SRP000015"]["groups"] = 1

    # Write it.
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump(config))

    # Check that it is rejected.
    with pytest.raises(Exception, match = "groups"):
        ioutil.load_config_recount3(\
            config_file = str(tmp_path / "bad.yaml"),
            project_name = "SRA")
