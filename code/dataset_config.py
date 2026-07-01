"""
dataset_config.py -- default paths and metadata for real-world datasets.

Both generator.py and arena.py import this module to resolve dataset paths
without requiring the user to repeat them in every sweep config entry.

To add a new dataset, add an entry to REAL_WORLD_DATASETS with:
  - "input_file":       path to the raw original file (read by the parser)
  - "transformed_file": path where the wire-format output is written/read
  - "d":                dimensionality of the points in this dataset
  - "real_world_data":  the --real-world-data flag value accepted by generator.py
"""
import numpy as np
import os
from tqdm import tqdm

from collections import defaultdict
from datetime import datetime

REAL_WORLD_DATASETS = {
    "gowalla": {
        "input_file":       "./data/real_datasets/Gowalla_totalCheckins.txt",
        "transformed_file": "./data/Gowalla.txt",
        "d":                2,
        "real_world_data":  "gowalla",
    },
}


# --------------------------------------------------------------------------
# Ad-hoc functions for parsing data from real life datasets
# --------------------------------------------------------------------------

def gowalla_parser(force_rerun           = False,
                   verbose               = True,
                   ORIGINAL_FILE_PATH    = None,
                   TRANSFORMED_FILE_PATH = None,
                   with_lifetimes        = True,
                   query_mode            = "none",
                   query_density         = 0.0):
    _defaults = REAL_WORLD_DATASETS["gowalla"]
    if ORIGINAL_FILE_PATH is None:
        ORIGINAL_FILE_PATH = _defaults["input_file"]
    if TRANSFORMED_FILE_PATH is None:
        TRANSFORMED_FILE_PATH = _defaults["transformed_file"]
    if verbose:
        print("Now parsing Gowalla dataset")

    original_file_present = os.path.exists(ORIGINAL_FILE_PATH)
    transformed_file_present = os.path.exists(TRANSFORMED_FILE_PATH)

    if not force_rerun and transformed_file_present:
        if verbose:
            print("Transformed version of Gowalla already present")
        return 
    
    if (force_rerun or not transformed_file_present) and not original_file_present:
        raise FileExistsError(f"Error: no file to be parsed found at {ORIGINAL_FILE_PATH}")

    user_registrations = defaultdict(list)

    f = open(ORIGINAL_FILE_PATH, "r")
    if verbose:
        print(f"Reaing file {ORIGINAL_FILE_PATH}...")
        f = tqdm(f)

    for line in f:
        line_data = line.split()
        user_id = line_data[0]
        timestamp = int(datetime.fromisoformat(line_data[1].replace('Z', '+00:00')).timestamp())
        coords = np.array([line_data[2],line_data[3]])

        user_registrations[user_id].append([timestamp, coords])

    f.close()
    if verbose:
        print("Done")
        print("Generating insertions/deletions from extracted data...")

    operations = []
    all_coords = []
    pt_id = 0
    for loc_data in user_registrations.values():
        loc_data.sort(key=lambda x: x[0])

        for i in range(len(loc_data)-1):
            operations.append(["I", loc_data[i][0], pt_id, loc_data[i+1][0]])
            operations.append(["D", loc_data[i+1][0], pt_id, None])
            all_coords.append(loc_data[i][1])
            pt_id += 1
            
    if verbose:
        print("Done")
        print("Sorting operations in order of timestamp...")
    operations.sort(key=lambda x: x[1])

    if verbose:
        print("Done")
        print("Writing to output file...")
        operations = tqdm(operations)

    out = open(TRANSFORMED_FILE_PATH, "w")

    out.write(f"{len(all_coords)} 2\n")

    for op in operations:
        if op[0] == "I":
            coord_str = ";".join(repr(float(c)) for c in all_coords[op[2]])
            if with_lifetimes:
                out.write(f"I {op[1]} {op[2]} [{coord_str}] {op[3]}\n")
            else:
                out.write(f"I {op[1]} {op[2]} [{coord_str}]\n")
            if query_mode == "every" or (query_mode == "random" and np.random.random() < query_density):
                out.write(f"Q {op[1]}\n")

        else:
            out.write(f"D {op[1]} {op[2]}\n")

    out.close()
