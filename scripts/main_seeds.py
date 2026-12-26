"""Print the main experiment's seeds, one setting a line, from splits/main_test.tsv or from the code's seeds_main.json."""
import csv
import json
import sys

seeds = {}
if sys.argv[1].endswith(".tsv"):
    for row in csv.DictReader(open(sys.argv[1], newline=""), delimiter="\t"):
        seeds.setdefault((row["family"], int(row["clearance_um"])), []).append(int(row["seed"]))
else:
    seeds = {(part, int(gap)): found for part, gaps in json.load(open(sys.argv[1])).items() for gap, found in gaps.items()}
assert len(seeds) == 16 and all(len(set(found)) == 10 for found in seeds.values())
for setting, found in sorted(seeds.items()):
    print(*setting, *found)
