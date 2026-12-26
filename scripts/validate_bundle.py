"""Verify the PEGS asset snapshot and the fixed initial-state splits."""

from collections import Counter, defaultdict
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parents[1]


def split(name):
    with (ROOT / "splits" / f"{name}.tsv").open(newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        result = {}
        for row in reader:
            key = (row["family"], int(row["clearance_um"]), int(row["seed"]))
            assert key not in result, (name, key)
            assert re.fullmatch(r"[0-9a-f]{64}", row["state_id"]), (name, key)
            result[key] = row["state_id"]
        return result


def main():
    manifest = json.loads((ROOT / "benchmark.json").read_text())
    assets = manifest["assets"]
    task_settings = {(entry["family"], entry["clearance_um_per_side"]): entry for entry in assets}
    assert len(task_settings) == len(assets) == 18
    assert len({entry["asset_id"] for entry in assets}) == 18
    for entry in assets:
        model_id = entry["asset_id"]
        for filename, expected in entry["sha256"].items():
            assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == expected, filename
        metadata = (ROOT / entry["metadata"]).read_text()
        match = re.search(r"^clearance_exported_m:\s*(\S+)", metadata, re.MULTILINE)
        assert match, model_id
        clearance = Decimal(match[1]) * 10**6
        assert abs(clearance - entry["clearance_um_per_side"]) < Decimal("1e-9"), model_id
        model = ElementTree.parse(ROOT / entry["mjcf"]).getroot()
        assert model.tag == "mujoco" and model.get("model") == model_id, model_id
        for element in model.iter():
            if filename := element.get("file"):
                target = (ROOT / entry["mjcf"]).parent / filename
                assert target.is_file(), (model_id, filename)

    main_settings = {key for key, row in task_settings.items() if row["cohort"] == "main"}
    assert len(main_settings) == 16
    paired = split("paired_test")
    learning = split("hexashell_learning")
    ablation = split("ablation")
    main_test = split("main_test")
    assert Counter(key[:2] for key in paired) == dict.fromkeys(main_settings, 10)
    assert Counter(key[:2] for key in main_test) == dict.fromkeys(main_settings, 10)
    assert not {s for *_, s in main_test} & {s for *_, s in [*paired, *learning, *ablation]}
    assert Counter(key[:2] for key in learning) == dict.fromkeys(main_settings, 3)
    tight = {(family, min(g for f, g in main_settings if f == family)) for family, _ in main_settings}
    assert Counter(key[:2] for key in ablation) == dict.fromkeys(tight, 10)
    paired_seeds = defaultdict(set)
    for family, _, seed in paired:
        paired_seeds[family].add(seed)
    assert all(seed not in paired_seeds[family] for family, _, seed in learning)
    assert all(ablation[key] == paired[key] for key in ablation.keys() & paired.keys())
    assert len(ablation.keys() - paired.keys()) == 3
    print(f"Verified {len(assets)} assets, {len(main_test)} main tests, {len(paired)} tests of the previous round, {len(learning)} learning starts, "
          f"and {len(ablation)} ablation starts.")


if __name__ == "__main__":
    main()
