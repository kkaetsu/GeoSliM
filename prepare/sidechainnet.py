"""Prepare both SidechainNet experiments from the official CASP12 thinning-30 pickle."""
import argparse
import pickle
from pathlib import Path
import zlib

import numpy as np
from materialize_sidechainnet_torus_windows import ProteinAngles, _materialize_split


def prepare(raw_file, output):
    with np.load(Path(__file__).with_name("chain_splits.npz")) as split:
        ids = {name: split[name + "_chain_ids"].astype(str) for name in ("train", "val", "test")}
    train_pdb = {cid[:4].lower() for cid in ids["train"]}
    held = {cid for cid in (*ids["val"], *ids["test"]) if cid[:4].lower() not in train_pdb}
    expected_ids = set(np.concatenate(list(ids.values())))
    angles_by_id = {}
    pools = {"general": [], "prepro": []}
    with raw_file.open("rb") as handle:
        records = pickle.load(handle)
    for partition in records.values():
        if not isinstance(partition, dict) or "ang" not in partition:
            continue
        for cid, angles, mask, seq in zip(*(partition[k] for k in ("ids","ang","msk","seq")), strict=True):
            cid = str(cid)
            if cid not in expected_ids:
                continue
            if cid in angles_by_id:
                raise ValueError(f"Duplicate chain {cid}")
            angles = np.asarray(angles)[:, :2]
            observed = np.array(list(mask)) == "+"
            if len(seq) != len(angles) or len(mask) != len(seq):
                raise ValueError(f"Chain lengths disagree for {cid}")
            angles_by_id[cid] = ProteinAngles(cid, angles.astype(np.float32), observed)
            if cid not in held:
                continue
            prepro = bool(zlib.crc32(cid[:4].lower().encode()) % 2)
            eligible = [i for i in range(1,len(seq)-1) if seq[i] not in "GP" and
                        (seq[i+1] == "P") == prepro and observed[i-1:i+2].all()
                        and np.isfinite(angles[i]).all()]
            if eligible:
                rng = np.random.default_rng([20261012, zlib.crc32(cid.encode())])
                i = eligible[rng.integers(len(eligible))]
                pools["prepro" if prepro else "general"].append(
                    (cid, i, seq[i], np.mod(angles[i].astype(float) * 180 / np.pi, 360)))
    if set(angles_by_id) != expected_ids:
        raise ValueError(f"The official release is missing {len(expected_ids - set(angles_by_id))} split chains")
    output.mkdir(parents=True, exist_ok=True)
    for kind, rows in pools.items():
        chains, positions, residues, degrees = zip(*rows)
        np.savez_compressed(output/f"protein_{kind}.npz", chain_id=chains, center=positions, aa=residues,
                            degrees=degrees)
    windows = {}
    for name, salt in (("train",10000),("val",20000),("test",30000)):
        arr, _ = _materialize_split([angles_by_id[cid] for cid in ids[name]], angle_indices=(0,1),
                                    window_length=256, stride=64, max_windows_per_chain=8,
                                    seed=42+salt, input_unit="radians")
        windows["target" if name == "train" else name+"_target"] = arr
    np.savez_compressed(output/"sidechainnet_phi_psi_window_512d.npz", **windows,
                        **{k+"_chain_ids": v for k,v in ids.items()}, dim=512, window_length=256,
                        stride=64, max_windows_per_chain=8, angle_indices=[0,1], angle_names=["phi","psi"],
                        source_dataset="sidechainnet", split_level="chain")
    print({k: len(v) for k,v in (pools | windows).items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pickle", type=Path, help="Official sidechainnet_casp12_30.pkl")
    parser.add_argument("--output", type=Path, default=Path("data"))
    args = parser.parse_args()
    prepare(args.pickle, args.output)
