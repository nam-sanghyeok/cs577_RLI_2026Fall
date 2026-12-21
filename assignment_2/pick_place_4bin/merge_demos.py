import json
import h5py
from robomimic.scripts.split_train_val import split_train_val_from_hdf5
from stage2_train_bc import ensure_env_args, extract_observations

inputs = [
    "../demos_4bin/demos_4bin_00/demo.hdf5",
    "../demos_4bin/demos_4bin_01/demo.hdf5",
    "../demos_4bin/demos_4bin_02/demo.hdf5",
    "../demos_4bin/demos_4bin_03/demo.hdf5",
    "../demos_4bin/demos_4bin_04/demo.hdf5",
    "../demos_4bin/demos_4bin_05/demo.hdf5",
    "../demos_4bin/demos_4bin_06/demo.hdf5",
    "../demos_4bin/demos_4bin_07/demo.hdf5",
    "../demos_4bin/demos_4bin_08/demo.hdf5",
    "../demos_4bin/demos_4bin_09/demo.hdf5",
    "../demos_4bin/demos_4bin_10/demo.hdf5"
]
output = "../demos_4bin/demo.hdf5"

n, env_info = 0, None
with h5py.File(output, "w") as out:
    data = out.create_group("data")
    for path in inputs:
        with h5py.File(path, "r") as f:
            src = f["data"]
            info = json.loads(src.attrs["env_info"])

            # env info
            if env_info is None:
                env_info = info
                for k, v in src.attrs.items():
                    data.attrs[k] = v
            assert info == env_info

            # append demo data
            for name in sorted(src, key=lambda s: int(s.split("_")[1])):
                n += 1
                src.copy(src[name], data, name=f"demo_{n}")

    if "env_args" in data.attrs:
        del data.attrs["env_args"]

# low-dim demo
ensure_env_args(output)
extract_observations(output, "../demos_4bin/demo_low_dim.hdf5")

# train / val set
split_train_val_from_hdf5("../demos_4bin/demo_low_dim.hdf5", val_ratio=0.1)
