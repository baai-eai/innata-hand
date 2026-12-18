"""Convert a local MANO v1.2 pair from pickle to NumPy archives."""

from __future__ import annotations

import argparse
import codecs
import copyreg
import importlib
import pickle
import tempfile
from pathlib import Path
from typing import Any, cast

import numpy as np

_HANDS = ("LEFT", "RIGHT")
_FIXED_SHAPES = {
    "f": (1538, 3),
    "v_template": (778, 3),
    "posedirs": (778, 3, 135),
    "J_regressor": (16, 778),
    "weights": (778, 16),
    "kintree_table": (2, 16),
    "hands_mean": (45,),
}


class _StoredArray:
    def __setstate__(self, state: dict[str, Any]) -> None:
        self.values = state["x"]

    def materialize(self) -> np.ndarray:
        return _array(self.values)


class _IndexedArray:
    def __setstate__(self, state: dict[str, Any]) -> None:
        self.values = state["a"]
        self.indices = state["idxs"]
        self.shape = state["preferred_shape"]

    def materialize(self) -> np.ndarray:
        return np.take(_array(self.values), self.indices).reshape(self.shape)


class _CompressedColumns:
    def __setstate__(self, state: dict[str, Any]) -> None:
        self.shape = tuple(state["_shape"])
        self.values = state["data"]
        self.rows = state["indices"]
        self.offsets = state["indptr"]

    def materialize(self) -> np.ndarray:
        columns = np.repeat(np.arange(self.shape[1]), np.diff(self.offsets))
        matrix = np.zeros(self.shape, dtype=self.values.dtype)
        np.add.at(matrix, (self.rows, columns), self.values)
        return matrix


class _ModelReader(pickle.Unpickler):
    """Decode the numeric records used in MANO without importing their original libraries."""

    def find_class(self, module: str, name: str):
        records = {
            ("chumpy.ch", "Ch"): _StoredArray,
            ("chumpy.reordering", "Select"): _IndexedArray,
            ("scipy.sparse.csc", "csc_matrix"): _CompressedColumns,
            ("scipy.sparse._csc", "csc_matrix"): _CompressedColumns,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("_codecs", "encode"): codecs.encode,
            ("__builtin__", "object"): object,
            ("builtins", "object"): object,
        }
        if module in {"copy_reg", "copyreg"} and name == "_reconstructor":
            return getattr(copyreg, name)
        if module in {"builtins", "__builtin__"} and name in {"set", "frozenset", "slice"}:
            return {"set": set, "frozenset": frozenset, "slice": slice}[name]
        if (module, name) in records:
            return records[module, name]
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"} and name in {
            "_reconstruct",
            "scalar",
        }:
            return getattr(importlib.import_module(module), name)
        if module in {"numpy.core.numeric", "numpy._core.numeric"} and name == "_frombuffer":
            return getattr(importlib.import_module(module), name)
        raise pickle.UnpicklingError(f"Unsupported MANO pickle record: {module}.{name}")


def _array(record: object) -> np.ndarray:
    if isinstance(record, (_StoredArray, _IndexedArray, _CompressedColumns)):
        return record.materialize()
    return np.asarray(record)


def read_mano(path: Path) -> dict[str, np.ndarray]:
    with path.open("rb") as stream:
        fields = _ModelReader(stream, encoding="latin1").load()
    arrays = {key: _array(fields[key]) for key in (*_FIXED_SHAPES, "shapedirs", "hands_components")}
    for key, values in arrays.items():
        if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
            raise ValueError(f"{path.name}: invalid numeric array {key}")
    for key, shape in _FIXED_SHAPES.items():
        if arrays[key].shape != shape:
            raise ValueError(f"{path.name}: expected {key} shape {shape}, got {arrays[key].shape}")
    shape = arrays["shapedirs"].shape
    if len(shape) != 3 or shape[:2] != (778, 3) or shape[2] < 10:
        raise ValueError(f"{path.name}: invalid shape directions")
    components = arrays["hands_components"].shape
    if len(components) != 2 or components[1] != 45:
        raise ValueError(f"{path.name}: invalid hand PCA components")
    return arrays


def prepare(source: Path, destination: Path) -> None:
    models = [(source / f"MANO_{hand}.pkl", destination / f"MANO_{hand}.npz") for hand in _HANDS]
    for _, output in models:
        if output.exists():
            raise FileExistsError(output)
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mano-", dir=destination) as staging:
        temporary = Path(staging)
        for model, output in models:
            arrays = cast(dict[str, Any], read_mano(model))
            np.savez(temporary / output.name, **arrays)
        for _, output in models:
            (temporary / output.name).replace(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src", type=Path, required=True, help="Official MANO v1.2 models directory"
    )
    parser.add_argument("--dst", type=Path, required=True, help="Directory for both NumPy archives")
    args = parser.parse_args()
    prepare(args.src, args.dst)


if __name__ == "__main__":
    main()
