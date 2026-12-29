"""Ordered, lossless cache identities for supported preprocessing inputs."""

from hashlib import sha256
import struct

import numpy as np
import pandas as pd


_NULLABLE_NUMPY_DTYPES = {
    pd.BooleanDtype: np.dtype("bool"),
    pd.Float32Dtype: np.dtype("float32"),
    pd.Float64Dtype: np.dtype("float64"),
    pd.Int8Dtype: np.dtype("int8"),
    pd.Int16Dtype: np.dtype("int16"),
    pd.Int32Dtype: np.dtype("int32"),
    pd.Int64Dtype: np.dtype("int64"),
    pd.UInt8Dtype: np.dtype("uint8"),
    pd.UInt16Dtype: np.dtype("uint16"),
    pd.UInt32Dtype: np.dtype("uint32"),
    pd.UInt64Dtype: np.dtype("uint64"),
}


class UnsupportedCacheIdentity(TypeError):
    """Input is outside the canonical scientific types; run it without reuse."""


def canonical_content_digest(value, *, configuration=False):
    digest = sha256()

    def token(data):
        digest.update(struct.pack(">Q", len(data)))
        digest.update(data)

    def array(values):
        dtype = values.dtype
        # Extended floating formats can carry unspecified padding bytes.
        if dtype.kind not in "biufcmMOSU" or (dtype.kind == "f" and dtype.itemsize > 8) or (
                dtype.kind == "c" and dtype.itemsize > 16):
            raise UnsupportedCacheIdentity(str(dtype))
        token(b"ndarray")
        write(dtype.str)
        write(values.shape)
        if dtype.hasobject:
            for item in values.flat:
                object_cell(item)
        else:
            token(values.tobytes(order="C"))

    def object_cell(item):
        if type(item) is tuple:
            token(b"cell tuple")
            write(len(item))
            for element in item:
                object_cell(element)
        elif (item is None or item is pd.NA or item is pd.NaT or
              type(item) in {bool, int, float, complex, str, bytes} or isinstance(item, np.generic)):
            write(item)
        else:
            raise UnsupportedCacheIdentity(f"Unsupported object-array cell: {type(item).__qualname__}")

    def extension_array(values):
        dtype = values.dtype
        if isinstance(dtype, np.dtype) and dtype.kind in "mM":
            array(values.to_numpy(dtype=dtype))
        elif isinstance(dtype, pd.CategoricalDtype):
            token(b"categorical")
            write(values.categories)
            write(values.ordered)
            # Code width is representational; the categories and codes are not.
            array(values.codes.astype(np.int64, copy=False))
        elif isinstance(dtype, pd.StringDtype):
            # Python/Arrow backing does not change how preprocessing sees strings.
            token(b"pandas string")
            write(dtype.na_value)
            array(values.to_numpy(dtype=object))
        elif (numpy_dtype := _NULLABLE_NUMPY_DTYPES.get(type(dtype))) is not None:
            token(b"pandas nullable")
            write(dtype.name)
            missing = np.asarray(values.isna(), dtype=bool)
            array(missing)
            # Never read backing bytes for masked cells or coerce integers to float.
            array(values[~missing].to_numpy(dtype=numpy_dtype))
        else:
            raise UnsupportedCacheIdentity(str(dtype))

    def pandas_values(values):
        if isinstance(values.dtype, np.dtype):
            array(values.to_numpy(copy=False))
        else:
            extension_array(values.array)

    def write(item):
        kind = type(item)
        if item is pd.NA:
            token(b"pandas NA")
        elif item is pd.NaT:
            token(b"pandas NaT")
        elif item is None:
            token(b"none")
        elif kind is bool:
            token(b"true" if item else b"false")
        elif kind is int:
            token(b"int")
            token(str(item).encode("ascii"))
        elif kind is float:
            token(b"float")
            token(struct.pack(">d", item))
        elif kind is complex:
            token(b"complex")
            token(struct.pack(">dd", item.real, item.imag))
        elif kind is str:
            token(b"str")
            token(item.encode("utf-8", errors="surrogatepass"))
        elif kind is bytes:
            token(b"bytes")
            token(item)
        elif isinstance(item, np.generic):
            token(b"numpy scalar")
            array(np.asarray(item))
        elif kind is np.ndarray:
            array(item)
        elif kind in (tuple, list):
            token(b"tuple" if kind is tuple else b"list")
            write(len(item))
            for value in item:
                write(value)
        elif kind is dict and configuration:
            token(b"dict")
            write(len(item))
            for key, value in item.items():
                write(key)
                write(value)
        elif kind is pd.DataFrame:
            token(b"dataframe")
            write(item.index)
            write(item.columns)
            for i in range(item.shape[1]):
                pandas_values(item.iloc[:, i])
        elif kind is pd.Series:
            token(b"series")
            write(item.name)
            write(item.index)
            pandas_values(item)
        elif isinstance(item, pd.MultiIndex):
            token(b"multiindex")
            write(tuple(item.names))
            write(tuple(item.levels))
            for codes in item.codes:
                array(codes.astype(np.int64, copy=False))
        elif isinstance(item, pd.Index):
            token(b"index")
            write(item.name)
            pandas_values(item)
        elif isinstance(item, pd.api.extensions.ExtensionArray):
            token(b"pandas extension array")
            extension_array(item)
        elif configuration and (
                kind.__module__.startswith(("sklearn.", "core."))
                and callable(getattr(item, "get_params", None))):
            # Configuration only: constructor params, never learned fields.
            token(b"estimator")
            write((kind.__module__, kind.__qualname__))
            write(tuple(sorted(item.get_params(deep=False).items())))
        else:
            raise UnsupportedCacheIdentity(f"{kind.__module__}.{kind.__qualname__}")

    write(value)
    return digest.hexdigest()
