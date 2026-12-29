"""Bounded, process-local reuse of deterministic training-fitted state."""

from collections import Counter, OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from inspect import signature
import logging
from pathlib import Path
import pickle
from tempfile import NamedTemporaryFile
from time import perf_counter

from joblib import hash as content_hash

from core.preprocessing_cache_identity import UnsupportedCacheIdentity, canonical_content_digest

_ACTIVE = ContextVar("preprocessing_fit_cache", default=None)
_DIAGNOSTIC_TARGET = ContextVar("preprocessing_cache_diagnostics", default=None)


@contextmanager
def cache_diagnostic_target(directory, prefix):
    token = _DIAGNOSTIC_TARGET.set((Path(directory).resolve(), Path(str(prefix)).name or "biomarkerml"))
    try:
        yield
    finally:
        _DIAGNOSTIC_TARGET.reset(token)


def _write_cache_summary(message):
    directory, prefix = _DIAGNOSTIC_TARGET.get() or (Path.cwd(), "biomarkerml")
    try:
        logs = directory / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=logs, prefix=f"{prefix}_cache_diagnostics_",
                                suffix=".log", delete=False) as handle:
            handle.write(message + "\n")
    except OSError as exc:
        logging.getLogger(__name__).warning("Could not save cache diagnostics in %s: %s", directory, exc)


class _FitCache:
    def __init__(self, byte_limit):
        self.byte_limit = byte_limit
        self.entries = OrderedDict()
        self.bytes = self.hits = self.fits = self.selection_fits = 0
        self.transform_hits = self.fit_misses = self.transform_misses = 0
        self.peak_bytes = 0
        self.evictions, self.evicted_bytes = Counter(), Counter()
        self.oversized, self.serialization_failures, self.rejected_transforms = Counter(), Counter(), 0
        self.unsupported_keys = Counter()
        self.fit_seconds = 0.

    def _store(self, key, value):
        kind = key[0]
        try:
            snapshot = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
        except (pickle.PicklingError, TypeError, AttributeError):
            self.serialization_failures[kind] += 1
            return
        size = len(snapshot)
        if size > self.byte_limit:
            self.oversized[kind] += 1
            return
        # A disposable matrix must not evict fitted state. Among eligible
        # victims retain LRU order; fitted entries can also evict older fits.
        transforms = [entry for entry in self.entries if entry[0] == "transform"]
        if kind == "transform" and self.bytes + size - sum(len(self.entries[k]) for k in transforms) > self.byte_limit:
            self.rejected_transforms += 1
            return
        victims = transforms + ([k for k in self.entries if k[0] == "fit"] if kind == "fit" else [])
        for victim in victims:
            if self.bytes + size <= self.byte_limit:
                break
            removed = len(self.entries.pop(victim))
            self.bytes -= removed
            self.evictions[victim[0]] += 1
            self.evicted_bytes[victim[0]] += removed
        self.entries[key] = snapshot
        self.bytes += size
        self.peak_bytes = max(self.peak_bytes, self.bytes)

    def fit(self, preprocessor, fit, X, y):
        try:
            configuration = canonical_content_digest(preprocessor, configuration=True)
            inputs = canonical_content_digest((X, y))
            key = ("fit", fit.__module__, fit.__qualname__, configuration, inputs)
        except UnsupportedCacheIdentity:
            self.unsupported_keys["fit"] += 1
            key = None
        if key is not None and key in self.entries:
            self.entries.move_to_end(key)
            preprocessor.__dict__.update(pickle.loads(self.entries[key]))
            self.hits += 1
            return preprocessor
        self.fit_misses += 1
        started = perf_counter()
        try:
            result = fit(preprocessor, X, y)
            self.fits += 1
        finally:
            self.fit_seconds += perf_counter() - started
        if key is not None:
            self._store(key, {name: value for name, value in preprocessor.__dict__.items()
                              if name.endswith("_") and name != "neural_validation_plan_"})
        return result

    def transform(self, preprocessor, transform, X):
        try:
            inputs = canonical_content_digest(X)
            # The fitted object is a state guard, not an input/configuration key.
            # Keep all learned arrays, selector state and configuration in it.
            state = content_hash(preprocessor, hash_name="sha1")
            key = ("transform", transform.__module__, transform.__qualname__, state, inputs)
        except (UnsupportedCacheIdentity, pickle.PicklingError, TypeError, AttributeError):
            self.unsupported_keys["transform"] += 1
            self.transform_misses += 1
            return transform(preprocessor, X)
        if key in self.entries:
            result = pickle.loads(self.entries[key])
            self.entries.move_to_end(key)
            self.transform_hits += 1
            return result
        self.transform_misses += 1
        imputer = getattr(preprocessor, "biomarker_imputer_", None)
        used_fallback = getattr(imputer, "fallback_used_", None)
        result = transform(preprocessor, X)
        # A KNN-to-median transition changes subsequent transforms and QC.
        # A matrix-only hit cannot reproduce that state change or its warning.
        if getattr(imputer, "fallback_used_", None) == used_fallback:
            self._store(key, result)
        return result

    def summary(self):
        occupancy = Counter()
        for key, value in self.entries.items():
            occupancy[key[0]] += len(value)
        return (f"fit hits/misses={self.hits}/{self.fit_misses}, transform hits/misses="
                f"{self.transform_hits}/{self.transform_misses}, completed fits={self.fits}, "
                f"selection fits started={self.selection_fits}, evictions={dict(self.evictions)}, "
                f"evicted bytes={dict(self.evicted_bytes)}, peak/capacity bytes={self.peak_bytes}/{self.byte_limit}, "
                f"oversized={dict(self.oversized)}, serialization failures={dict(self.serialization_failures)}, "
                f"unsupported keys={dict(self.unsupported_keys)}, "
                f"transforms not admitted={self.rejected_transforms}, final bytes={dict(occupancy)}, total={self.bytes}")

@contextmanager
def preprocessing_fit_scope(label, *, byte_limit=128 * 1024**2, inherit=False):
    # Optuna and inner CV dispatch serially. Separate worker processes own
    # separate scopes. Work without a scope simply takes the original fit path.
    active = _ACTIVE.get()
    if inherit and active is not None:
        yield active
        return
    cache = _FitCache(byte_limit)
    token = _ACTIVE.set(cache)
    started = perf_counter()
    try:
        yield cache
    finally:
        _ACTIVE.reset(token)
        if cache.fit_misses or cache.transform_misses:
            _write_cache_summary(f"{label}: {cache.summary()}, fit wall={cache.fit_seconds:.3f}s, "
                                 f"stage wall={perf_counter() - started:.3f}s")


def scoped_preprocessing(label):
    def decorate(function):
        parameters = signature(function)

        @wraps(function)
        def scoped(*args, **kwargs):
            if _DIAGNOSTIC_TARGET.get() is None and "prefix" in parameters.parameters:
                prefix = parameters.bind(*args, **kwargs).arguments.get("prefix")
                if prefix:
                    with cache_diagnostic_target(Path(prefix).parent, prefix), preprocessing_fit_scope(label):
                        return function(*args, **kwargs)
            with preprocessing_fit_scope(label):
                return function(*args, **kwargs)
        return scoped
    return decorate


def reuse_training_fit(preprocessor, fit, X, y):
    cache = _ACTIVE.get()
    if cache is None or not preprocessor._cacheable_training_fit():
        return fit(preprocessor, X, y)
    return cache.fit(preprocessor, fit, X, y)


def reuse_transform(preprocessor, transform, X):
    cache = _ACTIVE.get()
    if cache is None or not preprocessor._cacheable_training_fit():
        return transform(preprocessor, X)
    return cache.transform(preprocessor, transform, X)


def record_selection_fit():
    if cache := _ACTIVE.get():
        cache.selection_fits += 1


@contextmanager
def measured_final_fit(model):
    start = perf_counter()
    try:
        yield
    finally:
        print(f"{model}: final fitted-model stage wall={perf_counter() - start:.3f}s")
