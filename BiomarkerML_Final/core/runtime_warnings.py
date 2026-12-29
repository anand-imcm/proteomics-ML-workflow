from __future__ import annotations

import logging
import os
import re
import select
import threading
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from time import perf_counter
from typing import Callable, TypeVar


SKLEARN_PARALLEL_DELAYED_WARNING = (
    r".*(?:"
    r"`sklearn\.utils\.parallel\.Parallel` needs to be used in conjunction with "
    r"`sklearn\.utils\.parallel\.delayed` instead of `joblib\.delayed`"
    r"|"
    r"`sklearn\.utils\.parallel\.delayed` should be used with "
    r"`sklearn\.utils\.parallel\.Parallel` to make it possible to propagate the "
    r"scikit-learn configuration of the current thread to the joblib workers"
    r").*"
)

SKLEARN_PARALLEL_DELAYED_PYTHONWARNINGS = (
    "ignore:`sklearn.utils.parallel.Parallel` needs to be used in conjunction with "
    "`sklearn.utils.parallel.delayed` instead of `joblib.delayed`:UserWarning",
    "ignore:`sklearn.utils.parallel.delayed` should be used with "
    "`sklearn.utils.parallel.Parallel` to make it possible to propagate the "
    "scikit-learn configuration of the current thread to the joblib workers:UserWarning",
)

_APPLICATION_STDERR_FILTER_ACTIVE = "BIOMARKERML_STDERR_FILTER_ACTIVE"
_SKLEARN_PARALLEL_WARNING_HEADER = re.compile(r"sklearn/utils/parallel\.py:\d+: UserWarning:")
_TARGET_WARNING_BODIES = (
    "`sklearn.utils.parallel.Parallel` needs to be used in conjunction with "
    "`sklearn.utils.parallel.delayed` instead of `joblib.delayed`",
    "`sklearn.utils.parallel.delayed` should be used with "
    "`sklearn.utils.parallel.Parallel` to make it possible to propagate the "
    "scikit-learn configuration of the current thread to the joblib workers",
)
T = TypeVar("T")

_SHAP_DIAGNOSTICS = ContextVar("shap_diagnostics", default=None)
_LIGHTGBM_BINARY_NOTICE = (
    "LightGBM binary classifier with TreeExplainer shap values output has changed to a list of ndarray"
)
_SHAP_BACKGROUND_NOTICE = re.compile(
    r"Background dataset has (\d+) samples but max_samples=(\d+)\. "
    r"Subsampling to (\d+) samples for SHAP value computation\."
    r"(?: To use all samples, set max_samples=(\d+) when initializing the masker\.)?"
)


def append_task_diagnostic(directory, prefix, channel, message):
    """Append to the task's logs without installing a process-wide handler."""
    logs = Path(directory) / "logs"
    try:
        logs.mkdir(parents=True, exist_ok=True)
        with (logs / f"{Path(str(prefix)).name or 'biomarkerml'}_{channel}_diagnostics.log").open(
            "a", encoding="utf-8",
        ) as handle:
            handle.write(f"{message}\n")
    except OSError as exc:
        logging.getLogger(__name__).warning("Could not save %s diagnostics in %s: %s", channel, logs, exc)
        return False
    return True


def log_shap_diagnostic(message):
    target = _SHAP_DIAGNOSTICS.get()
    if target is None:
        return False
    directory, prefix, task, model = target
    return append_task_diagnostic(directory, prefix, "shap", f"task={task} model={model} {message}")


@contextmanager
def shap_model_diagnostics(directory, prefix, task, model):
    token = _SHAP_DIAGNOSTICS.set((Path(directory).resolve(), prefix, task, model))
    started = perf_counter()
    try:
        log_shap_diagnostic("started")
        yield
    except BaseException as exc:
        log_shap_diagnostic(f"failed elapsed_seconds={perf_counter() - started:.3f} {type(exc).__name__}: {exc}")
        raise
    else:
        log_shap_diagnostic(f"finished model call elapsed_seconds={perf_counter() - started:.3f}")
    finally:
        _SHAP_DIAGNOSTICS.reset(token)


@contextmanager
def shap_library_notice(kind, *, requested_background=None):
    """Route only confirmed SHAP notices from their actual emitting modules."""
    target = _SHAP_DIAGNOSTICS.get()
    if target is None:
        yield
        return
    if kind == "binary_lightgbm":
        original = warnings.showwarning

        def route(message, category, filename, lineno, file=None, line=None):
            if (category is UserWarning and str(message) == _LIGHTGBM_BINARY_NOTICE
                    and filename.replace("\\", "/").endswith("/shap/explainers/_tree.py")
                    and _SHAP_DIAGNOSTICS.get() is target and log_shap_diagnostic(str(message))):
                return
            original(message, category, filename, lineno, file=file, line=line)

        with warnings.catch_warnings():
            warnings.showwarning = route
            yield
    elif kind == "linear_background":
        logger = logging.getLogger("shap")

        def relay(record):
            if (_SHAP_DIAGNOSTICS.get() is not target or record.levelno != logging.WARNING
                    or not record.pathname.replace("\\", "/").endswith("/shap/maskers/_tabular.py")):
                return True
            message = record.getMessage()
            match = _SHAP_BACKGROUND_NOTICE.fullmatch(message)
            if (match is None or int(match[1]) != requested_background
                    or int(match[1]) <= 100 or match[2] != "100" or match[3] != "100"
                    or match[4] not in (None, match[1])):
                return True
            return not log_shap_diagnostic(message)

        logger.addFilter(relay)
        try:
            yield
        finally:
            logger.removeFilter(relay)
    else:
        raise ValueError(f"Unsupported SHAP diagnostic scope: {kind}.")


def install_runtime_warning_filters() -> None:
    """Install only the sklearn nested-Parallel warning filters for this process tree."""
    warnings.filterwarnings(
        "ignore",
        message=SKLEARN_PARALLEL_DELAYED_WARNING,
        category=UserWarning,
    )
    entries = [entry for entry in os.environ.get("PYTHONWARNINGS", "").split(",") if entry]
    for rule in SKLEARN_PARALLEL_DELAYED_PYTHONWARNINGS:
        if rule not in entries:
            entries.append(rule)
    os.environ["PYTHONWARNINGS"] = ",".join(entries)


def _is_target_parallel_warning(record: list[str]) -> bool:
    normalized = " ".join("".join(record).split())
    return any(body in normalized for body in _TARGET_WARNING_BODIES)


def _relay_filtered_stderr(read_fd: int, stop_fd: int, output_fd: int) -> None:
    """Forward filtered stderr until EOF or an explicit final-drain signal.

    ``read_fd`` belongs to this relay. ``stop_fd`` belongs to the caller and is
    deliberately left open until the caller has joined this thread.
    """
    pending = ""
    record: list[str] | None = None

    def emit(text: str) -> None:
        payload = memoryview(text.encode(errors="replace"))
        while payload:
            written = os.write(output_fd, payload)
            payload = payload[written:]

    def finish_record() -> None:
        nonlocal record
        if record is not None:
            if not _is_target_parallel_warning(record):
                emit("".join(record))
            record = None

    def consume_line(line: str) -> None:
        nonlocal record
        if record is not None:
            if re.match(r"^[ \t]+warnings\.warn\(", line):
                record.append(line)
                finish_record()
                return
            # Only a bounded prefix of the two known warning bodies may continue
            # a header. Tracebacks and other output start a separate record.
            candidate = [*record, line]
            message = " ".join("".join(candidate).split("UserWarning:", 1)[1].split())
            if len(record) < 4 and message and any(body.startswith(message) or message == body + "." for body in _TARGET_WARNING_BODIES):
                record = candidate
                return
            finish_record()
        if _SKLEARN_PARALLEL_WARNING_HEADER.search(line):
            record = [line]
        else:
            emit(line)

    def consume(chunk: bytes) -> None:
        nonlocal pending
        pending += chunk.decode(errors="replace")
        while "\n" in pending:
            line, pending = pending.split("\n", 1)
            consume_line(line + "\n")

    def finish_pending() -> None:
        nonlocal pending
        if pending:
            consume_line(pending)
            pending = ""
        finish_record()

    try:
        while True:
            ready, _, _ = select.select((read_fd, stop_fd), (), ())
            if stop_fd in ready:
                os.read(stop_fd, 1)
                os.set_blocking(read_fd, False)
                while True:
                    try:
                        chunk = os.read(read_fd, 65536)
                    except BlockingIOError:
                        break
                    if not chunk:
                        break
                    consume(chunk)
                finish_pending()
                return
            chunk = os.read(read_fd, 65536)
            if not chunk:
                finish_pending()
                return
            consume(chunk)
    finally:
        os.close(read_fd)


@contextmanager
def filter_runtime_stderr_records():
    """Relay inherited stderr while removing only the two sklearn warning records."""
    if os.environ.get(_APPLICATION_STDERR_FILTER_ACTIVE) == "1":
        yield
        return

    original_fd = os.dup(2)
    read_fd, write_fd = os.pipe()
    stop_read_fd, stop_write_fd = os.pipe()
    previous = os.environ.get(_APPLICATION_STDERR_FILTER_ACTIVE)
    os.environ[_APPLICATION_STDERR_FILTER_ACTIVE] = "1"
    os.dup2(write_fd, 2)
    os.close(write_fd)
    relay = threading.Thread(
        target=_relay_filtered_stderr,
        args=(read_fd, stop_read_fd, original_fd),
        name="_relay_filtered_stderr",
    )
    relay.start()
    try:
        yield
    finally:
        # Restoring fd 2 closes the parent pipe writer. Children may still
        # hold inherited writers, so final draining cannot depend on pipe EOF.
        os.dup2(original_fd, 2)
        os.write(stop_write_fd, b"1")
        os.close(stop_write_fd)
        relay.join()
        os.close(stop_read_fd)
        os.close(original_fd)
        if previous is None:
            os.environ.pop(_APPLICATION_STDERR_FILTER_ACTIVE, None)
        else:
            os.environ[_APPLICATION_STDERR_FILTER_ACTIVE] = previous


def run_with_runtime_output_filter(main_function: Callable[[], T]) -> T:
    """Initialize runtime filtering before application work or worker creation."""
    install_runtime_warning_filters()
    with filter_runtime_stderr_records():
        return main_function()
