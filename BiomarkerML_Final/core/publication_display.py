"""Collect identity evidence from publication writers, never from image pixels."""

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path


_FIGURES = ContextVar("publication_figures", default=None)


@contextmanager
def publication_figures():
    figures = {}
    token = _FIGURES.set(figures)
    try:
        yield figures
    finally:
        _FIGURES.reset(token)


def record_figure_proteins(path, proteins):
    figures = _FIGURES.get()
    if figures is not None:
        figures[Path(path)] = {str(protein) for protein in proteins if protein is not None and str(protein).strip()}
