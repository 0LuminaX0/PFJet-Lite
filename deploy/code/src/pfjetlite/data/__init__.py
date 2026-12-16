"""Jet-SSD calorimeter data: preparation (HDF5 -> CSR), the event store, rendering, splits."""
from . import geometry
from .render import SparseEvent, render_core
from .store import EventStore

__all__ = ["geometry", "SparseEvent", "render_core", "EventStore"]
