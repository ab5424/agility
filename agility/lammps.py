# Copyright (c) 2021 Alexander Bonkowski.
# Distributed under the terms of the MIT License.

"""Compatibility helpers for the LAMMPS Python API."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray


class _LammpsNumpyAPI(Protocol):
    """Describe the native LAMMPS NumPy extraction methods used by the adapter."""

    def extract_atom(self, name: str) -> NDArray[np.generic]:
        """Extract per-atom data."""

    def extract_compute(self, compute_id: str, style: int, data_type: int) -> NDArray[np.generic]:
        """Extract compute data."""


class _LammpsAPI(Protocol):
    """Describe the native LAMMPS methods used by the command adapter."""

    numpy: _LammpsNumpyAPI

    def command(self, command: str) -> None:
        """Execute a LAMMPS command."""

    def get_natoms(self) -> int:
        """Return the number of atoms in the current system."""

    def extract_box(
        self,
    ) -> tuple[object, object, object, object, object, tuple[int, int, int], object]:
        """Return the simulation box bounds and periodicity."""

    def extract_setting(self, name: str) -> int:
        """Return an integer LAMMPS setting."""

    def close(self) -> None:
        """Close the native LAMMPS instance."""


class _LammpsNumpyInterface:
    """Normalize native atom arrays to locally owned atoms."""

    def __init__(self, lmp: _LammpsAPI) -> None:
        """Initialize with the native LAMMPS instance."""
        self._lmp = lmp

    def extract_atom(self, name: str) -> NDArray[np.generic]:
        """Extract per-atom data, excluding unused capacity and ghost slots."""
        return np.asarray(self._lmp.numpy.extract_atom(name))[: self._lmp.get_natoms()]

    def extract_compute(self, compute_id: str, style: int, data_type: int) -> NDArray[np.generic]:
        """Extract compute data."""
        return self._lmp.numpy.extract_compute(compute_id, style, data_type)


class _LammpsHandle:
    """Expose native LAMMPS methods with normalized NumPy atom extraction."""

    def __init__(self, lmp: _LammpsAPI) -> None:
        """Initialize with the native LAMMPS instance."""
        self._lmp = lmp
        self.numpy = _LammpsNumpyInterface(lmp)

    def command(self, command: str) -> None:
        """Execute a LAMMPS command."""
        self._lmp.command(command)

    def get_natoms(self) -> int:
        """Return the number of atoms in the current system."""
        return self._lmp.get_natoms()

    def extract_box(
        self,
    ) -> tuple[object, object, object, object, object, tuple[int, int, int], object]:
        """Return the simulation box bounds and periodicity."""
        return self._lmp.extract_box()

    def extract_setting(self, name: str) -> int:
        """Return an integer LAMMPS setting."""
        return self._lmp.extract_setting(name)

    def close(self) -> None:
        """Close the native LAMMPS instance."""
        self._lmp.close()

    def __getattr__(self, name: str) -> object:
        """Forward native API attributes not explicitly adapted here."""
        return getattr(self._lmp, name)


class LammpsCommandInterface:
    """Provide the PyLammps command interface using the native LAMMPS Python API."""

    def __init__(self, lmp: _LammpsAPI) -> None:
        """Initialize the native LAMMPS instance and track computes created through this adapter."""
        self.lmp = _LammpsHandle(lmp)
        self._computes: list[dict[str, str]] = []

    @property
    def computes(self) -> list[dict[str, str]]:
        """Return the computes created through this adapter."""
        return self._computes

    @property
    def system(self) -> _LammpsSystem:
        """Expose the current atom count using the PyLammps system interface."""
        return _LammpsSystem(self.lmp.get_natoms())

    def __getattr__(self, name: str) -> Callable[..., None]:
        """Route PyLammps-style methods to native LAMMPS commands."""
        if name == "image":
            msg = "Image rendering requires the removed PyLammps/IPyLammps interface."
            raise NotImplementedError(msg)

        def execute(*args: object, **kwargs: object) -> None:
            if kwargs:
                msg = f"LAMMPS command {name!r} does not support keyword arguments."
                raise TypeError(msg)
            command = " ".join((name, *(str(arg) for arg in args)))
            self.lmp.command(command)
            if name == "compute" and args:
                fields = str(args[0]).split()
                if len(fields) >= 3:
                    self._computes.append({"style": fields[2]})

        return execute


class _LammpsSystem:
    """Expose the system properties provided by PyLammps."""

    def __init__(self, natoms: int) -> None:
        """Initialize with the number of atoms."""
        self.natoms = natoms
