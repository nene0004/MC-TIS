"""Read complex fields on the native Sim4Life LF mesh."""
from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator


def text_attr(value):
    return value.decode("utf8") if isinstance(value, bytes) else str(value)


class IndependentSource:
    def __init__(self, path):
        self.path = Path(path)
        self.before = self.path.stat()
        self.f = h5py.File(path, "r")
        self.edge_checks = []
        try:
            self._load_mesh()
        except Exception:
            self.f.close()
            raise

    def _load_mesh(self):
        mesh = next(g for g in self.f["Meshes"].values() if "axis_x" in g)
        self.axes = [mesh["axis_"+a][()] for a in "xyz"]
        self.centers = [(a[:-1]+a[1:])/2 for a in self.axes]
        if text_attr(mesh["_Object"].attrs["_Unit"]) != "m" or any(np.any(np.diff(a) <= 0) for a in self.axes):
            raise ValueError("The mesh must have increasing rectilinear axes in metres")
        fields = next(g["AllFields"] for g in self.f["FieldGroups"].values()
                      if "AllFields" in g and "EM E(x,y,z,f0)" in g["AllFields"])
        e = fields["EM E(x,y,z,f0)/_Object"]
        v = fields["EM Potential(x,y,z,f0)/_Object"]
        for item, unit, location in ((e, "V/m", 2), (v, "V", 0)):
            if (text_attr(item.attrs["field_unit"]) != unit or item.attrs["field_location"] != location
                    or item["Snapshots/0"].attrs["parameter"] != 2000):
                raise ValueError("Expected native 2 kHz edge fields and nodal potentials in SI units")
        if self.f["OutputFileStatus"].attrs["output_file_status"] != 30:
            raise ValueError("Incomplete solver output")
        self.ed = [e[f"Snapshots/0/comp{j}"] for j in range(3)]
        self.vd = v["Snapshots/0/comp0"]
        for j, dataset in enumerate([*self.ed, self.vd]):
            shape = tuple(len(a)-int(k == j) for k, a in enumerate(self.axes)) + (2,)
            if dataset.shape != shape or dataset.attrs["_IsComplex"] != 1:
                raise ValueError(f"Unexpected complex grid layout for {dataset.name}")

    @staticmethod
    def read(dataset, slices):
        count = int(np.prod([s.stop-s.start for s in slices]))
        if count*16 > 32*1024**2:
            raise MemoryError("Reduce the number of path samples per read")
        block = dataset[tuple(slices)+(slice(None),)]
        return block[..., 0] + 1j*block[..., 1]

    @staticmethod
    def corners(points, axes):
        indices = []
        for j, a in enumerate(axes):
            if not np.all((points[:, j] >= a[0]) & (points[:, j] <= a[-1])):
                raise ValueError("Nerve path extends outside the field grid")
            indices.append(np.clip(np.searchsorted(a, points[:, j], side="right")-1, 0, len(a)-2))
        indices = np.column_stack(indices)
        return indices.min(axis=0), indices.max(axis=0)+1

    def sample(self, points):
        lo, hi = self.corners(points, self.centers)
        plo, phi = self.corners(points, self.axes)
        vlo, vhi = np.minimum(plo, lo), np.maximum(phi, hi+1)
        vp = self.read(self.vd, [slice(a, b+1) for a, b in zip(vlo, vhi)])
        vaxes = [axis[l:h+1] for axis, l, h in zip(self.axes, vlo, vhi)]
        potential = RegularGridInterpolator(vaxes, vp)(points)
        cell_axes = [axis[l:h+1] for axis, l, h in zip(self.centers, lo, hi)]
        voltage_cells = vp[tuple(slice(l-v, h-v+2) for l, h, v in zip(lo, hi, vlo))]
        components = []
        for j, dataset in enumerate(self.ed):
            slices = [slice(lo[k], hi[k]+1+int(k != j)) for k in range(3)]
            edges = self.read(dataset, slices)
            step = np.diff(self.axes[j][lo[j]:hi[j]+2])
            shape = [1, 1, 1]
            shape[j] = len(step)
            gradient = -np.diff(voltage_cells, axis=j)/step.reshape(shape)
            if not np.allclose(edges, gradient, rtol=1e-11, atol=1e-12):
                raise ValueError("Native edge E and the negative nodal potential gradient disagree")
            self.edge_checks.append({"component": j, "passed": True})
            # Each field component occupies edges parallel to its own axis.
            centered = edges
            for axis in range(3):
                if axis != j:
                    left, right = [slice(None)]*3, [slice(None)]*3
                    left[axis], right[axis] = slice(None, -1), slice(1, None)
                    centered = (centered[tuple(left)] + centered[tuple(right)])/2
            components.append(RegularGridInterpolator(cell_axes, centered)(points))
        return np.column_stack(components), potential

    def close(self):
        self.f.close()
        after = self.path.stat()
        if (self.before.st_size, self.before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("Source field file changed during sampling")
