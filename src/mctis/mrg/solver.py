"""CPU integration with an externally installed NEURON and PyFibers."""
import os
from functools import cache
from pathlib import Path
import sys
import numpy as np

from .distal import assess
from .first_propagation import midpoint_diagnostic
from .protocol import DT, carrier_waves, distal_sites, layout

_DLL_HANDLES = []


@cache
def runtime():
    root = os.getenv("MCTIS_NEURON_HOME")
    if root and os.name == "nt":
        root = Path(root).resolve()
        bindir = root / "bin"
        if not (bindir / "nrniv.exe").is_file():
            raise RuntimeError("MCTIS_NEURON_HOME must point to an installed NEURON directory")
        os.environ["NEURONHOME"] = str(root)
        os.environ["PATH"] = os.pathsep.join((str(bindir), str(root/"mingw/usr/bin"), os.environ["PATH"]))
        sys.path.insert(0, str(root/"lib/python"))
        _DLL_HANDLES.append(os.add_dll_directory(str(bindir)))
    try:
        import neuron
        import pyfibers
        probe = neuron.h.Section(name="mctis_mechanism_check")
        try:
            probe.insert("axnode_myel")
        finally:
            neuron.h.delete_section(sec=probe)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        raise RuntimeError("Install compatible NEURON and PyFibers with compiled axnode_myel in this Python environment. " + str(error)) from error
    return neuron.h, pyfibers


def compartment_drive_mV(phi, source_arc, section_arc, alpha):
    """Remove each carrier's complex path mean before interpolation to MRG compartments."""
    phi = np.asarray(phi)
    if phi.shape != (2, len(source_arc)) or not np.isfinite(phi).all():
        raise ValueError("Expected two finite potential profiles over the complete sampled nerve")
    centered = phi - phi.mean(axis=1, keepdims=True)
    # Row order matches the two sine and two cosine components of carrier_waves.
    profiles = np.concatenate((centered.real, centered.imag))
    return 1000 * alpha * np.stack([np.interp(section_arc, source_arc, row) for row in profiles])


def simulate_nerve(nerve, phi, name, alpha, diameter, beat, destination, *, anchors=None, save_vm=False):
    if not np.isfinite([alpha, diameter]).all() or alpha < 0 or diameter <= 0:
        raise ValueError("Invalid amplitude or diameter")
    if diameter != 12 and anchors is None:
        raise ValueError("Supply physical distal sites from the reference 12-um fiber")
    h, pf = runtime()
    on, off, steps = layout(beat)
    path_um = nerve.points*1e6
    fiber = pf.build_fiber_3d(fiber_model=pf.FiberModel.MRG_INTERPOLATION, diameter=diameter,
                              path_coordinates=path_um, temperature=37, shift=0, center=False, passive_end_nodes=0)
    try:
        fiber.v_rest = -80.
        segments = [section(.5) for section in fiber.sections]
        section_arc = np.asarray(fiber.longitudinal_coordinates)
        source_arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path_um, axis=0), axis=1))]
        if section_arc[0] < 0 or section_arc[-1] > source_arc[-1]:
            raise ValueError("Native path must cover all compartments")
        indices = {sec:i for i, sec in enumerate(fiber.sections)}
        node_s = np.interp(section_arc[[indices[n] for n in fiber.nodes]], source_arc, nerve.arc)
        sites, physical = distal_sites(node_s, anchors)
        space = compartment_drive_mV(phi, source_arc, section_arc, alpha)
        waves = carrier_waves(beat)
        h.CVode().active(0)
        h.secondorder = 0
        stimulus = pf.ScaledStim(waveform=lambda t: 0., dt=DT*1000, tstop=steps*DT*1000,
                                 t_init_ss=-5., dt_init_ss=.1, pad_waveform=False, truncate_waveform=False)
        stimulus.pre_run_setup(fiber, ap_detect_threshold=-30)
        if abs(h.t) > 1e-6 or abs(h.dt-DT*1000) > 1e-12 or h.celsius != 37:
            raise RuntimeError("Unexpected NEURON timing or temperature after equilibration")
        ptr = h.PtrVector(len(segments))
        for i, segment in enumerate(segments):
            ptr.pset(i, segment._ref_e_extracellular)
        values = h.Vector(len(segments))
        view = values.as_numpy()
        node_ptr = h.PtrVector(len(fiber.nodes))
        for j, node in enumerate(fiber.nodes):
            node_ptr.pset(j, node(.5)._ref_v)
        sample = h.Vector(len(fiber.nodes))
        node_values = sample.as_numpy()
        vm = np.empty((len(node_s), steps+1), dtype=float, order="F")
        node_ptr.gather(sample)
        np.multiply(node_values, 1e-3, out=vm[:, 0])
        for i in range(steps):
            np.dot(waves[:, i], space, out=view)
            ptr.scatter(values)
            h.fadvance()
            node_ptr.gather(sample)
            np.multiply(node_values, 1e-3, out=vm[:, i+1])
        if vm.shape != (len(node_s), steps+1) or not np.isfinite(vm).all():
            raise RuntimeError("Incomplete or nonfinite membrane recording")
        if save_vm:
            np.savez_compressed(destination/(name+"_vm.npz"), vm_V=vm, node_s_m=node_s,
                                t_s=np.arange(steps+1)*DT)
        distal = assess(vm, node_s, dict(nerve=name, distal_s_m=physical, on_step=on, off_step=off, beat_Hz=beat))
        roi_nodes, midpoint = midpoint_diagnostic(vm, node_s, nerve.roi, sites, on, off)
        first_evidence = dict(window_samples=[on, off], window="[on, off)",
                              distal_arrivals=[s["stimulation_arrival"] for s in distal["sites"]])
        return dict(first=distal["first"], five=distal["five"], arrival=distal["arrival"], sites=distal["sites"],
                    five_majority_reference=distal["five_majority_reference"],
                    distal_s_m=physical.tolist(), first_evidence=first_evidence,
                    roi_nodes=roi_nodes, roi_midpoint_evidence=midpoint,
                    neuron=h.nrnversion(), pyfibers=pf.__version__)
    finally:
        for section in list(fiber.sections):
            h.delete_section(sec=section)
