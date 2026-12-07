"""Command line entry points for the three computational stages."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .basis.library import NERVES, ELECTRODES, PORTS, load_basis, prepare


@contextmanager
def new_output(path):
    dest = Path(path).resolve()
    if dest.exists():
        raise FileExistsError(f"Choose a new output path: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temporary:
        pending = Path(temporary)/"result"
        pending.mkdir()
        yield pending
        if dest.exists():
            raise FileExistsError(dest)
        pending.rename(dest)


def main():
    parser = argparse.ArgumentParser(prog="mctis", description="Multi-channel temporal interference stimulation")
    commands = parser.add_subparsers(dest="command", required=True)
    template = commands.add_parser("input-template", help="write a blank path manifest for private FEM exports")
    template.add_argument("file")
    prep = commands.add_parser("prepare", help="sample 15 private Sim4Life basis exports")
    prep.add_argument("manifest")
    prep.add_argument("output")
    rec = commands.add_parser("reconstruct", help="reconstruct both carrier fields and potentials")
    opt = commands.add_parser("optimize", help="search and select balanced current prescriptions")
    opt.add_argument("basis")
    opt.add_argument("output")
    opt.add_argument("--target", choices=NERVES, default="median")
    opt.add_argument("--seeds", type=int, nargs="+", default=list(range(2026110801, 2026110806)))
    opt.add_argument("--population", type=int, default=300)
    opt.add_argument("--generations", type=int, default=500)
    opt.add_argument("--boundary-control", action="store_true", help="select the balanced diagnostic prescription just above F2 = 1")
    commands.add_parser("check-neuron", help="test the external runtime and actual axnode_myel insertion")
    sim = commands.add_parser("simulate", help="run three CPU MRG fibers at one amplitude")
    scan = commands.add_parser("thresholds", help="scan and refine three endpoint boundaries")
    for p in (rec, sim, scan):
        p.add_argument("basis")
        p.add_argument("prescription")
        p.add_argument("output")
    for p in (opt, rec, sim, scan):
        p.add_argument("--roi", help="JSON with arc bounds in metres for a previously sampled basis")
    for p in (sim, scan):
        p.add_argument("--diameter", type=float, default=12, metavar="UM")
        p.add_argument("--beat", type=int, choices=(10, 25, 50), default=25, metavar="HZ")
        p.add_argument("--sites", help="private distal_sites_m.json from the 12-um reference")
    sim.add_argument("--alpha", type=float, required=True)
    sim.add_argument("--save-vm", action="store_true")
    scan.add_argument("--grid", type=float, nargs="+", required=True)
    scan.add_argument("--tolerance", type=float, default=.001,
                      help="Relative fail-to-pass bracket width, (high - low) / high (default 0.001 = 0.1%%)")
    args = parser.parse_args()

    if args.command == "input-template":
        manifest = dict(admittance="admittance.xlsx", ports={p:p+"_Output.h5" for p in PORTS},
                        nerves={n:dict(native_curve=n+"_native.npz", line_mat=n+".mat") for n in NERVES})
        with Path(args.file).open("x", encoding="utf8") as f:
            json.dump(manifest, f, indent=2)
        return
    if args.command == "check-neuron":
        from .mrg.solver import runtime
        h, pf = runtime()
        print(h.nrnversion(), "| PyFibers", pf.__version__, "| axnode_myel OK")
        return
    with new_output(args.output) as destination:
        if args.command == "prepare":
            prepare(args.manifest, destination)
            return
        basis = load_basis(args.basis, args.roi)
        if args.command == "reconstruct":
            import numpy as np
            record = json.loads(Path(args.prescription).read_text(encoding="utf-8-sig"))
            if record["electrodes"] != list(ELECTRODES):
                raise ValueError("Contact order mismatch")
            for name, (field, phi) in basis.reconstruct(record["currents_A"]).items():
                n = basis.nerves[name]
                np.savez_compressed(destination/(name+".npz"), E_Vpm=field, phi_V=phi,
                                    points_m=n.points, s_m=n.arc, roi_m=n.roi)
        elif args.command == "optimize":
            from .optimization.search import optimize
            optimize(basis, args.target, args.seeds, args.population, args.generations, destination,
                     boundary_control=args.boundary_control)
        else:
            from .mrg.study import Study, scan as scan_thresholds
            study = Study(basis, args.prescription, args.diameter, args.beat, args.sites)
            if args.command == "simulate":
                study.evaluate(args.alpha, destination, args.save_vm)
            else:
                scan_thresholds(study, args.grid, args.tolerance, destination)
