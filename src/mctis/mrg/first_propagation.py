import numpy as np
from ..basis.spatial import nearest_nodes
from .protocol import DT
from .evidence_leaf import detect_candidates
from .propagation import propagate

def midpoint_diagnostic(vm, positions, roi, sites, on, off):
    """Keep the five-checkpoint ROI measurement as supporting evidence."""
    try:
        nodes = nearest_nodes(positions, np.linspace(*roi, 5), .002)["indices"].tolist()
    except ValueError as error:
        return [], dict(status="unavailable", reason=str(error))
    if len(set(nodes)) != 5 or not sites[0] < nodes[2] < sites[1]:
        return nodes, dict(status="unavailable", reason="ROI checkpoints coincide or midpoint lies outside the distal sites")
    return nodes, dict(status="available", **measure(vm, positions, nodes, on, off)["10"])

def measure(vm, positions, mapping, on, off):
    mapping=list(map(int,mapping))
    fixed=mapping[2]
    focus={n:detect_candidates(np.asarray(vm[n]),DT) for n in mapping}
    result={}
    for floor in (0,5,10,15):
        waves=propagate(focus,positions,mapping,fixed,floor,on*DT,off*DT)
        valid=[w for w in waves if w["accepted_independent"]]
        # Use the actual sample index at the fixed site for half-open time windows.
        arrivals=sorted(e["index"] for w in valid for e in w["events"] if e["node"]==fixed)
        result[str(floor)]=dict(arrival_samples=arrivals,full_count=len(arrivals),
            confirmed_stim_propagation=sum(on<=i<off for i in arrivals),
            confirmed_first100ms=sum(on<=i<min(off,on+40000) for i in arrivals),
            post_count=sum(i>=off for i in arrivals),
            unprojected_wavefronts=sum(w["fixed_time_s"] is None for w in valid))
    return result
