"""One all-node candidate extraction, shared by the two physical observation sites."""
import numpy as np
from .evidence_leaf import detect_candidates
from . import allnode_graph as graph
from .directional_output import directional_output_events
from .endpoints import classify_sides
from .protocol import DT,distal_sites

FEATURES=('index','peak_V','amplitude_V','prominence_V','up_Vps','down_Vps','width_s','truncated')
def assess(vm,pos,s):
    sites,physical=distal_sites(pos,s.get('distal_s_m'))
    features=[];indices=[];traces={}
    for lo in range(0,len(pos),8):
        slab=vm[lo:lo+8]
        if not np.isfinite(slab).all():raise ValueError('Nonfinite all-node trace')
        for offset,trace in enumerate(slab):
            node=lo+offset
            candidates=detect_candidates(trace,DT)
            features.extend([[e[k] for k in FEATURES] for e in candidates])
            indices.extend([node]*len(candidates))
            if node in sites:traces[node]=trace.copy()
    features=np.array(features,dtype=float).reshape(-1,len(FEATURES))
    indices=np.asarray(indices,dtype=int)
    outputs={n:{} for n in sites}
    for rule,low,high in [('balanced',20,120),('balanced',30,90),('inclusive',20,120),('conservative',20,120)]:
        use=graph.morphology_mask(features,rule);a=features[use];ns=indices[use]
        edges,components,groups,_=graph.tracks_from_candidates(ns,a,pos,vmin=low,vmax=high)
        for node in sites:
            events=directional_output_events(ns,a,edges,components,groups,node,pos,min_links=5)
            for depth in ((5,10,20) if (rule,low)==('balanced',20) else (10,)):
                outputs[node][rule,low,depth]=[e['index'] for e in events if e['upstream_links']>=depth]
    sides=[];mapping=[]
    for node,x in zip(sites,physical):
        observations=outputs[node]
        times=observations['balanced',20,10]
        check=graph.crossing_check(traces[node],[{'index':i} for i in times])
        reliable=check['bijection'] and all(v==times for v in observations.values())
        sides.append(dict(node=node,spatial_consistent=reliable,temporal=dict(full_record_times_s=[i*DT for i in times])))
        mapping.append(dict(node=node,reference_s_m=float(x),actual_s_m=float(pos[node]),crossing=check,
            sample_indices=times,sensitivity_indices={'%s_%s_%s'%k:v for k,v in observations.items()},
            first100ms_count=sum(s['on_step']<=i<min(s['off_step'],s['on_step']+40000) for i in times)))
    return dict(**classify_sides(sides,s['beat_Hz']),mapping=mapping)
