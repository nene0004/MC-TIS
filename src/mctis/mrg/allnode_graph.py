import collections
import numpy as np
from . import evidence_leaf as evlib
DT=2.5e-6
def morphology_mask(a,rule):
    r=evlib.RULES[rule]
    return ((a[:,2]>=r['amplitude_V']) & (a[:,3]>=r['prominence_V']) &
            (a[:,4]>=r['up_Vps']) & (a[:,5]>=r['down_Vps']) &
            (a[:,6]>=.000020) & (a[:,6]<=.001) & (a[:,7]==0))

def tracks_from_candidates(nodes, a, pos, vmin=20., vmax=120., tolerance=2.5e-6):
    """Adjacent-node directed graph. No skipping nodes or choosing nearest of ties.

    Each directional link must be unique at source AND destination. Components
    are only spatial evidence, not automatically distinct initiation events.
    """
    nn=len(pos); times=a[:,0]*DT
    per=[np.flatnonzero(nodes==n) for n in range(nn)]
    edges=[];ambiguous=0
    for n in range(nn-1):
        dist=pos[n+1]-pos[n]
        low=max(DT*.5,dist/vmax-tolerance);high=dist/vmin+tolerance
        for src,dst in ((per[n],per[n+1]),(per[n+1],per[n])):
            if not len(src) or not len(dst):continue
            ts=times[src];td=times[dst]
            l=np.searchsorted(td,ts+low-1e-14);r=np.searchsorted(td,ts+high+1e-14,side='right')
            rl=np.searchsorted(ts,td-high-1e-14);rr=np.searchsorted(ts,td-low+1e-14,side='right')
            for ii in np.flatnonzero(r-l==1):
                jj=l[ii]
                if rr[jj]-rl[jj]==1:edges.append((int(src[ii]),int(dst[jj])))
                else:ambiguous+=1
            ambiguous+=int(np.sum(r-l>1))
    parent=np.arange(len(nodes));size=np.ones(len(nodes),dtype=int)
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return int(i)
    for i,j in edges:
        ri,rj=root(i),root(j)
        if ri!=rj:
            if size[ri]<size[rj]:ri,rj=rj,ri
            parent[rj]=ri;size[ri]+=size[rj]
    groups=collections.defaultdict(list)
    for i in range(len(nodes)):groups[root(i)].append(i)
    component_id=np.empty(len(nodes),dtype=int);components=[]
    for ix,ids in enumerate(groups.values()):
        ids=np.array(ids,dtype=int);ns=nodes[ids];ts=times[ids]
        component_id[ids]=ix
        source_idx=ids[np.argmin(ts)]
        components.append(dict(id=ix,n_events=len(ids),n_nodes=len(np.unique(ns)),
             min_node=int(ns.min()),max_node=int(ns.max()),span_mm=float((pos[ns.max()]-pos[ns.min()])*1000),
             first_node=int(nodes[source_idx]),first_time_s=float(ts.min()),last_time_s=float(ts.max()),
             multiple_events_at_same_node=len(ns)!=len(np.unique(ns)),
             minimum_peak_mV=float(a[ids,1].min()*1000),maximum_peak_mV=float(a[ids,1].max()*1000)))
    return np.array(edges,dtype=int).reshape(-1,2),component_id,components,ambiguous

def crossing_indices(v):
    up=np.flatnonzero((v[:-1]<-.03)&(v[1:]>=-.03))+1;prev=0;out=[]
    for k in up:
        if np.any(v[prev:k]<=-.04):out.append(int(k))
        prev=k
    return np.array(out,dtype=int)

def crossing_check(v,events):
    cr=crossing_indices(v);pk=np.array([e['index'] for e in events],dtype=int)
    # Sorted one-to-one interval matching; both unmatched sets retained.
    i=j=0;matched=[];uc=[];up=[]
    while i<len(cr) and j<len(pk):
        if pk[j]<cr[i]:up.append(int(pk[j]));j+=1
        elif pk[j]-cr[i]>400:uc.append(int(cr[i]));i+=1
        else:matched.append((int(cr[i]),int(pk[j])));i+=1;j+=1
    uc.extend(cr[i:].astype(int).tolist());up.extend(pk[j:].astype(int).tolist())
    return dict(crossings=len(cr),output_events=len(pk),bijection=not uc and not up,
        matched_pairs=matched,unmatched_crossings=uc,unmatched_output_peaks=up,
        crossing_definition='-30mV upward with -40mV reset; peak within1ms; diagnostic only')
