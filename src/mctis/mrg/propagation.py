from collections import Counter, defaultdict
from . import evidence_leaf as evlib

def orders(mapping):
    m=list(map(int,mapping));mid=len(m)//2
    return [('increasing_s',m),('decreasing_s',m[::-1]),('lower_from_middle',[m[mid]]+m[:mid][::-1]),('upper_from_middle',m[mid:])]

def dedupe(tracks,fixed,on,off):
    """Connected components sharing an identical native node/sample event."""
    parent=list(range(len(tracks)))
    def root(i):
        while parent[i]!=i: parent[i]=parent[parent[i]];i=parent[i]
        return i
    seen={}
    for i,t in enumerate(tracks):
        for key in zip(t['nodes'],t['peak_indices']):
            if key in seen: parent[root(i)]=root(seen[key])
            else: seen[key]=i
    groups=defaultdict(list)
    for i,t in enumerate(tracks):groups[root(i)].append(t)
    out=[]
    for ts in groups.values():
        events={(int(n),int(ix)):float(tm) for t in ts for n,ix,tm in zip(t['nodes'],t['peak_indices'],t['arrival_times_s'])}
        nodes=Counter(n for n,ix in events);conflict=any(v>1 for v in nodes.values())
        fixed_times=[tm for (n,ix),tm in events.items() if n==fixed]
        out.append(dict(wavefront_id=len(out),branch_track_ids=[t['branch_track_id'] for t in ts],support_nodes=sorted(nodes),events=[dict(node=n,index=ix,time_s=tm,in_stim=on<=tm<off) for (n,ix),tm in sorted(events.items())],fixed_time_s=fixed_times[0] if len(fixed_times)==1 else None,time_source='fixed_node_arrival' if len(fixed_times)==1 else 'UNPROJECTED',conflicting_shared_event=conflict,accepted_independent=not conflict,branch_count=len(ts)))
    return sorted(out,key=lambda x:min(e['time_s'] for e in x['events']))

def propagate(events,positions,mapping,fixed,floor,on,off,rule='balanced'):
    es={n:[e for e in xs if not evlib.rule_rejections(e,rule) and e['peak_V']>=floor/1000] for n,xs in events.items()}
    tracks=[];rejected=[]
    for name,order in orders(mapping):
        r=evlib.assess_propagation(es,positions,order)
        for t in r['tracks']:
            tracks.append(dict(t,branch=name,nodes=order,branch_track_id=len(tracks)))
        rejected.extend(dict(x,branch=name,source_node=order[0]) for x in r['rejected'])
    waves=dedupe(tracks,fixed,on,off)
    return waves
