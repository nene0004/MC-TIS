"""Unfiltered local event evidence and one-to-one propagation, version 2."""
import numpy as np
from scipy.signal import find_peaks, peak_widths

VERSION='response_evidence_v2.0'
# OUR_DIAGNOSTIC_RULE. Broad local morphology, not paper AP thresholds.
RULES={
 'inclusive':dict(amplitude_V=.020,prominence_V=.020,up_Vps=50,down_Vps=20),
 'balanced':dict(amplitude_V=.035,prominence_V=.035,up_Vps=80,down_Vps=30),
 'conservative':dict(amplitude_V=.050,prominence_V=.050,up_Vps=100,down_Vps=40)}
HALF_CONTEXT_S=.0006
def detect_candidates(v,dt,offset=0):
    v=np.asarray(v); n=len(v); w=max(3,int(round(2*HALF_CONTEXT_S/dt))|1)
    ix,p=find_peaks(v,prominence=.005,wlen=w)
    widths=peak_widths(v,ix,.5,prominence_data=(p['prominences'],p['left_bases'],p['right_bases']))[0]*dt if len(ix) else []
    out=[]
    for k,i in enumerate(ix):
        # Local minima stop at neighboring candidate peaks, never an arbitrarily distant AP.
        lo=max(0,i-w//2,int(ix[k-1]) if k else 0);hi=min(n-1,i+w//2,int(ix[k+1]) if k+1<len(ix) else n-1)
        l=lo+int(np.argmin(v[lo:i+1]));r=i+int(np.argmin(v[i:hi+1]))
        up=float(np.max(np.diff(v[l:i+1]))/dt) if l<i else 0.;down=float(-np.min(np.diff(v[i:r+1]))/dt) if r>i else 0.
        crosses=np.flatnonzero((v[l:i]<-.03)&(v[l+1:i+1]>=-.03))+l
        cross=None
        if len(crosses):
            j=int(crosses[-1]);cross=(offset+j+(-.03-v[j])/(v[j+1]-v[j]))*dt
        out.append(dict(index=int(offset+i),peak_time_s=(offset+int(i))*dt,peak_V=float(v[i]),left_index=int(offset+l),right_index=int(offset+r),pre_valley_V=float(v[l]),post_valley_V=float(v[r]),local_baseline_V=float(v[l]),amplitude_V=float(min(v[i]-v[l],v[i]-v[r])),prominence_V=float(p['prominences'][k]),up_Vps=up,down_Vps=down,width_s=float(widths[k]),previous_peak_interval_s=float((i-ix[k-1])*dt) if k else None,crossing_minus30_s=cross,crossing_count_local=int(len(crosses)),truncated=bool(i-w//2<0 or i+w//2>=n),candidate_source='unfiltered local peak prominence>=5mV; wlen1.2ms; no height/refractory'))
    return out

def rule_rejections(e,name):
    r=RULES[name];bad=[]
    for field,limit in r.items():
        if e[field]<limit:bad.append(field+'_below_min')
    if not .000020<=e['width_s']<=.001:bad.append('width_outside20us_1ms')
    if e['truncated']:bad.append('record_edge_context_missing')
    return bad

def assess_propagation(events,positions,order,*,vmin=20,vmax=120,tolerance=15e-6):
    """Unique admissible candidate only; source/target peak times, no crossing mixing."""
    used={i:set() for i in order};tracks=[];rejected=[]
    ts={i:np.array([e['peak_time_s'] for e in events[i]]) for i in order}
    for n,e in enumerate(events[order[0]]):
        t=e['peak_time_s'];idx=[n];arr=[t];reason=None
        for k,i in enumerate(order[1:],1):
            d=abs(positions[i]-positions[order[0]]);step=abs(positions[i]-positions[order[k-1]])
            lo=np.searchsorted(ts[i],t+d/vmax-tolerance);hi=np.searchsorted(ts[i],t+d/vmin+tolerance,side='right')
            candidates=[j for j in range(lo,hi) if j not in used[i] and ts[i][j]>arr[-1] and step/vmax-tolerance<=ts[i][j]-arr[-1]<=step/vmin+tolerance]
            if len(candidates)!=1:
                reason='AMBIGUOUS' if len(candidates)>1 else 'NO_ADMISSIBLE_SPEED_OR_UNMATCHED';break
            idx.append(candidates[0]);arr.append(float(ts[i][candidates[0]]))
        if reason:rejected.append(dict(source_index=n,time_s=t,reason=reason));continue
        for i,j in zip(order,idx):used[i].add(j)
        tracks.append(dict(track_id=len(tracks),source_time_s=t,arrival_time_s=arr[-1],arrival_times_s=arr,indices=idx,peak_indices=[events[i][j]['index'] for i,j in zip(order,idx)],local_velocities_mps=[abs(positions[b]-positions[a])/(tb-ta) for a,b,ta,tb in zip(order[:-1],order[1:],arr[:-1],arr[1:])],velocity_mps=abs(positions[order[-1]]-positions[order[0]])/(arr[-1]-t),time_semantics='all peak times; quantization <=dt per site'))
    return dict(order=list(map(int,order)),positions_m=[float(positions[i]) for i in order],vmin=vmin,vmax=vmax,tolerance_s=tolerance,tracks=tracks,rejected=rejected,station_counts={str(i):len(events[i]) for i in order},unmatched={str(i):[j for j in range(len(events[i])) if j not in used[i]] for i in order},ambiguous=sum(r['reason']=='AMBIGUOUS' for r in rejected))
