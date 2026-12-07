import numpy as np
from scipy.signal import savgol_filter

def finite(x, name):
    x=np.asarray(x)
    if not np.all(np.isfinite(x)): raise ValueError(name+": NaN/Inf")
    return x

def increasing(s):
    s=finite(np.asarray(s,dtype=float),"arc length")
    if s.ndim != 1 or len(s)<3 or np.any(np.diff(s)<=0): raise ValueError("Need >=3 strictly increasing arc coordinates")
    return s

def tangent(s, points):
    s=increasing(s); p=finite(points,"points")
    d=np.gradient(p,s,axis=0,edge_order=2)
    norm=np.linalg.norm(d,axis=1)
    if np.any(norm==0): raise ValueError("Undefined tangent")
    return d/norm[:,None]

def nearest_nodes(node_s_m, requested_s_m, max_error_m):
    nodes=increasing(node_s_m); request=finite(np.atleast_1d(requested_s_m).astype(float),"sites")
    if np.any(request<nodes[0]) or np.any(request>nodes[-1]): raise ValueError("Observation site outside actual fiber nodes")
    if max_error_m is None or max_error_m<0: raise ValueError("Mapping tolerance pending")
    idx=np.abs(nodes[:,None]-request[None,:]).argmin(axis=0)
    error=np.abs(nodes[idx]-request)
    if np.any(error>max_error_m): raise ValueError("Nearest node beyond mapping tolerance")
    return {"indices":idx,"requested_s_m":request,"actual_s_m":nodes[idx],"error_m":error}

def derivative(s, values):
    s=increasing(s); v=finite(values,"differentiate")
    if len(v)!=len(s): raise ValueError("Unaligned values")
    return np.gradient(v,s,axis=0,edge_order=2)

def smoothing_window(s, width_m, polyorder):
    """Choose the valid odd window whose physical span is closest to the request.

    Requested widths are physical spans, not sample counts.  The effective width of
    an odd window is (window_points-1)*ds, so ceil(width/ds)+1 can move by two
    points when ds carries a small remainder.  Exact ties are resolved to the
    larger window; no result-dependent adjustment is allowed.
    """
    s=increasing(s)
    spacing=np.diff(s)
    if not np.allclose(spacing,spacing[0],rtol=1e-8,atol=1e-14): raise ValueError("Resample uniformly before smoothing")
    if width_m is None or not np.isfinite(width_m) or width_m<0: raise ValueError("Smoothing scale pending/invalid")
    if not isinstance(polyorder,(int,np.integer)) or isinstance(polyorder,bool) or polyorder<0: raise ValueError("Smoothing polyorder must be a nonnegative integer")
    if width_m==0: return 1,0.0
    n=len(s); step=float(spacing[0]); max_width=float((n-1)*step)
    if width_m>max_width+step: raise ValueError("Smoothing width exceeds trajectory span")
    candidates=[w for w in range(3,n+1,2) if w>polyorder]
    if not candidates: raise ValueError("Smoothing window incompatible with trajectory/polyorder")
    window=min(candidates,key=lambda w:(round(abs((w-1)*step-width_m),12),-w))
    if window<=polyorder: raise ValueError("Smoothing window incompatible with polyorder")
    return window,float((window-1)*step)

def smooth(s, values, width_m, polyorder, *, window=None, effective_width_m=None):
    s=increasing(s); v=finite(values,"smooth")
    if window is None:
        window,effective=smoothing_window(s,width_m,polyorder)
    else:
        # Reuse a window chosen once at preparation time.  Validate it against
        # this path so a changed spacing cannot silently reuse a stale window.
        if not isinstance(window,(int,np.integer)) or isinstance(window,bool) or window<1 or window%2==0:
            raise ValueError("Prepared smoothing window must be a positive odd integer")
        if window>len(s): raise ValueError("Prepared smoothing window exceeds trajectory")
        if window>1 and window<=polyorder: raise ValueError("Prepared smoothing window incompatible with polyorder")
        step=float(np.diff(s)[0]) if len(s)>1 else 0.0
        effective=float((window-1)*step) if effective_width_m is None else float(effective_width_m)
    if window==1: return v.copy(),{"requested_width_m":float(width_m),"window_points":1,"effective_width_m":0.0,"polyorder":polyorder,"selection_rule":"width_zero_no_smoothing"}
    out=savgol_filter(v.real,window,polyorder,axis=0,mode="interp")
    if np.iscomplexobj(v): out=out+1j*savgol_filter(v.imag,window,polyorder,axis=0,mode="interp")
    return out,{"requested_width_m":float(width_m),"window_points":window,"effective_width_m":effective,"polyorder":polyorder,"selection_rule":"closest_effective_width_odd_window"}
