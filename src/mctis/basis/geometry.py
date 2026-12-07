import numpy as np


ROI_EXTENSION_M = 0.030

def arc(p):return np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]

def interp(s,p,t):return np.column_stack([np.interp(t,s,col) for col in p.T])

def closest(q,curve):
    start=curve[:-1];delta=np.diff(curve,axis=0);sq=np.einsum('ij,ij->i',delta,delta);s=arc(curve)
    par=[];err=[]
    for p in q:
        t=np.clip(np.einsum('ij,ij->i',p-start,delta)/sq,0,1)
        dist=np.linalg.norm(start+t[:,None]*delta-p,axis=1);j=np.argmin(dist)
        par.append(s[j]+t[j]*np.sqrt(sq[j]));err.append(dist[j])
    return np.array(err),np.array(par)

def match(old,raw):
    if raw.ndim!=2 or raw.shape[1]!=3 or len(raw)<2 or not np.isfinite(raw).all():return None
    raw=raw[np.r_[True,np.linalg.norm(np.diff(raw,axis=0),axis=1)>0]]
    for p in [raw,raw[::-1]]:
        if np.linalg.norm(old[[0,-1]]-p[[0,-1]],axis=1).max()>1e-6:continue
        err,s=closest(old,p)
        if err.max()<=1e-6 and np.all(np.diff(s)>0):return p.copy(),float(err.max())
    return None

def pad_geometry(mesh,axes):
    names={int(k[1:]):v.decode() for k,v in mesh['name_map'].attrs.items() if k[1:].isdigit()}
    if not np.array_equal(mesh['index_map'][()], np.arange(len(mesh['index_map']))):
        raise ValueError('Unsupported mesh material index mapping')
    tags=[f'{r}-{i}' for r in (1,2) for i in range(1,9)]
    counts={t:0 for t in tags};low={t:np.full(3,np.inf) for t in tags};high={t:np.full(3,-np.inf) for t in tags}
    pads={i:name.removeprefix("Sponge ") for i,name in names.items()
          if name.removeprefix("Sponge ") in tags}
    electrodes={i:name.removeprefix("Electrode ") for i,name in names.items()
                if name.removeprefix("Electrode ") in tags}
    for k in range(0,len(axes[0])-1,24):
        v=mesh['voxels'][k:k+24]
        for i in set(np.unique(v))&set(pads):
            row=np.array(np.where(v==i));row[0]+=k;t=pads[i];counts[t]+=row.shape[1]
            low[t]=np.minimum(low[t],[a[r.min()] for a,r in zip(axes,row)]);high[t]=np.maximum(high[t],[a[r.max()+1] for a,r in zip(axes,row)])
    centers={};edge_count={}
    for t in tags:
        if not counts[t]:raise ValueError('Missing occupied contact '+t)
        lo=np.array([max(0,np.searchsorted(ax,q-.012)-1) for ax,q in zip(axes,low[t])]);hi=np.array([min(len(ax),np.searchsorted(ax,q+.012)+1) for ax,q in zip(axes,high[t])])
        pts=[];weights=[]
        for j in range(3):
            ds=mesh['edges'+str(j)];stop=np.minimum(hi,ds.shape)
            v=ds[tuple(slice(a,b) for a,b in zip(lo,stop))]
            pick=np.argwhere(np.isin(v,[i for i,tag in electrodes.items() if tag==t]))
            if not len(pick):continue
            if np.any(pick==0) or np.any(pick==np.array(v.shape)-1):raise ValueError('PEC crop clipped')
            pick+=lo;q=np.column_stack([a[r] for a,r in zip(axes,pick.T)])
            length=axes[j][pick[:,j]+1]-q[:,j];q[:,j]+=length/2
            pts.append(q);weights.append(length)
        if not pts:raise ValueError('Missing PEC edges '+t)
        a=np.concatenate(pts);w=np.concatenate(weights);centers[t]=np.sum(w[:,None]*a,axis=0)/w.sum();edge_count[t]=len(a)
    first,second=[np.mean([centers[f'{r}-{j}'] for j in range(1,9)],axis=0) for r in (1,2)]
    pitch = np.linalg.norm(second-first)
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("Distinct ring centers are required to define the array axis")
    direction = (second-first)/pitch
    pad_min, pad_max = np.inf, -np.inf
    for tag in tags:
        start = [np.searchsorted(axis, value) for axis, value in zip(axes, low[tag])]
        stop = [np.searchsorted(axis, value) for axis, value in zip(axes, high[tag])]
        crop = mesh["voxels"][tuple(slice(i, j) for i, j in zip(start, stop))]
        materials = [key for key, label in pads.items() if label == tag]
        indices = np.argwhere(np.isin(crop, materials)) + start
        # For an oblique axis each occupied cell has its own extreme corners.
        # Projecting the bounding box of the entire pad can include empty space.
        lower = np.column_stack([axis[row] for axis, row in zip(axes, indices.T)])
        upper = np.column_stack([axis[row+1] for axis, row in zip(axes, indices.T)])
        least = np.where(direction >= 0, lower, upper)
        greatest = np.where(direction >= 0, upper, lower)
        pad_min = min(pad_min, float(((least-first) @ direction).min()))
        pad_max = max(pad_max, float(((greatest-first) @ direction).max()))
    return dict(center1_m=first.tolist(), center2_m=second.tolist(), axis=direction.tolist(),
                pitch_m=float(pitch), pad_axial_bounds_m=[pad_min, pad_max],
                roi_extension_m=ROI_EXTENSION_M,
                axial_bounds_m=[pad_min-ROI_EXTENSION_M, pad_max+ROI_EXTENSION_M],
                contacts={t:dict(n_voxels=counts[t],n_pec_edges=edge_count[t],PEC_center_m=centers[t].tolist(),pad_bbox_m=[low[t].tolist(),high[t].tolist()]) for t in tags})

def path_geometry(old, facet, ring):
    matched = match(old, facet)
    if matched is None:
        raise ValueError("Native curve no longer matches its original MAT")
    points, registration_error = matched
    native_arc = arc(points)
    dense_arc = np.linspace(0, native_arc[-1], 4*int(np.ceil(native_arc[-1]/0.001))+1)
    dense_points = interp(native_arc, points, dense_arc)

    # Locate the two slab planes on the native polyline, in either path direction.
    axial = (points - ring["center1_m"]) @ ring["axis"]
    ends = []
    for bound in ring["axial_bounds_m"]:
        offsets = axial - bound
        offsets[np.isclose(offsets, 0, rtol=0, atol=1e-12)] = 0
        vertices = np.flatnonzero(offsets == 0)
        crossings = np.flatnonzero(offsets[:-1]*offsets[1:] < 0)
        if len(vertices) + len(crossings) != 1:
            raise ValueError("Each evaluation plane must intersect the native nerve path once")
        if len(vertices):
            ends.append(native_arc[vertices[0]])
        else:
            i = crossings[0]
            fraction = -offsets[i] / (offsets[i+1]-offsets[i])
            ends.append(native_arc[i] + fraction*(native_arc[i+1]-native_arc[i]))
    roi = np.sort(ends)
    if not 0 < roi[0] < roi[1] < dense_arc[-1]:
        raise ValueError("The evaluation interval must lie inside the native nerve path")
    return dense_points, dense_arc, dict(
        native_length_m=float(dense_arc[-1]), native_facet_points=len(points),
        mat_to_native_max_m=registration_error, actual_step_m=float(dense_arc[1]),
        dense_points=len(dense_arc), roi_m=roi.tolist())
