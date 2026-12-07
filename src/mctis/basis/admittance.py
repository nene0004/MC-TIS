import re
import numpy as np

PORTS=[f'{r}-{j}' for r in (1,2) for j in range(1,9)][1:]

def matrix(path, kind):
    from openpyxl import load_workbook
    w=load_workbook(path,read_only=True,data_only=False)
    try:
        rows=list(w.active.values)
        if len(w.sheetnames)!=1 or len(rows)!=2 or len(rows[0])!=451 or rows[0][0]!='Frequency [Hz]' or rows[1][0]!=2000:
            raise ValueError(f'Malformed 2 kHz matrix: {path}')
        pairs={}
        for h,v in zip(rows[0][1:],rows[1][1:]):
            a,b,u,part=re.fullmatch(r'(.*?) - (.*?) \[(.*?)\] \[(real|imag)\]',h).groups()
            def name(x):
                m=re.fullmatch(r'(?:Electrode )?([12])-([1-8])\s+\((?:lin|lf)\s*([12])\)',x)
                if not m or m[1]!=m[3]:raise ValueError(x)
                return m[1]+'-'+m[2]
            k=(name(a),name(b),part)
            if u not in ({'S','Siemens'} if kind=='Y' else {'Ohm'}) or k in pairs or not np.isfinite(v):raise ValueError(h)
            pairs[k]=v
        return np.array([[complex(pairs[a,b,'real'],pairs[a,b,'imag']) for b in PORTS] for a in PORTS])
    finally:w.close()
