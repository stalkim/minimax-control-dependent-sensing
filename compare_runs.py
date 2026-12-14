"""Compare a full rerun with the original archives, retaining divergence by policy and plant."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def cases(path):
    with (path/'cases.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    by_id={r['case_id']:r for r in rows}
    if len(by_id)!=len(rows): raise ValueError(f'duplicate scenario ID in {path}')
    return by_id


def group_table(path, by):
    with (path/'summary.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    keyed={tuple(r[b] for b in by):float(r['tail_peak']) for r in rows}
    if len(keyed)!=len(rows):raise ValueError('duplicate group key')
    return keyed


def compare(old,new):
    original, regenerated = cases(old),cases(new)
    if original.keys()!=regenerated.keys():raise ValueError('case ID mismatch')
    metrics={}
    for key in original:
        row=original[key]; other=regenerated[key]
        if (row['status'],other['status'])!=('PASS','PASS'):raise ValueError('incomplete run')
        if row['completed_steps']!=other['completed_steps']:raise ValueError('horizon mismatch')
        condition='/'.join([row.get('controller',row.get('mode')),row['plant'],row.get('regime','nominal')])
        group=metrics.setdefault(condition,{'cases':0,'array_count':0,'equal_array_count':0,'sign_changes':0,
            'commands':0,'max_abs_command_difference':0.,'max_abs_state_difference':0.})
        group['cases']+=1
        with np.load(old/'trajectories'/(key+'.npz')) as a, np.load(new/'trajectories'/(key+'.npz')) as b:
            if set(a.files)!=set(b.files):raise ValueError('stored quantities differ')
            for field in a.files:
                x,y=a[field],b[field]
                if x.shape!=y.shape or x.dtype!=y.dtype:raise ValueError('stored array layout differs')
                group['array_count']+=1
                group['equal_array_count']+=int(x.tobytes()==y.tobytes())
                if field in ('commands','states'):
                    metric='max_abs_command_difference' if field=='commands' else 'max_abs_state_difference'
                    group[metric]=max(group[metric],float(np.max(np.abs(x-y))))
                if field=='commands':
                    group['commands']+=x.size
                    group['sign_changes']+=int(np.count_nonzero(np.signbit(x)!=np.signbit(y)))
                if field in ['native_warning_count','native_limit_events','native_steps_completed','command_applied'] and not np.array_equal(x,y):
                    raise ValueError(f'different execution/diagnostics in {key}, {field}')
    with (old/'summary.csv').open() as header_stream:
        cols=csv.DictReader(header_stream).fieldnames
    by=(["family","noise_index","controller","plant","regime"] if 'family' in cols else ["epsilon","mode","plant"])
    p,q=group_table(old,by),group_table(new,by)
    if p.keys()!=q.keys():raise ValueError('group keys differ')
    return {'case_count':len(original),'groups':len(p),'record_comparison':metrics,
            'max_absolute_group_tail_peak_change':max(abs(q[k]-v) for k,v in p.items()),
            'max_relative_group_tail_peak_change':max(abs(q[k]/v-1) for k,v in p.items() if v>0)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archived',type=Path,required=True);p.add_argument('--rerun',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    result={name:compare(args.archived/name,args.rerun/name) for name in ('run_vector_v2_20260923','run_floor_v1_20260923')}
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
