"""Write portable design decisions, model matrices and numerical-library information."""
import argparse
import csv
import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy


def write_csv(path, rows):
    with path.open('w',newline='') as stream:
        out=csv.DictWriter(stream,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)


def poles(a):
    return [[float(v.real),float(v.imag)] for v in np.linalg.eigvals(a)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True,help='directory containing the two admission folders')
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    v_path = args.base/'admission_vector_v1_20260923'/'admission.json'
    o_path = args.base/'admission_floor_v1_20260923'/'admission.json'
    if not v_path.exists():
        v_path,o_path = args.base/'cyclic_design'/'admission.json',args.base/'observer_design'/'admission.json'
    v=json.loads(v_path.read_text())
    o=json.loads(o_path.read_text())
    def selected(row,selection,keys):return all(row[k]==selection[k] for k in keys)
    rows=[]
    for r in v['rows']:
        b0,br=r.get('input_first_at_top'),r.get('input_recurrent_at_top')
        rows.append(dict(dt=r['dt'],H=r['H'],decision=r['status'],selected=selected(r,v['selected'],['dt','H']),
            eps_top=r.get('epsilon_top'),K_R=r.get('radius_coefficient'),initial_input_floor=r.get('initial_input_floor'),
            reserve_at_cap=None if b0 is None else 1-max(b0,br),left_inverse_residual=r.get('observability_inverse_residual'),right_inverse_residual=r.get('steering_inverse_residual')))
    args.output.mkdir(parents=True,exist_ok=True)
    write_csv(args.output/'cyclic_candidates.csv',rows)
    rows=[]
    for r in o['rows']:
        bounds=r.get('bounds_top',{})
        rows.append(dict(input_weight=r['input_weight'],observer_weight=r['observer_weight'],selected=selected(r,o['selected'],['input_weight','observer_weight']),
            status=r['status'],reason=r.get('reason'),eps_top=r.get('epsilon_top'),K_R=r.get('radius_coefficient'),initial_input_floor=r.get('initial_input_floor'),
            reserve_at_cap=1-bounds['all_input'] if bounds else None))
    write_csv(args.output/'observer_candidates.csv',rows)
    models=[]
    for dt,m in v['models'].items():
        d=m['physical']['diagnostics']
        for h,change in zip(d['fd_steps'],[None]+d['fd_relative_changes']):models.append({'dt':dt,'h':h,'successive_relative_inf':change,'gate_finest_pair':d['fd_convergence_tolerance']})
    write_csv(args.output/'finite_differences.csv',models)
    d=o['design'];A,b,C=np.array(d['A']),np.array(d['b']),np.array(d['C']);r=o['selected'];K,L=np.array(r['K']),np.array(r['L'])
    results=args.base if (args.base/'run_vector_v2_20260923').is_dir() else args.base/'results'
    actual=json.loads((results/'run_vector_v2_20260923'/'manifest.json').read_text())['source']
    if actual['control_interval']!=d['dt']:
        raise ValueError('source metadata does not identify the selected sampling interval')
    model={'normalized_coordinates':True,'order':['cart position','upright pole angle','cart velocity','pole angular velocity'],
        'A':A.tolist(),'b':b.tolist(),'Cbar':C.tolist(),'D':np.diag(d['state_scale']).tolist(),'K_f':K.tolist(),'L_f':L.tolist(),
        'poles_A':poles(A),'poles_A_plus_bK':poles(A+np.outer(b,K.ravel())),'poles_A_minus_LC':poles(A-L@C),'dt':d['dt'],'H':d['H'],
        'input_weight':r['input_weight'],'observer_weight':r['observer_weight'], 'observer_initial_state':'zero','source':actual}
    (args.output/'selected_model.json').write_text(json.dumps(model,indent=2,allow_nan=False)+'\n')
    versions={'python':sys.version.split()[0],'platform_machine':platform.machine(),'numpy':np.__version__,'scipy':scipy.__version__,
        'numpy_build':np.show_config(mode='dicts')['Build Dependencies']}
    try:
        versions['scipy_build']=scipy.show_config(mode='dicts')['Build Dependencies']
    except TypeError:
        versions['scipy_build']='See scipy.show_config() with the pinned SciPy wheel.'
    (args.output/'numerical_environment.json').write_text(json.dumps(versions,indent=2,default=str)+'\n')


if __name__=='__main__':main()
