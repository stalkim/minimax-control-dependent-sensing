"""Finite-difference and switching sensitivity on the smallest matched noise grid point."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

BASE = Path(__file__).resolve().parent / 'experiments' / 'sensing_mujoco'
sys.path.insert(0,str(BASE))
from floor import FloorController, certificate, gains
from model import CartpolePlant, FD_STEPS, _jacobian
from vector_cyclic import build_maps


def as_design(jac, scale, c, horizon, weights):
    a = jac[:, :4] * scale[None,:] / scale[:,None]
    b = jac[:,4] / scale
    k,l = gains(a,b,c,*weights)
    cert = certificate(a,b,c,k,l)
    maps = build_maps(a,b,c,horizon)
    ax,bx,_=cert.gains_x
    return a,b,k,l,float(np.sqrt(bx/ax)),{'cyclic_upper': float(2*np.sqrt(maps.Q*maps.L)),
        'observer_upper': float(2*np.sqrt(ax*bx)), 'spectral_radius': float(max(abs(np.linalg.eigvals(a)))),
        'observation_condition': float(np.linalg.cond(maps.O)), 'contraction':cert.theta,
        'feedback_poles':np.linalg.eigvals(a+np.outer(b,k)).tolist(),
        'observer_poles':np.linalg.eigvals(a-l@c).tolist()}


def simulate(design,c,e,x0):
    a,b,k,l,alpha,_=design
    ctrl=FloorController(a,b,c,k,l,alpha)
    x=np.array(x0)
    states=[x.copy()]
    v,u=[],[]
    for err in e:
        v.append((k@ctrl.xhat).item())
        cmd=ctrl.command()
        u.append(cmd)
        ctrl.observe(cmd*(c@x)+err)
        x=a@x+b*cmd
        states.append(x.copy())
    return np.array(u),np.array(v),np.linalg.norm(states[-73:],axis=1).max()


def switches(design,c):
    a,b,k,l,alpha,_=design
    ctrl=FloorController(a,b,c,k,l,alpha)
    unit=k.ravel()/np.inner(k.ravel(),k.ravel())
    values=[]
    for target in (-np.finfo(float).eps*alpha,0,np.finfo(float).eps*alpha):
        ctrl.xhat=unit*target
        ctrl.pending=None
        values.append({'v':float((k@ctrl.xhat).item()),'u':ctrl.command()})
    return values


def encode(z):
    if isinstance(z,complex):return [z.real,z.imag]
    raise TypeError(type(z).__name__)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=BASE/'results')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    run=args.results/'run_floor_v1_20260923'
    manifest=json.loads((run/'manifest.json').read_text()); d=manifest['design']
    selected=json.loads((run/'admission.json').read_text())['selected']
    weights=[selected['input_weight'],selected['observer_weight']]
    c,scale=np.array(d['C']),np.array(d['state_scale'])
    eps=d['levels']['matched'][-1]
    plant=CartpolePlant(d['dt']); jac=[_jacobian(plant,h) for h in FD_STEPS]
    designs=[]; columns=[]
    for idx in [-1,-2]:
        des=list(as_design(jac[idx],scale,c,d['H'],weights)); des[4]*=np.sqrt(eps)
        designs.append(des); columns.append(des[-1])
    run_ids=[v['case_id'] for v in manifest['case_plan'] if v['family']=='matched' and v['noise_index']==8 and v['controller']=='floor' and v['plant']=='linear']
    assert len(run_ids)==18
    rows=[]
    for case in run_ids:
        with np.load(run/'trajectories'/(case+'.npz')) as file:
            pairs=[simulate(des,c,file['errors'],file['states'][0]) for des in designs]
            original_peak=float(np.linalg.norm(file['states'][-73:],axis=1).max())
            original_sign_diff=int(np.count_nonzero(np.signbit(file['commands'])!=np.signbit(pairs[0][0])))
        cmd0,v0,peak0=pairs[0]; cmd1,v1,peak1=pairs[1]
        flips=np.abs(np.signbit(cmd0).astype(int)-np.signbit(cmd1).astype(int))
        rows.append({'id':case,'peak_h_fine':float(peak0),'peak_h_coarse':float(peak1),
            'saved_peak':original_peak,'fine_saved_sign_differences':original_sign_diff,
            'sign_differences':int(flips.sum()),'first_difference':int(np.argmax(flips)) if flips.any() else None,
            'smallest_nonzero_abs_v':float(np.abs(v0[v0!=0]).min()),
            'exact_zeros':int((v0==0).sum()),'max_abs_u_fine':float(abs(cmd0).max()),'max_abs_u_coarse':float(abs(cmd1).max())})
    maxima=[max(r[key] for r in rows) for key in ['peak_h_fine','peak_h_coarse','saved_peak']]
    relative={k:abs(columns[1][k]/columns[0][k]-1) for k in ['cyclic_upper','observer_upper','spectral_radius','observation_condition','contraction']}
    report={'scope':'Review sensitivity extension, nominal linear observer, fixed level/initial states/error samples for both designs. Each surrogate and its controller are built from the same step. No additional member of the archived grids.',
        'epsilon':eps,'step_fine':FD_STEPS[-1],'step_alternate':FD_STEPS[-2], 'X':d['X'],'alpha_fine':designs[0][4],
        'cases':len(rows),'commands_per_case':720,'peak_window_states':[648,720],
        'per_step_input_test':switches(designs[0],c),'fine_coefficients':columns[0],'alternate_coefficients':columns[1],
        'absolute_relative_changes':relative,'fine_tail_group_max':maxima[0],'alternate_tail_group_max':maxima[1],
        'saved_tail_group_max':maxima[2],'tail_max_rel_difference':float(abs(maxima[1]/maxima[0]-1)),
        'sign_differences':sum(r['sign_differences'] for r in rows),'cases_with_differences':sum(r['sign_differences']>0 for r in rows),
        'fine_vs_archived_sign_differences':sum(r['fine_saved_sign_differences'] for r in rows),'per_case':rows,
        'fd_all_steps':list(FD_STEPS),'fd_successive_relative_inf':[float(np.linalg.norm(y-x,np.inf)/max(1,np.linalg.norm(y,np.inf))) for x,y in zip(jac,jac[1:])]}
    args.output.write_text(json.dumps(report,indent=2,default=encode,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['per_case','fine_coefficients','alternate_coefficients','scope']},indent=2))


if __name__=='__main__':main()
