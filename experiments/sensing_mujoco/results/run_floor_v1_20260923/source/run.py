"""Frozen paired linear/MuJoCo study, with sentinel-first failure retention."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np

from model import CartpolePlant
from vector_cyclic import build_maps, CyclicController, all_policy_lower_bound

ERRORS=("zero","constant_0","constant_1","alternating_0","alternating_1","witness")
MODES=("active","passive")
PLANTS=("linear","mujoco")


def write_json(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def write_csv(path,rows):
    if not rows:
        return
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def error_at(kind,step,maps,epsilon,witness):
    if kind=="witness":
        phase=step%maps.N
        return epsilon*witness[(step//maps.N)%2,phase] if phase<maps.n else np.zeros(maps.d)
    error=np.zeros(maps.d)
    if kind!="zero":
        error[int(kind[-1])]=epsilon*((-1.0)**step if kind.startswith("alternating") else 1.0)
    return error


def one_case(maps,scale,plant,kind,initial,epsilon,delta,alpha,noise_id,witness,blocks):
    """Truth is confined to this plant driver; controller sees command/observe."""
    controller=CyclicController(maps,alpha,delta)
    steps=blocks*maps.N
    states=np.full((steps+1,4),np.nan)
    commands=np.full(steps,np.nan)
    observations=np.full((steps,2),np.nan)
    errors=np.full((steps,2),np.nan)
    residuals=np.full(steps,np.nan)
    native_max_position=np.full(steps,np.nan)
    native_max_angle=np.full(steps,np.nan)
    native_limit_events=np.zeros(steps,dtype=int)
    z=initial.copy()
    states[0]=z
    if kind=="mujoco":
        plant.reset(scale*z)
    status,reason,finished="PASS","",0
    partial_native_steps=0
    for step in range(steps):
        try:
            u=controller.command()
            if not np.isfinite(u) or abs(u)>1:
                status,reason="FAIL_INPUT",f"command {u:.17g} outside source bounds"
                break
            e=error_at(noise_id,step,maps,epsilon,witness)
            if np.linalg.norm(e)>epsilon*(1+1e-12):
                raise ValueError("error generator violated its ball")
            y=(delta+u)*(maps.C@z)+e
            controller.observe(y)
            predicted=maps.A@z+maps.b*u
            native_failure=None
            if kind=="linear":
                next_z=predicted
            else:
                # Exactly the same held command and unchanged native integrator.
                # Read native endpoints to detect intermediate limit activation.
                plant.physics.set_control(np.array([u]))
                positions,angles=[],[]
                for _ in range(plant.substeps):
                    plant.physics.step(nstep=1)
                    positions.append(abs(float(plant.physics.data.qpos[0])))
                    angles.append(abs(float(plant.physics.data.qpos[1])))
                    native_limit_events[step]+=int(plant.physics.data.nefc>0)
                    if positions[-1]>=1.8 or angles[-1]>=np.pi/2 or native_limit_events[step]:
                        native_failure=("FAIL_NATIVE_DOMAIN","rail constraint or upright chart left at native endpoint")
                        break
                    if np.any(plant.physics.data.warning.number):
                        native_failure=("FAIL_SIMULATOR_WARNING","MuJoCo warning counter incremented")
                        break
                next_z=plant.state()/scale
                native_max_position[step]=max(positions)
                native_max_angle[step]=max(angles)
                if native_failure and len(positions)<plant.substeps:
                    partial_native_steps=len(positions)
            commands[step],observations[step],errors[step]=u,y,e
            residuals[step]=np.linalg.norm(next_z-predicted)
            states[step+1]=next_z
            finished=step+1
            z=next_z
            if native_failure:
                status,reason=native_failure
                break
            if not np.all(np.isfinite(z)):
                status,reason="FAIL_NONFINITE","nonfinite state"
                break
            if abs(z[0]*scale[0])>=1.8 or abs(z[1])>=np.pi/2:
                status,reason="FAIL_DOMAIN","rail threshold or upright chart left"
                break
            if kind=="mujoco" and np.any(plant.physics.data.warning.number):
                status,reason="FAIL_SIMULATOR_WARNING","MuJoCo warning counter incremented"
                break
        except (ValueError,FloatingPointError,RuntimeError) as exc:
            status,reason="FAIL_EXCEPTION",str(exc)
            break
    tail_start=(blocks-2)*maps.N
    norms=np.linalg.norm(states[:finished+1],axis=1)
    finite_norms=norms[np.isfinite(norms)]
    finite_residuals=residuals[:finished][np.isfinite(residuals[:finished])]
    finite_native_positions=native_max_position[np.isfinite(native_max_position)]
    finite_native_angles=native_max_angle[np.isfinite(native_max_angle)]
    metrics={"status":status,"reason":reason,"completed_steps":finished,
             "tail_peak":float(norms[tail_start:].max()) if status=="PASS" else "",
             "max_state":float(finite_norms.max()) if finite_norms.size else "",
             "max_input":float(np.max(np.abs(commands[:finished]))) if finished else 0.0,
             "max_model_residual":float(finite_residuals.max()) if finite_residuals.size else 0.0,
             "tail_model_residual":float(np.max(residuals[tail_start:])) if status=="PASS" else "",
             "native_limit_events":int(native_limit_events.sum()),
             "native_max_position":float(finite_native_positions.max()) if finite_native_positions.size else "",
             "native_max_angle":float(finite_native_angles.max()) if finite_native_angles.size else "",
             "partial_native_steps":partial_native_steps}
    arrays={"states":states,"commands":commands,"observations":observations,
            "errors":errors,"model_residuals":residuals,
            "native_max_position":native_max_position,"native_max_angle":native_max_angle,
            "native_limit_events":native_limit_events}
    return metrics,arrays


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--admission",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--sentinel-only",action="store_true")
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    admission=json.loads(args.admission.read_text())
    choice=admission["selected"]
    if choice is None:
        raise ValueError("missing admitted design")
    model=admission["models"][str(choice["dt"]) ]
    A,b,C,scale=(np.asarray(model[key]) for key in ("A","b","C","scale"))
    maps=build_maps(A,b,C,choice["H"])
    eps_top=choice["epsilon_top"]
    epsilon_levels=eps_top*10.0**(-np.arange(9)/2)
    delta_passive=float(np.sqrt(maps.L*epsilon_levels[4]/maps.Q))
    X=float(admission["initial_radius"])
    blocks=12
    design={"dt":choice["dt"],"H":maps.H,"N":maps.N,"n":maps.n,"d":maps.d,
            "X":X,"U":1.0,"epsilon_top":eps_top,"delta_passive":delta_passive,
            "state_scale":scale.tolist(),"output":choice["output"],
            "noise_levels":epsilon_levels.tolist(),"blocks":blocks,"Q":maps.Q,"L":maps.L,
            "A":A.tolist(),"b":b.tolist(),"C":C.tolist()}
    bounds,witnesses,policies={},{},{}
    for k,eps in enumerate(epsilon_levels):
        for mode in MODES:
            delta=0.0 if mode=="active" else delta_passive
            alpha=maps.bound_optimal_alpha(eps,delta)
            ib=maps.input_bounds(X,alpha,eps,delta)
            if ib.I0>1 or ib.Ir>1:
                raise ValueError("frozen passive/active design did not meet input certificate")
            low=all_policy_lower_bound(A,b,C,eps,delta)
            witness=maps.feasible_witness(alpha,eps,delta)
            witnesses[k,mode]=witness.vector.reshape(2,maps.n,maps.d)
            policies[k,mode]=(delta,alpha)
            bounds[k,mode]={"epsilon":float(eps),"mode":mode,"alpha":alpha,"delta":delta,
                           "I0":ib.I0,"Ir":ib.Ir,"lower_bound":low.bound,
                           "upper_bound":maps.upper_bound(alpha,eps,delta),
                           "witness_radius":witness.radius_feasible,"witness_phase":int(witness.phase),
                           "witness_vector":witness.vector.tolist(),
                           "witness_converged":bool(witness.converged)}
    initials=[np.zeros(4)]
    initial_ids=["zero"]
    for axis in range(4):
        for sign in (1,-1):
            initials.append(sign*X*np.eye(4)[axis])
            initial_ids.append(f"axis{axis}_{'plus' if sign==1 else 'minus'}")
    cases=list(itertools.product(range(9),range(9),ERRORS,MODES,PLANTS))
    def sentinel(case):
        k,i,_,_,_=case
        return k in (0,8) and i in (3,4)
    cases.sort(key=lambda case:not sentinel(case))
    sentinel_count=sum(sentinel(c) for c in cases)
    if args.sentinel_only:
        cases=[c for c in cases if sentinel(c)]
    args.output.mkdir(parents=True)
    (args.output/"trajectories").mkdir()
    base=Path(__file__).parent
    source_names=("run.py","model.py","vector_cyclic.py","cyclic.py","admit_vector.py",
                  "protocol.md","amendment_vector_20260923.md")
    plant=CartpolePlant(choice["dt"])
    manifest={"status":"DESIGN_FROZEN_BEFORE_TRAJECTORIES","design":design,
              "source":plant.source_metadata(),"admission_path":str(args.admission),
              "source_sha256":{name:hashlib.sha256((base/name).read_bytes()).hexdigest() for name in source_names},
              "admission_sha256":hashlib.sha256(args.admission.read_bytes()).hexdigest(),
              "planned_cases":len(cases),"sentinel_cases":sentinel_count,"bounds":list(bounds.values()),
              "showcase":{"noise_index":4,"initial_id":"axis1_plus","noise_id":"alternating_0"},
              "tail_definition":"last two complete blocks, including the terminal state; not a limsup",
              "scope":"fixed-coefficient linear surrogate and nonlinear transfer, simulation only"}
    write_json(args.output/"manifest.json",manifest)
    rows,traces=[],[]
    started=time.monotonic()
    for index,(k,i,noise_id,mode,kind) in enumerate(cases):
        eps=float(epsilon_levels[k])
        delta,alpha=policies[k,mode]
        case_id=f"e{k}_{initial_ids[i]}_{noise_id}_{mode}_{kind}"
        metrics,arrays=one_case(maps,scale,plant,kind,initials[i],eps,delta,alpha,
                               noise_id,witnesses[k,mode],blocks)
        row={"case_id":case_id,"plant":kind,"mode":mode,"noise_index":k,"epsilon":eps,
             "initial_id":initial_ids[i],"noise_id":noise_id,"sentinel":sentinel(cases[index]),**metrics}
        rows.append(row)
        np.savez_compressed(args.output/"trajectories"/(case_id+".npz"),**arrays)
        if k==4 and i==3 and noise_id=="alternating_0":
            for step,u in enumerate(arrays["commands"]):
                if not np.isfinite(u):
                    break
                x=arrays["states"][step]*scale
                traces.append({"case_id":case_id,"plant":kind,"mode":mode,"epsilon":eps,
                               "noise_id":noise_id,"step":step,"time":step*choice["dt"],
                               **{f"x{j}":float(x[j]) for j in range(4)},
                               "state_norm":float(np.linalg.norm(arrays["states"][step])),
                               "u":float(u),"gain":float(delta+u),
                               "phase":"probe" if step%maps.N<maps.n else "steer"})
        if (index+1)%24==0:
            print(f"Completed {index+1}/{len(cases)}; failures={sum(r['status']!='PASS' for r in rows)}",flush=True)
            write_csv(args.output/"cases.csv",rows)
        if index+1==sentinel_count and any(r["status"]!="PASS" for r in rows):
            manifest["status"]="STOPPED_SENTINEL_FAILURE"
            break
        if time.monotonic()-started>600:
            manifest["status"]="STOPPED_BUDGET"
            break
    else:
        manifest["status"]="COMPLETED_SENTINELS" if args.sentinel_only else "COMPLETED"
    write_csv(args.output/"cases.csv",rows)
    write_csv(args.output/"traces.csv",traces)
    summary=[]
    for k,eps in enumerate(epsilon_levels):
        for mode,kind in itertools.product(MODES,PLANTS):
            group=[r for r in rows if r["noise_index"]==k and r["mode"]==mode and r["plant"]==kind]
            if not group:
                continue
            passed=[r for r in group if r["status"]=="PASS"]
            summary.append({"epsilon":float(eps),"mode":mode,"plant":kind,
                            "tail_peak":max((r["tail_peak"] for r in passed),default=""),
                            "max_input":max(r["max_input"] for r in group),
                            "failures":len(group)-len(passed),"case_count":len(group),
                            "lower_bound":bounds[k,mode]["lower_bound"] if kind=="linear" else "",
                            "cyclic_radius":"",
                            "upper_bound":bounds[k,mode]["upper_bound"] if kind=="linear" else "",
                            "witness_radius":bounds[k,mode]["witness_radius"] if kind=="linear" else "",
                            "max_model_residual":max(r["max_model_residual"] for r in group)})
    write_csv(args.output/"summary.csv",summary)
    manifest.update(completed_cases=len(rows),failures=sum(r["status"]!="PASS" for r in rows),
                    elapsed_seconds=time.monotonic()-started)
    write_json(args.output/"manifest.json",manifest)
    print(json.dumps({k:manifest[k] for k in ("status","completed_cases","failures","elapsed_seconds")},indent=2))


if __name__=="__main__":
    main()
