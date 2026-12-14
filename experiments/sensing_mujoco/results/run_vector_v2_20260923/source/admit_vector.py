"""Pre-trajectory design admission for the declared two-channel sensor."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from admit import INTERVALS, HORIZONS, INITIAL_RADIUS, normalized_model
from model import CartpolePlant
from vector_cyclic import build_maps


def design_cap(maps, X=INITIAL_RADIUS, U=1.0):
    beta = float(np.sqrt(maps.L / maps.Q))
    startup = U-X*maps.kx
    residuals = {
        "observability_inverse_residual": float(np.linalg.norm(maps.O_dagger @ maps.O-np.eye(maps.n),2)),
        "steering_inverse_residual": float(np.linalg.norm(maps.Gamma @ maps.Gamma_right-np.eye(maps.n),2)),
    }
    if max(residuals.values()) > 1e-7:
        return {"status": "REJECTED_INVERSE_RESIDUAL", **residuals}
    if np.any(startup <= 0):
        return {"status": "REJECTED_INITIAL_INPUT", "initial_input_floor": float(X*maps.kx.max()), **residuals}
    d0 = beta*maps.ka+maps.k0/beta
    dr = beta*maps.ka+maps.kr/beta
    KR = maps.Q*beta+maps.L/beta
    root_cap = float(np.min(np.r_[U/beta,startup/d0,U/dr,X/KR]))
    if not np.isfinite(root_cap) or root_cap<=0:
        return {"status": "REJECTED_NUMERICAL", **residuals}
    eps = (root_cap/2)**2
    bounds = maps.input_bounds(X,beta*np.sqrt(eps),eps,0)
    return {"status":"ADMITTED", "epsilon_top":eps,"beta":beta,
            "radius_coefficient":float(KR),"radius_upper_at_top":float(KR*np.sqrt(eps)),
            "initial_input_floor":float(X*maps.kx.max()),
            "input_first_at_top":bounds.I0,"input_recurrent_at_top":bounds.Ir,
            "observability_condition":float(np.linalg.cond(maps.O)),
            "Q":maps.Q,"L":maps.L,**residuals}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    start=time.monotonic()
    rows,models=[],{}
    for dt in INTERVALS:
        plant=CartpolePlant(dt)
        linear,scale,A,b,_=normalized_model(plant,"cart")
        C=np.eye(4)[:2]
        models[str(dt)]={"A":A.tolist(),"b":b.tolist(),"C":C.tolist(),
                        "scale":scale.tolist(),"physical":linear.as_dict()}
        for H in HORIZONS:
            row={"dt":dt,"H":H,"output":"cart_and_angle","block_seconds":dt*(4+H)}
            try:
                maps=build_maps(A,b,C,H)
                row.update(design_cap(maps))
            except (ValueError,np.linalg.LinAlgError,FloatingPointError) as exc:
                row.update(status="REJECTED_MAP",reason=str(exc))
            rows.append(row)
    admitted=[r for r in rows if r["status"]=="ADMITTED"]
    selected=sorted(admitted,key=lambda r:(-r["epsilon_top"],r["block_seconds"]))[0] if admitted else None
    base=Path(__file__).parent
    selected_source=CartpolePlant(selected["dt"]).source_metadata() if selected else None
    report={"source":selected_source,"initial_radius":INITIAL_RADIUS,
            "rows":rows,"models":models,"selected":selected,"elapsed_seconds":time.monotonic()-start,
            "protocol_sha256":hashlib.sha256((base/"protocol.md").read_bytes()).hexdigest(),
            "amendment_sha256":hashlib.sha256((base/"amendment_vector_20260923.md").read_bytes()).hexdigest()}
    (args.output/"admission.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"selected":selected,"statuses":{s:sum(r["status"]==s for r in rows)
                        for s in sorted({r["status"] for r in rows})}},indent=2))
    if selected is None:
        raise RuntimeError("no admitted vector design")


if __name__=="__main__":
    main()
