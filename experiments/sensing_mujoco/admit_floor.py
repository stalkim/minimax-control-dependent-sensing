"""Nine predetermined gain candidates; no trajectory-based tuning."""
import argparse
import hashlib
import json
from pathlib import Path
from dataclasses import asdict
import numpy as np
from floor import gains,certificate


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    ref=json.loads(args.reference.read_text())
    des=ref["design"]
    A,b,C=[np.array(des[k]) for k in ("A","b","C")]
    X,U=des["X"],des["U"]
    rows=[]
    for r in (0.1,1.0,10.0):
        for o in (0.1,1.0,10.0):
            row={"input_weight":r,"observer_weight":o}
            try:
                K,L=gains(A,b,C,r,o)
                cert=certificate(A,b,C,K,L)
                ax,bx,cx=cert.gains_x
                av,bv,cv=cert.gains_v
                beta=np.sqrt(bx/ax)
                KR=ax*beta+bx/beta
                startup=cert.initial_v*X
                row.update(K=K.tolist(),L=L.tolist(),gains_x=cert.gains_x.tolist(),gains_v=cert.gains_v.tolist(),
                           initial_x=cert.initial_x,initial_v=cert.initial_v,block=cert.block,
                           theta=cert.theta,terms=cert.terms,tails_x=cert.tails_x.tolist(),tails_v=cert.tails_v.tolist(),
                           radius_coefficient=float(KR),beta=float(beta),initial_input_floor=startup,
                           model_error_threshold=1/cx)
                if startup>=U:
                    row.update(status="REJECTED_INITIAL_INPUT")
                else:
                    root=min(U/beta,(U-startup)/(av*beta+bv/beta),X/KR)
                    eps=(root/2)**2
                    row.update(status="ADMITTED",epsilon_top=float(eps),bounds_top=cert.bounds(X,beta*np.sqrt(eps),eps))
            except (ValueError,np.linalg.LinAlgError) as exc:
                row.update(status="REJECTED",reason=str(exc))
            rows.append(row)
    candidates=[r for r in rows if r["status"]=="ADMITTED"]
    selected=min(candidates,key=lambda r:(-r["epsilon_top"],r["radius_coefficient"])) if candidates else None
    args.output.mkdir(parents=True)
    report={"reference_manifest":str(args.reference),"reference_sha256":hashlib.sha256(args.reference.read_bytes()).hexdigest(),
            "design":des,"rows":rows,"selected":selected,
            "protocol_sha256":hashlib.sha256(Path(__file__).with_name("protocol_floor_20260923.md").read_bytes()).hexdigest()}
    (args.output/"admission.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"selected":selected,"admitted":len(candidates)},indent=2))


if __name__=="__main__":main()
