"""Causal floored-input observer feedback and sufficient convolution bounds."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_discrete_are


def gains(A,b,C,input_weight=1.0,observer_weight=1.0):
    n=A.shape[0]
    b=b.reshape(n,1)
    P=solve_discrete_are(A,b,np.eye(n),np.array([[input_weight]]))
    K=-np.linalg.solve(np.array([[input_weight]])+b.T@P@b,b.T@P@A)
    S=solve_discrete_are(A.T,C.T,np.eye(n),observer_weight*np.eye(C.shape[0]))
    L=np.linalg.solve(observer_weight*np.eye(C.shape[0])+C@S@C.T,C@S@A.T).T
    return K,L


@dataclass
class Certificate:
    A: np.ndarray
    b: np.ndarray
    C: np.ndarray
    K: np.ndarray
    L: np.ndarray
    F: np.ndarray
    gains_x: np.ndarray
    gains_v: np.ndarray
    initial_x: float
    initial_v: float
    block: int
    theta: float
    terms: int
    tails_x: np.ndarray
    tails_v: np.ndarray

    def robust(self,a=0.0,beta=0.0):
        ax,bx,cx=self.gains_x
        av,bv,cv=self.gains_v
        rho=a*cx+beta*cv
        if min(a,beta)<0 or rho>=1:
            raise ValueError("relative residual small-gain condition failed")
        ha=a*ax+beta*(av+1)
        hb=a*bx+beta*bv
        init=a*self.initial_x+beta*self.initial_v
        return {"rho":float(rho),
                "x_alpha":float(ax+cx*ha/(1-rho)),
                "x_noise":float(bx+cx*hb/(1-rho)),"x_w":float(cx/(1-rho)),
                "v_alpha":float(av+cv*ha/(1-rho)),
                "v_noise":float(bv+cv*hb/(1-rho)),"v_w":float(cv/(1-rho)),
                "initial_x":float(self.initial_x+cx*init/(1-rho)),
                "initial_v":float(self.initial_v+cv*init/(1-rho))}

    def bounds(self,X,alpha,epsilon,w=0.0,a=0.0,beta=0.0):
        if alpha<=0 or min(X,epsilon,w)<0:
            raise ValueError("invalid error/prior/probe")
        r=self.robust(a,beta)
        radius=r["x_alpha"]*alpha+r["x_noise"]*epsilon/alpha+r["x_w"]*w
        v=r["v_alpha"]*alpha+r["v_noise"]*epsilon/alpha+r["v_w"]*w
        return {"radius":float(radius),"all_state":float(r["initial_x"]*X+radius),
                "all_input":float(max(alpha,r["initial_v"]*X+v)),
                "asymptotic_input":float(max(alpha,v))}


def certificate(A,b,C,K,L,max_terms=4096):
    n=len(b)
    Ac,Ao=A+np.outer(b,K.ravel()),A-L@C
    F=np.block([[Ac,-np.outer(b,K.ravel())],[np.zeros((n,n)),Ao]])
    if np.max(np.abs(np.linalg.eigvals(F)))>=1:
        raise ValueError("augmented observer/control matrix is not Schur")
    Hx=np.column_stack((np.eye(n),np.zeros((n,n))))
    Hv=np.column_stack((K,-K))
    D0=np.vstack((np.eye(n),np.eye(n)))
    Gs=(np.r_[b,np.zeros(n)][:,None],np.vstack((np.zeros((n,C.shape[0])),-L)),D0)
    powers=[np.eye(2*n)]
    m=None
    for j in range(1,max_terms+1):
        powers.append(powers[-1]@F)
        norm=float(np.linalg.norm(powers[-1],2))
        if m is None and norm<0.5:
            m=j
            theta=norm
        if m is not None and j%m==0 and norm<1e-12:
            J=j
            break
    else:
        raise ValueError("no finite contraction/tail admission within budget")
    all_g,all_t,initials=[],[],[]
    for H in (Hx,Hv):
        seq=[np.array([np.linalg.norm(H@power@G,2) for G in Gs]) for power in powers[:J]]
        tail=np.array([np.linalg.norm(H,2)*np.linalg.norm(powers[J],2)*
                      sum(np.linalg.norm(power@G,2) for power in powers[:m])/(1-theta) for G in Gs])
        # Small numerical safety inflation is not an interval certificate.
        all_g.append((np.sum(seq,axis=0)+tail)*(1+1e-10))
        all_t.append(tail)
        initial=max(max(np.linalg.norm(H@power@D0,2) for power in powers[:J]),
                    np.linalg.norm(H,2)*np.linalg.norm(powers[J],2)*
                    max(np.linalg.norm(power@D0,2) for power in powers[:m]))
        initials.append(float(initial*(1+1e-10)))
    return Certificate(A,b,C,K,L,F,all_g[0],all_g[1],*initials,m,theta,J,*all_t)


class FloorController:
    def __init__(self,A,b,C,K,L,alpha):
        if alpha<=0:
            raise ValueError("positive input floor required")
        self.A,self.b,self.C,self.K,self.L=A,b,C,K,L
        self.alpha=alpha
        self.xhat=np.zeros(len(b))
        self.pending=None

    def command(self):
        if self.pending is not None:
            raise RuntimeError("observe the previous command before requesting another")
        v=(self.K@self.xhat).item()
        self.pending=max(v,self.alpha) if v>=0 else min(v,-self.alpha)
        return self.pending

    def observe(self,y):
        if self.pending is None:
            raise RuntimeError("command must precede current observation")
        u=self.pending
        self.xhat=self.A@self.xhat+self.b*u+self.L@(np.asarray(y)/u-self.C@self.xhat)
        self.pending=None
