"""Generate Figures 1--3 from the two complete archived campaigns. No trajectory selection."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from review_numeric import all_policy_curve, campaign_paths, read_rows


def samples(rows, **spec):
    selected = [r for r in rows if all(r.get(k) == v for k, v in spec.items())]
    return sorted(selected, key=lambda x: float(x["epsilon"]))


def values(rows, key):
    return np.array([float(r[key]) for r in rows])


def save(fig, path):
    fig.savefig(path, facecolor="white", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


BLUE, RUST, INK = "#145688", "#B44918", "#21282F"
DASH = (0, (5, 2.5))
DOT = (0, (1.1, 2.0))


def tidy(ax):
    ax.set_axisbelow(True)
    ax.grid(which="major", axis="y", color="#DBE1E5", linewidth=.48)
    ax.minorticks_off()
    ax.tick_params(length=3.0, width=.7, color=INK, pad=3)
    for spine in ax.spines.values():
        spine.set_color(INK)


def noise_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(.007, 142)
    ax.set_xticks([.01,.1,1,10,100], labels=[r"$10^{-2}$",r"$10^{-1}$","1","10",r"$10^2$"])
    ax.axvline(1,ls=(0,(3,3)),color="#6D7880",lw=.9,zorder=.6)
    tidy(ax)


def rate(design, summary, path):
    fig,(ax,bx) = plt.subplots(1,2,figsize=(6.32,3.55))
    switch=design["noise_levels"][4]
    keys=[]
    for mode,c,m,ls,title in (
            ("active",BLUE,"o","-",r"Active only  ($\delta=0$)"),
            ("passive",RUST,"s",DASH,r"Passive gain  ($\delta=\delta_{\rm p}$)")):
        lr,mr = [samples(summary,mode=mode,plant=p) for p in ("linear","mujoco")]
        eps=values(lr,"epsilon")
        assert np.array_equal(eps,values(mr,"epsilon"))
        lp,mp = values(lr,"tail_peak"),values(mr,"tail_peak")
        delta=design["delta_passive"] if mode=="passive" else 0
        # The continuous curves are analytical, not fitted to the simulations.
        grid=np.geomspace(eps[0],eps[-1],401)
        Q,L=design["Q"],design["L"]
        probe=np.maximum(0,np.sqrt(L*grid/Q)-delta)
        envelope=Q*probe+L*grid/(delta+probe)
        np.testing.assert_allclose(envelope[::50],values(lr,"upper_bound"),rtol=1e-8,atol=0)
        ax.loglog(grid/switch,envelope,color=c,ls=ls,lw=1.65)
        ax.loglog(grid/switch,all_policy_curve(design,grid,delta),ls=DOT,color=c,lw=1.45)
        ax.loglog(eps/switch,lp,ls="none",marker=m,color=c,mfc="white",mew=1.2,
                  ms=5.0,markevery=[0,1,2,3,4,5,7] if mode=="active" else [0,1,2,3,4,6,8])
        gap=100*np.abs(mp-lp)/lp
        bx.loglog(eps/switch,gap,color=c,ls=ls,lw=1.45,marker=m,
                  ms=5.1,mfc="white",mew=1.2)
        keys.append(Line2D([],[],label=title,marker=m,ms=5.1,color=c,ls=ls,
                           lw=1.6,mew=1.2,mfc="white"))
    for entry in ax,bx:
        noise_axis(entry)
        entry.set_xlabel(r"Noise level $\varepsilon/\varepsilon_4$")
    ax.set_title("(a)  Cyclic regulation",loc="left",pad=8)
    bx.set_title("(b)  Model discrepancy",loc="left",pad=8)
    ax.set_ylabel("Radius or peak norm")
    ax.set_ylim(4e-10,.075)
    ax.set_yticks(10.**np.arange(-9,0,2))
    bx.set_ylabel("Peak difference (%)")
    bx.set_ylim(1.35e-6,.055)
    bx.set_yticks(10.**np.arange(-6,-1,1))
    ax.text(.04,.785,r"$\propto\sqrt{\varepsilon}$",transform=ax.transAxes,color=BLUE)
    ax.text(.14,.465,r"$\propto\varepsilon$",transform=ax.transAxes,color=RUST)
    ax.text(.56,.085,"Lower bounds",transform=ax.transAxes,color=INK,fontsize=10.4)
    fig.legend(handles=keys,loc="lower center",frameon=False,ncol=2,
               bbox_to_anchor=(.535,-.005),columnspacing=2,handlelength=2.7)
    fig.subplots_adjust(left=.116,right=.98,top=.886,bottom=.28,wspace=.42)
    save(fig,path)


def traces(design,first,path):
    fig, grid=plt.subplots(2,2,figsize=(6.32,4.52),sharex="col",
                           gridspec_kw={"height_ratios":[1.1,1]})
    N=design["N"]
    nstep=N*design["blocks"]
    t=np.arange(nstep+1)
    for j,pos in enumerate((0,nstep-2*N)):
        for mode,c,ls,m in (("active",BLUE,"-","o"),("passive",RUST,DASH,"s")):
            for plant in ("linear","mujoco"):
                key=f"e4_axis1_plus_alternating_0_{mode}_{plant}"
                with np.load(first/"trajectories"/f"{key}.npz") as arr:
                    norms=np.linalg.norm(arr["states"],axis=1)
                    u=arr["commands"]/design["U"]
                assert len(norms)==nstep+1 and len(u)==nstep
                factor=1000 if j else 1
                if plant=="linear":
                    grid[0,j].plot(t[pos:],norms[pos:],lw=1.32,color=c,ls=ls)
                    grid[1,j].stairs(factor*u[pos:],t[pos:],baseline=None,lw=1.25,color=c,ls=ls)
                else:
                    for ax,times,v in ((grid[0,j],t,norms),(grid[1,j],t[:-1],u*factor)):
                        skip=4 if j else 11
                        offset=0 if mode=="active" else skip//2
                        sel=slice(pos+offset,None,skip)
                        ax.plot(times[sel],v[sel],m,ms=3.0 if not j else 3.7,
                                color=c,mew=.86,mfc="white",zorder=4)
        for ax in grid[:,j]:
            for k in range(pos,nstep,N):
                ax.axvspan(k,k+design["n"],facecolor="#E7EBEE",edgecolor="none",zorder=0)
            ax.set_xlim(pos-(1 if j else 6),nstep+(1 if j else 6))
            ax.set_xticks(np.arange(pos,nstep+1,18 if j else 108))
            tidy(ax)
        grid[0,j].set_yscale("log")
        grid[0,j].minorticks_off()
        grid[0,j].set_ylim((5e-8,2.4e-3) if j else (4e-8,.6))
        grid[0,j].set_yticks([1e-7,1e-5,1e-3] if j else [1e-7,1e-5,1e-3,1e-1])
        grid[1,j].set_xlabel(r"Sample $t$")
    grid[0,0].set_title("(a)  Full response",loc="left",pad=9)
    grid[0,1].set_title("(b)  Last two blocks",loc="left",pad=9)
    for j in (0,1):
        grid[0,j].set_ylabel(r"$\|x_t\|_2$",labelpad=2)
    grid[1,0].set_ylabel(r"$u_t/U$",labelpad=4)
    grid[1,1].set_ylabel(r"$10^3 u_t/U$")
    grid[1,1].set_ylim(-3.2,1.3)
    grid[1,1].set_yticks([-3,-2,-1,0,1])
    grid[1,0].set_ylim(-.19,.47)
    grid[1,0].set_yticks([-.1,0,.2,.4],labels=[r"$-0.1$","0","0.2","0.4"])
    labels=[Line2D([],[],color=c,marker=m,mfc="white",mew=1.1,ms=4.4,ls=ls,lw=1.45,label=label)
            for c,m,ls,label in [(BLUE,"o","-","Active only"),(RUST,"s",DASH,"Passive gain")]]
    labels.append(matplotlib.patches.Patch(facecolor="#E7EBEE",edgecolor=".8",lw=.5,label="Observation"))
    fig.legend(handles=labels,loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(.525,.002),
               handlelength=2.3,handletextpad=.6,columnspacing=1.6)
    fig.subplots_adjust(left=.11,right=.965,bottom=.22,top=.91,hspace=.22,wspace=.39)
    save(fig,path)


def floor_figure(design,rows,path):
    fig,(ax,bx)=plt.subplots(1,2,figsize=(6.32,4.02))
    for pol,m,c,word in (("cyclic","o",BLUE,"Cyclic"),("floor","s",RUST,"Observer")):
        lr,mr=[samples(rows,family="matched",controller=pol,plant=p) for p in ("linear","mujoco")]
        eps=values(lr,"epsilon")
        u=eps/eps.max()
        scale=np.sqrt(eps)
        ax.loglog(u,values(lr,"specific_radius")/scale,ls=DASH,color=c,lw=1.45)
        ax.loglog(u,values(lr,"tail_peak")/scale,color=c,lw=1.2)
        ax.loglog(u,values(mr,"tail_peak")/scale,ls="none",marker="o",color=c,
                  ms=4.9,mfc="white",mew=1.1)
    ax.loglog(u,all_policy_curve(design,eps,0)/scale,ls=DOT,color=INK,lw=1.6)
    ax.set_ylim(.28,750)
    ax.set_yticks([1,10,100])
    ax.set_ylabel(r"Radius or peak  $/\sqrt{\varepsilon}$")
    ax.set_title("(a)  Nominal plant",loc="left",pad=9)
    ax.text(.065,.78,"Cyclic",color=BLUE,transform=ax.transAxes)
    ax.text(.065,.35,"Observer",color=RUST,transform=ax.transAxes)
    ax.text(.065,.11,"Minimax lower bound",color=INK,transform=ax.transAxes,fontsize=10.2)
    ax.text(.065,.535,"Observer upper bound",color=RUST,transform=ax.transAxes,fontsize=10.2)
    ax.set_xlabel(r"$\varepsilon/\varepsilon_{\max}$")
    for regime,c,m in (("nominal",BLUE,"o"),("relative",BLUE,"s"),
                       ("additive",RUST,"o"),("combined",RUST,"s")):
        lr=samples(rows,family="extended",controller="floor",plant="linear",regime=regime)
        eps=values(lr,"epsilon")
        u=eps/eps.max()
        p=values(lr,"tail_peak")
        bx.loglog(u,p,ls="-" if regime in ("nominal","additive") else DASH,color=c,lw=1.2,
                  marker=m,mfc="white",ms=5.1,mew=1.2,
                  markevery=[0,2,4] if regime in ("nominal","additive") else [1,3])
    grid=np.geomspace(eps[0],eps[-1],401)
    coeff=design["combined_effective_coefficients"]
    d=design["beta_probe"]
    robust=(coeff["x_alpha"]*d+coeff["x_noise"]/d)*np.sqrt(grid)+coeff["x_w"]*design["w_test"]
    np.testing.assert_allclose(robust[::100],values(lr,"common_robust_radius"),rtol=1e-10,atol=0)
    bx.loglog(grid/eps.max(),robust,ls=DASH,color=INK,lw=1.5)
    bx.loglog(grid/eps.max(),np.maximum(design["w_test"],all_policy_curve(design,grid,0)),
              ls=DOT,color=INK,lw=1.65)
    bx.set_title("(b)  Observer under uncertainty",loc="left",pad=9)
    bx.set_ylabel("Radius or peak norm")
    bx.set_ylim(1.05e-5,.033)
    bx.text(.05,.878,"Robust upper bound",color=INK,transform=bx.transAxes,fontsize=10.2)
    bx.text(.12,.48,r"$w=w_{\rm test}$",color=RUST,transform=bx.transAxes)
    bx.text(.06,.32,r"$w=0$",color=BLUE,transform=bx.transAxes)
    bx.text(.37,.067,"Robust lower bound",color=INK,transform=bx.transAxes,fontsize=10.2)
    bx.set_xlabel(r"$\varepsilon/\varepsilon_{\rm rob}$")
    for a in ax,bx:
        a.set_xlim(6.7e-5,1.52)
        a.set_xticks([1e-4,1e-3,1e-2,1e-1,1],labels=[r"$10^{-4}$",r"$10^{-3}$",r"$10^{-2}$",r"$10^{-1}$","1"])
        tidy(a)
    fig.subplots_adjust(left=.11,right=.98,bottom=.25,top=.90,wspace=.39)
    def key(txt,ls="none",marker=""):
        return Line2D([],[],label=txt,color=INK,lw=1.35,ls=ls,marker=marker,mfc="white",ms=4.5)
    opts=dict(loc="lower center",ncol=2,frameon=False,handlelength=1.8,
              handletextpad=.45,columnspacing=1.1,fontsize=10.3)
    fig.legend(handles=[key("Linear","-"),key("MuJoCo",marker="o")],
               bbox_to_anchor=(.28,.001),**opts)
    fig.legend(handles=[key(r"$a=0$","-","o"),key(r"$a=a_{\rm test}$",DASH,"s")],
               bbox_to_anchor=(.79,.001),**opts)
    save(fig,path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"STIXGeneral","mathtext.fontset":"stix",
                         "font.size":11,"axes.labelsize":11.8,"xtick.labelsize":10.6,
                         "ytick.labelsize":10.6,"legend.fontsize":10.9,"axes.titlesize":12.2,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.7,
                         "pdf.fonttype":42})
    first,second=campaign_paths(args.base)
    manifests=[json.loads((d/"manifest.json").read_text()) for d in (first,second)]
    rows=[read_rows(d/"summary.csv") for d in (first,second)]
    for m,rs,n,ng in zip(manifests,rows,(1944,1098),(36,61)):
        if m["completed_cases"] != n or m["failures"] or len(rs)!=ng or any(int(r["failures"]) for r in rs):
            raise ValueError("figures require both complete campaigns")
    rate(manifests[0]["design"],rows[0],args.output/"cartpole_noise_rate.pdf")
    traces(manifests[0]["design"],first,args.output/"cartpole_traces.pdf")
    floor_figure(manifests[1]["design"],rows[1],args.output/"cartpole_floor_comparison.pdf")


if __name__ == "__main__":
    main()
