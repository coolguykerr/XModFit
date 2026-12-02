import sys, os, warnings
import numpy as np
ROOT=sys.argv[1]; sys.path.insert(0,ROOT); sys.path.insert(0,os.path.join(ROOT,'tests')); warnings.filterwarnings('ignore')
from lss_core import covariance_export as ce
from synthetic import xrr, xrr_scans as xs
bl=xs.Beamline(**xs.REAL_MONITOR)
def red(r,m):
    if m=='joint': return ce.tracked_chain(r.per_scan,r.order,method='joint').covdata('legacy')
    if m=='corrected': return ce.corrected_chain(r.per_scan,r.order).covdata('total')
    return ce.joint_covdata(r.per_scan,r.order)
for pname,plan in (('nx_like',xs.nx_like_plan),('staggered4',lambda: xs.standard_plan(4,grid='staggered')),('standard4',lambda: xs.standard_plan(4))):
  for m in ('joint','corrected','stitched'):
    D=[];Cs=[];W=None
    for seed in range(300):
        r=xs.measure(xrr.film(25.0,0.39,3.5),plan(),beamline=bl,seed=seed,errors='counting+monitor')
        cd=red(r,m); s=r.true_scales(); t=r.truth(cd.x)/s[r.order[0]]
        D.append(np.log(cd.y)-np.log(t)); Cs.append(cd.covariance('log')); W=cd.W
    D=np.array(D); Cm=np.mean(Cs,0); ratio=D.var(0,ddof=1)/np.diag(Cm)
    one=np.isclose(W.max(1),1.0)
    # adjacent-point correlation: empirical vs model, among mixed (averaged/overlap) neighbours
    Ce=np.cov(D.T); ce_r=Ce/np.sqrt(np.outer(np.diag(Ce),np.diag(Ce))); cm_r=Cm/np.sqrt(np.outer(np.diag(Cm),np.diag(Cm)))
    idx=[i for i in range(len(one)-1) if (not one[i]) and (not one[i+1])]
    dc=[ce_r[i,i+1]-cm_r[i,i+1] for i in idx]
    print('%-10s %-9s single-scan pts n=%2d var ratio median %.2f [%.2f,%.2f] | averaged pts n=%2d median %.2f [%.2f,%.2f] | adj corr emp-model among averaged: mean %+.2f max %+.2f'%(
        pname,m,one.sum(),np.median(ratio[one]),ratio[one].min(),ratio[one].max(),(~one).sum(),
        np.median(ratio[~one]) if (~one).any() else np.nan, ratio[~one].min() if (~one).any() else np.nan, ratio[~one].max() if (~one).any() else np.nan,
        np.mean(dc) if dc else np.nan, np.max(dc) if dc else np.nan),flush=True)
