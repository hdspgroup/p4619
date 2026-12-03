"""V5.0: selección adaptativa reproducible; no usa residuos de inversión."""
from dataclasses import replace
import hashlib,json
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from scipy.optimize import nnls

Q_GRID=(3.,5.,8.); I_GRID=(5.,10.,20.); DV_GRID=(.1,.25,.5,1.)
MIN_COVERAGE=.50

def stats(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    if not len(x):return dict(n=0)
    p=np.percentile(x,[5,25,50,75,95]);return dict(n=len(x),mean=float(x.mean()),std=float(x.std(ddof=1)) if len(x)>1 else None,median=float(p[2]),mad=float(np.median(abs(x-p[2]))),iqr=float(p[3]-p[1]),p05=float(p[0]),p25=float(p[1]),p75=float(p[3]),p95=float(p[4]))

def split(iv):
    return np.array([int(hashlib.sha256(f'{min(a,b)}:{max(a,b)}:V5'.encode()).hexdigest()[:8],16)%4==0 for a,b in iv[:,1:3].astype(int)])

def pilot_metrics(p,mask):
    f=p.loc[mask]; blocks=f.groupby(['ROW1','ROW2']).ERROR_PCT.median()
    return dict(n=len(f),blocks=len(blocks),sources=len(set(f.ROW1)|set(f.ROW2)),median=float(blocks.median()) if len(blocks) else np.nan,p80=float(blocks.quantile(.8)) if len(blocks) else np.nan)

def adaptive_prior(core,entry,user):
    iv,n,_,_=core.leer_iv(entry.iv);q,qe=core.leer_q(entry.q,iv,n);xyz,_,_=core.leer_kml(entry.kml,n)
    check=core.leer_elec(entry.elec_check,n);log=core.leer_log(entry.log,iv)
    ev=core.electrode_evidence(iv,check,n);disabled=tuple(map(int,ev.loc[ev.DESACTIVADO_CONFIRMADO,'ELECTRODO']))
    base=core.Config(pair_q_max=5.,current_min_a=min(I_GRID)/1000,min_dv_v=min(DV_GRID)/1000,disabled_excluded=disabled,manual_excluded=tuple(user.excluded))
    _,_,e,_=core.instrumental(iv,q,qe,check,log,base)
    bad=(e.Q_EVALUATED>=10)&(e.Q_BAD_FRACTION>=.8)&e.LAST_CHECK_STATE.eq('Bad')&(e.CHECK_EVALUATED>=2)&~e.EXCLUDED
    excluded=tuple(sorted(set(user.excluded)|set(map(int,e.loc[bad,'ELECTRODO']))));e['EXCLUSION_CONFIRMADA']=bad;e['EXCLUSION_FINAL']=e.ELECTRODO.isin(set(excluded)|set(disabled));user=replace(user,excluded=excluded)
    cfg=replace(base,pair_q_max=max(Q_GRID),manual_excluded=excluded,rho_min=user.rho_range[0] if user.rho_range else 0.,rho_max=user.rho_range[1] if user.rho_range else 1000.,rho_range_enabled=user.rho_range is not None,position_sigma_m=user.position_m)
    inj,ch,el,rec=core.instrumental(iv,q,qe,check,log,cfg);xx=xyz-xyz.min(0);pieces=[]
    dist=np.linalg.norm(xx[:,None]-xx[None,:],axis=2);np.fill_diagonal(dist,np.inf);spacing=float(np.median(dist.min(1)))
    for j in np.flatnonzero(inj.INJECTION_OK.to_numpy()):
        a,b=iv[j,1:3].astype(int)-1;ids=np.flatnonzero(rec[j]);m,k=np.triu_indices(len(ids),1);m,k=ids[m],ids[k]
        g,_=core.geometry(xx,a,b,m,k,None);dv=-(iv[j,4+m]-iv[j,4+k]);I=iv[j,3]
        with np.errstate(divide='ignore',invalid='ignore'):rho=dv/I/g
        ok=np.isfinite(rho)&(rho>0)&(abs(g)>=cfg.min_abs_g)&(abs(dv)>=.0001)
        if cfg.rho_range_enabled:ok&=(rho>=cfg.rho_min)&(rho<=cfg.rho_max)
        m,k=m[ok],k[ok];center=(xx[m,:2]+xx[k,:2])/2;L=dist[m,k];az=np.mod(np.arctan2(xx[k,1]-xx[m,1],xx[k,0]-xx[m,0]),np.pi)
        code=np.ravel_multi_index((np.clip((center[:,0]/(4*spacing)).astype(int),0,31),np.clip((center[:,1]/(4*spacing)).astype(int),0,31),np.digitize(L/spacing,[1.5,3,6]),np.full(len(m),np.digitize(dist[a,b]/spacing,[2,5,10]),int),np.minimum((az*4/np.pi).astype(int),3),np.digitize(np.log10(abs(g[ok])*spacing),[-4,-3,-2,-1])),(32,32,4,4,4,5))
        if len(m):pieces.append((j,m,k,np.maximum(q[j,m],q[j,k]),abs(dv[ok])*1000,np.log10(rho[ok]),code))
    if not pieces:raise ValueError('Sin pares físicamente admisibles')
    allcodes=set(np.concatenate([p[6] for p in pieces]));ref_rank=sum(len(np.unique(np.r_[p[1],p[2]]))-1 for p in pieces)
    bins=np.linspace(min(p[5].min() for p in pieces),max(p[5].max() for p in pieces)+1e-10,81);dx=np.diff(bins);refhist=sum(np.histogram(p[5],bins)[0]/len(p[5]) for p in pieces)/len(pieces)
    pilot=core.pilot_comparisons(iv,q,tuple(sorted(set(excluded)|set(disabled))));hold=split(iv);r1=pilot.ROW1.to_numpy(int);r2=pilot.ROW2.to_numpy(int);train=~hold[r1]&~hold[r2];test=hold[r1]&hold[r2];pilot['PARTICION']=np.where(train,'AJUSTE',np.where(test,'RESERVA','CRUCE_NO_USADO'))
    rows=[]
    for Q in Q_GRID:
      for I in I_GRID:
       for V in DV_GRID:
        rank=0;src=0;codes=set();hist=np.zeros(len(dx));count=0
        for j,m,k,qq,dv,x,c in pieces:
            if abs(iv[j,3])*1000<I:continue
            ok=(qq<=Q)&(dv>=V)
            if not ok.any():continue
            src+=1;count+=int(ok.sum());rank+=len(np.unique(np.r_[m[ok],k[ok]]))-1;codes.update(np.unique(c[ok]));hist+=np.histogram(x[ok],bins)[0]/ok.sum()
        cov=rank/ref_rank;geom=len(codes)/len(allcodes);source=src/len(pieces);w=float(np.sum(abs(np.cumsum(hist/max(src,1)-refhist))*dx)) if src else np.inf
        filt=(pilot.Q_MAX<=Q)&(pilot.I_MIN_MA>=I)&(pilot.DV_MIN_MV>=V);tr=pilot_metrics(pilot,filt&train);te=pilot_metrics(pilot,filt&test);coverage=min(cov,geom,source)
        quality=tr['blocks']>=60 and tr['sources']>=20 and tr['median']<=10 and tr['p80']<=30
        rows.append(dict(Q=Q,I_mA=I,DV_mV=V,n_candidates=count,rank_proxy=rank,coverage_rank=cov,coverage_geometry=geom,coverage_sources=source,coverage_min=coverage,wasserstein_log_hist=w,**{'train_'+k:v for k,v in tr.items()},**{'holdout_'+k:v for k,v in te.items()},acceptable=bool(quality and coverage>=MIN_COVERAGE)))
    table=pd.DataFrame(rows)
    # La distancia al ideal normaliza las metas operativas (10%, 30%, 0.2 dex).
    # Penalización Q secundaria, común para todos los levantamientos. No ajustar por inversión.
    table['score_compromise']=np.sqrt((table.train_median/10)**2+(table.train_p80/30)**2+(1-table.coverage_min)**2+(table.wasserstein_log_hist/.2)**2+.25*(table.Q/max(Q_GRID))**2)
    support=(table.train_blocks>=60)&(table.train_sources>=20)&(table.coverage_min>=MIN_COVERAGE)&np.isfinite(table.score_compromise)
    valid=table[table.acceptable].copy();origin='EMPIRICO_PARETO'
    if valid.empty:
        valid=table[support].copy();origin='COMPROMISO_NO_VALIDADO'
    table['pareto']=False
    for i,r in valid.iterrows():
        x=np.array([r.train_median,r.train_p80,-r.coverage_min,r.wasserstein_log_hist,r.Q]);mat=valid[['train_median','train_p80','coverage_min','wasserstein_log_hist','Q']].to_numpy(float)*[1,1,-1,1,1]
        table.loc[i,'pareto']=not np.any((mat<=x).all(1)&(mat<x).any(1))
    if len(valid):
        chosen=table[table.pareto].sort_values(['score_compromise','coverage_min','Q','I_mA','DV_mV'],ascending=[True,False,True,True,False]).iloc[0]
    else:
        chosen=table[(table.Q==5)&(table.I_mA==5)&(table.DV_mV==.1)].iloc[0];origin='RESPALDO_OPERATIVO'
    table['selected']=False;table.loc[chosen.name,'selected']=True;Q,I,V=map(float,[chosen.Q,chosen.I_mA,chosen.DV_mV]);f=pilot[(pilot.Q_MAX<=Q)&(pilot.I_MIN_MA>=I)&(pilot.DV_MIN_MV>=V)&train];block=f.groupby(['ROW1','ROW2']).ERROR_PCT.median();med=float(block.median()) if len(block) else np.nan;scale=1.4826*float(np.median(abs(block-med))) if len(block) else np.nan
    warn,reject=(float(np.clip(med+1.5*scale,8,15)),float(np.clip(med+3*scale,15,30))) if len(block)>=60 else (15.,30.)
    cfg=replace(cfg,pair_q_max=Q,current_min_a=I/1000,min_dv_v=V/1000,reciprocal_abs_tolerance_v=V/1000,reciprocal_warn_pct=warn,reciprocal_reject_pct=reject,repeat_reject_pct=reject,electrode_bad_q_fraction=.8).validate()
    decisions=pd.DataFrame([dict(PARAMETRO=k,VALOR=v,ORIGEN=origin,CRITERIO='Selección conjunta cobertura/calidad/distribución; ver tabla') for k,v in [('Q máximo',Q),('Corriente mínima mA',I),('ΔV mínima mV',V),('Reciprocidad aviso %',warn),('Reciprocidad rechazo %',reject)]])
    refx=np.concatenate([p[5] for p in pieces]);metrics=pd.DataFrame([dict(VARIABLE='rho log10 referencia preestadística',**stats(refx)),dict(VARIABLE='rho lineal referencia preestadística',**stats(10**refx))])
    status='ADVERTENCIA_SOPORTE_O_CALIDAD' if origin!='EMPIRICO_PARETO' or chosen.holdout_blocks<20 or chosen.holdout_sources<10 or chosen.holdout_median>10 or chosen.holdout_p80>30 else 'PILOTO_CONCORDANTE'
    return user,dict(cfg=cfg,decisions=decisions,threshold_tests=table,metrics=metrics,pilot=pilot,holdout=hold,quality_status=status,reference_rank_proxy=ref_rank,reference_source_count=len(pieces),selected_policy=origin),e

def calibrate(df,cfg,hold):
    valid=~df[['INVALID_GEOMETRY','LOW_DV','QUARANTINE_RAW_REC','QUARANTINE_MAD_SNR']].any(axis=1);v=df.loc[valid,['CANONICAL_KEY','RECIPROCAL_KEY','R_CANONICAL','ROW','Q_PAIR_MAX']]
    g=v.groupby('CANONICAL_KEY').agg(r=('R_CANONICAL','median'),partner=('RECIPROCAL_KEY','first'),row=('ROW','first'),q=('Q_PAIR_MAX','max'));p=g[(g.index<g.partner)&g.partner.isin(g.index)];o=g.reindex(p.partner.to_numpy())
    cal=pd.DataFrame(dict(mag=(abs(p.r.to_numpy())+abs(o.r.to_numpy()))/2,diff=p.r.to_numpy()-o.r.to_numpy(),row1=p.row.to_numpy(int),row2=o.row.to_numpy(int),q=np.maximum(p.q.to_numpy(),o.q.to_numpy())))
    rep=v.sort_values('ROW').groupby('CANONICAL_KEY').agg(r1=('R_CANONICAL','first'),r2=('R_CANONICAL','last'),row1=('ROW','first'),row2=('ROW','last'),q=('Q_PAIR_MAX','max'));rep=rep[rep.row1!=rep.row2];cal=pd.concat([cal,pd.DataFrame(dict(mag=(abs(rep.r1)+abs(rep.r2))/2,diff=rep.r1-rep.r2,row1=rep.row1,row2=rep.row2,q=rep.q))],ignore_index=True)
    cal=cal[np.isfinite(cal.mag)&np.isfinite(cal['diff'])&(cal.mag>0)].copy();h1=hold[cal.row1.to_numpy(int)];h2=hold[cal.row2.to_numpy(int)];tr=cal[~h1&~h2];te=cal[h1&h2]
    def fit(t):
        if len(t)<60 or t.mag.nunique()<6:return None
        bs=t.assign(bin=pd.qcut(t.mag,q=min(8,len(t)//15),duplicates='drop')).groupby('bin',observed=True).agg(x=('mag','median'),y=('diff',lambda x:np.median(abs(x))/(.67448975*np.sqrt(2))),n=('mag','size'));bs=bs[bs.n>=10]
        if len(bs)<3:return None
        x=bs.x.to_numpy();y=bs.y.to_numpy();xs=max(np.median(x),1e-12);ys=max(np.median(y),1e-12);w=1/np.maximum((y/ys)**2,.1);c=nnls(np.column_stack([np.ones(len(x)),(x/xs)**2])*w[:,None],(y/ys)**2*w)[0];a,b=np.sqrt(c)*[ys,ys/xs];return (float(a),float(b)) if a+b>0 else None
    coeff=fit(tr);fallback=coeff is None
    if fallback:coeff=fit(cal)
    if coeff is None:return None,dict(status='INSUFFICIENT_CALIBRATION',n=len(cal),train=len(tr),holdout=len(te))
    a,b=coeff
    def z(t):return abs(t['diff'].to_numpy())/(np.sqrt(2)*np.maximum(np.hypot(a,b*t.mag.to_numpy()),cfg.min_sigma_r))
    factors={0:1.,1:1.};proposed=factors.copy();scores={};use_q=False
    for k in (0,1):
        t=tr[(tr.q>3)==bool(k)];u=te[(te.q>3)==bool(k)]
        if len(t)>=60 and t.groupby(['row1','row2']).ngroups>=20 and len(u)>=20 and u.groupby(['row1','row2']).ngroups>=10:proposed[k]=float(np.clip(np.median(z(t))/.67448975,.5,3.));scores[k]=[float(np.median(z(u))),float(np.median(z(u)/proposed[k]))]
    if not fallback and len(scores)==2:
        before=sum(abs(np.log(max(x[0],1e-12)/.67448975)) for x in scores.values());after=sum(abs(np.log(max(x[1],1e-12)/.67448975)) for x in scores.values());use_q=after<.9*before
        if use_q:factors=proposed
    boot=[];rng=np.random.default_rng(20261201);sample=tr if not fallback else cal;groups=list(sample.groupby(['row1','row2']).indices.values())
    if len(groups)>=20:
        for _ in range(30):
            ix=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))]);fit0=fit(sample.iloc[ix])
            if fit0 is not None:boot.append(fit0)
    R=df.DOBS_V_PER_A.to_numpy();sg=df.SIGMA_G_1_PER_M.to_numpy();G=df.GEOMETRIC_G_1_PER_M.to_numpy()
    base=np.maximum(np.hypot(a,b*R)*np.where(df.Q_PAIR_MAX>3,factors[1],factors[0]),cfg.min_sigma_r)
    rec=df.REC_DIFF_R.to_numpy()/np.sqrt(2);repeat=abs(R)*df.REPEAT_ERROR_PCT.to_numpy()/100/np.sqrt(2)
    electrical=np.fmax(base,np.fmax(rec,repeat));sigma=electrical.copy()
    if cfg.position_sigma_m is not None:
        with np.errstate(divide='ignore',invalid='ignore'):sigma=np.hypot(electrical,abs(R/G)*sg)
    df['STD_R_V_PER_A']=sigma;df['STD_R_REL']=np.divide(sigma,abs(R),out=np.full(len(R),np.inf),where=R!=0)
    df['STD_RHO_ELECTRICAL_OHM_M']=np.divide(electrical,abs(G),out=np.full(len(R),np.inf),where=G!=0)
    df['STD_RHO_OHM_M']=np.divide(sigma,abs(G),out=np.full(len(R),np.inf),where=G!=0);df['ERROR_ESTIMATION']='EMPIRICAL_V5_EFFECTIVE'
    diag=dict(status='EMPIRICAL_V5_EFFECTIVE',a_ohm=a,b_relative=b,calibration_count=len(cal),train_count=len(tr),holdout_count=len(te),holdout_blocks=te.groupby(['row1','row2']).ngroups,fit_all_fallback=fallback,holdout_median_abs_z=float(np.median(z(te)/np.where(te.q>3,factors[1],factors[0]))) if len(te) and not fallback else None,holdout_within2=float(np.mean(z(te)/np.where(te.q>3,factors[1],factors[0])<=2)) if len(te) and not fallback else None,q_conditioned=bool(use_q),q_factors=factors,q_validation=scores,bootstrap_n=len(boot),bootstrap_95=np.percentile(boot,[2.5,97.5],axis=0).tolist() if boot else None,geometry_uncertainty='not estimated' if cfg.position_sigma_m is None else 'propagated',modeling_uncertainty='not estimated',assumptions='Effective diagonal scale. Holdout source split; local disagreement added after validation. Pair blocks share sources: bootstrap intervals exploratory. Q factor selection uses reserve; not independent final test.')
    return diag,diag

def audit(r,prior):
    from procesamiento_core import forest
    folder=r['folder'];df=r['candidates'];s=r['selected'];xyz=r['xyz'];spacing=r['summary']['spacing_m'];physical=~df[['INVALID_GEOMETRY','K_REJECT','LOW_DV','G_REJECT','RHO_NONPOSITIVE','RHO_OUTSIDE_RANGE']].any(axis=1);ref=df[physical];idx=[]
    for j,f in ref.groupby('ROW'):
        ix=forest(f.M_ID.to_numpy()-1,f.N_ID.to_numpy()-1,f.Q_PAIR_MAX.to_numpy(),f.MN_DISTANCE_M.to_numpy(),xyz,spacing,int(j)+20261201);idx.extend(f.index.to_numpy()[ix])
    base=df.loc[idx];rows=[];changes=[]
    def metrics(a,b,group):
        for scale in ('linear','log10'):
            x=a.RHO_A_OHM_M_DIAG.to_numpy();y=b.RHO_A_OHM_M_DIAG.to_numpy();x=x[np.isfinite(x)&(x>0)];y=y[np.isfinite(y)&(y>0)]
            if scale=='log10':x,y=np.log10(x),np.log10(y)
            for label,v in [('referencia_bosque_fisico',x),('final',y)]:rows.append(dict(group=group,scale=scale,stage=label,**stats(v)))
            if len(x) and len(y):
                a0,b0=stats(x),stats(y);eps=1e-9;changes.append(dict(group=group,scale=scale,n_ref=len(x),n_final=len(y),retention=len(y)/len(x),median_shift=abs(b0['median']-a0['median'])/(1.4826*a0['mad']+eps),iqr_log_ratio=abs(np.log((b0['iqr']+eps)/(a0['iqr']+eps))),wasserstein=float(wasserstein_distance(x,y))))
    metrics(base,s,'global')
    for name,edges,fn in [('MN',[1.5,3,6],lambda f:f.MN_DISTANCE_M/spacing),('AB',[2,5,10],lambda f:np.linalg.norm(xyz[f.A_ID.to_numpy(int)-1]-xyz[f.B_ID.to_numpy(int)-1],axis=1)/spacing),('G',[-4,-3,-2,-1],lambda f:np.log10(abs(f.GEOMETRIC_G_1_PER_M)*spacing))]:
        x=np.digitize(fn(base),edges);y=np.digitize(fn(s),edges)
        for k in range(len(edges)+1):metrics(base[x==k],s[y==k],f'{name}_{k}')
    for key,f in base.groupby(['A_ID','B_ID']):metrics(f,s[(s.A_ID==key[0])&(s.B_ID==key[1])],f'AB_{key[0]}_{key[1]}')
    pd.DataFrame(rows).to_csv(folder/'ESTADISTICAS_REPRESENTATIVIDAD.csv',index=False)
    changes_df=pd.DataFrame(changes)
    changes_df['alerta_exploratoria']=(changes_df.scale=='log10')&(changes_df.n_ref>=30)&((changes_df.median_shift>.5)|(changes_df.iqr_log_ratio>np.log(1.5))|(changes_df.wasserstein>.2)|(changes_df.retention<.5))
    changes_df.to_csv(folder/'CAMBIOS_DISTRIBUCION.csv',index=False)
    # Estadísticas por etapa: candidatos redundantes y bosque son universos distintos.
    stage_rows=[]
    for label,t in [('candidatos_tras_Q_I',df),('fisicamente_admisibles',ref),('admisibles_QC',df[df.PHYSICAL_STAT_OK]),('bosque_referencia_fisica',base),('bosque_final',s)]:
        vals=t.RHO_A_OHM_M_DIAG.to_numpy();vals=vals[np.isfinite(vals)&(vals>0)]
        for sc,x in [('linear',vals),('log10',np.log10(vals))]:stage_rows.append(dict(stage=label,scale=sc,**stats(x)))
    pd.DataFrame(stage_rows).to_csv(folder/'ESTADISTICAS_POR_ETAPA.csv',index=False)
    aa=df.groupby('ROW').agg(n_candidatos=('ROW','size'),q_mediana=('Q_PAIR_MAX','median'),rho_mediana=('RHO_A_OHM_M_DIAG','median'),rho_iqr=('RHO_A_OHM_M_DIAG',lambda x:x.quantile(.75)-x.quantile(.25)),mad_evaluados=('MAD_Z','count'),mad_alertas=('MAD_WARN','sum'),rec_evaluados=('REC_AVAILABLE','sum'),rec_alertas=('REC_WARN','sum'),n_final=('SELECTED','sum'))
    inj=r['inj'].reset_index().rename(columns={'index':'ROW'}).merge(aa,left_on='ROW',right_index=True,how='left');inj['rec_warn_fraction']=inj.rec_alertas/inj.rec_evaluados;inj['mad_warn_fraction']=inj.mad_alertas/inj.mad_evaluados;inj['estado_v5']=np.select([~inj.INJECTION_OK,inj.rec_evaluados.ge(5)&inj.rec_warn_fraction.ge(.5),inj.mad_evaluados.ge(12)&inj.mad_warn_fraction.ge(.25),inj.rec_evaluados.lt(5)|inj.rec_evaluados.isna()],['INVALIDA_QC','SOSPECHOSA_REC','SOSPECHOSA_MAD','NO_EVALUABLE_REC'],default='SIN_ALERTA_DETECTADA');# Comparación de amplitud contra mediana recíproca canónica, sólo donde existe.
    rg=df.groupby('CANONICAL_KEY').agg(r=('R_CANONICAL','median'),q=('Q_PAIR_MAX','median'))
    f=df.loc[df.REC_AVAILABLE,['ROW','R_CANONICAL','RECIPROCAL_KEY','Q_PAIR_MAX','M_ID','N_ID']].copy()
    f['rrec']=rg.r.reindex(f.RECIPROCAL_KEY).to_numpy();f['qrec']=rg.q.reindex(f.RECIPROCAL_KEY).to_numpy()
    f=f[(f.R_CANONICAL*f.rrec>0)&(f.qrec<=3)&(f.R_CANONICAL!=0)&(f.rrec!=0)]
    f['logratio']=np.log10(abs(f.R_CANONICAL/f.rrec));f['same_direction_big']=(abs(f.logratio)>=np.log10(2))
    amp=f.groupby('ROW').agg(n_amp=('RECIPROCAL_KEY','nunique'),logratio_med=('logratio','median'),amp_frac_positive=('logratio',lambda v:float(np.mean(v>=np.log10(2)))),amp_frac_negative=('logratio',lambda v:float(np.mean(v<=-np.log10(2)))))
    inj=inj.merge(amp,left_on='ROW',right_index=True,how='left');amp_flag=inj.n_amp.ge(8)&(inj[['amp_frac_positive','amp_frac_negative']].max(axis=1)>=.75)
    inj.loc[inj.INJECTION_OK & amp_flag,'estado_v5']='SOSPECHOSA_AMPLITUD_REC'
    inj.to_csv(folder/'AUDITORIA_INYECCIONES_V5.csv',index=False)
    df.groupby(['M_ID','N_ID']).agg(n=('ROW','size'),sources=('ROW','nunique'),rec_n=('REC_AVAILABLE','sum'),rec_warn=('REC_WARN','sum'),mad_n=('MAD_Z','count'),mad_warn=('MAD_WARN','sum'),selected=('SELECTED','sum')).to_csv(folder/'AUDITORIA_DIPLOS_RECEPTORES.csv')
    s[['DATA_ID','SERIAL_NO','A_ID','B_ID','M_ID','N_ID','CURRENT_A','STD_R_V_PER_A']].to_csv(folder/'INCIDENCIA_COVARIANZA.csv',index=False)
    global_warn=bool(changes_df.loc[(changes_df.group=='global')&(changes_df.scale=='log10'),'alerta_exploratoria'].any())
    status=prior['quality_status'] if not global_warn and len(s)>=.5*prior['reference_rank_proxy'] else 'ADVERTENCIA_SOPORTE_O_CALIDAD'
    return dict(quality_status=status,pilot_status=prior['quality_status'],statistical_global_warning=global_warn,group_statistical_warnings=int(changes_df.alerta_exploratoria.sum()),selection_policy=prior['selected_policy'],reference_rank_proxy=prior['reference_rank_proxy'],reference_source_count=prior['reference_source_count'],reference_forest_n=len(base),final_n=len(s),global_log_change=next((x for x in changes if x['group']=='global' and x['scale']=='log10'),{}),n_injections_suspect=int(inj.estado_v5.str.startswith('SOSPECHOSA').sum()),covariance='diagonal; incidence exported for future estimation')

def choose_forest(core_forest,f,xyz,spacing,seed,cost):
    """Tres bosques candidatos: rango máximo, no empeorar avisos, representación.
    Referencia = pares admisibles de esta inyección (no independientes); no se
    preserva la distribución de mediciones rechazadas. Nunca se rellena un ciclo.
    """
    m=f.M_ID.to_numpy(int)-1;n=f.N_ID.to_numpy(int)-1;q=f.Q_PAIR_MAX.to_numpy(float);dist=f.MN_DISTANCE_M.to_numpy(float);x=np.log10(f.RHO_A_OHM_M_DIAG.to_numpy(float))
    ref=stats(x);scale=max(1.4826*ref['mad'],.05);iqr=max(ref['iqr'],.05)
    az=np.mod(np.arctan2(xyz[n,1]-xyz[m,1],xyz[n,0]-xyz[m,0]),np.pi)
    geo=6*np.digitize(dist/spacing,[1.5,3.,6.])+np.minimum((az*6/np.pi).astype(int),5);ngeos=len(np.unique(geo))
    strata=np.digitize(x,np.quantile(x,[1/3,2/3]));warn=f[['ELECTRODE_WARN','REC_WARN','G_WARN','MAD_WARN']].any(axis=1).to_numpy();sigma=np.minimum(np.nan_to_num(f.STD_R_REL.to_numpy(),nan=10.,posinf=10.),10.)
    opts=[]
    for name,seed0,ss in [('calidad_geometria',seed,None),('calidad_geometria_alterna',seed+1,None),('calidad_geometria_rho',seed,strata)]:
        ix=core_forest(m,n,q,dist,xyz,spacing,seed0,cost,strata=ss)
        if not len(ix):continue
        y=x[ix];ss0=stats(y);w=float(wasserstein_distance(x,y));coverage=len(np.unique(geo[ix]))/ngeos
        shift=abs(ss0['median']-ref['median'])/scale;iqrerr=abs(np.log(max(ss0['iqr'],.05)/iqr))
        score=float(w/scale+.25*shift+.25*iqrerr+(1-coverage)+.1*np.median(sigma[ix])+.05*np.median(q[ix])/max(Q_GRID))
        opts.append((ix,dict(method=name,rank=len(ix),warn=int(warn[ix].sum()),score=score,wasserstein_log=w,median_shift=shift,iqr_log_ratio=iqrerr,coverage_geom=coverage)))
    if not opts:raise ValueError('Bosques sin aristas para candidatos admisibles')
    # Prioridad lexicográfica: rango, número de avisos; representación entre alternativas equivalentes.
    best=min(opts,key=lambda p:(-p[1]['rank'],p[1]['warn'],p[1]['score'],p[1]['method']))
    return best[0],[dict(**r,selected=(r['method']==best[1]['method'])) for _,r in opts]
