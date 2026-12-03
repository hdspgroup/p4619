from pathlib import Path
import json,argparse
import numpy as np
import pandas as pd
import procesamiento_core as core
from adaptativo import adaptive_prior,audit
JOBS=(827,828,829,830,843,844)
def ejecutar(root,job,output=None,rho_range=(0.,2000.),excluded=(),position_m=None):
    root=Path(root);entry=core.identificar_archivos((root/'datos'/f'Job-{job}'/'originales').iterdir());user=core.UserConfig(rho_range=rho_range,excluded=tuple(excluded),position_m=position_m);user,prior,evidence=adaptive_prior(core,entry,user)
    print('V5',job,prior['cfg'].pair_q_max,prior['cfg'].current_min_a,prior['cfg'].min_dv_v,prior['quality_status'],flush=True)
    r=core.procesar_job(entry,user,Path(output) if output else root/'datos_v50',prepared=prior)
    folder=r['folder'];evidence.to_csv(folder/'ELECTRODOS_PRESELECCION_V5.csv',index=False);sel=r['selected']
    if not len(sel) or not np.isfinite(sel.STD_R_V_PER_A).all() or not (sel.STD_R_V_PER_A>0).all():
        (folder/'AUDITORIA_V5.json').write_text(json.dumps(dict(quality_status='DATASET_INSUFICIENTE',n=len(sel),reason='Sin observaciones o incertidumbre no estimada; no generar manifiesto de inversión'),indent=2))
        raise ValueError(f'Job {job}: dataset insuficiente, ver {folder}')
    diag=audit(r,prior);diag['calibration']=prior.get('calibration_audit',{})
    if diag['calibration'].get('status')!='EMPIRICAL_V5_EFFECTIVE' or diag['calibration'].get('fit_all_fallback',False):diag['quality_status']='ADVERTENCIA_SOPORTE_O_CALIDAD'
    (folder/'AUDITORIA_V5.json').write_text(json.dumps(diag,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
    for _,f in sel.groupby('SERIAL_NO'):
        par={}
        def find(a):
            par.setdefault(a,a)
            while par[a]!=a:a=par[a]
            return a
        for m,n in zip(f.M_ID,f.N_ID):
            a,b=find(m),find(n);assert a!=b,'Ciclo en receptores';par[a]=b
    manifest=core.write_manifest(folder,job,user.excluded);manifest.update(processing_version='V5.0',processing_revision='V5.0-adaptativo',selection_policy='independent_forest_adaptive',quality_status=diag['quality_status']);(folder/'MANIFEST_DATOS.json').write_text(json.dumps(manifest,indent=2));print('FINAL',job,len(sel),manifest['sources'],r['error_model']['calibration_count'],flush=True)
    return dict(job=job,n=len(sel),sources=manifest['sources'],q=manifest['q_max'],current_mA=manifest['current_min_a']*1000,dv_mV=manifest['voltage_min_v']*1000,rho_min=float(sel.RHO_A_OHM_M_DIAG.min()),rho_max=float(sel.RHO_A_OHM_M_DIAG.max()),quality=diag['quality_status'],**{k:r['error_model'].get(k) for k in ['a_ohm','b_relative','calibration_count','holdout_count','q_conditioned']})
if __name__=='__main__':
    p=argparse.ArgumentParser(description='Procesamiento físico-estadístico adaptativo V5.0')
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--jobs',type=int,nargs='+',default=list(JOBS));p.add_argument('--output',type=Path)
    p.add_argument('--rho-min',type=float,default=0.);p.add_argument('--rho-max',type=float,default=2000.);p.add_argument('--sin-rango',action='store_true');p.add_argument('--position-sigma-m',type=float)
    a=p.parse_args();out=a.output or a.root/'datos_v50';rho=None if a.sin_rango else (a.rho_min,a.rho_max)
    rows=[ejecutar(a.root,j,out,rho_range=rho,position_m=a.position_sigma_m) for j in a.jobs];pd.DataFrame(rows).to_csv(out/'RESUMEN_V5.csv',index=False)
