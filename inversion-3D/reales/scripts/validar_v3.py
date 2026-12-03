#!/usr/bin/env python3
from pathlib import Path
import sys,json,hashlib,ast,contextlib,io,shutil,os
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'procesamiento'))
from inversion.politica_beta import decision_beta
from covarianza import incidence,block_covariance
from adaptativo import choose_forest,stats,split
from procesamiento_core import forest,validar_xyz,validar_rango_resistividad_aparente,Config

def beta_tests():
    base=dict(stage_steps=15,stage=0,stage_max=8,stage_loss=3.483253,data_loss=3.482074,recent_losses=[3.4832,3.483,3.4828,3.4825,3.4821],chi2=158.)
    t=decision_beta(**base);assert t['reason']=='meseta_con_mal_ajuste'
    assert decision_beta(**{**base,'data_loss':3.3})['reason']=='progreso_y_meseta'
    assert not decision_beta(**{**base,'stage':8})['eligible']
    assert not decision_beta(**{**base,'stage_steps':4,'trigger':'armijo'})['eligible']
    assert decision_beta(**{**base,'stage_steps':5,'trigger':'armijo'})['reason']=='rescate_armijo_con_mal_ajuste'
    assert not decision_beta(**{**base,'budget':False})['eligible']
    assert not decision_beta(**{**base,'data_loss':.3,'chi2':.9})['eligible']
    B=incidence([1,2],[2,3],3);C=block_covariance([1,2],[2,3],[1.,1.,1.],2.)
    np.testing.assert_allclose(C,np.array([[2.,-1.],[-1.,2.]])/4)
    assert np.linalg.matrix_rank(B)==2 and np.linalg.eigvalsh(C).min()>0
    # Test of selection on a complete receiver graph, with data on both tails.
    xyz=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    m,n=np.triu_indices(4,1);f=pd.DataFrame(dict(M_ID=m+1,N_ID=n+1,Q_PAIR_MAX=np.ones(len(m)),MN_DISTANCE_M=np.linalg.norm(xyz[m]-xyz[n],axis=1),RHO_A_OHM_M_DIAG=np.geomspace(10,1000,len(m)),ELECTRODE_WARN=False,REC_WARN=False,G_WARN=False,MAD_WARN=False,STD_R_REL=.05))
    ii,rec=choose_forest(forest,f,xyz,1.,8,np.zeros(len(m)));assert len(ii)==3 and np.linalg.matrix_rank(incidence(f.M_ID.iloc[ii],f.N_ID.iloc[ii],4))==3 and sum(x['selected'] for x in rec)==1
    assert split(np.array([[1,1,2],[2,2,1]]))[0]==split(np.array([[1,1,2],[2,2,1]]))[1]
    return {'politica_beta':'PASS: meseta, rescate, límites y discrepancia','covarianza':'PASS: B C B^T, signo de covarianza compartida','bosque':'PASS: rango y selección única','split':'PASS: mismos AB y BA en misma partición'}

def main():
    report={'synthetic':beta_tests(),'jobs':[],'cuda_inversion':'NOT_RUN'}
    os.chdir(ROOT)
    for p in sorted((ROOT/'notebooks').glob('*.ipynb')):
        nb=json.loads(p.read_text());code=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'];[ast.parse(x) for x in code]
        ns={'__name__':'__main__'};out=io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(compile(code[0],str(p)+':0','exec'),ns)
            try:exec(compile(code[2],str(p)+':2','exec'),ns)
            finally:
                if 'RESULTS_DIR' in ns:shutil.rmtree(ns['RESULTS_DIR'],ignore_errors=True)
        df=ns['abmn_all'];job=ns['JOB'];folder=ns['JOB_DATA_DIR'];xyz=ns['coords_global'];cfg=Config(**json.loads((folder/'CONFIGURACION.json').read_text()));validar_xyz(df,xyz);validar_rango_resistividad_aparente(df,cfg)
        for _,f in df.groupby('SERIAL_NO'):
            # Forest check using only involved receiver columns.
            B=incidence(f.M_ID,f.N_ID,len(xyz));assert np.linalg.matrix_rank(B)==len(f)
        report['jobs'].append(dict(job=job,n=len(df),sources=ns['EXPECTED_SOURCES'],rho_min=float(df.RHO_A_OHM_M_DIAG.min()),rho_max=float(df.RHO_A_OHM_M_DIAG.max()),status='PASS lectura real, hashes, coordenadas, rango, sigma, rango algebraico'))
        print('PASS',job,len(df),flush=True)
    assert len(report['jobs'])==12
    (ROOT/'documentacion'/'VALIDACION_V3_REEJECUCION.json').write_text(json.dumps(report,indent=2,ensure_ascii=False));print(json.dumps(report,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
