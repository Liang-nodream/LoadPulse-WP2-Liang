import tempfile,unittest
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from diagnostic_core import Candidate,DiagnosticGAM,fit_candidate,prepare,split
from diagnose import arguments as diag_args,run as diag_run,collinearity,SOLVERS
from sensitivity import arguments as sens_args,run as sens_run,folds,candidates
from mock_data import fake_solar_loader
from gam_model import CalendarGAM
from models import FEATURES

class TestV31(unittest.TestCase):
    def setUp(self):
        self.limit=threadpool_limits(limits=1);self.addCleanup(self.limit.restore_original_limits)
    def test_legacy_gam_and_basis(self):
        a=sens_args(['--mock']);data,x,ok,meta=prepare(a,'2024-01-01','2025-02-01',True)
        tr,t,v,cut=split(data,ok,meta['timezone'],'2025-01-01','2025-02-01',0);xx=x.loc[tr];yy=data.loc[tr,'actual'];xt=x.loc[v.index[v]]
        old=CalendarGAM('M2').fit(xx,yy);new=DiagnosticGAM('M2',Candidate('base','gam'),len(xx)).fit(xx,yy)
        np.testing.assert_allclose(old.predict(xt),new.predict(xt),atol=1e-8)
        g=DiagnosticGAM('M2',Candidate('alt','gam',hour_basis=24,month_basis=12),len(xx)).fit(xx,yy)
        np.testing.assert_allclose(g.effect('hour',[0]),g.effect('hour',[24]),atol=1e-8);np.testing.assert_allclose(g.effect('month',[1]),g.effect('month',[13]),atol=1e-8)
        changed=xt.copy();changed['pv_gw']=999.;changed['actual']=1e9;changed['temperature']=1e9
        np.testing.assert_allclose(g.predict(xt),g.predict(changed));self.assertNotIn('pv_gw',g.feature_names_)
    def test_solver_agreement(self):
        a=sens_args(['--mock']);d,x,ok,m=prepare(a,'2024-01-01','2025-02-01',False);tr,t,v,cut=split(d,ok,m['timezone'],'2025-01-01','2025-02-01',0);xx=x.loc[tr];yy=d.loc[tr,'actual'];xt=x.loc[v.index[v]]
        p1,c1,s1=fit_candidate(xx,yy,xt,'M1',SOLVERS[1],False);p2,c2,s2=fit_candidate(xx,yy,xt,'M1',SOLVERS[2],False)
        np.testing.assert_allclose(p1,p2,atol=1e-6);self.assertLess(s2['gradient_inf'],1e-3);self.assertGreater(collinearity(xx,'M1',False)['trend_calendar_r2'],.98)
    def test_penalty_scaling_and_grid(self):
        self.assertEqual(Candidate('x','gam',penalty='per_row').effective(17538),(2.,20.));self.assertEqual(Candidate('x','gam').effective(17538),(1.,10.));self.assertEqual(len(candidates('full')),17);self.assertEqual(len({c.name for c in candidates('full')}),17)
    def test_dev_lock(self):
        for argv in [['--dev-end','2026-02-01'],['--validation-starts','2026-01-01'],['--validation-starts','2024-02-01'],['--validation-starts','2025-01-01','2025-01-01']]:
            with self.assertRaises(ValueError):folds(sens_args(argv))
    def test_diagnostic_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=diag_run(diag_args(['--mock','--solar','--experiments','E3','--output-dir',tmp]));d=pd.read_csv(out/'solver_comparison.csv');p=pd.read_csv(out/'diagnostic_predictions.csv')
            self.assertEqual(len(d),36);self.assertEqual(d.n_valid.nunique(),1);self.assertEqual(d.train_rows.nunique(),1);self.assertEqual(len(p),36*744);self.assertTrue((d.loc[d.solver.eq('dense_svd'),'relative_objective_gap']==0).all())
    def test_development_pipeline_and_no_future(self):
        calls=[]
        def loader(*a,**kw):
            calls.append(kw['end']);return fake_solar_loader(*a,**kw)
        with tempfile.TemporaryDirectory() as tmp:
            args=sens_args(['--solar','--validation-starts','2025-01-01','2025-10-01','--output-dir',tmp]);cs=[Candidate('ridge_svd_base','ridge'),Candidate('gam_base','gam')];out=sens_run(args,loader=loader,grid_override=cs)
            f=pd.read_csv(out/'fold_metrics.csv');s=pd.read_csv(out/'development_summary.csv');a=pd.read_csv(out/'sample_audit.csv');self.assertEqual(len(f),48);self.assertEqual(len(s),24);self.assertTrue((s.delta_mae_vs_base_mw.abs()<1e-9).all());self.assertEqual(f.groupby('fold').n_valid.nunique().max(),1)
            self.assertLess(calls[0],pd.Timestamp('2025-12-31T14:00Z'));self.assertFalse((a.train_eligible&a.validation_target).any());self.assertTrue((pd.to_datetime(a.timestamp,utc=True)<pd.Timestamp('2025-12-31T14:00Z')).all())
if __name__=='__main__':unittest.main()
