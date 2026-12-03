"""Política V3: decisiones puras, no altera modelo, gradiente ni operador."""
import math

def decision_beta(*,stage_steps,stage,stage_max,stage_loss,data_loss,recent_losses,chi2,progress_min=.02,plateau_tol=.005,cool_every=15,trigger='plateau',budget=True):
    progress=(stage_loss-data_loss)/max(abs(stage_loss),1e-30)
    plateau=(recent_losses[0]-recent_losses[-1])/max(abs(recent_losses[0]),1e-30) if len(recent_losses)>=2 else float('nan')
    bad_fit=bool(data_loss>.5 or chi2>1.)
    reason=None
    if budget and stage<stage_max and bad_fit:
        if trigger=='plateau' and stage_steps>=cool_every and len(recent_losses)>=5 and math.isfinite(plateau) and 0<=plateau<=plateau_tol:
            reason='progreso_y_meseta' if progress>=progress_min else 'meseta_con_mal_ajuste'
        elif trigger in ('armijo','gradiente') and stage_steps>=5:
            reason='rescate_'+trigger+'_con_mal_ajuste'
    return dict(eligible=reason is not None,reason=reason,progress=progress,plateau=plateau,bad_fit=bad_fit)
