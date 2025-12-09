// src/pot_odds.rs
use crate::obs::Observation;
use crate::state::Action;

/// Agent très simple basé sur pot-odds.
/// threshold ~ équité requise (ex. 0.25 => call si pot-odds ≤ 25%)
#[derive(Clone, Copy, Debug)]
pub struct PotOddsAgent {
    pub threshold: f32,
}

impl PotOddsAgent {
    pub fn new(threshold: f32) -> Self { Self { threshold } }

    /// Retourne l'index **local** dans `obs.action_space`.
    pub fn select(&self, obs: &Observation) -> usize {
        // 1) Check si possible
        if let Some(i) = obs.action_space.iter().position(|a| matches!(a, Action::Check)) {
            return i;
        }

        // 2) Cherche Call(...), calcule pot-odds
        let call_pos = obs.action_space.iter().position(|a| matches!(a, Action::Call(_)));

        // Features: x[6]=pot/bb, x[7]=to_call/bb
        let pot_over_bb = obs.x.get(6).copied().unwrap_or(0.0).max(0.0);
        let tocall_over_bb = obs.x.get(7).copied().unwrap_or(0.0).max(0.0);

        if let Some(i_call) = call_pos {
            let denom = pot_over_bb + tocall_over_bb;
            let pot_odds = if denom > 1e-6 { tocall_over_bb / denom } else { 0.0 };
            if pot_odds <= self.threshold {
                return i_call; // Call
            } else {
                // sinon Fold si possible, sinon min-raise si dispo
                if let Some(i_fold) = obs.action_space.iter().position(|a| matches!(a, Action::Fold)) {
                    return i_fold;
                }
                if let Some(i_rmin) = obs.action_space.iter().position(|a| matches!(a, Action::RaiseTo(_))) {
                    return i_rmin;
                }
                return i_call; // fallback
            }
        } else {
            // Pas de Call légal : Fold sinon premier RaiseTo sinon premier légal
            if let Some(i_fold) = obs.action_space.iter().position(|a| matches!(a, Action::Fold)) {
                return i_fold;
            }
            if let Some(i_r) = obs.action_space.iter().position(|a| matches!(a, Action::RaiseTo(_))) {
                return i_r;
            }
        }
        0
    }
}
