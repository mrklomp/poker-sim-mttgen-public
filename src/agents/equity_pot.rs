use crate::cards::Card;
use crate::equity::estimate_equity_naive;
use crate::obs::{build_observation, Observation, ACT_CALL, ACT_CHECK, ACT_FOLD};
use crate::rng::PRNG;
use crate::rules::Street;
use crate::state::{Action, TableState};

#[allow(clippy::upper_case_acronyms)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PosBucket {
    EP,
    MP,
    CO,
    BTN,
    SB,
    BB,
}

#[inline]
fn pos_bucket(ts: &TableState, seat: usize) -> PosBucket {
    let n = ts.players.len();
    let dealer = ts.hand.dealer; // BTN
    let dist = (seat + n - dealer) % n;

    if n == 2 {
        // HU: dealer = BTN & SB ; l'autre siège = BB
        return if dist == 0 {
            PosBucket::SB /* BTN/SB */
        } else {
            PosBucket::BB
        };
    }

    if dist == 0 {
        return PosBucket::BTN;
    }
    if dist == 1 {
        return PosBucket::SB;
    }
    if dist == 2 {
        return PosBucket::BB;
    }
    if dist == n - 1 {
        return PosBucket::CO;
    }
    if dist <= 4 {
        PosBucket::EP
    } else {
        PosBucket::MP
    }
}

#[inline]
fn open_bb_for_bucket(bucket: PosBucket, eq: f32, p: &SizingParams) -> f32 {
    let base = match bucket {
        PosBucket::EP => 2.2,
        PosBucket::MP => 2.3,
        PosBucket::CO => 2.4,
        PosBucket::BTN => 2.5,
        PosBucket::SB => 3.0,
        PosBucket::BB => 0.0,
    };
    let t = ((eq - 0.50) / 0.30).clamp(0.0, 1.0);
    // jitter un peu plus généreux pour ouvrir plus loose quand l'équité est bonne
    let jitter = 0.3 * t; // (au lieu de 0.2)
    (base + jitter).clamp(p.preflop_base_min_bb, p.preflop_base_max_bb)
}

#[inline]
fn threebet_mult_for_bucket(inc_bb: f32, bucket: PosBucket, bump_multiway: f32) -> f32 {
    let ip = matches!(bucket, PosBucket::BTN | PosBucket::CO);
    let oop = matches!(bucket, PosBucket::SB | PosBucket::BB);

    if inc_bb <= 2.5 {
        let base = if ip { 3.0 } else if oop { 3.5 } else { 3.2 };
        base + bump_multiway
    } else if inc_bb <= 8.0 {
        let base = if ip { 2.0 } else if oop { 2.5 } else { 2.2 };
        base + 0.5 * bump_multiway
    } else if ip {
        1.5
    } else if oop {
        1.7
    } else {
        1.6
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SizingParams {
    pub k_sigmoid: f32,
    pub risk_aversion: f32,
    pub spr_ref: f32,
    pub min_frac: f32,
    pub max_frac: f32,
    pub multiway_penalty: f32,
    pub street_mult_flop: f32,
    pub street_mult_turn: f32,
    pub street_mult_river: f32,
    pub min_raise_over_call_frac_of_pot: f32,
    pub preflop_base_min_bb: f32,
    pub preflop_base_max_bb: f32,
}

impl Default for SizingParams {
    fn default() -> Self {
        // Défaut plus volontaire postflop
        Self {
            k_sigmoid: 7.5,
            risk_aversion: 0.18,
            spr_ref: 6.0,
            min_frac: 0.35,
            max_frac: 0.95,
            multiway_penalty: 0.15,
            street_mult_flop: 1.10,
            street_mult_turn: 1.25,
            street_mult_river: 1.40,
            min_raise_over_call_frac_of_pot: 0.30,
            preflop_base_min_bb: 2.2,
            preflop_base_max_bb: 3.0,
        }
    }
}

#[derive(Debug)]
pub struct EquityPotAgent {
    pub margin: f32,
    pub mc_samples: usize,

    // DEBUG
    pub last_eq: f32,
    pub last_pot_odds: f32,
    pub last_gap: f32,
    pub last_pick: usize,
    pub last_target_bet: i64,

    params: SizingParams,
}

impl Default for EquityPotAgent {
    fn default() -> Self {
        Self::new()
    }
}

impl EquityPotAgent {
    // ==== NOUVEAU : constantes d’impl cohérentes continu/discret ====
    const PREFLOP_NONALLIN_CAP_BB: i64 = 14; // cap “raise to” hors put_in quand SPR élevé
    const PREFLOP_SHOVE_SPR: f32 = 1.5; // shove préflop autorisé si SPR <= 1.5

    pub fn new() -> Self {
        Self {
            margin: 0.01, // léger biais conservateur
            mc_samples: 0,
            last_eq: f32::NAN,
            last_pot_odds: f32::NAN,
            last_gap: f32::NAN,
            last_pick: usize::MAX,
            last_target_bet: 0,
            params: SizingParams::default(),
        }
    }

    pub fn set_params(&mut self, p: SizingParams) {
        self.params = p;
    }

    /// Preset “conservateur / value-first”.
    pub fn apply_conservative_preset(&mut self) {
        self.params = SizingParams {
            k_sigmoid: 8.5,
            risk_aversion: 0.35,
            spr_ref: 6.0,
            min_frac: 0.28,
            max_frac: 0.70,
            multiway_penalty: 0.22,
            street_mult_flop: 0.95,
            street_mult_turn: 1.00,
            street_mult_river: 1.15,
            min_raise_over_call_frac_of_pot: 0.40,
            preflop_base_min_bb: 2.1,
            preflop_base_max_bb: 2.8,
        };
        self.margin = 0.01;
    }

    pub fn apply_realistic_preset(&mut self) {
        self.params = SizingParams {
            k_sigmoid: 8.0,
            risk_aversion: 0.50,
            spr_ref: 6.0,
            min_frac: 0.25,
            max_frac: 0.55,
            multiway_penalty: 0.30,
            street_mult_flop: 0.90,
            street_mult_turn: 0.90,
            street_mult_river: 1.00,
            min_raise_over_call_frac_of_pot: 0.50,
            preflop_base_min_bb: 2.0,
            preflop_base_max_bb: 2.5,
        };
        self.margin = 0.02;
    }

    /// Preset “MTTR postflop” plus agressif (optionnel).
    pub fn apply_mttr_postflop_preset(&mut self) {
        self.params = SizingParams::default(); // déjà agressif
        self.margin = 0.01;
    }

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    fn context(ts: &TableState, seat: usize) -> (usize, i64, i64, i64, f32, Street) {
        let n_active = (0..ts.players.len())
            .filter(|&i| {
                !ts.players[i].sitting_out && !ts.players[i].has_folded && !ts.players[i].all_in
            })
            .count();
        let to_call = (ts.hand.current_bet - ts.hand.put_in_street[seat]).max(0);
        let pot = ts.hand.pot;
        let my_stack = ts.players[seat].stack;
        let eff = (0..ts.players.len())
            .filter(|&i| {
                i != seat
                    && !ts.players[i].sitting_out
                    && !ts.players[i].has_folded
                    && !ts.players[i].all_in
            })
            .map(|i| ts.players[i].stack)
            .fold(my_stack, |acc, s| acc.min(s));
        let spr = if pot > 0 {
            (eff as f32) / (pot as f32)
        } else {
            f32::INFINITY
        };
        (n_active, to_call, pot, eff, spr, ts.hand.street)
    }

    /// Bornes de sizing continue. Renvoie (min_to, max_to).
    fn bounds_continuous(ts: &TableState, seat: usize, bb: i64) -> (i64, i64) {
        let to_call = (ts.hand.current_bet - ts.hand.put_in_street[seat]).max(0);
        let pot = ts.hand.pot;

        let my_stack = ts.players[seat].stack;

        // borne min
        let min_to = if to_call == 0 {
            let base = ((pot as f32) * 0.25).round() as i64;
            base.max(1).min(my_stack) // on peut toujours donk-shove < bb si short
        } else {
            let cur = ts.hand.current_bet;
            let incr = ts.hand.last_raise_incr.max(bb);
            (cur + incr).min(ts.hand.put_in_street[seat] + my_stack)
        };

        // *** IMPORTANT *** : en NL, la borne max = tout mon stack (side pots si besoin)
        let max_to = ts.hand.put_in_street[seat] + my_stack;

        if my_stack <= 0 {
            return (0, 0);
        }
        (min_to.max(1).min(max_to), max_to)
    }

    #[allow(clippy::too_many_arguments)]
    fn dynamic_target_to_raw(
        eq: f32,
        pot: i64,
        to_call: i64,
        eff: i64,
        spr: f32,
        n_active: usize,
        street: Street,
        bb: i64,
        is_raise: bool,
        gap: f32,
        params: &SizingParams,
    ) -> i64 {
        if matches!(street, Street::Preflop) {
            let t = ((eq - 0.50) / 0.30).clamp(0.0, 1.0);
            let mut bb_mult =
                params.preflop_base_min_bb + t * (params.preflop_base_max_bb - params.preflop_base_min_bb);
            if n_active >= 3 {
                bb_mult *= 1.0 + 0.15 * (n_active as f32 - 2.0);
            }
            let mut tgt = (bb_mult * (bb as f32)).round() as i64;
            if is_raise && to_call > 0 {
                tgt += to_call;
            }
            return tgt.min(eff.max(bb));
        }

        let w = Self::sigmoid(params.k_sigmoid * gap);
        let mut frac = params.min_frac + w * (params.max_frac - params.min_frac);

        if street != Street::Preflop && spr.is_finite() {
            // plus de pression quand SPR est bas
            let spr_scale = if spr < 1.5 {
                1.60
            } else if spr < 3.0 {
                1.30
            } else if spr < 6.0 {
                1.05
            } else {
                0.90
            };
            frac *= spr_scale;
        }
        if n_active >= 3 {
            let extras = (n_active as f32 - 2.0).max(0.0);
            frac *= (1.0 - params.multiway_penalty).powf(extras);
        }
        frac *= match street {
            Street::Flop => params.street_mult_flop,
            Street::Turn => params.street_mult_turn,
            Street::River => params.street_mult_river,
            Street::Preflop => 1.0,
            Street::Showdown => 0.0,
        };
        frac *= (1.0 - params.risk_aversion).clamp(0.0, 1.0);

        let mut target = (frac * pot as f32).round() as i64;
        if is_raise && to_call > 0 {
            // relâche la contrainte min-raise-over-call
            let min_over = (params.min_raise_over_call_frac_of_pot * pot as f32).round() as i64;
            target = (target + to_call).max(to_call + min_over);
        }
        target.min(eff).max(bb.min(eff))
    }

    #[inline]
    fn enforce_low_spr_call_guard(ts: &TableState, seat: usize, bb: i64, gap: f32) -> Option<Action> {
        const LOW_SPR: f32 = 0.02;
        let to_call = (ts.hand.current_bet - ts.hand.put_in_street[seat]).max(0);
        let pot = ts.hand.pot;
        if to_call <= 0 || pot <= 0 {
            return None;
        }

        let my_stack = ts.players[seat].stack;
        let eff_vs = (0..ts.players.len())
            .filter(|&i| {
                i != seat
                    && !ts.players[i].sitting_out
                    && !ts.players[i].has_folded
                    && !ts.players[i].all_in
            })
            .map(|i| ts.players[i].stack)
            .fold(my_stack, |acc, s| acc.min(s));
        let eff = my_stack.min(eff_vs);
        let spr = if pot > 0 {
            (eff as f32) / (pot as f32)
        } else {
            f32::INFINITY
        };

        if to_call >= my_stack {
            return None;
        }
        if spr.is_finite() && spr <= LOW_SPR {
            if gap <= -0.10 {
                return Some(Action::Fold);
            }
            let incr = ts.hand.last_raise_incr;
            // Si la dernière "relance" n'atteint pas le min-raise, on n’a PAS le droit de sur-relancer.
            if incr < bb {
                // À SPR ~ 0, on se limite à call/fold.
                return Some(Action::Call(to_call));
            }

            let min_to = (ts.hand.current_bet + incr).min(eff);
            return Some(Action::RaiseTo(min_to));
        }
        None
    }

    pub fn select_continuous_action(
        &mut self,
        ts: &TableState,
        seat: usize,
        bb: i64,
        _rng: &mut PRNG,
    ) -> Action {
        let _obs = build_observation(ts, seat, bb);

        let me = &ts.players[seat];
        let hole2: [Card; 2] = match (me.hole[0], me.hole[1]) {
            (Some(c0), Some(c1)) => [c0, c1],
            _ => {
                let to_call = (ts.hand.current_bet - ts.hand.put_in_street[seat]).max(0);
                return if to_call == 0 {
                    Action::Check
                } else {
                    Action::Call(to_call)
                };
            }
        };

        let board: &[Card] = &ts.hand.board;
        let eq: f32 = estimate_equity_naive(hole2, board);

        let (n_active, to_call, pot, _eff, spr, street) = Self::context(ts, seat);

        let denom = pot.saturating_add(to_call);
        let pot_odds = if denom > 0 {
            (to_call as f32) / (denom as f32)
        } else {
            0.0
        };
        let gap = eq - pot_odds - self.margin;

        // ===== CASE: to_call == 0 =====
        if to_call == 0 {
            // seuil de bet en value/semi-value un peu plus bas
            if eq < 0.52 {
                self.last_eq = eq;
                self.last_pot_odds = 0.0;
                self.last_gap = eq - self.margin;
                self.last_target_bet = 0;
                self.last_pick = ACT_CHECK;
                return Action::Check;
            }
            let raw = Self::dynamic_target_to_raw(
                eq, pot, to_call, _eff, spr, n_active, street, bb,
                false, eq - self.margin, &self.params,
            );
            let (min_to, max_to) = Self::bounds_continuous(ts, seat, bb);
            if max_to <= 0 {
                self.last_target_bet = 0;
                self.last_pick = ACT_CHECK;
                self.last_eq = eq;
                self.last_pot_odds = 0.0;
                self.last_gap = eq - self.margin;
                return Action::Check;
            }
            let target_to = raw.clamp(min_to, max_to);
            if target_to <= 0 {
                self.last_target_bet = 0;
                self.last_pick = ACT_CHECK;
                self.last_eq = eq;
                self.last_pot_odds = 0.0;
                self.last_gap = eq - self.margin;
                return Action::Check;
            }
            self.last_target_bet = target_to;
            self.last_eq = eq;
            self.last_pot_odds = 0.0;
            self.last_gap = eq - self.margin;
            // (log uniquement; on n'a pas d'index BET dédié ici)
            self.last_pick = ACT_CHECK;
            return Action::Bet(target_to);
        }

        // ===== CASE: to_call > 0 =====
        if let Some(force_act) = Self::enforce_low_spr_call_guard(ts, seat, bb, gap) {
            self.last_eq = eq;
            self.last_pot_odds = pot_odds;
            self.last_gap = gap;
            self.last_target_bet = match force_act {
                Action::RaiseTo(v) | Action::Bet(v) => v,
                _ => 0,
            };
            self.last_pick = ACT_CALL;
            return force_act;
        }

        // Seuils par street (postflop un peu plus agressifs)
        let (fold_th, raise_th) = match street {
            Street::Flop  => (-0.02, 0.24),
            Street::Turn  => (-0.05, 0.22),
            Street::River => (-0.05, 0.22),
            _             => (-0.05, 0.28), // préflop
        };

        // BIAIS FLOP: spot neutre -> call pour progresser à la turn
        if street == Street::Flop && gap > -0.06 && gap < 0.06 {
            self.last_eq = eq; self.last_pot_odds = pot_odds; self.last_gap = gap;
            self.last_target_bet = 0; self.last_pick = ACT_CALL;
            return Action::Call(to_call);
        }

        if gap <= fold_th {
            self.last_eq = eq; self.last_pot_odds = pot_odds; self.last_gap = gap;
            self.last_target_bet = 0; self.last_pick = ACT_FOLD;
            return Action::Fold;
        }
        if gap < raise_th {
            self.last_eq = eq; self.last_pot_odds = pot_odds; self.last_gap = gap;
            self.last_target_bet = 0; self.last_pick = ACT_CALL;
            return Action::Call(to_call);
        }

        // ==== PRÉFLOP (CONTINU) : cap non-all-in si deep (SPR>1.5) ====
        if street == Street::Preflop {
            let (min_to, max_to) = Self::bounds_continuous(ts, seat, bb);
            let bucket = pos_bucket(ts, seat);

            // open / 3bet
            let mut target_to = if ts.hand.last_raise_incr <= bb {
                if bucket == PosBucket::BB {
                    0
                } else {
                    let open_bb = open_bb_for_bucket(bucket, eq, &self.params);
                    (open_bb * (bb as f32)).round() as i64
                }
            } else {
                let inc = ts.hand.last_raise_incr;
                let inc_bb = (inc as f32) / (bb as f32);
                let bump =
                    if n_active >= 3 { 0.5_f32.min((n_active as f32 - 2.0) * 0.25) } else { 0.0 };
                let base_mult = threebet_mult_for_bucket(inc_bb, bucket, bump);
                let mut t = to_call + ((inc as f32) * base_mult).round() as i64;

                let soft_cap_to = ts.hand.current_bet + 4 * inc;
                if t > soft_cap_to { t = soft_cap_to; }
                t
            };

            // cap non-all-in si deep
            let (_nact2, _tc2, _p2, eff2, spr2, _st2) = Self::context(ts, seat);
            if spr2 > Self::PREFLOP_SHOVE_SPR {
                let non_allin_cap = ts.hand.put_in_street[seat] + Self::PREFLOP_NONALLIN_CAP_BB * bb;
                target_to = target_to.min(non_allin_cap.min(eff2));
            }

            if max_to <= to_call || max_to <= 0 {
                self.last_target_bet = 0;
                self.last_eq = eq; self.last_pot_odds = pot_odds; self.last_gap = gap;
                self.last_pick = ACT_CALL;
                return Action::Call(to_call);
            }
            target_to = target_to.clamp(min_to, max_to);
            if target_to <= to_call || target_to <= 0 {
                self.last_target_bet = 0;
                self.last_eq = eq; self.last_pot_odds = pot_odds; self.last_gap = gap;
                self.last_pick = ACT_CALL;
                return Action::Call(to_call);
            }
            self.last_target_bet = target_to;
            self.last_eq = eq; self.last_pot_odds = pot_odds; self.last_gap = gap;
            self.last_pick = ACT_CALL;
            return Action::RaiseTo(target_to);
        }

        // Postflop raise continu
        let raw = Self::dynamic_target_to_raw(
            eq, pot, to_call, _eff, spr, n_active, street, bb,
            true, gap, &self.params,
        );
        let (min_to, max_to) = Self::bounds_continuous(ts, seat, bb);
        if max_to <= to_call || max_to <= 0 {
            self.last_target_bet = 0;
            self.last_pick = ACT_CALL;
            self.last_eq = eq; self.last_pot_odds = pot_odds; self.last_gap = gap;
            return Action::Call(to_call);
        }
        let target_to = raw.clamp(min_to, max_to);
        if target_to <= to_call || target_to <= 0 {
            self.last_target_bet = 0;
            self.last_pick = ACT_CALL;
            self.last_eq = eq; self.last_pot_odds = pot_odds; self.last_gap = gap;
            return Action::Call(to_call);
        }
        self.last_target_bet = target_to;
        self.last_eq = eq; self.last_pot_odds = pot_odds; self.last_gap = gap;
        self.last_pick = ACT_CALL;
        Action::RaiseTo(target_to)
    }

    pub fn select(&mut self, ts: &TableState, seat: usize, bb: i64, rng: &mut PRNG) -> usize {
        let obs = build_observation(ts, seat, bb);
        let me = &ts.players[seat];
        let hole2: [Card; 2] = match (me.hole[0], me.hole[1]) {
            (Some(c0), Some(c1)) => [c0, c1],
            _ => {
                let to_call: i64 = (ts.hand.current_bet - ts.hand.put_in_street[seat]).max(0);
                let pot: i64 = ts.hand.pot;
                return self.pick_action_pot_odds(&obs.action_space, to_call, pot, rng);
            }
        };
        let board: &[Card] = &ts.hand.board;
        let eq: f32 = estimate_equity_naive(hole2, board);
        let to_call: i64 = (ts.hand.current_bet - ts.hand.put_in_street[seat]).max(0);
        let pot: i64 = ts.hand.pot;
        self.decide_with_equity_dynamic(&obs, eq, to_call, pot, bb, ts, seat)
    }

    fn nearest_raise_or_bet_index(action_space: &[Action], target_to: i64) -> Option<usize> {
        let mut best_ix: Option<usize> = None;
        let mut best_diff: i64 = i64::MAX;
        for (i, act) in action_space.iter().enumerate() {
            match *act {
                Action::Bet(v) | Action::RaiseTo(v) => {
                    let d = (v - target_to).abs();
                    if d < best_diff {
                        best_diff = d;
                        best_ix = Some(i);
                    }
                }
                _ => {}
            }
        }
        best_ix
    }

    fn max_raise_or_bet_index(action_space: &[Action]) -> Option<usize> {
        let mut best: Option<(i64, usize)> = None; // (to, ix)
        for (i, act) in action_space.iter().enumerate() {
            if let Action::Bet(v) | Action::RaiseTo(v) = *act {
                match best {
                    None => best = Some((v, i)),
                    Some((cur, _)) if v > cur => best = Some((v, i)),
                    _ => {}
                }
            }
        }
        best.map(|(_, ix)| ix)
    }

    #[allow(clippy::too_many_arguments)]
    fn decide_with_equity_dynamic(
        &mut self,
        obs: &Observation,
        eq: f32,
        to_call: i64,
        pot: i64,
        bb: i64,
        ts: &TableState,
        seat: usize,
    ) -> usize {
        let denom = pot.saturating_add(to_call);
        let pot_odds = if denom > 0 { (to_call as f32) / (denom as f32) } else { 0.0 };
        let gap = eq - pot_odds - self.margin;

        let (n_active, _tc, _p, eff, spr, street) = Self::context(ts, seat);

        // CASE: to_call == 0
        if to_call == 0 {
            if eq < 0.52 {
                self.last_eq = eq; self.last_pot_odds = 0.0; self.last_gap = eq - self.margin;
                self.last_target_bet = 0; self.last_pick = ACT_CHECK;
                return ACT_CHECK;
            }
            let raw = Self::dynamic_target_to_raw(
                eq, pot, to_call, eff, spr, n_active, street, bb,
                false, eq - self.margin, &self.params,
            );
            let (min_to, max_to) = Self::bounds_continuous(ts, seat, bb);
            if max_to <= 0 {
                self.last_target_bet = 0;
                self.last_eq = eq; self.last_pot_odds = 0.0; self.last_gap = eq - self.margin;
                self.last_pick = ACT_CHECK;
                return ACT_CHECK;
            }
            let target_to = raw.clamp(min_to, max_to);
            if target_to <= 0 {
                self.last_target_bet = 0;
                self.last_eq = eq; self.last_pot_odds = 0.0; self.last_gap = eq - self.margin;
                self.last_pick = ACT_CHECK;
                return ACT_CHECK;
            }
            self.last_target_bet = target_to;
            self.last_eq = eq; self.last_pot_odds = 0.0; self.last_gap = eq - self.margin;
            if let Some(ix) = Self::nearest_raise_or_bet_index(&obs.action_space, target_to) {
                self.last_pick = ix; return ix;
            }
            if let Some(ix) = Self::max_raise_or_bet_index(&obs.action_space) {
                self.last_pick = ix; return ix;
            }
            self.last_pick = ACT_CHECK;
            return ACT_CHECK;
        }

        // Garde-fou SPR≈0
        if let Some(force_act) = Self::enforce_low_spr_call_guard(ts, seat, bb, gap) {
            match force_act {
                Action::RaiseTo(v) | Action::Bet(v) => {
                    if let Some(ix) = Self::nearest_raise_or_bet_index(&obs.action_space, v) {
                        self.last_eq = eq; self.last_pot_odds = pot_odds; self.last_gap = gap;
                        self.last_target_bet = v; self.last_pick = ix; return ix;
                    }
                    if let Some(ix) = Self::max_raise_or_bet_index(&obs.action_space) {
                        self.last_eq = eq; self.last_pot_odds = pot_odds; self.last_gap = gap;
                        self.last_target_bet = v; self.last_pick = ix; return ix;
                    }
                }
                Action::Fold => {
                    self.last_eq = eq; self.last_pot_odds = pot_odds; self.last_gap = gap;
                    self.last_target_bet = 0; self.last_pick = ACT_FOLD;
                    return ACT_FOLD;
                }
                _ => {}
            }
        }

        // ---- BIAIS FLOP unique : spot neutre -> CALL pour progresser
        if street == Street::Flop && to_call > 0 {
            if gap > -0.06 && gap < 0.06 {
                self.last_eq = eq; self.last_pot_odds = pot_odds; self.last_gap = gap;
                self.last_target_bet = 0; self.last_pick = ACT_CALL;
                return ACT_CALL;
            }
        }

        // Seuils par street (plus permissifs postflop)
        let (fold_th, raise_th) = match street {
            Street::Flop  => (-0.02, 0.24),
            Street::Turn  => (-0.05, 0.22),
            Street::River => (-0.05, 0.22),
            _             => (-0.05, 0.28),
        };

        // Portes FOLD/CALL/RAISE
        if gap <= fold_th {
            self.last_eq = eq; self.last_pot_odds = pot_odds; self.last_gap = gap;
            self.last_target_bet = 0; self.last_pick = ACT_FOLD;
            return ACT_FOLD;
        }
        if gap < raise_th {
            self.last_eq = eq; self.last_pot_odds = pot_odds; self.last_gap = gap;
            self.last_target_bet = 0; self.last_pick = ACT_CALL;
            return ACT_CALL;
        }

        // ==== PRÉFLOP (DISCRET) : cap non-all-in si deep (SPR>1.5) ====
        if street == Street::Preflop {
            let (min_to, max_to) = Self::bounds_continuous(ts, seat, bb);
            let bucket = pos_bucket(ts, seat);

            let mut target_to = if ts.hand.last_raise_incr <= bb {
                if bucket == PosBucket::BB {
                    0
                } else {
                    let open_bb = open_bb_for_bucket(bucket, eq, &self.params);
                    (open_bb * (bb as f32)).round() as i64
                }
            } else {
                let inc = ts.hand.last_raise_incr;
                let inc_bb = (inc as f32) / (bb as f32);
                let bump = if n_active >= 3 { 0.5_f32.min((n_active as f32 - 2.0) * 0.25) } else { 0.0 };
                let base_mult = threebet_mult_for_bucket(inc_bb, bucket, bump);
                let mut t = to_call + ((inc as f32) * base_mult).round() as i64;

                let soft_cap_to = ts.hand.current_bet + 4 * inc;
                if t > soft_cap_to { t = soft_cap_to; }
                t
            };

            // cap non-all-in si deep
            let (_nact2, _tc2, _p2, eff2, spr2, _st2) = Self::context(ts, seat);
            if spr2 > Self::PREFLOP_SHOVE_SPR {
                let non_allin_cap = ts.hand.put_in_street[seat] + Self::PREFLOP_NONALLIN_CAP_BB * bb;
                target_to = target_to.min(non_allin_cap.min(eff2));
            }

            if target_to > 0 {
                let target_to = target_to.clamp(min_to, max_to);
                if target_to <= 0 || target_to <= to_call {
                    self.last_target_bet = 0;
                    self.last_eq = eq; self.last_pot_odds = pot_odds; self.last_gap = gap;
                    self.last_pick = ACT_CALL;
                    return ACT_CALL;
                }
                self.last_target_bet = target_to;
                self.last_eq = eq; self.last_pot_odds = pot_odds; self.last_gap = gap;
                if let Some(ix) = Self::nearest_raise_or_bet_index(&obs.action_space, target_to) {
                    self.last_pick = ix; return ix;
                }
                if let Some(ix) = Self::max_raise_or_bet_index(&obs.action_space) {
                    self.last_pick = ix; return ix;
                }
            }
            self.last_pick = ACT_CALL;
            return ACT_CALL;
        }

        // Postflop raise -> projeter sur index
        let raw = Self::dynamic_target_to_raw(
            eq, pot, to_call, eff, spr, n_active, street, bb,
            true, gap, &self.params,
        );
        let (min_to, max_to) = Self::bounds_continuous(ts, seat, bb);
        if max_to <= to_call || max_to <= 0 {
            self.last_target_bet = 0;
            self.last_eq = eq; self.last_pot_odds = pot_odds; self.last_gap = gap;
            self.last_pick = ACT_CALL;
            return ACT_CALL;
        }
        let target_to = raw.clamp(min_to, max_to);
        if target_to <= to_call || target_to <= 0 {
            self.last_target_bet = 0;
            self.last_eq = eq; self.last_pot_odds = pot_odds; self.last_gap = gap;
            self.last_pick = ACT_CALL;
            return ACT_CALL;
        }
        self.last_target_bet = target_to;
        self.last_eq = eq; self.last_pot_odds = pot_odds; self.last_gap = gap;
        if let Some(ix) = Self::nearest_raise_or_bet_index(&obs.action_space, target_to) {
            self.last_pick = ix; return ix;
        }
        if let Some(ix) = Self::max_raise_or_bet_index(&obs.action_space) {
            self.last_pick = ix; return ix;
        }
        self.last_pick = ACT_CALL;
        ACT_CALL
    }

    pub fn pick_action_pot_odds(
        &mut self,
        _action_space: &[Action],
        to_call: i64,
        _pot: i64,
        _rng: &mut PRNG,
    ) -> usize {
        let pick = if to_call == 0 { ACT_CHECK } else { ACT_FOLD };
        self.last_eq = f32::NAN;
        self.last_pot_odds = f32::NAN;
        self.last_gap = f32::NAN;
        self.last_pick = pick;
        self.last_target_bet = 0;
        pick
    }
}
