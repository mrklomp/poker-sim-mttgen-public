// src/obs.rs
use crate::{state::TableState, rules::Street};
use crate::state::Action;

pub const ACT_FOLD:    usize = 0;
pub const ACT_CHECK:   usize = 1;
pub const ACT_CALL:    usize = 2;
pub const ACT_BET_S:   usize = 3;
pub const ACT_BET_M:   usize = 4;
pub const ACT_BET_L:   usize = 5;
pub const ACT_RAISE_S: usize = 6;
pub const ACT_RAISE_M: usize = 7;
pub const ACT_RAISE_L: usize = 8;
pub const MAX_ACTIONS: usize = 24;



#[derive(Clone, Debug)]
pub struct Observation {
    pub x: Vec<f32>,
    pub legal_mask: Vec<u8>,     // longueur FIXE = MAX_ACTIONS
    pub action_space: Vec<Action>, // longueur FIXE = MAX_ACTIONS (padded)
}

pub fn build_observation(ts: &TableState, seat: usize, bb: i64) -> Observation {
    // ---------- Features (identiques à ta version) ----------
    let mut x = vec![0.0; 5];
    let s_idx = match ts.hand.street {
        Street::Preflop=>0, Street::Flop=>1, Street::Turn=>2, Street::River=>3, Street::Showdown=>4
    };
    x[s_idx] = 1.0;

    let me = &ts.players[seat];
    x.push(me.stack as f32 / bb as f32);
    x.push(ts.hand.pot as f32 / bb as f32);
    let put_in = ts.hand.put_in_street[seat];
    let to_call = (ts.hand.current_bet - put_in).max(0);
    x.push(to_call as f32 / bb as f32);

    let mut board_ranks = vec![0.0f32; 13];
    for c in &ts.hand.board {
        let r = (c.rank as u8) as usize - 2;
        board_ranks[r] += 1.0;
    }
    x.extend(board_ranks);
    let mut hole_r = vec![0.0f32; 13];
    if let (Some(h0), Some(h1)) = (me.hole[0], me.hole[1]) {
        hole_r[(h0.rank as u8 - 2) as usize] += 1.0;
        hole_r[(h1.rank as u8 - 2) as usize] += 1.0;
    }
    x.extend(hole_r);

    // ---------- Mapping d’actions à indices fixes ----------
    let mut legal_mask = vec![0u8; MAX_ACTIONS];
    let mut action_space = vec![Action::Fold; MAX_ACTIONS]; // rempli/paddé

    // Quelques helpers poker
    let stack_left = me.stack; // stack restant
    let pot = ts.hand.pot;
    let cur_bet = ts.hand.current_bet;
    let last_inc = ts.hand.last_raise_incr.max(bb); // garde au moins BB
    let can_check = to_call == 0;
    let can_call  = to_call > 0 && stack_left > 0;

    // borne un montant à [min, stack_total]
    let stack_total_for_clamp = (stack_left + put_in).max(1);
    let clamp_to_stack = |amt: i64| amt.clamp(1, stack_total_for_clamp);

    // ---- Bets (si aucun bet en cours) ----
    // paliers simples : 1/3, 2/3, pot (>= bb), puis bornés au stack
    let min_bet = bb.max(1);
    let (bet_s, bet_m, bet_l, can_bet_s, can_bet_m, can_bet_l) = if cur_bet == 0 {
        let b_s = clamp_to_stack(((pot as f64 * 0.33).round() as i64).max(min_bet));
        let b_m = clamp_to_stack(((pot as f64 * 0.66).round() as i64).max(min_bet));
        let b_l = clamp_to_stack(pot.max(min_bet));

        let can_s = b_s > 0 && b_s <= stack_left;
        let can_m = b_m > 0 && b_m <= stack_left;
        let can_l = b_l > 0 && b_l <= stack_left;

        (b_s, b_m, b_l, can_s, can_m, can_l)
    } else {
        (0, 0, 0, false, false, false)
    };

    // ---- Raises (si un bet en cours) ----
    // paliers : min-raise, ~3x incrément, shove
    let (raise_s, raise_m, raise_l, can_rs, can_rm, can_rl) = if cur_bet > 0 {
        let min_raise_to = cur_bet + last_inc; // règle NLHE
        // un palier "moyen" un peu plus gros
        let raise_mid_to = cur_bet + (3 * last_inc);

        let r_s = clamp_to_stack(min_raise_to);
        let r_m = clamp_to_stack(raise_mid_to.max(min_raise_to));
        let r_l = clamp_to_stack(stack_left + put_in); // all-in → to=stack total

        let can_s = r_s > cur_bet && (r_s - put_in) <= stack_left;
        let can_m = r_m > cur_bet && (r_m - put_in) <= stack_left;
        let can_l = r_l > cur_bet && (r_l - put_in) <= stack_left;

        (r_s, r_m, r_l, can_s, can_m, can_l)
    } else {
        (0, 0, 0, false, false, false)
    };

    // 0: Fold (toujours possible tant qu’on n’est pas all-in)
    if !me.all_in {
        legal_mask[ACT_FOLD] = 1;
        action_space[ACT_FOLD] = Action::Fold;
    }

    // 1: Check (si to_call == 0)
    if can_check && !me.all_in {
        legal_mask[ACT_CHECK] = 1;
        action_space[ACT_CHECK] = Action::Check;
    }

    // 2: Call (si to_call > 0)
    if can_call && !me.all_in {
        let call_amt = to_call.min(stack_left + put_in);
        legal_mask[ACT_CALL] = 1;
        action_space[ACT_CALL] = Action::Call(call_amt);
    }

    if !me.all_in {
        // 3..5: Bets si aucun bet en cours
        if cur_bet == 0 {
            if can_bet_s {
                legal_mask[ACT_BET_S] = 1;
                action_space[ACT_BET_S] = Action::Bet(bet_s);
            }
            if can_bet_m {
                legal_mask[ACT_BET_M] = 1;
                action_space[ACT_BET_M] = Action::Bet(bet_m);
            }
            if can_bet_l {
                legal_mask[ACT_BET_L] = 1;
                action_space[ACT_BET_L] = Action::Bet(bet_l);
            }
        }

        // 6..8: Raises si un bet existe
        if cur_bet > 0 {
            if can_rs {
                legal_mask[ACT_RAISE_S] = 1;
                action_space[ACT_RAISE_S] = Action::RaiseTo(raise_s);
            }
            if can_rm {
                legal_mask[ACT_RAISE_M] = 1;
                action_space[ACT_RAISE_M] = Action::RaiseTo(raise_m);
            }
            if can_rl {
                legal_mask[ACT_RAISE_L] = 1;
                action_space[ACT_RAISE_L] = Action::RaiseTo(raise_l);
            }
        }
    }

    // Sanity checks
    debug_assert_eq!(legal_mask.len(), MAX_ACTIONS, "mask len");
    debug_assert_eq!(action_space.len(), MAX_ACTIONS, "action_space len");
    debug_assert!(legal_mask.contains(&1), "aucune action légale");

    Observation { x, legal_mask, action_space }
}
