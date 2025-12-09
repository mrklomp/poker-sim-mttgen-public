use crate::deck::Deck;
use crate::rules::{Street, NlStructure};
use crate::state::{TableState, Action};
use crate::eval::{best_rank, HandRank};
use crate::pot_manager::build_side_pots;

fn next_seat(ts: &TableState, s: usize) -> usize { (s + 1) % ts.players.len() }

fn next_active(ts: &TableState, mut s: usize) -> usize {
    let n = ts.players.len();
    for _ in 0..n {
        s = (s + 1) % n;
        let p = &ts.players[s];
        if !p.has_folded && !p.all_in && !p.sitting_out { return s; }
    }
    s
}

fn reset_street(ts: &mut TableState) {
    ts.hand.put_in_street.fill(0);
    ts.hand.current_bet = 0;
    ts.hand.last_raise_incr = 0;
    ts.hand.consecutive_checks = 0;
}

pub fn start_hand_nl(ts: &mut TableState, deck: &mut Deck, rules: NlStructure) {
    let n = ts.players.len();
    ts.hand.street = Street::Preflop;
    ts.hand.board.clear();
    ts.hand.pot = 0;
    ts.hand.put_in_street = vec![0; n];
    ts.hand.total_contrib = vec![0; n];
    ts.hand.current_bet = 0;
    ts.hand.last_raise_incr = 0;
    ts.hand.consecutive_checks = 0;

    for p in &mut ts.players {
        p.hole = [None, None];
        p.has_folded = false;
        p.all_in = false;
    }

    // Blinds
    let sb = next_seat(ts, ts.hand.dealer);
    let bb = next_seat(ts, sb);

    let mut post = |seat: usize, amt: i64| {
        let pay = amt.min(ts.players[seat].stack);
        ts.players[seat].stack -= pay;
        ts.hand.pot += pay;
        ts.hand.put_in_street[seat] += pay;
        ts.hand.total_contrib[seat] += pay;
        if ts.players[seat].stack == 0 { ts.players[seat].all_in = true; }
    };
    post(sb, rules.sb);
    post(bb, rules.bb);
    ts.hand.current_bet = rules.bb;
    ts.hand.last_raise_incr = rules.bb;

    // Préflop: UTG = après BB
    ts.hand.to_act = next_active(ts, bb);

    // Deal 2 cartes à tous les joueurs assis
    for _ in 0..2 {
        for seat in 0..n {
            if ts.players[seat].sitting_out { continue; }
            let c = deck.deal();
            let s = &mut ts.players[seat];
            if s.hole[0].is_none() { s.hole[0] = Some(c); } else { s.hole[1] = Some(c); }
        }
    }
}

fn everyone_settled_or_allin(ts: &TableState) -> bool {
    // Tous les joueurs encore "vivants" ont égalisé la mise (ou sont all-in)
    let mut max_put = 0;
    for (i, p) in ts.players.iter().enumerate() {
        if !p.has_folded && !p.sitting_out { max_put = max_put.max(ts.hand.put_in_street[i]); }
    }
    for (i, p) in ts.players.iter().enumerate() {
        if p.has_folded || p.sitting_out { continue; }
        if !p.all_in && ts.hand.put_in_street[i] != max_put { return false; }
    }
    true
}

fn deal_next_board_cards(ts: &mut TableState, deck: &mut Deck) {
    match ts.hand.street {
        Street::Preflop => { ts.hand.street = Street::Flop;  ts.hand.board.extend([deck.deal(),deck.deal(),deck.deal()]); }
        Street::Flop    => { ts.hand.street = Street::Turn;  ts.hand.board.push(deck.deal()); }
        Street::Turn    => { ts.hand.street = Street::River; ts.hand.board.push(deck.deal()); }
        Street::River | Street::Showdown => { ts.hand.street = Street::Showdown; }
    }
}

fn next_street(ts: &mut TableState, deck: &mut Deck) {
    reset_street(ts);
    // Postflop: premier actif à gauche du bouton
    ts.hand.to_act = next_active(ts, ts.hand.dealer);
    deal_next_board_cards(ts, deck);
}

pub fn step_action_nl(ts: &mut TableState, rules: NlStructure, deck: &mut Deck, act: Action) {
    use Action::*;
    let seat = ts.hand.to_act;
    if ts.hand.street == Street::Showdown { return; }
    if ts.players[seat].has_folded || ts.players[seat].all_in || ts.players[seat].sitting_out {
        ts.hand.to_act = next_active(ts, seat);
        return;
    }

    match act {
        Fold => {
            ts.players[seat].has_folded = true;
            // S'il ne reste qu'un joueur non-fold/non-sitout -> il prend le pot tout de suite.
            let alive = ts.players.iter().enumerate()
                .filter(|(_,p)| !p.has_folded && !p.sitting_out)
                .map(|(i,_)| i).collect::<Vec<_>>();
            if alive.len() == 1 {
                let w = alive[0];
                ts.players[w].stack += ts.hand.pot;
                ts.hand.pot = 0;
                ts.hand.street = Street::Showdown;
            } else {
                ts.hand.to_act = next_active(ts, seat);
            }
        }
        Check => {
            // Tourne à l’actif suivant ; si tout le monde check → street suivante
            let next = next_active(ts, seat);
            // Heuristique simple: si le prochain à parler est avant un agresseur inexistant et que tout le monde est à current_bet, on avance
            ts.hand.to_act = next;
            // On teste la condition "tous ont égalisé" pour avancer sur check/check...check.
            if everyone_settled_or_allin(ts) {
                if ts.hand.street == Street::River { ts.hand.street = Street::Showdown; }
                else { next_street(ts, deck); }
            }
        }
        Call(mut amt) => {
            let need = (ts.hand.current_bet - ts.hand.put_in_street[seat]).max(0);
            amt = amt.min(need).min(ts.players[seat].stack);
            ts.players[seat].stack -= amt;
            ts.hand.pot += amt;
            ts.hand.put_in_street[seat] += amt;
            ts.hand.total_contrib[seat] += amt;
            if ts.players[seat].stack == 0 { ts.players[seat].all_in = true; }
            if everyone_settled_or_allin(ts) {
                if ts.hand.street == Street::River { ts.hand.street = Street::Showdown; }
                else { next_street(ts, deck); }
            } else {
                ts.hand.to_act = next_active(ts, seat);
            }
        }
        Bet(to_total) => {
            let curr = ts.hand.put_in_street[seat];
            let min_total = curr + rules.bb;
            let target = to_total.max(min_total).min(curr + ts.players[seat].stack);
            let add = target - curr;
            if add > 0 {
                ts.players[seat].stack -= add;
                ts.hand.pot += add;
                ts.hand.put_in_street[seat] = target;
                ts.hand.total_contrib[seat] += add;
                ts.hand.last_raise_incr = target - ts.hand.current_bet;
                ts.hand.current_bet = target;
                if ts.players[seat].stack == 0 { ts.players[seat].all_in = true; }
            }
            ts.hand.to_act = next_active(ts, seat);
        }
        RaiseTo(to_total) => {
            let curr = ts.hand.put_in_street[seat];
            let min_raise_to = ts.hand.current_bet + ts.hand.last_raise_incr.max(rules.bb);
            let target_cap = curr + ts.players[seat].stack;
            let target = to_total.max(min_raise_to).min(target_cap);
            let add = target - curr;
            if add > 0 {
                ts.players[seat].stack -= add;
                ts.hand.pot += add;
                ts.hand.put_in_street[seat] = target;
                ts.hand.total_contrib[seat] += add;
                ts.hand.last_raise_incr = (target - ts.hand.current_bet).max(rules.bb);
                ts.hand.current_bet = target;
                if ts.players[seat].stack == 0 { ts.players[seat].all_in = true; }
            }
            ts.hand.to_act = next_active(ts, seat);
        }
    }
}

pub fn showdown(ts: &mut TableState) {
    use std::collections::HashMap;
    if ts.hand.board.len() < 5 { ts.hand.street = Street::Showdown; return; }

    let n = ts.players.len();
    let mut eligible_base = vec![false; n];
    for (i, el) in eligible_base.iter_mut().enumerate().take(n) {
        *el = !ts.players[i].has_folded && !ts.players[i].sitting_out;
    }


    let mut pots = build_side_pots(&ts.hand.total_contrib, &eligible_base);

    let b = &ts.hand.board;
    let board5 = [b[0], b[1], b[2], b[3], b[4]];
    let mut rank_cache: HashMap<usize, HandRank> = HashMap::new();
    for (i, _) in eligible_base.iter().enumerate().take(n) {
        if !eligible_base[i] { continue; }
        let h0 = ts.players[i].hole[0].unwrap();
        let h1 = ts.players[i].hole[1].unwrap();
        let seven = [h0, h1, board5[0], board5[1], board5[2], board5[3], board5[4]];
        rank_cache.insert(i, best_rank(&seven));
    }

    for pot in pots.drain(..) {
        let mut best = None;
        let mut winners: Vec<usize> = Vec::new();
        for &seat in &pot.eligible {
            if !eligible_base[seat] { continue; }
            let r = rank_cache[&seat];
            if let Some(br) = best {
                if r > br { best = Some(r); winners.clear(); winners.push(seat); }
                else if r == br { winners.push(seat); }
            } else {
                best = Some(r); winners.push(seat);
            }
        }
        if winners.is_empty() { continue; }
        let share = pot.amount / (winners.len() as i64);
        for &w in &winners { ts.players[w].stack += share; }
        let rem = pot.amount - share * (winners.len() as i64);
        if rem > 0 { ts.players[winners[0]].stack += rem; }
        ts.hand.pot -= pot.amount;
    }

    if ts.hand.pot > 0 {
        // sécurité (arrondis)
        let mut best = None; let mut win = None;
        for i in 0..n {
            if !eligible_base[i] { continue; }
            let r = rank_cache[&i];
            if best.is_none_or(|br| r > br) { best = Some(r); win = Some(i); }
        }
        if let Some(w) = win { ts.players[w].stack += ts.hand.pot; }
        ts.hand.pot = 0;
    }
    ts.hand.street = Street::Showdown;
}
