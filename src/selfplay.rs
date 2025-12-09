use crate::{rng::PRNG, deck::Deck, rules::{Street, NlStructure}, state::{TableState, PlayerState}};
use crate::engine::{start_hand_nl, step_action_nl, showdown};
use crate::actions::legal_actions_nl;
use crate::obs::Observation;

// --- Agent trait ---
pub trait Agent {
    fn select(&mut self, obs: &Observation, rng: &mut PRNG) -> usize; // retourne l'index dans action_space
}

// --- Agent epsilon-greedy uniforme (bootstrap) ---
pub struct EpsGreedy { pub eps: f32 }
impl EpsGreedy { pub fn new(eps: f32) -> Self { Self { eps } } }

impl Agent for EpsGreedy {
    fn select(&mut self, obs: &Observation, rng: &mut PRNG) -> usize {
        // on travaille en index LOCAL sur action_space
        let len = obs.action_space.len();

        match len {
            0 => 0, // rien de légal -> valeur inoffensive
            1 => 0, // une seule action locale -> index 0
            _ => {
                // exploration epsilon
                let explore = rng.gen_range_usize(0..10_000) < (self.eps * 10_000.0) as usize;
                if explore {
                    rng.gen_range_usize(0..len)
                } else {
                    // greedy trivial pour l’instant (première action locale)
                    0
                }
            }
        }
    }
}



// === HU simple (héritage) ===
pub fn play_match(seed: u64, hands: usize) -> i64 {
    let mut rng = PRNG::from_seed(seed);
    let mut deck = Deck::standard();
    let rules = NlStructure { sb: 50, bb: 100 };

    let n = 2;
    let mut players = Vec::with_capacity(n);
    for _ in 0..n {
        players.push(PlayerState { stack: 100_000, hole: [None,None], has_folded: false, all_in: false, sitting_out: false });
    }
    let mut ts = TableState {
        players,
        hand: crate::state::HandState {
            dealer: 0, to_act: 0, street: Street::Preflop, board: vec![], pot: 0,
            put_in_street: vec![0; n], current_bet: 0, last_raise_incr: 0, consecutive_checks: 0,
            total_contrib: vec![0; n],
        }
    };

    for h in 0..hands {
        deck.shuffle(&mut rng);
        ts.hand.dealer = h % n;

        start_hand_nl(&mut ts, &mut deck, rules);

        for _ in 0..1024 {
            if ts.hand.street == Street::Showdown { break; }
            let legals = legal_actions_nl(&ts, rules);
            if legals.is_empty() { break; }
            let idx = if legals.len() <= 1 { 0 } else { rng.gen_range_usize(0..legals.len()) };
            let act = legals[idx];
            step_action_nl(&mut ts, rules, &mut deck, act);
        }

        if ts.hand.street == Street::Showdown && ts.hand.pot > 0 && ts.hand.board.len() == 5 {
            showdown(&mut ts);
        }
    }
    ts.players[0].stack - ts.players[1].stack
}

// === Tournoi 9-max avec élimination jusqu’au dernier ===
pub fn run_tournament_9max(seed: u64, stacks: i64) -> usize {
    let mut rng = PRNG::from_seed(seed);
    let mut deck = Deck::standard();
    let rules = NlStructure { sb: 50, bb: 100 };

    let n = 9;
    let mut players = Vec::with_capacity(n);
    for _ in 0..n {
        players.push(PlayerState { stack: stacks, hole: [None,None], has_folded: false, all_in: false, sitting_out: false });
    }
    let mut ts = TableState {
        players,
        hand: crate::state::HandState {
            dealer: 0, to_act: 0, street: Street::Preflop, board: vec![], pot: 0,
            put_in_street: vec![0; n], current_bet: 0, last_raise_incr: 0, consecutive_checks: 0,
            total_contrib: vec![0; n],
        }
    };

    let mut hands_played: u64 = 0;
    loop {
        let alive: Vec<usize> = (0..n).filter(|&i| !ts.players[i].sitting_out && ts.players[i].stack > 0).collect();
        if alive.len() <= 1 {
            return alive.first().copied().unwrap_or(0);
        }

        deck.shuffle(&mut rng);

        // Avance le bouton jusqu'à un siège actif
        while ts.players[ts.hand.dealer].sitting_out || ts.players[ts.hand.dealer].stack == 0 {
            ts.hand.dealer = (ts.hand.dealer + 1) % n;
        }

        start_hand_nl(&mut ts, &mut deck, rules);

        for _ in 0..4096 {
            if ts.hand.street == Street::Showdown { break; }
            let seat = ts.hand.to_act;
            if ts.players[seat].sitting_out || ts.players[seat].stack == 0 || ts.players[seat].has_folded || ts.players[seat].all_in {
                ts.hand.to_act = (seat + 1) % n;
                continue;
            }
            let legals = legal_actions_nl(&ts, rules);
            if legals.is_empty() { break; }
            let idx = if legals.len() <= 1 { 0 } else { rng.gen_range_usize(0..legals.len()) };
            let act = legals[idx];
            step_action_nl(&mut ts, rules, &mut deck, act);
        }

        if ts.hand.board.len() == 5 && ts.hand.pot > 0 && ts.hand.street == Street::Showdown {
            showdown(&mut ts);
        } else if ts.hand.street == Street::Showdown && ts.hand.pot > 0 {
            if let Some(w) = (0..n).find(|&i| !ts.players[i].has_folded && !ts.players[i].sitting_out) {
                ts.players[w].stack += ts.hand.pot;
            }
            ts.hand.pot = 0;
        }

        // Élimine les bustos
        for i in 0..n {
            if ts.players[i].stack <= 0 { ts.players[i].stack = 0; ts.players[i].sitting_out = true; }
        }

        ts.hand.dealer = (ts.hand.dealer + 1) % n;
        hands_played += 1;
        if hands_played > 2_000_000 { return 0; } // garde-fou
    }
}
