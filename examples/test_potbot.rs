// src/bin/test_potbot.rs
use poker_sim::{
    state::{TableState, PlayerState, HandState},
    rules::NlStructure,
};
use poker_sim::rules::Street;
use poker_sim::agents::PotOddsAgent;         // le type de l’agent pot odds
use poker_sim::obs::build_observation;       // la fonction d’observation


fn main() {
    // Table minimaliste 2 joueurs
    let mut ts = TableState {
        players: vec![
            PlayerState { stack: 30000, hole: [None,None], has_folded:false, all_in:false, sitting_out:false },
            PlayerState { stack: 30000, hole: [None,None], has_folded:false, all_in:false, sitting_out:false },
        ],
        hand: HandState {
            dealer: 0,
            to_act: 0,
            street: Street::Preflop,
            board: vec![],
            pot: 0,
            put_in_street: vec![0,0],
            current_bet: 0,
            last_raise_incr: 0,
            consecutive_checks: 0,
            total_contrib: vec![0,0],
        }
    };

    let rules = NlStructure { sb: 50, bb: 100 };

    let agent = PotOddsAgent::new(0.25); // seuil 25%

    // Cas A: to_call = 0 -> Check attendu
    {
        ts.hand.to_act = 0;
        ts.hand.current_bet = 0;
        ts.hand.put_in_street = vec![0,0];
        ts.hand.pot = 150; // SB+BB par ex.

        let obs = build_observation(&ts, 0, rules.bb);
        let a_idx = agent.select(&obs);
        println!("Case A (to_call=0): {:?}", obs.action_space[a_idx]);
    }

    // Cas B: to_call = 100, pot=500 -> pot_odds = 100/600 ≈ 16.7% -> Call si seuil 25%
    {
        ts.hand.to_act = 0;
        ts.hand.current_bet = 200;      // BB + open 100 ?
        ts.hand.put_in_street = vec![100,200]; // Hero (seat 0) a déjà posté BB=100
        ts.hand.pot = 500;

        let obs = build_observation(&ts, 0, rules.bb);
        let a_idx = agent.select(&obs);
        println!("Case B (to_call=100, pot=500): {:?}", obs.action_space[a_idx]);
    }

    // Cas C: to_call = 1000, pot=1000 -> pot_odds = 50% > 25% -> Fold attendu
    {
        ts.hand.to_act = 0;
        ts.hand.current_bet = 1100;
        ts.hand.put_in_street = vec![100,1100];
        ts.hand.pot = 1000;

        let obs = build_observation(&ts, 0, rules.bb);
        let a_idx = agent.select(&obs);
        println!("Case C (to_call=1000, pot=1000): {:?}", obs.action_space[a_idx]);
    }
}
