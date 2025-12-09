// src/bin/test_equity_agent.rs
use poker_sim::{
    state::{TableState, PlayerState, HandState},
    rules::NlStructure,
};
use poker_sim::rules::Street;
use poker_sim::rng::PRNG;
use poker_sim::agents::EquityPotAgent;
use poker_sim::actions::legal_actions_nl;


fn main() {
    let n = 6usize;
    let mut ts = TableState {
        players: (0..n).map(|_| PlayerState {
            stack: 10_000, hole: [None,None], has_folded:false, all_in:false, sitting_out:false
        }).collect(),
        hand: HandState {
            dealer: 0, to_act: 1, street: Street::Flop, board: vec![],
            pot: 900, put_in_street: vec![0;n], current_bet: 300, last_raise_incr: 300, consecutive_checks:0,
            total_contrib: vec![0;n],
        }
    };
    // Héro au siège 1
    use poker_sim::cards::{Card, Rank::*, Suit::*};
    ts.players[1].hole = [Some(Card{rank:Ace,suit:Spades}), Some(Card{rank:Ace,suit:Hearts})];
    // Flop
    ts.hand.board = vec![
        Card{rank:King, suit:Clubs},
        Card{rank:Seven, suit:Spades},
        Card{rank:Two, suit:Diamonds},
    ];

    let rules = NlStructure{ sb:50, bb:100 };
    let mut rng = PRNG::from_seed(42);
    let mut agent = EquityPotAgent::new();agent.mc_samples = 2000;

    let legals = legal_actions_nl(&ts, rules);
    println!("Legals: {legals:?}");

    let k = agent.select(&ts, 1, rules.bb, &mut rng);
    println!("Chosen: {:?}", legals[k]);
}
