use poker_sim::{
    actions::legal_actions_nl,
    obs::{build_observation, MAX_ACTIONS},
    rules::{NlStructure, Street},
    state::{TableState, Action},
    cards::{Card, Rank, Suit},
};

fn print_legals(tag: &str, acts: &[Action]) {
    println!("--- {tag} ---");
    for (i,a) in acts.iter().enumerate() {
        println!("  {i:02}: {a:?}");
    }
}

fn print_mask_and_actions(tag: &str, mask: &[u8], acts: &[Action]) {
    debug_assert_eq!(mask.len(), acts.len(), "mask/acts doivent avoir la même longueur");
    debug_assert_eq!(mask.len(), MAX_ACTIONS, "mask/acts doivent faire MAX_ACTIONS");

    let legal_idxs: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &b)| if b == 1 { Some(i) } else { None })
        .collect();

    println!("{tag}: legal_mask.len() = {}, MAX_ACTIONS = {}", mask.len(), MAX_ACTIONS);
    println!("  legal indices: {legal_idxs:?}");
    println!("  legal actions (mask index):");
    for i in legal_idxs {
        println!("    idx {:02} -> {:?}", i, acts[i]); // <-- clé: on lit acts[i], pas acts[k_local]
    }
}

fn make_ts(to_act: usize, current_bet: i64, put0: i64, put1: i64, street: Street) -> TableState {
    let players = vec![
        poker_sim::state::PlayerState {
            stack: 30_000, hole: [Some(Card{rank:Rank::Ace, suit:Suit::Spades}), Some(Card{rank:Rank::King, suit:Suit::Hearts})],
            has_folded:false, all_in:false, sitting_out:false
        },
        poker_sim::state::PlayerState {
            stack: 30_000, hole: [Some(Card{rank:Rank::Queen, suit:Suit::Clubs}), Some(Card{rank:Rank::Jack, suit:Suit::Diamonds})],
            has_folded:false, all_in:false, sitting_out:false
        },
    ];
    TableState{
        players,
        hand: poker_sim::state::HandState {
            dealer: 1,                // peu importe
            to_act,
            street,
            board: vec![],            // vide = préflop/turn sans board, OK
            pot: 0,
            put_in_street: vec![put0, put1],
            current_bet,
            last_raise_incr: 0,
            consecutive_checks: 0,
            total_contrib: vec![0,0],
        }
    }
}

fn main() {
    let rules = NlStructure { sb: 50, bb: 100 };

    // Cas A: to_call == 0  -> on doit VOIR Check dans les légales
    let ts_a = make_ts(0, /*current_bet*/ 0, /*put0*/ 0, /*put1*/ 0, Street::Preflop);
    let acts_a = legal_actions_nl(&ts_a, rules);
    print_legals("A) to_call = 0 (préflop, personne n'a misé) -> Check attendu", &acts_a);

    let obs_a = build_observation(&ts_a, /*seat*/ 0, rules.bb);
    print_mask_and_actions("Observation A", &obs_a.legal_mask, &obs_a.action_space);

    // Cas B: to_call > 0  -> pas de Check, mais Call(to_call)
    // Simule: vilain a misé 100 (BB), héros n'a rien mis -> to_call = 100
    let ts_b = make_ts(0, /*current_bet*/ 100, /*put0*/ 0, /*put1*/ 0, Street::Preflop);
    let acts_b = legal_actions_nl(&ts_b, rules);
    print_legals("B) to_call = 100 (préflop, mise adverse) -> Call attendu, pas de Check", &acts_b);

    let obs_b = build_observation(&ts_b, /*seat*/ 0, rules.bb);
    print_mask_and_actions("Observation B", &obs_b.legal_mask, &obs_b.action_space);

    // Assert rapides (panic si ça échoue)
    assert_eq!(obs_a.legal_mask.len(), MAX_ACTIONS);
    assert_eq!(obs_a.action_space.len(), MAX_ACTIONS);
    assert!(obs_a.legal_mask.contains(&1), "A: aucune action légale ?");
    assert!(acts_a.iter().any(|a| matches!(a, Action::Check)), "A: Check manquant !");

    assert!(acts_b.iter().any(|a| matches!(a, Action::Call(_))), "B: Call manquant !");
    assert!(!acts_b.iter().any(|a| matches!(a, Action::Check)), "B: Check ne devrait PAS être légal !");
}
