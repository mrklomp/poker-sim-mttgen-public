// src/bin/trace_mtt.rs
use clap::Parser;
use poker_sim::{
    rng::PRNG,
    deck::Deck,
    rules::{NlStructure, Street},
    state::TableState,
    engine::{start_hand_nl, step_action_nl, showdown},
    selfplay::{Agent, EpsGreedy},
    obs::build_observation,
};
use poker_sim::agents::equity_pot::EquityPotAgent;
use poker_sim::cards::{Card, Rank, Suit};

#[derive(Parser, Debug)]
#[command(name="trace_mtt", about="Trace verbeux d'un mini-tournoi NLHE pour visualiser les décisions")]
struct Args {
    #[arg(long, default_value_t=6)] players: usize,
    #[arg(long, default_value_t=30_000)] stack: i64,
    #[arg(long, default_value_t=100)] bb0: i64,
    #[arg(long, default_value_t=42)] seed: u64,
    /// Nombre de mains à tracer (arrêt possible avant si un seul joueur reste)
    #[arg(long, default_value_t=3)] hands: usize,
    /// Agent: "equity_pot" ou "eps"
    #[arg(long, default_value = "equity_pot")] agent: String,
}

fn fmt_card_s(c: Card) -> String {
    let r = match c.rank {
        Rank::Ace => "A", Rank::King => "K", Rank::Queen => "Q", Rank::Jack => "J",
        Rank::Ten => "T", Rank::Nine => "9", Rank::Eight => "8", Rank::Seven => "7",
        Rank::Six => "6", Rank::Five => "5", Rank::Four => "4", Rank::Three => "3", Rank::Two => "2",
    };
    let s = match c.suit {
        Suit::Spades => "s", Suit::Hearts => "h", Suit::Diamonds => "d", Suit::Clubs => "c",
    };
    format!("{r}{s}")
}
fn fmt_hole(ts: &TableState, seat: usize) -> String {
    let h = ts.players[seat].hole;
    match (h[0], h[1]) {
        (Some(a), Some(b)) => format!("{}{}", fmt_card_s(a), fmt_card_s(b)),
        (Some(a), None)    => format!("{}-", fmt_card_s(a)),
        (None, Some(b))    => format!("-{}", fmt_card_s(b)),
        _                  => "--".to_string(),
    }
}
fn fmt_board(ts: &TableState) -> String {
    if ts.hand.board.is_empty() { return "-".to_string(); }
    ts.hand.board.iter().map(|&c| fmt_card_s(c)).collect::<Vec<_>>().join(" ")
}
fn street_name(s: Street) -> &'static str {
    match s {
        Street::Preflop => "Preflop",
        Street::Flop    => "Flop",
        Street::Turn    => "Turn",
        Street::River   => "River",
        Street::Showdown=> "Showdown",
    }
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    let mut rng  = PRNG::from_seed(args.seed);
    let mut deck = Deck::standard();

    let use_equity = args.agent == "equity_pot";
    let mut eq_agent = if use_equity { Some(EquityPotAgent::new()) } else { None };
    let mut eps_agent = EpsGreedy::new(0.0); // pur greedy (pas d'exploration), juste pour la démo

    let n = args.players;
    let mut players = Vec::with_capacity(n);
    for _ in 0..n {
        players.push(poker_sim::state::PlayerState {
            stack: args.stack, hole: [None,None], has_folded:false, all_in:false, sitting_out:false
        });
    }
    let mut ts = TableState {
        players,
        hand: poker_sim::state::HandState {
            dealer: rng.gen_range_usize(0..n),
            to_act: 0,
            street: Street::Preflop,
            board: vec![],
            pot: 0,
            put_in_street: vec![0; n],
            current_bet: 0, last_raise_incr: 0, consecutive_checks: 0,
            total_contrib: vec![0; n],
        }
    };

    println!("== TRACE MTT ==");
    println!("players={n}, stack0={}, bb0={}", args.stack, args.bb0);
    println!("agent={}", if use_equity { "equity_pot" } else { "eps" });

    let mut hand_count = 0usize;
    'tourney: loop {
        if hand_count >= args.hands { break 'tourney; }
        // Fin anticipée si un seul joueur vivant
        let alive: Vec<usize> = (0..n).filter(|&i| !ts.players[i].sitting_out && ts.players[i].stack > 0).collect();
        if alive.len() <= 1 {
            println!("-- Tournoi terminé (1 joueur restant).");
            break 'tourney;
        }

        // Blinds fixes simples pour la démo
        let rules = NlStructure { sb: args.bb0/2, bb: args.bb0 };

        // Trouver un dealer valide
        while ts.players[ts.hand.dealer].sitting_out || ts.players[ts.hand.dealer].stack == 0 {
            ts.hand.dealer = (ts.hand.dealer + 1) % n;
        }
        // Reset main
        ts.hand.street = Street::Preflop;
        ts.hand.board.clear();
        ts.hand.pot = 0;
        ts.hand.put_in_street.fill(0);
        ts.hand.current_bet = 0;
        ts.hand.last_raise_incr = 0;
        ts.hand.consecutive_checks = 0;
        ts.hand.total_contrib.fill(0);
        for p in &mut ts.players {
            p.hole = [None,None]; p.has_folded=false; p.all_in=false;
        }

        // Deal + blinds
        deck.shuffle(&mut rng);
        start_hand_nl(&mut ts, &mut deck, rules);

        hand_count += 1;
        println!("\n=== Hand #{hand_count} (dealer seat {}) ===", ts.hand.dealer);

        // Actions
        for step in 0..4096 {
            if ts.hand.street == Street::Showdown { break; }
            let seat = ts.hand.to_act;
            if ts.players[seat].sitting_out || ts.players[seat].has_folded || ts.players[seat].all_in {
                ts.hand.to_act = (seat + 1) % n;
                continue;
            }

            let obs = build_observation(&ts, seat, rules.bb);
            if obs.action_space.is_empty() {
                println!("  [warn] aucune action légale (seat={seat}), skip");
                break;
            }

            let legals = &obs.action_space;

            // Choisir action (index local)
            let a_idx = if use_equity {
                let wanted_global = eq_agent.as_mut().unwrap().select(&ts, seat, rules.bb, &mut rng);
                // map global -> local
                let mut k_local = 0usize;
                let mut picked = 0usize;
                for (i, &b) in obs.legal_mask.iter().enumerate() {
                    if b == 1 {
                        if i == wanted_global { picked = k_local; break; }
                        k_local += 1;
                    }
                }
                picked
            } else {
                eps_agent.select(&obs, &mut rng)
            };

            let act = legals[a_idx];

            // Infos lisibles
            let street = street_name(ts.hand.street);
            let hole_s = fmt_hole(&ts, seat);
            let board_s = fmt_board(&ts);

            // pot & to_call (info rapide)
            let to_call = (ts.hand.current_bet - ts.hand.put_in_street[seat]).max(0);
            let pot = ts.hand.pot;

            if use_equity {
                let ag = eq_agent.as_ref().unwrap();
                println!(
                    "[{street:<7}] seat={seat} stack={:>6} to_call={:>5} pot={:>6} | hole={} board={:<14} | legals={} | pick={:?} | eq={:.3} po={:.3} gap={:.3}",
                    ts.players[seat].stack, to_call, pot, hole_s, board_s,
                    legals.len(),
                    act, ag.last_eq, ag.last_pot_odds, ag.last_gap
                );
            } else {
                println!(
                    "[{street:<7}] seat={seat} stack={:>6} to_call={:>5} pot={:>6} | hole={} board={:<14} | legals={} | pick={:?}",
                    ts.players[seat].stack, to_call, pot, hole_s, board_s,
                    legals.len(), act
                );
            }

            // Appliquer l'action
            step_action_nl(&mut ts, rules, &mut deck, act);

            // Si on vient de changer de street, imprime le board
            if (step == 0 || matches!(ts.hand.street, Street::Flop | Street::Turn | Street::River | Street::Showdown))
                && !ts.hand.board.is_empty()
            {
                println!("          -> Board now: {}", fmt_board(&ts));
            }
        }

        // -- Tenter d'avancer un peu si quelqu'un peut encore agir --
        if ts.hand.pot > 0 && ts.hand.street != Street::Showdown {
            // y a-t-il au moins un siège capable d'agir ?
            let mut any_actor = false;
            for i in 0..n {
                if !ts.players[i].sitting_out && !ts.players[i].has_folded && !ts.players[i].all_in {
                    any_actor = true;
                    break;
                }
            }

            if any_actor {
                // On essaie quelques "ticks" prudents pour poser flop/turn/river si possible
                use poker_sim::state::Action;
                let mut safety = 0usize;
                while ts.hand.street != Street::Showdown && ts.hand.board.len() < 5 && safety < 100 {
                    let before = (
                        ts.hand.street as u8,
                        ts.hand.board.len(),
                        ts.hand.to_act,
                        ts.hand.pot,
                    );

                    // Sauter jusqu'à trouver un siège capable d'agir (sinon, on casse)
                    let mut rotated = 0usize;
                    while rotated < n
                        && (ts.players[ts.hand.to_act].sitting_out
                            || ts.players[ts.hand.to_act].has_folded
                            || ts.players[ts.hand.to_act].all_in)
                    {
                        ts.hand.to_act = (ts.hand.to_act + 1) % n;
                        rotated += 1;
                    }
                    if rotated >= n {
                        break; // personne pour agir
                    }

                    // Une "impulsion" Check pour laisser le moteur avancer si possible
                    step_action_nl(&mut ts, rules, &mut deck, Action::Check);

                    let after = (
                        ts.hand.street as u8,
                        ts.hand.board.len(),
                        ts.hand.to_act,
                        ts.hand.pot,
                    );

                    if ts.hand.board.len() > before.1 {
                        println!("          -> Board now: {}", fmt_board(&ts));
                    }
                    if after == before {
                        break; // aucun progrès : on arrête les frais
                    }
                    safety += 1;
                }
            }
        }

        // -- Résolution du pot (fallback identique à mttgen) --
        if ts.hand.street == Street::Showdown && ts.hand.board.len() == 5 && ts.hand.pot > 0 {
            showdown(&mut ts);
        } else if ts.hand.street == Street::Showdown && ts.hand.pot > 0 {
            // garde-fou: Showdown sans 5 cartes
            if let Some(w) = (0..n).find(|&i| !ts.players[i].has_folded && !ts.players[i].sitting_out) {
                ts.players[w].stack += ts.hand.pot;
            }
            ts.hand.pot = 0;
        } else if ts.hand.pot > 0 {
            // personne ne peut agir et pas de Showdown → fallback mttgen : attribue le pot au
            // premier joueur vivant (équivalent au cas "tout le monde sauf un a fold")
            if let Some(w) = (0..n).find(|&i| !ts.players[i].has_folded && !ts.players[i].sitting_out) {
                ts.players[w].stack += ts.hand.pot;
            }
            ts.hand.pot = 0;
        }


        // Showdown et distribution du pot s'il en reste
        if ts.hand.street == Street::Showdown && ts.hand.board.len() == 5 && ts.hand.pot > 0 {
            showdown(&mut ts);
        } else if ts.hand.street == Street::Showdown && ts.hand.pot > 0 {
            if let Some(w) = (0..n).find(|&i| !ts.players[i].has_folded && !ts.players[i].sitting_out) {
                ts.players[w].stack += ts.hand.pot;
            }
            ts.hand.pot = 0;
        }

        // Affiche stacks de fin de main
        print!("-- Stacks fin de main: ");
        for i in 0..n {
            let flag = if ts.players[i].sitting_out { "(OUT)" } else { "" };
            print!("[s{i}={}{}] ", ts.players[i].stack, flag);
        }
        println!();

        // Avance dealer
        ts.hand.dealer = (ts.hand.dealer + 1) % n;
    }

    println!("\n== FIN TRACE ==");
    Ok(())
}
