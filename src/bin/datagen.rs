// src/bin/datagen.rs
use clap::Parser;
use poker_sim::{
    rng::PRNG,
    deck::Deck,
    rules::{NlStructure, Street},
    state::TableState,
    engine::{start_hand_nl, step_action_nl, showdown},
    selfplay::{Agent, EpsGreedy},
    obs::build_observation,
    simlog::{SimLogger, TransitionRow},
};
use std::time::Instant;

#[derive(Parser, Debug)]
struct Args {
    #[arg(long, default_value_t = 6)]
    players: usize,
    #[arg(long, default_value_t = 100_000)]
    stack: i64,
    #[arg(long, default_value_t = 50_000)]
    decisions: usize,
    #[arg(long, default_value_t = 100)]
    bb: i64,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value = "transitions.ndjson")]
    out: String,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    eprintln!("cwd = {}", std::env::current_dir()?.display());
    eprintln!("writing to: {}", args.out);

    let rules = NlStructure { sb: args.bb / 2, bb: args.bb };
    let mut rng = PRNG::from_seed(args.seed);
    let mut deck = Deck::standard();
    let n = args.players;

    // Table
    let mut players = Vec::with_capacity(n);
    for _ in 0..n {
        players.push(poker_sim::state::PlayerState {
            stack: args.stack,
            hole: [None, None],
            has_folded: false,
            all_in: false,
            sitting_out: false,
        });
    }
    let mut ts = TableState {
        players,
        hand: poker_sim::state::HandState {
            dealer: 0,
            to_act: 0,
            street: Street::Preflop,
            board: vec![],
            pot: 0,
            put_in_street: vec![0; n],
            current_bet: 0,
            last_raise_incr: 0,
            consecutive_checks: 0,
            total_contrib: vec![0; n],
        },
    };

    let mut agent = EpsGreedy::new(0.2);
    let mut logger = SimLogger::new(&args.out)?;
    let t0 = Instant::now();
    let mut hand_id: u64 = 0;
    let mut logged = 0usize;

    while logged < args.decisions {
        // === GARDE ≥ 2 JOUEURS ACTIFS (AUTO-REBUY) ===
        let alive: Vec<usize> = (0..n)
            .filter(|&i| !ts.players[i].sitting_out && ts.players[i].stack > 0)
            .collect();

        if alive.len() < 2 {
            // Rebuy/reset pour la génération de données
            for p in &mut ts.players {
                p.stack = args.stack;
                p.sitting_out = false;
                p.has_folded = false;
                p.all_in = false;
                p.hole = [None, None];
            }
            // Reset complet de l'état de main
            ts.hand.street = Street::Preflop;
            ts.hand.board.clear();
            ts.hand.pot = 0;
            ts.hand.put_in_street.fill(0);
            ts.hand.total_contrib.fill(0);
            ts.hand.current_bet = 0;
            ts.hand.last_raise_incr = 0;
            ts.hand.consecutive_checks = 0;
            // Randomise le bouton pour éviter un biais d’ouverture
            ts.hand.dealer = rng.gen_range_usize(0..n);
            eprintln!("rebuy: table reset (trop peu de joueurs actifs), dealer={}", ts.hand.dealer);
        }

        deck.shuffle(&mut rng);

        // Avance dealer à un siège actif
        while ts.players[ts.hand.dealer].sitting_out || ts.players[ts.hand.dealer].stack == 0 {
            ts.hand.dealer = (ts.hand.dealer + 1) % n;
        }
        start_hand_nl(&mut ts, &mut deck, rules);

        // Boucle d'actions par main
        let mut decisions_this_hand = 0usize;

        for _ in 0..2048 {
            if ts.hand.street == Street::Showdown {
                break;
            }

            let seat = ts.hand.to_act;
            if ts.players[seat].sitting_out || ts.players[seat].has_folded || ts.players[seat].all_in {
                ts.hand.to_act = (seat + 1) % n;
                continue;
            }

            // Observation + actions légales
            let obs = build_observation(&ts, seat, args.bb);
            let legals = &obs.action_space;
            if legals.is_empty() {
                break;
            }

            // Choix de l'agent
            let a_idx = agent.select(&obs, &mut rng);
            let act = legals[a_idx];

            // Log de la décision (reward/terminal = 0/false pour l’instant)
            logger.log_row(&TransitionRow {
                hand_id,
                seat,
                obs: &obs.x,
                legal_mask: &obs.legal_mask,
                action_index: a_idx,
                action_human: format!("{act:?}"),
                reward: 0.0,
                terminal: false,
            })?;
            logged += 1;
            decisions_this_hand += 1;

            // Flush + progress périodiques
            if logged % 5000 == 0 {
                logger.flush()?;
                eprintln!("progress: {} / {} decisions (elapsed {:?})", logged, args.decisions, t0.elapsed());
            }
            if logged >= args.decisions {
                break;
            }

            // Applique l'action
            step_action_nl(&mut ts, rules, &mut deck, act);
        }

        // Si une main n’a produit aucune décision, on force la sortie propre
        if decisions_this_hand == 0 && ts.hand.pot > 0 {
                if ts.hand.board.len() == 5 {
                    showdown(&mut ts);
                } else if let Some(w) =
                    (0..n).find(|&i| !ts.players[i].has_folded && !ts.players[i].sitting_out)
                {
                    ts.players[w].stack += ts.hand.pot;
                }
                ts.hand.pot = 0;
            }
        

        // Résolution de la main (attribue pot)
        if ts.hand.street == Street::Showdown && ts.hand.board.len() == 5 && ts.hand.pot > 0 {
            showdown(&mut ts);
        } else if ts.hand.street == Street::Showdown && ts.hand.pot > 0 {
            if let Some(w) = (0..n).find(|&i| !ts.players[i].has_folded && !ts.players[i].sitting_out)
            {
                ts.players[w].stack += ts.hand.pot;
            }
            ts.hand.pot = 0;
        }

        // bustos → sitout
        for i in 0..n {
            if ts.players[i].stack <= 0 {
                ts.players[i].stack = 0;
                ts.players[i].sitting_out = true;
            }
        }

        ts.hand.dealer = (ts.hand.dealer + 1) % n;
        hand_id += 1;
    }

    logger.flush()?;
    eprintln!("Écrit {} décisions dans {}", logged, args.out);
    Ok(())
}
