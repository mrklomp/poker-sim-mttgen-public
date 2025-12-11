#![warn(dead_code, unused_imports, unused)]

use clap::Parser;
use poker_sim::{
    rng::PRNG,
    deck::Deck,
    rules::{NlStructure, Street},
    state::{TableState, Action},
    engine::{start_hand_nl, step_action_nl, showdown},
    selfplay::{Agent, EpsGreedy},
    obs::build_observation,
    simlog::{SimLogger, TransitionRow},
};
use poker_sim::nfsp::{NDJsonLogger, SLRow, RLRow};
use poker_sim::agents::equity_pot::EquityPotAgent;
use poker_sim::cards::{Card, Rank, Suit};
use rand::{Rng as _, SeedableRng};
use rand_chacha::ChaCha20Rng;

#[cfg(feature = "onnx")]
use poker_sim::onnx_agent::OnnxPolicy;

#[derive(Parser, Debug)]
#[command(name="mttgen", about="Génère des transitions MTT (6-max/9-max) avec niveaux et ICM terminal")]
pub struct Args {
    // ── Paramètres généraux ──────────────────────────────────────────────────
    #[arg(long, default_value_t = 9)]
    pub players: usize,
    #[arg(long, default_value_t = 30_000)]
    pub stack: i64,
    #[arg(long, default_value_t = 200_000)]
    pub decisions: usize,
    #[arg(long, default_value_t = 100)]
    pub bb0: i64,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,

    /// Agent principal: "eps" (epsilon-greedy local) ou "equity_pot"
    #[arg(long, value_name = "NAME", default_value = "eps")]
    pub agent: String,

    // ── Rebalance intégré (writer-side) ───────────────────────────────────────
    /// Cible de proportion postflop (flop+turn+river) dans la sortie NDJSON (0.20 = 20%).
    /// Mettre 0.0 pour désactiver le downsample du préflop.
    #[arg(long, value_name = "T", default_value_t = 0.20)]
    pub target_postflop: f32,

    /// Lissage EMA (non utilisé ici, gardé pour compat)
    #[arg(long, value_name = "ALPHA", default_value_t = 0.001)]
    pub rebalance_alpha: f32,

    /// Graine RNG pour le tirage aléatoire des lignes préflop conservées.
    #[arg(long, value_name = "SEED", default_value_t = 42)]
    pub rebalance_seed: u64,

    // ── ε-greedy ─────────────────────────────────────────────────────────────
    #[arg(long, default_value_t = 0.05)]
    pub eps: f32,
    /// Epsilon préflop (surclasse --eps global si fourni).
    #[arg(long, value_name = "EPS_PRE")]
    pub eps_pre: Option<f32>,
    /// Epsilon postflop (surclasse --eps global si fourni).
    #[arg(long, value_name = "EPS_POST")]
    pub eps_post: Option<f32>,

    // ── NFSP: mix AVG / BR ───────────────────────────────────────────────────
    /// Proportion d’actions jouées par BR (0..1).
    #[arg(long, default_value_t = 0.10)]
    pub eta: f32,

    /// Modèle AVG ONNX (chemin fichier). Mettre "" pour désactiver.
    #[arg(long, value_name = "FILE", default_value = "avg_policy.onnx")]
    pub avg: String,

    /// Modèle BR ONNX (chemin fichier). Mettre "" pour désactiver.
    #[arg(long, value_name = "FILE", default_value = "br_policy.onnx")]
    pub br: String,

    /// Température AVG (1.0 neutre).
    #[arg(long = "temp-avg", default_value_t = 1.0)]
    pub temp_avg: f32,

    /// Température BR (1.0 neutre).
    #[arg(long = "temp-br", default_value_t = 1.0)]
    pub temp_br: f32,

    /// Décision groupée côté BR (fold/check/call vs somme des raises).
    #[arg(long = "group-br", default_value_t = true)]
    pub group_br: bool,

    /// Boost multiplicatif appliqué à la masse "raise" (côté décision BR).
    #[arg(long = "raise-boost", default_value_t = 1.0)]
    pub raise_boost: f32,

    /// Marge add-on que la masse "raise" doit dépasser pour être choisie (côté décision BR).
    #[arg(long = "raise-margin", default_value_t = 0.02)]
    pub raise_margin: f32,

    // ── Fichiers de sortie ───────────────────────────────────────────────────
    #[arg(long, value_name = "FILE", default_value = "transitions_mtt.ndjson")]
    pub out: String,
    #[arg(long, value_name = "FILE", default_value = "nfsp_sl.ndjson")]
    pub sl_out: String,
    #[arg(long, value_name = "FILE", default_value = "nfsp_rl.ndjson")]
    pub rl_out: String,

    // ── Structure MTT ────────────────────────────────────────────────────────
    #[arg(long = "level-hands", default_value_t = 50)]
    pub level_hands: usize,
    #[arg(long, default_value_t = 0.125)]
    pub ante_bb: f64,
    #[arg(long, value_name = "R1,R2,...", default_value = "0.5,0.3,0.2")]
    pub payouts: String,
    #[arg(long, default_value_t = 2000)]
    pub icm_samples: usize,
    #[arg(long, default_value_t = 5000)]
    pub flush_interval: usize,
    /// 0 = illimité
    #[arg(long, value_name = "N", default_value_t = 0)]
    pub max_tourney_hands: usize,

    // ── Switchs de vitesse (tests) ───────────────────────────────────────────
    #[arg(long, default_value_t = false)]
    pub no_human: bool,
    #[arg(long, default_value_t = false)]
    pub no_rl_sl: bool,
    #[arg(long, default_value_t = false)]
    pub no_bc: bool,

    /// Mode actions continues (bet/raiseTo d'un montant libre) pour l'agent equity_pot
    #[arg(long, default_value_t = false)]
    pub continuous: bool,

    // ── Contrôle des coûts de l'agent equity ─────────────────────────────────
    /// 0 = heuristique rapide ; >0 = MC léger postflop (capé à 500)
    #[arg(long, default_value_t = 0)]
    pub eq_mc_samples: usize,

    /// Preset des sizings pour l’agent equity_pot: "default" | "conservative" | "realistic"
    #[arg(long, value_name = "PRESET", default_value = "default")]
    pub eq_preset: String,

    /// Affiche des timings par décision (obs/select/step)
    #[arg(long, default_value_t = false)]
    pub profile: bool,
}

#[derive(Clone, Copy)]
struct Level { sb: i64, bb: i64, ante: i64, hands: usize }

// ============ Utils mapping actions =========================================

/// map “global index” (position dans le mask) → index **local** (sur les 1 du mask)
fn global_to_local(legal_mask: &[u8], wanted_global: usize) -> Option<usize> {
    let mut k_local = 0usize;
    for (i, &b) in legal_mask.iter().enumerate() {
        if b == 1 {
            if i == wanted_global { return Some(k_local); }
            k_local += 1;
        }
    }
    None
}

/// map index **local** (dans les 1 du mask) → “global index” (position dans le mask)
fn local_to_global(legal_mask: &[u8], wanted_local: usize) -> Option<usize> {
    let mut k_local = 0usize;
    for (i, &b) in legal_mask.iter().enumerate() {
        if b == 1 {
            if k_local == wanted_local { return Some(i); }
            k_local += 1;
        }
    }
    None
}

#[inline]
fn rand_local_ix_among_legals(rng: &mut PRNG, legal_mask: &[u8]) -> usize {
    let legal_count = legal_mask.iter().filter(|&&b| b == 1).count();
    match legal_count {
        0 | 1 => 0,
        _ => rng.gen_range_usize(0..legal_count),
    }
}

/// Détecte la street via le one-hot au début de l'observation (0..3 ; ignore showdown).
fn street_from_obs(obs: &[f32]) -> Street {
    let n = obs.len().min(4);
    if n == 0 { return Street::Preflop; }
    let mut best = 0usize;
    for i in 1..n {
        if obs[i] > obs[best] { best = i; }
    }
    match best {
        0 => Street::Preflop,
        1 => Street::Flop,
        2 => Street::Turn,
        3 => Street::River,
        _ => Street::Preflop,
    }
}

/// Projette un montant cible (to) sur l'index **global** (position dans mask) du Bet/RaiseTo le plus proche.
fn nearest_global_for_action(
    legals: &[Action],
    target_to: i64
) -> usize {
    let mut best_ix: Option<usize> = None;
    let mut best_diff: i64 = i64::MAX;
    for (i, act) in legals.iter().enumerate() {
        match *act {
            Action::Bet(v) | Action::RaiseTo(v) => {
                let d = (v - target_to).abs();
                if d < best_diff { best_diff = d; best_ix = Some(i); }
            }
            _ => {}
        }
    }
    best_ix.unwrap_or(0)
}

// ============ Levels / ICM ===================================================

fn build_levels(bb0: i64, ante_ratio: f64, hands_per_level: usize) -> Vec<Level> {
    let mults = [1.0, 1.3, 1.7, 2.2, 3.0, 4.0, 5.5, 7.5, 10.0, 13.0, 17.0, 22.0, 30.0];
    mults.iter().map(|m| {
        let bb = ((bb0 as f64) * m).round() as i64;
        let sb = (bb/2).max(1);
        let ante = ((bb as f64) * ante_ratio).round() as i64;
        Level { sb, bb, ante, hands: hands_per_level }
    }).collect()
}

fn parse_payouts(csv: &str) -> Vec<f64> {
    let mut v: Vec<f64> = csv.split(',').filter_map(|s| s.trim().parse::<f64>().ok()).collect();
    let sum: f64 = v.iter().sum();
    if sum > 0.0 { for x in &mut v { *x /= sum; } }
    v
}

fn icm_equity_mc(stacks: &[i64], payouts: &[f64], samples: usize) -> Vec<f64> {
    let n = stacks.len();
    let mut rng = rand_chacha::ChaCha20Rng::from_seed([7u8; 32]);
    let mut ev = vec![0.0f64; n];

    for _ in 0..samples {
        let mut alive: Vec<(usize, f64)> = stacks.iter().enumerate()
            .map(|(i, &s)| (i, (s.max(0) as f64).max(1.0)))
            .collect();
        let mut order: Vec<usize> = Vec::with_capacity(n);
        while !alive.is_empty() {
            let sumw: f64 = alive.iter().map(|(_, w)| *w).sum();
            let mut r = rng.gen::<f64>() * sumw;
            let mut pick = 0usize;
            for (k, &(_, w)) in alive.iter().enumerate() {
                if r <= w { pick = k; break; }
                r -= w;
            }
            let (who, _) = alive.remove(pick);
            order.push(who);
        }
        order.reverse();
        for (pos, &player) in order.iter().enumerate() {
            if pos < payouts.len() { ev[player] += payouts[pos]; }
        }
    }
    for x in &mut ev { *x /= samples as f64; }
    ev
}

fn post_antes(ts: &mut TableState, ante: i64) {
    if ante <= 0 { return; }
    let n = ts.players.len();
    for seat in 0..n {
        if ts.players[seat].sitting_out || ts.players[seat].stack <= 0 { continue; }
        let pay = ante.min(ts.players[seat].stack);
        ts.players[seat].stack -= pay;
        ts.hand.pot += pay;
        ts.hand.total_contrib[seat] += pay;
        if ts.players[seat].stack == 0 { ts.players[seat].all_in = true; }
    }
}

// ============ Pretty print cartes (logs) =====================================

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

// ============ Rebalance controller ===========================================

struct RebalanceCtrl {
    target_post: f64,   // T (0..1)
    warmup_p: f64,      // proba de garder préflop tant qu'aucun postflop écrit
    written_pre: u64,   // préflop gardés
    written_post: u64,  // postflop écrits
    rng: ChaCha20Rng,
    disabled: bool,
}

impl RebalanceCtrl {
    fn new(target_postflop: f32, _alpha_unused: f32, seed: u64) -> Self {
        let t = target_postflop.clamp(0.0, 0.9999) as f64;
        Self {
            target_post: t,
            warmup_p: if t > 0.0 { 0.1 } else { 1.0 }, // 10% préflop avant 1er post
            written_pre: 0,
            written_post: 0,
            rng: ChaCha20Rng::seed_from_u64(seed),
            disabled: t <= 0.0,
        }
    }

    /// Retourne vrai si on écrit la ligne. Toujours garder postflop ; préflop selon cible.
    fn should_write(&mut self, street: Street) -> bool {
        if self.disabled { return true; }

        // 1) Toujours écrire postflop (Flop/Turn/River) et incrémenter le compteur
        if matches!(street, Street::Flop | Street::Turn | Street::River) {
            self.written_post += 1;
            return true;
        }

        // 2) Préflop : si aucun post encore écrit, warmup probabiliste
        if self.written_post == 0 {
            let keep = self.rng.gen::<f64>() < self.warmup_p;
            if keep { self.written_pre += 1; }
            return keep;
        }

        // 3) Cible exacte : pre_keep <= post * (1/T - 1)
        let desired_pre_max = (self.written_post as f64) * (1.0 / self.target_post - 1.0);
        if (self.written_pre as f64) < desired_pre_max {
            self.written_pre += 1;
            true
        } else {
            false
        }
    }

    #[allow(dead_code)]
    fn debug_ratio(&self) -> f64 {
        let pre = self.written_pre as f64;
        let post = self.written_post as f64;
        if pre + post == 0.0 { 0.0 } else { post / (pre + post) }
    }
}

// ============ Main ============================================================

fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    // Prépare fichiers
    if let Some(parent) = std::path::Path::new(&args.out).parent() {
        std::fs::create_dir_all(parent)?;
    }
    let _touch = std::fs::File::create(&args.out)?; // crée/tronque le fichier même avec --no-bc

    #[cfg(feature = "onnx")]
    let mut avg_pol: Option<OnnxPolicy> = if !args.avg.is_empty() {
        let mut p = OnnxPolicy::new(&args.avg)?; p.temp = args.temp_avg; Some(p)
    } else { None };
    #[cfg(feature = "onnx")]
    let mut br_pol: Option<OnnxPolicy> = if !args.br.is_empty() {
        let mut p = OnnxPolicy::new(&args.br)?;
        p.set_temp(args.temp_br);
        p.set_group_decision(args.group_br);
        p.set_raise_boost(args.raise_boost);
        p.set_raise_margin(args.raise_margin);
        Some(p)
    } else {
        None
    };

    eprintln!("cwd = {}", std::env::current_dir()?.display());
    eprintln!("writing to: {}", args.out);

    let payouts = parse_payouts(&args.payouts);
    let levels = build_levels(args.bb0, args.ante_bb, args.level_hands);

    let mut logger   = if args.no_bc     { None } else { Some(SimLogger::new(&args.out)?) };
    let mut sl_logger= if args.no_rl_sl  { None } else { Some(NDJsonLogger::create(&args.sl_out)?) };
    let mut rl_logger= if args.no_rl_sl  { None } else { Some(NDJsonLogger::create(&args.rl_out)?) };

    let mut rng  = PRNG::from_seed(args.seed);
    let mut deck = Deck::standard();

    // Rebalance « writer-side »
    let mut rebalance = RebalanceCtrl::new(args.target_postflop, args.rebalance_alpha, args.rebalance_seed);

    // Epsilon effectif par street
    let eps_global = args.eps;
    let eps_pre  = args.eps_pre.unwrap_or(eps_global);
    let eps_post = args.eps_post.unwrap_or(eps_global);

    let use_equity_agent = args.agent == "equity_pot";
    let mut equity_agent = if use_equity_agent {
        let mut a = EquityPotAgent::new();
        a.mc_samples = args.eq_mc_samples;
        match args.eq_preset.as_str() {
            "realistic" => a.apply_realistic_preset(),
            "conservative" | "value" | "value_first" => a.apply_conservative_preset(),
            _ => {}
        }
        Some(a)
    } else { None };

    let mut tourney_id: u64 = 0;
    let mut logged = 0usize;

    while logged < args.decisions {
        tourney_id += 1;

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

        let mut level_ix = 0usize;
        let mut hands_in_level: usize = 0;
        let mut hand_id: u64 = 0;
        let mut hands_played_in_tourney: usize = 0;
        let mut agent_eps = EpsGreedy::new(0.2);

        'tourney: loop {
            let alive: Vec<usize> = (0..n).filter(|&i| !ts.players[i].sitting_out && ts.players[i].stack > 0).collect();
            if alive.len() <= 1 { break 'tourney; }

            let lvl = levels[level_ix.min(levels.len()-1)];
            let rules = NlStructure { sb: lvl.sb, bb: lvl.bb };

            deck.shuffle(&mut rng);
            while ts.players[ts.hand.dealer].sitting_out || ts.players[ts.hand.dealer].stack == 0 {
                ts.hand.dealer = (ts.hand.dealer + 1) % n;
            }
            // reset main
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

            start_hand_nl(&mut ts, &mut deck, rules);
            post_antes(&mut ts, lvl.ante);

            // actions
            for _ in 0..4096 {
                if ts.hand.street == Street::Showdown { break; }
                let seat = ts.hand.to_act;
                if ts.players[seat].sitting_out || ts.players[seat].has_folded || ts.players[seat].all_in {
                    ts.hand.to_act = (seat + 1) % n; continue;
                }

                // --- profiling: obs
                let t0 = std::time::Instant::now();
                let obs = build_observation(&ts, seat, rules.bb);
                let t_obs = t0.elapsed();

                let legals = &obs.action_space;
                if legals.is_empty() { break; }

                // epsilon **par street**
                let st_for_eps = street_from_obs(&obs.x);
                let eps_eff = match st_for_eps {
                    Street::Preflop => eps_pre,
                    Street::Flop | Street::Turn | Street::River | Street::Showdown => eps_post,
                };

                // ===================== SÉLECTION =====================
                let t1 = std::time::Instant::now();

                // Décide qui agit dans le slot BR (NFSP): proportion args.eta, indépendant de ONNX
                let acted_by_br = rand_index(&mut rng, 10_000) < (args.eta * 10_000.0) as usize;

                let act_and_global: (Action, usize) = {
                    if use_equity_agent && args.continuous {
                        // === MODE CONTINU (EquityPot calcule un montant libre) ===
                        let a = equity_agent.as_mut().unwrap()
                            .select_continuous_action(&ts, seat, rules.bb, &mut rng);

                        // Projection **en index global** (position dans mask)
                        let target_to = match a { Action::Bet(v) | Action::RaiseTo(v) => v, _ => 0 };
                        let gix = nearest_global_for_action(&obs.action_space, target_to);
                        (a, gix)
                    } else {
                        // === MODE DISCRET ===
                        #[cfg(feature = "onnx")]
                        {
                            if use_equity_agent {
                                let wanted_global = equity_agent.as_mut().unwrap().select(&ts, seat, rules.bb, &mut rng);
                                (legals[wanted_global], wanted_global)
                            } else {
                                if acted_by_br {
                                    if let Some(ref mut pol) = br_pol {
                                        let explore = rand_index(&mut rng, 10_000) < (eps_eff * 10_000.0) as usize;
                                        let local = if explore {
                                            rand_local_ix_among_legals(&mut rng, &obs.legal_mask)
                                        } else {
                                            pol.select(&obs, &mut rng) // retourne un **local**
                                        };
                                        let g = local_to_global(&obs.legal_mask, local).unwrap_or(0);
                                        (legals[g], g)
                                    } else {
                                        // Pas de modèle BR chargé : fallback epsilon-greedy
                                        let explore = rand_index(&mut rng, 10_000) < (eps_eff * 10_000.0) as usize;
                                        let local = if explore {
                                            rand_local_ix_among_legals(&mut rng, &obs.legal_mask)
                                        } else {
                                            agent_eps.select(&obs, &mut rng) // local
                                        };
                                        let g = local_to_global(&obs.legal_mask, local).unwrap_or(0);
                                        (legals[g], g)
                                    }
                                } else {
                                    if let Some(ref mut pol) = avg_pol {
                                        let explore = rand_index(&mut rng, 10_000) < (eps_eff * 10_000.0) as usize;
                                        let local = if explore {
                                            rand_local_ix_among_legals(&mut rng, &obs.legal_mask)
                                        } else {
                                            pol.select(&obs, &mut rng) // local
                                        };
                                        let g = local_to_global(&obs.legal_mask, local).unwrap_or(0);
                                        (legals[g], g)
                                    } else {
                                        // Pas de modèle AVG : fallback epsilon-greedy
                                        let explore = rand_index(&mut rng, 10_000) < (eps_eff * 10_000.0) as usize;
                                        let local = if explore {
                                            rand_local_ix_among_legals(&mut rng, &obs.legal_mask)
                                        } else {
                                            agent_eps.select(&obs, &mut rng) // local
                                        };
                                        let g = local_to_global(&obs.legal_mask, local).unwrap_or(0);
                                        (legals[g], g)
                                    }
                                }
                            }
                        }
                        #[cfg(not(feature = "onnx"))]
                        {
                            if use_equity_agent {
                                let wanted_global = equity_agent.as_mut().unwrap().select(&ts, seat, rules.bb, &mut rng);
                                (legals[wanted_global], wanted_global)
                            } else {
                                // IMPORTANT: même sans ONNX, on respecte eta pour marquer le slot BR
                                if acted_by_br {
                                    // “BR slot”: utiliser epsilon-greedy comme placeholder de BR
                                    let explore = rand_index(&mut rng, 10_000) < (eps_eff * 10_000.0) as usize;
                                    let local = if explore {
                                        rand_local_ix_among_legals(&mut rng, &obs.legal_mask)
                                    } else {
                                        agent_eps.select(&obs, &mut rng) // local
                                    };
                                    let g = local_to_global(&obs.legal_mask, local).unwrap_or(0);
                                    (legals[g], g)
                                } else {
                                    // “AVG slot”: epsilon-greedy fallback si pas de modèle AVG
                                    let explore = rand_index(&mut rng, 10_000) < (eps_eff * 10_000.0) as usize;
                                    let local = if explore {
                                        rand_local_ix_among_legals(&mut rng, &obs.legal_mask)
                                    } else {
                                        agent_eps.select(&obs, &mut rng) // local
                                    };
                                    let g = local_to_global(&obs.legal_mask, local).unwrap_or(0);
                                    (legals[g], g)
                                }
                            }
                        }
                    }
                };
                let t_sel = t1.elapsed();

                let (act, global_idx) = act_and_global;

                // capture obs/mask (pour logs potentiels)
                let obs_t  = obs.x.clone();
                let mask_t = obs.legal_mask.clone();

                // STEP
                let t2 = std::time::Instant::now();
                step_action_nl(&mut ts, rules, &mut deck, act);
                let t_step = t2.elapsed();

                if args.profile {
                    eprintln!("[prof] obs={t_obs:?} select={t_sel:?} step={t_step:?}");
                }

                // Rebala nce (writer-side)
                let st_for_log = street_from_obs(&obs_t);
                let write_this = rebalance.should_write(st_for_log);

                if write_this {
                    // NFSP logs
                    if !args.no_rl_sl {
                        if acted_by_br {
                            if let Some(ref mut rl) = rl_logger {
                                let next = build_observation(&ts, seat, rules.bb);
                                rl.append(&RLRow {
                                    tourney_id, hand_id, seat,
                                    obs: obs_t.clone(), legal_mask: mask_t.clone(),
                                    action_index: global_idx,
                                    reward: 0.0, done: false,
                                    next_obs: next.x,
                                    next_legal_mask: next.legal_mask,
                                })?;
                            }
                        } else if let Some(ref mut sl) = sl_logger {
                            sl.append(&SLRow {
                                obs: obs_t.clone(), legal_mask: mask_t.clone(), action_index: global_idx
                            })?;
                        }
                    }

                    // BC (facultatif)
                    if !args.no_bc {
                        // Tags compacts pour tri post-hoc
                        let st_tag = match ts.hand.street {
                            Street::Preflop => "Preflop",
                            Street::Flop    => "Flop",
                            Street::Turn    => "Turn",
                            Street::River   => "River",
                            Street::Showdown=> "SD",
                        };

                        // #actifs
                        let n_active = (0..ts.players.len())
                            .filter(|&i| !ts.players[i].sitting_out && !ts.players[i].has_folded && !ts.players[i].all_in)
                            .count();

                        // SPR courant (stack effectif vs pot)
                        let seat_eff_vs = (0..ts.players.len())
                            .filter(|&i| i != seat && !ts.players[i].sitting_out && !ts.players[i].has_folded)
                            .map(|i| ts.players[i].stack)
                            .min()
                            .unwrap_or(ts.players[seat].stack);
                        let eff = ts.players[seat].stack.min(seat_eff_vs);
                        let spr = if ts.hand.pot > 0 { (eff as f32) / (ts.hand.pot as f32) } else { f32::INFINITY };

                        let lri = ts.hand.last_raise_incr;

                        // cartes pour logs
                        let hole_s  = fmt_hole(&ts, seat);
                        let board_s = fmt_board(&ts);

                        let action_human = if !args.no_human && use_equity_agent {
                            if let Some(ref ag) = equity_agent {
                                if ag.last_eq.is_finite() && ag.last_pot_odds.is_finite() && ag.last_gap.is_finite() {
                                    format!(
                                        "{:?} | st={} | eq={:.3} po={:.3} gap={:.3} target={} spr={:.2} active={} lri={} hole={} board={}",
                                        act, st_tag, ag.last_eq, ag.last_pot_odds, ag.last_gap,
                                        ag.last_target_bet, spr, n_active, lri, hole_s, board_s
                                    )
                                } else {
                                    format!(
                                        "{:?} | st={} | eq=NA po=NA gap=NA hole={} board={}",
                                        act, st_tag, hole_s, board_s
                                    )
                                }
                            } else {
                                format!("{act:?} | st={st_tag} hole={hole_s} board={board_s}")
                            }
                        } else {
                            String::new()
                        };

                        if let Some(ref mut bc) = logger {
                            bc.log_row(&TransitionRow {
                                tourney_id,
                                hand_id,
                                seat,
                                obs: &obs.x,
                                legal_mask: &obs.legal_mask,
                                action_index: global_idx,
                                action_human,
                                reward: 0.0,
                                terminal: false,
                            })?;
                        }
                    }

                    logged += 1;

                    if logged % args.flush_interval == 0 {
                        if let Some(ref mut bc) = logger    { bc.flush()?; }
                        if let Some(ref mut sl) = sl_logger { sl.flush()?; }
                        if let Some(ref mut rl) = rl_logger { rl.flush()?; }
                        eprintln!("[MTT] progress {} / {}", logged, args.decisions);
                    }

                    if logged >= args.decisions { break 'tourney; }
                }
            }

            // résolution pot
            if ts.hand.street == Street::Showdown && ts.hand.board.len() == 5 && ts.hand.pot > 0 {
                showdown(&mut ts);
            } else if ts.hand.street == Street::Showdown && ts.hand.pot > 0 {
                if let Some(w) = (0..n).find(|&i| !ts.players[i].has_folded && !ts.players[i].sitting_out) {
                    ts.players[w].stack += ts.hand.pot;
                }
                ts.hand.pot = 0;
            }

            // éliminations
            for i in 0..n {
                if !ts.players[i].sitting_out && ts.players[i].stack <= 0 {
                    ts.players[i].stack = 0;
                    ts.players[i].sitting_out = true;
                }
            }

            // passage de niveau (FIX)
            let lvl = levels[level_ix.min(levels.len()-1)];
            hands_in_level += 1;
            if hands_in_level >= lvl.hands {
                hands_in_level = 0;
                level_ix += 1;
            }

            // Compte la main terminée
            hands_played_in_tourney += 1;

            // CAP tournois pour éviter les marathons
            if args.max_tourney_hands > 0 && hands_played_in_tourney >= args.max_tourney_hands {
                // Payout ICM sur stacks actuels (coupe-circuit "tourney cap")
                let stacks_all: Vec<i64> = (0..args.players).map(|i| ts.players[i].stack).collect();
                let ev = icm_equity_mc(&stacks_all, &payouts, args.icm_samples);

                for seat in 0..args.players {
                    if !args.no_bc {
                        if let Some(ref mut bc) = logger {
                            bc.log_row(&TransitionRow {
                                tourney_id,
                                hand_id: u64::MAX,
                                seat,
                                obs: &[],
                                legal_mask: &[],
                                action_index: 0,
                                action_human: "TERMINAL/ICM (cap)".to_string(),
                                reward: ev[seat] as f32,
                                terminal: true,
                            })?;
                        }
                    }
                    if !args.no_rl_sl {
                        if let Some(ref mut rl) = rl_logger {
                            rl.append(&RLRow {
                                tourney_id, hand_id: u64::MAX, seat,
                                obs: vec![], legal_mask: vec![],
                                action_index: 0, reward: ev[seat] as f32,
                                done: true, next_obs: vec![], next_legal_mask: vec![],
                            })?;
                        }
                    }
                }

                // Flush immédiat pour que ça se voie sur disque
                if let Some(ref mut bc) = logger    { bc.flush()?; }
                if let Some(ref mut sl) = sl_logger { sl.flush()?; }
                if let Some(ref mut rl) = rl_logger { rl.flush()?; }

                break 'tourney;
            }

            ts.hand.dealer = (ts.hand.dealer + 1) % n;
            hand_id += 1;
        } // fin tournoi

        // payoff ICM (si fin de tournoi)
        let alive_final: Vec<usize> = (0..args.players)
            .filter(|&i| !ts.players[i].sitting_out && ts.players[i].stack > 0)
            .collect();

        if alive_final.len() == 1 {
            let stacks_all: Vec<i64> = (0..args.players).map(|i| ts.players[i].stack).collect();
            let ev = icm_equity_mc(&stacks_all, &payouts, args.icm_samples);

            for (seat, _) in ev.iter().enumerate().take(args.players) {
                if !args.no_bc {
                    if let Some(ref mut bc) = logger {
                        bc.log_row(&TransitionRow {
                            tourney_id,
                            hand_id: u64::MAX,
                            seat,
                            obs: &[],
                            legal_mask: &[],
                            action_index: 0,
                            action_human: "TERMINAL/ICM".to_string(),
                            reward: ev[seat] as f32,
                            terminal: true,
                        })?;
                    }
                }
                if !args.no_rl_sl {
                    if let Some(ref mut rl) = rl_logger {
                        rl.append(&RLRow {
                            tourney_id, hand_id: u64::MAX, seat,
                            obs: vec![], legal_mask: vec![],
                            action_index: 0, reward: ev[seat] as f32,
                            done: true, next_obs: vec![], next_legal_mask: vec![],
                        })?;
                    }
                }
            }
        }

        if let Some(ref mut bc) = logger { bc.flush()?; }
        if let Some(ref mut sl) = sl_logger { sl.flush()?; }
        if let Some(ref mut rl) = rl_logger { rl.flush()?; }
    } // while

    eprintln!("MTT generation done. Decisions written: {logged}");
    Ok(())
}

// petit helper PRNG pour usize
#[inline]
fn rand_index(rng: &mut PRNG, upper: usize) -> usize {
    match upper {
        0 | 1 => 0,
        _ => rng.gen_range_usize(0..upper),
    }
}
