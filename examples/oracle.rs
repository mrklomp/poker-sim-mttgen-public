// src/bin/oracle.rs
#![allow(dead_code)]
use clap::Parser;
use poker_sim::{
    state::{TableState, PlayerState, HandState},
    rules::Street,
    cards::{Card, Rank, Suit},
};

#[cfg(feature = "onnx")]
use ort::{inputs, session::Session, value::Tensor};
#[cfg(feature = "onnx")]
use ndarray::Array2;

#[derive(Parser, Debug)]
#[command(name="oracle", about="Interroge un modèle ONNX sur un game state JSON")]
struct Args {
    #[arg(long, default_value = "mystate.json")] state: String,
    #[arg(long, default_value = "policy.onnx")] model: String,
    #[arg(long, default_value_t = 100)] bb: i64,
    #[arg(long, default_value_t = 1.0)] temp: f32, // température d’inférence
    #[arg(long, default_value_t=false)] ignore_mask: bool,
}

// -------- JSON d'entrée --------
#[derive(serde::Deserialize)]
struct PlayerIn {
    stack: i64,
    has_folded: bool,
    all_in: bool,
    sitting_out: bool,
}

#[derive(serde::Deserialize)]
struct GameStateIn {
    bb: Option<i64>,
    seat: usize,          // index du joueur dont on veut la policy
    street: String,       // "Preflop" | "Flop" | "Turn" | "River" | "Showdown"
    pot: i64,
    to_act: usize,
    players: Vec<PlayerIn>,
    board: Vec<String>,       // ["Ah","Kd","2c"] ...
    hole: Vec<String>,        // 2 cartes du joueur seat: ["As","Ad"]
    put_in_street: Vec<i64>,  // taille n
    current_bet: i64,
    last_raise_incr: i64,
}

// -------- utilitaires --------
fn parse_card(s: &str) -> Card {
    let b = s.as_bytes();
    if b.len() < 2 { panic!("bad card string: {s}"); }

    let rank = match b[0].to_ascii_uppercase() {
        b'2' => Rank::Two,
        b'3' => Rank::Three,
        b'4' => Rank::Four,
        b'5' => Rank::Five,
        b'6' => Rank::Six,
        b'7' => Rank::Seven,
        b'8' => Rank::Eight,
        b'9' => Rank::Nine,
        b'T' => Rank::Ten,
        b'J' => Rank::Jack,
        b'Q' => Rank::Queen,
        b'K' => Rank::King,
        b'A' => Rank::Ace,
        _ => panic!("bad rank in card: {s}"),
    };

    let suit = match b[1].to_ascii_lowercase() {
        b'c' => Suit::Clubs,
        b'd' => Suit::Diamonds,
        b'h' => Suit::Hearts,
        b's' => Suit::Spades,
        _ => panic!("bad suit in card: {s}"),
    };

    Card { rank, suit }
}

fn street_from_str(s: &str) -> Street {
    match s {
        "Preflop" => Street::Preflop,
        "Flop"    => Street::Flop,
        "Turn"    => Street::Turn,
        "River"   => Street::River,
        "Showdown"=> Street::Showdown,
        _ => Street::Preflop,
    }
}

// -------- reconstruction du TableState --------
fn build_table_from_json(gs: &GameStateIn, _bb: i64) -> TableState {
    let n = gs.players.len();

    // joueurs
    let mut players: Vec<PlayerState> = Vec::with_capacity(n);
    for p in &gs.players {
        players.push(PlayerState {
            stack: p.stack,
            hole: [None, None],               // on remplira pour seat après
            has_folded: p.has_folded,
            all_in: p.all_in,
            sitting_out: p.sitting_out,
        });
    }

    // board
    let mut board = Vec::new();
    for s in &gs.board {
        board.push(parse_card(s));
    }

    // put_in_street -> s'assurer de la taille n
    let put_in = if gs.put_in_street.len() == n {
        gs.put_in_street.clone()
    } else {
        vec![0; n]
    };

    let hand = HandState {
        dealer: 0, // non-pertinent pour l'observation
        to_act: gs.to_act,
        street: street_from_str(&gs.street),
        board,
        pot: gs.pot,
        put_in_street: put_in,
        current_bet: gs.current_bet,
        last_raise_incr: gs.last_raise_incr,
        consecutive_checks: 0,
        total_contrib: vec![0; n],
    };

    let mut ts = TableState { players, hand };

    // hole du joueur "seat" (INDISPENSABLE pour éviter l'unwrap() panic dans obs.rs)
    if gs.hole.len() == 2 {
        let c0 = parse_card(&gs.hole[0]);
        let c1 = parse_card(&gs.hole[1]);
        ts.players[gs.seat].hole = [Some(c0), Some(c1)];
    } else {
        // Si tu veux forcer une erreur explicite:
        // panic!("mystate.json: champ 'hole' doit contenir 2 cartes pour le seat {}", gs.seat);
    }

    ts
}

#[cfg(feature = "onnx")]
fn run_with_onnx(args: Args) -> anyhow::Result<()> {
    // 1) charge état
    let txt = std::fs::read_to_string(&args.state)?;
    let gs: GameStateIn = serde_json::from_str(&txt)?;
    let bb = gs.bb.unwrap_or(args.bb);

    // 2) construit table + obs
    let ts = build_table_from_json(&gs, bb);
    let obs = build_observation(&ts, gs.seat, bb);
    let legals = &obs.action_space;

    // DEBUG: montre le masque et les positions à 1
    let ones: Vec<usize> = obs.legal_mask.iter().enumerate()
        .filter_map(|(i,&b)| if b==1 { Some(i) } else { None }).collect();
    println!("legal_mask (len={}): {:?}", obs.legal_mask.len(), obs.legal_mask);
    println!("legal indices: {:?}", ones);
    println!("actions(len={}): {:?}", legals.len(), legals);


    // 3) charge modèle
    let mut session = Session::builder()?.commit_from_file(&args.model)?;

    // 4) prépare entrées
    let x: Array2<f32> = Array2::from_shape_vec((1, obs.x.len()), obs.x.clone())?;
    let m: Array2<f32> = if args.ignore_mask {
        // mask = 1 pour toutes les actions (test de peaking intrinsèque)
        Array2::from_shape_vec((1, obs.legal_mask.len()), vec![1.0; obs.legal_mask.len()])?
    } else {
        Array2::from_shape_vec(
            (1, obs.legal_mask.len()),
            obs.legal_mask.iter().map(|&b| b as f32).collect(),
        )?
    };


    let x_t = Tensor::from_array(x)?;
    let m_t = Tensor::from_array(m)?;

    // 5) run
    let outputs = session.run(inputs!["x" => x_t, "mask" => m_t])?;
    let logits = outputs["logits"].try_extract_array::<f32>()?;
    let mut v = logits.iter().copied().collect::<Vec<f32>>();

    // 6) softmax masqué + température
    let mask = &obs.legal_mask;
    let inv_t = if args.temp <= 1e-6 { 1e6 } else { 1.0 / args.temp };
    if args.ignore_mask {
        for i in 0..v.len() { v[i] *= inv_t; }
    } else {
        for (i, &ok) in mask.iter().enumerate() {
            if ok == 1 { v[i] *= inv_t; } else { v[i] = f32::NEG_INFINITY; }
        }
    }
    let mut maxv = f32::NEG_INFINITY;
    for (i, &ok) in mask.iter().enumerate() {
        if ok == 1 && v[i] > maxv { maxv = v[i]; }
    }
    let mut sum = 0.0;
    for (i, &ok) in mask.iter().enumerate() {
        if ok == 1 { v[i] = (v[i] - maxv).exp(); sum += v[i]; } else { v[i] = 0.0; }
    }
    if sum > 0.0 { for z in &mut v { *z /= sum; } }

    // 7) affichage
    println!("actions: {:?}", legals);
    println!("policy: {:?}", v);
    if !v.is_empty() {
        let best = (0..v.len()).max_by(|&i, &j| v[i].partial_cmp(&v[j]).unwrap()).unwrap();
        println!("argmax_action: {:?}", legals[best]);
    }
    Ok(())
}

#[cfg(not(feature = "onnx"))]
fn run_with_onnx(_args: Args) -> anyhow::Result<()> {
    anyhow::bail!("Binaire compilé sans feature `onnx`.")
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    run_with_onnx(args)
}
