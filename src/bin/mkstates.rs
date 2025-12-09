use std::{fs, path::Path};
use serde::Serialize;

#[derive(Serialize)]
struct PlayerIn {
    stack: i64,
    has_folded: bool,
    all_in: bool,
    sitting_out: bool,
}

#[derive(Serialize)]
struct GameStateIn {
    bb: Option<i64>,
    seat: usize,
    street: String,
    pot: i64,
    to_act: usize,
    players: Vec<PlayerIn>,
    board: Vec<String>,
    hole: Vec<String>,
    put_in_street: Vec<i64>,
    current_bet: i64,
    last_raise_incr: i64,
}

fn write_json(path: &str, v: &GameStateIn) {
    if let Some(dir) = Path::new(path).parent() {
        fs::create_dir_all(dir).ok();
    }
    let s = serde_json::to_string_pretty(v).unwrap();
    fs::write(path, s).unwrap();
    eprintln!("wrote {path}");
}

fn six_players(stacks: [i64;6]) -> Vec<PlayerIn> {
    stacks.iter().map(|&stk| PlayerIn {
        stack: stk, has_folded:false, all_in:false, sitting_out:false
    }).collect()
}

fn main() {
    // ---- State 1: Préflop, open 3bb, HJ to act (6-max) ----
    let s1 = GameStateIn {
        bb: Some(100),
        seat: 2,                 // on veut la policy du siège 2
        street: "Preflop".into(),
        pot: 150,                // SB 50 + BB 100 (antes ignorées ici)
        to_act: 3,               // c'est au siège 3 d'agir
        players: six_players([30000,30000,30000,30000,30000,30000]),
        board: vec![],
        hole: vec!["As".into(),"Ad".into()], // siège 2
        put_in_street: vec![0,0,0,0,0,0],
        current_bet: 300,        // open à 3bb
        last_raise_incr: 200,    // incrément de la dernière relance (3bb - 1bb)
    };

    // ---- State 2: Flop, petit cbet, BTN à l’action ----
    let s2 = GameStateIn {
        bb: Some(100),
        seat: 4,                 // BTN
        street: "Flop".into(),
        pot: 1200,               // pot après open/call préflop
        to_act: 4,
        players: six_players([28000,30500,29700,28900,30100,29800]),
        board: vec!["Ah".into(),"Kd".into(),"2c".into()],
        hole: vec!["Qh".into(),"Jh".into()], // gutshot+backdoors
        put_in_street: vec![0,0,0,0,0,0],
        current_bet: 300,        // petit cbet 1/4 pot
        last_raise_incr: 300,
    };

    // ---- State 3: Turn, pot gonflé, grosse relance possible ----
    let s3 = GameStateIn {
        bb: Some(100),
        seat: 1,                 // SB par ex.
        street: "Turn".into(),
        pot: 5200,
        to_act: 1,
        players: six_players([26000,27000,15000,33000,24000,35000]),
        board: vec!["9s".into(),"9d".into(),"4s".into(),"Ks".into()],
        hole: vec!["Qs".into(),"Ts".into()], // tirage couleur max + gutshot
        put_in_street: vec![0,0,0,0,0,0],
        current_bet: 2600,       // mise 1/2 pot
        last_raise_incr: 2000,
    };

    write_json("states/preflop.json", &s1);
    write_json("states/flop.json",    &s2);
    write_json("states/turn.json",    &s3);
}


