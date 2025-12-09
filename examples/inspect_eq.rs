// src/bin/inspect_eq.rs
#![allow(dead_code)]
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::collections::HashMap;
use serde::Deserialize;

#[derive(Deserialize)]
struct Row {
    hand_id: u64,
    seat: usize,
    #[serde(default)]
    obs: Vec<f32>,
    #[serde(default)]
    legal_mask: Vec<u8>,
    action_index: usize,
    action_human: String,
    reward: f32,
    terminal: bool,
}

#[derive(Default)]
struct Stat {
    vals: Vec<f32>,
}
impl Stat {
    fn push(&mut self, v: f32) { self.vals.push(v); }
    fn mean(&self) -> f32 {
        if self.vals.is_empty() { return f32::NAN; }
        self.vals.iter().sum::<f32>() / (self.vals.len() as f32)
    }
    fn median(&mut self) -> f32 {
        if self.vals.is_empty() { return f32::NAN; }
        self.vals.sort_by(|a,b| a.partial_cmp(b).unwrap());
        let n = self.vals.len();
        if n%2==1 { self.vals[n/2] } else { 0.5*(self.vals[n/2-1] + self.vals[n/2]) }
    }
    fn n(&self) -> usize { self.vals.len() }
}

fn street_from_action_human(s: &str) -> &'static str {
    // board=... (séparé par |)
    if let Some(i) = s.find("board=") {
        let ss = &s[i+6..];
        let part = ss.split('|').next().unwrap_or("-");
        if part.trim() == "-" { return "preflop"; }
        let cnt = part.split_whitespace().count();
        return match cnt {
            0 => "preflop",
            3 => "flop",
            4 => "turn",
            5 => "river",
            _ => "unknown",
        };
    }
    "unknown"
}

// Parse à la main "eq=0.847" dans action_human
fn parse_eq(s: &str) -> Option<f32> {
    let key = "eq=";
    let i = s.find(key)?;
    let rest = &s[i + key.len()..];
    // s'arrêter au premier séparateur espace / pipe
    let mut end = rest.len();
    for (k, ch) in rest.char_indices() {
        if ch == ' ' || ch == '|' { end = k; break; }
    }
    rest[..end].trim().parse::<f32>().ok()
}

fn main() -> anyhow::Result<()> {
    let path = std::env::args().nth(1).unwrap_or_else(|| "transitions_mtt.ndjson".to_string());
    let f = File::open(&path)?;
    let br = BufReader::new(f);

    let mut by_street_action: HashMap<(&'static str, usize), Stat> = HashMap::new();
    let mut counts_street: HashMap<&'static str, usize> = HashMap::new();

    for line in br.lines() {
        let line = line?;
        if line.trim().is_empty() { continue; }
        let row: Row = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(_) => continue,
        };

        let street = street_from_action_human(&row.action_human);
        *counts_street.entry(street).or_insert(0) += 1;

        if let Some(eq) = parse_eq(&row.action_human) {
            by_street_action.entry((street, row.action_index)).or_default().push(eq);
        }
    }

    println!("=== Répartition par street ===");
    let mut keys: Vec<_> = counts_street.iter().collect();
    keys.sort_by_key(|(_,v)| *v);
    keys.reverse();
    for (st, n) in keys {
        println!("  {st:7}: {n:>6} lignes");
    }

    println!("\n=== Équité moyenne/médiane par street × action_index ===");
    println!("Index mapping attendu:");
    println!("  0: Fold");
    println!("  1: Call / Check");
    println!("  2: RaiseTo (S)");
    println!("  3: RaiseTo (M)");
    println!("  4: RaiseTo (L)\n");

    let mut entries: Vec<_> = by_street_action.into_iter().collect();
    entries.sort_by(|a,b| a.0.cmp(&b.0));
    for ((street, aidx), mut stat) in entries {
        let mean = stat.mean();
        let med  = stat.median();
        println!("  {:7} × {:>1}:  n={:<6}  mean={:.3}  median={:.3}",
            street, aidx, stat.n(), mean, med);
    }

    println!("\nAttendu : à street donnée, Fold < Call/Check < RaiseS < RaiseM < RaiseL en moyenne.");
    Ok(())
}



