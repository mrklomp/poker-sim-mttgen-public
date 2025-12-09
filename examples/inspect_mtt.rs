use std::{fs::File, io::{BufRead, BufReader}};
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Deserialize)]
struct Row {
    // champs utiles présents dans TransitionRow
    action_index: Option<usize>,
    action_human: Option<String>,
    terminal: Option<bool>,
}

fn main() -> anyhow::Result<()> {
    let path = std::env::args().nth(1).unwrap_or_else(|| "transitions_mtt.ndjson".into());
    let f = File::open(&path)?;
    let rdr = BufReader::new(f);

    let mut n_total = 0usize;
    let mut n_terminal = 0usize;
    let mut by_index: HashMap<usize, usize> = HashMap::new();
    let mut by_label: HashMap<String, usize> = HashMap::new();

    for line in rdr.lines() {
        let line = line?;
        if line.trim().is_empty() { continue; }
        let row: Row = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(_) => continue,
        };
        if row.terminal.unwrap_or(false) {
            n_terminal += 1;
            continue;
        }
        n_total += 1;

        if let Some(ix) = row.action_index {
            *by_index.entry(ix).or_insert(0) += 1;
        }
        if let Some(lbl) = row.action_human {
            *by_label.entry(lbl).or_insert(0) += 1;
        }
    }

    println!("File: {path}");
    println!("Non-terminal decisions: {n_total}");
    println!("Terminal rows        : {n_terminal}");
    println!();

    // Rappel mapping global (doit matcher obs.rs)
    println!("Index mapping attendu:");
    println!("  0: Fold");
    println!("  1: Call / Check");
    println!("  2: RaiseTo (S)");
    println!("  3: RaiseTo (M)");
    println!("  4: RaiseTo (L)");
    println!();

    // Tri et affichage
    let mut idxs: Vec<_> = by_index.into_iter().collect();
    idxs.sort_by_key(|&(k, _)| k);
    println!("=== Par action_index (global) ===");
    for (k, v) in idxs {
        println!("{k:>2} : {v}");
    }
    println!();

    let mut labels: Vec<_> = by_label.into_iter().collect();
    labels.sort_by(|a,b| b.1.cmp(&a.1));
    println!("=== Top libellés action_human ===");
    for (lbl, c) in labels.into_iter().take(20) {
        println!("{c:>6}  {lbl}");
    }

    Ok(())
}
