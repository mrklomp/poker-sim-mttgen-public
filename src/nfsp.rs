// src/nfsp.rs
use std::{fs::{OpenOptions, File}, io::{Write, BufWriter}};
use serde::Serialize;

#[derive(Serialize)]
pub struct SLRow {
    pub obs: Vec<f32>,
    pub legal_mask: Vec<u8>,   // aligné sur obs.legal_mask
    pub action_index: usize,   // index GLOBAL 0..23
}

#[derive(Serialize)]
pub struct RLRow {
    pub tourney_id: u64,       // identifiant tournoi
    pub hand_id: u64,          // identifiant main
    pub seat: usize,           // siège acteur de la décision
    pub obs: Vec<f32>,
    pub legal_mask: Vec<u8>,
    pub action_index: usize,   // 0..23
    pub reward: f32,           // 0.0 pour non-terminal, ICM au terminal
    pub done: bool, 
    pub next_obs: Vec<f32>,
    pub next_legal_mask: Vec<u8>,          
}


pub struct NDJsonLogger {
    w: BufWriter<File>,
}

impl NDJsonLogger {
    pub fn create(path: &str) -> std::io::Result<Self> {
        let f = OpenOptions::new().create(true).write(true).truncate(true).open(path)?;
        Ok(Self { w: BufWriter::new(f) })
    }
    pub fn append<T: Serialize>(&mut self, row: &T) -> std::io::Result<()> {
        let s = serde_json::to_string(row).unwrap();
        self.w.write_all(s.as_bytes())?;
        self.w.write_all(b"\n")?;
        Ok(())
    }
    pub fn flush(&mut self) -> std::io::Result<()> { self.w.flush() }
}
