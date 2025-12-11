// src/simlog.rs
use serde::Serialize;
use std::fs::File;
use std::io::{BufWriter, Write};


#[derive(Serialize)]
pub struct TransitionRow<'a> {
    pub tourney_id: u64,
    pub hand_id: u64,
    pub seat: usize,
    pub obs: &'a [f32],
    pub legal_mask: &'a [u8],
    pub action_index: usize,
    pub action_human: String,
    pub reward: f32,
    pub terminal: bool,
}

pub struct SimLogger {
    w: BufWriter<File>,
}

impl SimLogger {
    pub fn new(path: &str) -> std::io::Result<Self> {
        let f = File::create(path)?;
        Ok(Self { w: BufWriter::new(f) })
    }

    pub fn log_row(&mut self, row: &TransitionRow) -> std::io::Result<()> {
        serde_json::to_writer(&mut self.w, row)?;
        self.w.write_all(b"\n")?;
        Ok(())
    }

    pub fn flush(&mut self) -> std::io::Result<()> {
        self.w.flush()
    }
}
