// src/onnx_agent.rs
#![cfg(feature = "onnx")]

use anyhow::{anyhow, Context, Result};
use ndarray::Array2;
use ort::{inputs, session::Session, value::Tensor};

use crate::obs::Observation;
use crate::rng::PRNG;
use crate::selfplay::Agent;

/// Signatures ONNX possibles détectées au runtime.
#[derive(Clone, Copy, Debug)]
enum Sig {
    XMask,   // inputs: "x",   "mask"
    ObsMask, // inputs: "obs", "mask"
    XOnly,   // inputs: "x"
    ObsOnly, // inputs: "obs"
}

pub struct OnnxPolicy {
    session: Session,
    sig: Option<Sig>,         // découverte au 1er run OK
    pub temp: f32,            // 1.0 = neutre (scale logits)
    pub group_decision: bool, // si true: compare fold/check/call/sum(raises)
    pub raise_boost: f32,     // >=1.0 — multiplie p_raise_sum côté décision
    pub raise_margin: f32,    // marge que p_raise_boosted doit dépasser
}

impl OnnxPolicy {
    pub fn new(model_path: &str) -> Result<Self> {
        // Avec ort 2.0.0-rc.10, Session::builder() -> Result<SessionBuilder, Error>
        let session_builder = Session::builder()
            .with_context(|| "Impossible d'initialiser le SessionBuilder")?;
        let session = session_builder
            .commit_from_file(model_path)
            .with_context(|| format!("Impossible de charger le modèle ONNX: {model_path}"))?;

        Ok(Self {
            session,
            sig: None,
            temp: 1.0,
            group_decision: true,
            raise_boost: 1.0,
            raise_margin: 0.02,
        })
    }

    pub fn set_temp(&mut self, t: f32) { self.temp = t.max(1e-6); }
    pub fn set_group_decision(&mut self, on: bool) { self.group_decision = on; }
    pub fn set_raise_boost(&mut self, b: f32) { self.raise_boost = b.max(0.0); }
    pub fn set_raise_margin(&mut self, m: f32) { self.raise_margin = m.max(0.0); }

    #[inline]
    fn inv_temp(&self) -> f32 {
        if self.temp <= 1e-6 { 1e6 } else { 1.0 / self.temp }
    }

    /// Softmax masqué + température → proba normalisée sur actions légales.
    fn softmax_masked_with_temp(mut logits: Vec<f32>, mask: &[u8], temp: f32) -> Vec<f32> {
        let inv_t = if temp <= 1e-6 { 1e6 } else { 1.0 / temp };

        // Applique 1/temp aux logits légaux, -inf sinon
        for (i, &ok) in mask.iter().enumerate() {
            logits[i] = if ok == 1 { logits[i] * inv_t } else { f32::NEG_INFINITY };
        }

        // log-sum-exp stable sur le support légal
        let mut m = f32::NEG_INFINITY;
        for (i, &ok) in mask.iter().enumerate() {
            if ok == 1 && logits[i] > m { m = logits[i]; }
        }
        let mut sum = 0.0;
        for (i, &ok) in mask.iter().enumerate() {
            if ok == 1 {
                let e = (logits[i] - m).exp();
                logits[i] = e;
                sum += e;
            } else {
                logits[i] = 0.0;
            }
        }
        if sum > 0.0 {
            for v in &mut logits { *v /= sum; }
        }
        logits
    }

    /// Argmax sous masque (après scaling 1/temp). Renvoie un index GLOBAL.
    #[inline]
    fn argmax_masked_scaled(logits: &[f32], mask: &[u8], inv_t: f32) -> usize {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &ok) in mask.iter().enumerate() {
            if ok == 1 {
                let v = logits[i] * inv_t;
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
        }
        best_i
    }

    /// Décision par groupes: fold/check/call/sum(raises) avec
    /// - boost multiplicatif sur la masse raise (self.raise_boost)
    /// - marge (self.raise_margin) que raise doit dépasser.
    fn argmax_grouped(&self, probs: &[f32], mask: &[u8]) -> usize {
        let mut p_fold = 0.0f32;
        let mut p_check = 0.0f32;
        let mut p_call = 0.0f32;
        let mut p_raise_sum = 0.0f32;

        for (i, &ok) in mask.iter().enumerate() {
            if ok == 0 { continue; }
            let p = probs[i];
            match i {
                0 => p_fold = p,
                1 => p_check = p,
                2 => p_call = p,
                3..=8 => p_raise_sum += p,
                _ => {}
            }
        }

        let p_raise_boosted = p_raise_sum * self.raise_boost;
        let best_non = p_fold.max(p_check).max(p_call);

        // Choix du groupe
        let group = if p_raise_boosted > best_non + self.raise_margin {
            "raise"
        } else if best_non == p_fold {
            "fold"
        } else if best_non == p_check {
            "check"
        } else {
            "call"
        };

        if group == "raise" {
            // Choisir le bin de raise le plus probable parmi {3..8} (et légales)
            let mut best_ix = None;
            let mut best_p = f32::NEG_INFINITY;
            for i in 3..=8 {
                if i < probs.len() && mask[i] == 1 {
                    let p = probs[i];
                    if p > best_p {
                        best_p = p;
                        best_ix = Some(i);
                    }
                }
            }
            if let Some(ix) = best_ix { return ix; }
        }

        // fallback: meilleur des non-raises sur le support légal
        let mut best_ix = 0usize;
        let mut best_p = f32::NEG_INFINITY;
        for (i, &ok) in mask.iter().enumerate() {
            if ok == 1 {
                let p = match i {
                    0 => p_fold,
                    1 => p_check,
                    2 => p_call,
                    _ => -1.0, // on ignore les raises ici
                };
                if p > best_p {
                    best_p = p;
                    best_ix = i;
                }
            }
        }
        best_ix
    }

    /// Map GLOBAL -> LOCAL (rang parmi les 1 du masque).
    #[inline]
    fn global_to_local(mask: &[u8], gix: usize) -> usize {
        let mut k = 0usize;
        for (i, &m) in mask.iter().enumerate() {
            if m == 1 {
                if i == gix { return k; }
                k += 1;
            }
        }
        0
    }

    /// Exécute la session avec une signature donnée → (logits, signature) si OK.
    fn try_run_with_sig(
        &mut self,
        x_t: &Tensor<f32>,
        m_t: &Tensor<f32>,
        sig: Sig,
    ) -> Option<(Vec<f32>, Sig)> {
        let outputs = match sig {
            Sig::XMask   => self.session.run(inputs!["x"   => x_t.clone(), "mask" => m_t.clone()]).ok()?,
            Sig::ObsMask => self.session.run(inputs!["obs" => x_t.clone(), "mask" => m_t.clone()]).ok()?,
            Sig::XOnly   => self.session.run(inputs!["x"   => x_t.clone()]).ok()?,
            Sig::ObsOnly => self.session.run(inputs!["obs" => x_t.clone()]).ok()?,
        };

        // Priorité à la sortie nommée "logits", sinon on prend la 1ère.
        let mut first_value = None;
        for (name, dv) in outputs.into_iter() {
            if name == "logits" {
                let arr = dv.try_extract_array::<f32>().ok()?;
                return Some((arr.iter().copied().collect::<Vec<f32>>(), sig));
            }
            if first_value.is_none() {
                first_value = Some(dv);
            }
        }
        if let Some(dv) = first_value {
            let arr = dv.try_extract_array::<f32>().ok()?;
            return Some((arr.iter().copied().collect::<Vec<f32>>(), sig));
        }
        None
    }

    /// Récupère les logits en mémorisant la signature qui marche au 1er essai.
    fn get_logits(&mut self, x_t: &Tensor<f32>, m_t: &Tensor<f32>) -> Result<Vec<f32>> {
        if let Some(sig) = self.sig {
            if let Some((logits, _)) = self.try_run_with_sig(x_t, m_t, sig) {
                return Ok(logits);
            }
            self.sig = None; // si la session a changé, re-détecte
        }

        for s in [Sig::XMask, Sig::ObsMask, Sig::XOnly, Sig::ObsOnly] {
            if let Some((logits, good_sig)) = self.try_run_with_sig(x_t, m_t, s) {
                self.sig = Some(good_sig);
                return Ok(logits);
            }
        }
        Err(anyhow!(
            "onnx run: aucune signature compatible (essayé x+mask, obs+mask, x, obs)"
        ))
    }

    /// Retourne un index **local** (0..#legals-1), c'est ce qu’attend `Agent`.
    pub fn select_local(&mut self, obs: &Observation) -> usize {
        // Tensors [1, D] et [1, A]
        let x: Array2<f32> = Array2::from_shape_vec((1, obs.x.len()), obs.x.clone())
            .expect("shape x");
        let m: Array2<f32> = Array2::from_shape_vec(
            (1, obs.legal_mask.len()),
            obs.legal_mask.iter().map(|&b| b as f32).collect(),
        ).expect("shape mask");

        let x_t: Tensor<f32> = Tensor::from_array(x).expect("tensor x");
        let m_t: Tensor<f32> = Tensor::from_array(m).expect("tensor mask");

        // Logits (détection de signature si nécessaire)
        let logits = self.get_logits(&x_t, &m_t).expect("ONNX run failed");

        // Probas masquées avec température
        let probs = Self::softmax_masked_with_temp(logits, &obs.legal_mask, self.temp);

        // Décision
        let best_global = if self.group_decision {
            self.argmax_grouped(&probs, &obs.legal_mask)
        } else {
            // déjà softmaxées: inv_t = 1.0
            Self::argmax_masked_scaled(&probs, &obs.legal_mask, 1.0)
        };

        // Global -> Local (rang parmi les légales)
        Self::global_to_local(&obs.legal_mask, best_global)
    }
}

impl Agent for OnnxPolicy {
    fn select(&mut self, obs: &Observation, _rng: &mut PRNG) -> usize {
        self.select_local(obs)
    }
}
