# poker-sim MTT sandbox (mttgen)

Ce dépôt fournit une sandbox minimale autour du moteur **poker-sim** pour générer des tournois MTT (6–9 joueurs) et analyser des runs de self-play au format NDJSON.

L’objectif :  
- lancer rapidement des simulations MTT avec `mttgen`,  
- obtenir des fichiers NDJSON structurés (BC / SL / RL),  
- disposer de scripts Python simples pour résumer le self-play (structure MTT + profil d’agression par street).

Les scripts d’entraînement et les gros jeux de données restent hors de ce dépôt public.

---

## Contenu principal

- `src/bin/mttgen.rs`  
  Binaire MTT principal. Gère :
  - structure de tournois (niveaux de blinds, antes, ICM terminal),
  - agents (epsilon-greedy local, agent `equity_pot`, hooks optionnels pour ONNX AVG/BR),
  - rebalance writer-side préflop/postflop (cible de proportion postflop).

- `src/simlog.rs`  
  Logger BC simple vers NDJSON. Chaque ligne contient notamment :
  - `tourney_id` : identifiant du tournoi (global),
  - `hand_id` : identifiant de la main (local au tournoi),
  - `seat` : siège du joueur,
  - `obs` : vecteur d’observation,
  - `legal_mask` : masque d’actions légales (24 actions globales),
  - `action_index` : index global d’action choisi,
  - `action_human` : description optionnelle (vide pour la plupart des lignes, `TERMINAL/ICM` pour les payoffs),
  - `reward` : payoff (non nul surtout sur les lignes terminales),
  - `terminal` : booléen (fin de tournoi / ICM).

- `scripts/summary_selfplay.py`  
  Résumé **BC** (fichier `--out`) :  
  - nombre de tournois, mains, décisions,  
  - décisions moyennes par tournoi / par main,  
  - distribution par siège,  
  - distribution des `action_index`,  
  - **profil d’agression global** (actions index 0 vs index ≠ 0),  
  - **profil d’agression par street** (Preflop / Flop / Turn / River, via les 4 premiers éléments de `obs`).

- `scripts/summary_selfplay_rl.py`  
  Résumé **RL** (fichier `--rl-out`, par défaut `nfsp_rl.ndjson`) :  
  - transitions RL par tournoi (`tourney_id`),  
  - mains approximatives par tournoi (via `hand_id`),  
  - ratio de transitions terminales (`done=True`),  
  - distribution des `action_index` et des rewards moyens par tournoi.

Les fichiers de données (`data/`), modèles (`models/`) et environnements virtuels (`.venv*`) sont ignorés par Git.

---

## Prérequis

- **Rust** stable (édition 2021)
- **Python** 3.10+ (pour les scripts de résumé)
- Optionnel : dépendances ONNX si vous utilisez de vrais modèles AVG/BR  
  (par défaut on peut désactiver les modèles ONNX via les flags `--avg "" --br ""`).

Sur Windows, les exemples ci-dessous supposent `cmd.exe` (pas PowerShell).

---

## Build

Compilation du binaire `mttgen` :

```cmd
cargo build --release --bin mttgen

---

## Lancer un run de démo

Exemple : générer **200 000** décisions BC, avec rebalance postflop à 20 %, sans modèles ONNX (AVG/BR désactivés).

```cmd
target\release\mttgen.exe ^
  --out data\mtt_demo.ndjson ^
  --decisions 200000 ^
  --target-postflop 0.20 ^
  --eps 0.05 ^
  --eta 0.10 ^
  --avg "" --br ""

