# poker-sim MTT — Overview

## Résumé exécutif

Ce document décrit la version “sandbox publique” de **poker-sim** côté MTT :

- un **moteur Rust** capable de simuler des tournois No-Limit Hold’em (MTT, 6–9 joueurs) ;
- un binaire `mttgen` qui génère des **runs de self-play** au format NDJSON (BC / SL / RL) ;
- des **scripts Python** pour résumer les runs (structure MTT, agressivité, RL slots) et tracer un histogramme des actions ;
- un exemple reproductible **end-to-end** :  
  `commande → NDJSON → stats → graphe → conclusions`.

L’objectif explicite : fournir une sandbox raisonnable pour expérimenter, pas un bot “fort” ni un pipeline de recherche complet.  
Le tuning fin (politiques ONNX, structure de raises, volume Turn/River, entraînement NFSP) est volontairement **hors** de ce dépôt public.

---

## Architecture du moteur

### Cœur Rust

Le moteur est organisé autour de quelques modules principaux (dans le crate `poker_sim`) :

- `state` / `rules` / `engine`  
  Gèrent la dynamique du jeu :
  - `TableState`, `PlayerState`, `HandState` ;
  - `NlStructure` (blinds, antes) ;
  - fonctions `start_hand_nl`, `step_action_nl`, `showdown`.

- `deck` / `cards`  
  Gestion du paquet standard 52 cartes, distribution des cartes privées et du board.

- `obs`  
  Construction des observations (vecteurs `obs.x` + `obs.legal_mask` + `obs.action_space`).  
  Le début de `obs.x` contient un **one-hot de la street** (Preflop, Flop, Turn, River), utilisé côté analyse pour inférer la street.

- `selfplay`  
  Interface d’agent générique (`Agent`), epsilon-greedy (`EpsGreedy`), RNG, etc.

- `nfsp`  
  Structures pour logger les transitions SL / RL au format NDJSON (`SLRow`, `RLRow`, `NDJsonLogger`).

### Binaire `mttgen`

Le binaire principal pour les MTT est `src/bin/mttgen.rs`. Il gère :

- la **structure de tournoi** :
  - niveaux de blinds/antes (`build_levels`) ;
  - ante global par siège (`post_antes`) ;
  - payoffs ICM via Monte Carlo (`icm_equity_mc`) en fin de tournoi ou à cap de mains.

- la **boucle de self-play** :
  - boucles `tourney` / `hand` / `decision` ;
  - gestion des dealers, éliminations, passage de niveau, cap de mains par tournoi.

- le **rebalance writer-side** :
  - cible `--target-postflop` (par ex. `0.20` = 20 % des décisions non terminales écrites en postflop) ;
  - contrôleur `RebalanceCtrl` qui décide pour chaque décision si elle est loggée ou non ;
  - garantie empirique : ~80 % préflop, ~20 % postflop dans le BC gardé.

- le **logging NDJSON** :
  - BC via `SimLogger` (`src/simlog.rs`) ;
  - SL / RL via `NDJsonLogger` (`poker_sim::nfsp`).

---

## Agents disponibles

Dans cette sandbox, trois familles de comportements sont possibles :

1. **Epsilon-greedy local (fallback / baseline)**  
   - Agent simple (`EpsGreedy`) qui choisit une action selon une distribution (probabilité d’exploration contrôlée par `--eps`, `--eps-pre`, `--eps-post`) ;
   - fonctionne sans modèle externe, utilisé en fallback si aucun ONNX n’est chargé.

2. **Agent `equity_pot` (Rust)**  
   - Agent plus riche (`EquityPotAgent`) :
     - estimation d’équité naïve / MC (paramètre `--eq-mc-samples`) ;
     - presets (`--eq-preset default|realistic|conservative`) pour ajuster les sizings ;
     - mode discret (projection sur des actions globales Bet/RaiseTo existantes) ou **mode “continu”** (montants libres projetés sur l’espace discret via `nearest_global_for_action`).
   - Pensé pour des expériences locales, pas exposé comme “solution optimale”.

3. **Hooks AVG / BR (ONNX, optionnels)**  
   - Le binaire sait charger des politiques ONNX via `OnnxPolicy` (feature `onnx`) :
     - `--avg` : modèle AVG (policy SL),
     - `--br` : modèle BR (policy RL),
     - `--temp-avg` / `--temp-br` : température,
     - `--group-br`, `--raise-boost`, `--raise-margin` : contrôle de la masse de raises côté BR.
   - Le mix NFSP est contrôlé par `--eta` (probabilité que la décision courante soit jouée par le slot BR).
   - Dans la sandbox publique, on fournit surtout le **plumbing** (BC / SL / RL) plutôt que des modèles ONNX entraînés.

---

## Pipeline de self-play

### 1. Build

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

