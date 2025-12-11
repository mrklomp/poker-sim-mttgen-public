# Vue d ensemble self-play MTT (`mttgen`)

## Objectif

Ce document illustre un run de self-play complet avec `mttgen` :

- génération de données MTT au format NDJSON ;
- résumé chiffré (structure MTT + agressivité) ;
- un graphe simple sur la distribution des actions.

Le but est de fournir un exemple reproductible et lisible de l’usage de la sandbox.

---

## 1. Génération des données

Commande utilisée :

```cmd
cargo build --release --bin mttgen

target\release\mttgen.exe ^
  --out data\mtt_demo.ndjson ^
  --decisions 200000 ^
  --target-postflop 0.20 ^
  --eps 0.05 ^
  --eta 0.10 ^
  --avg "" --br ""
