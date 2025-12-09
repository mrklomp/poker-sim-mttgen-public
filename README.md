# poker-sim MTT generator

Generateur de transitions MTT pour le simulateur poker-sim.

## Compilation

```cmd
cargo build --release --bin mttgen
```

## Exemple d utilisation

```cmd
target\release\mttgen.exe --out data\mtt_samples.ndjson --max-tourney-hands 5000
```
