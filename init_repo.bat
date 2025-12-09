@echo off
REM Se placer dans le dossier où se trouve le .bat
cd /d "%~dp0"

REM 1) Créer dossiers et placeholders
mkdir docs
mkdir models
mkdir data
mkdir private

REM 2) Un README pour data et models (pour ne pas pousser de fichiers volumineux)
echo (dossier pour données locales; non versionné) > data\README.md
echo (placer ici un petit modele de demo si besoin) > models\README.md

REM 3) Déplacer scripts sensibles vers 'private' si tu veux les garder hors public
REM (à adapter selon tes fichiers)
REM move train_bc.py private\
REM move train_nfsp_br.py private\
REM move *.ndjson data\
