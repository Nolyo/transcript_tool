# Transcript Tool

Outil en ligne de commande pour transcrire des fichiers vidéo/audio en texte avec horodatage.

Deux backends disponibles :
- **openai** — API distante OpenAI Whisper (nécessite une clé API, payant)
- **local** — faster-whisper en local (gratuit, nécessite ~2-8 Go de RAM selon le modèle)

## Prérequis

- Python 3.10+
- ffmpeg (utilisé par pydub pour extraire l'audio)

```bash
# Ubuntu/Debian
sudo apt install ffmpeg

# macOS
brew install ffmpeg
```

## Installation

```bash
cd transcript_tool
pip install -r requirements.txt
```

## Configuration

### Backend OpenAI (distant)

Créer un fichier `.env` à la racine du projet :

```
OPENAI_API_KEY=sk-proj-xxx
```

La clé se génère sur https://platform.openai.com/api-keys

### Backend local (faster-whisper)

Rien à configurer. Le modèle est téléchargé automatiquement au premier lancement (~1.5 Go pour `medium`, ~3 Go pour `large-v3`).

#### Optionnel : token Hugging Face

Sans token, un warning s'affiche et les téléchargements de modèles peuvent être plus lents/rate-limités. Pour l'éviter :

1. Créer un compte sur https://huggingface.co
2. Générer un token sur https://huggingface.co/settings/tokens
3. L'exporter avant de lancer le script :

```bash
export HF_TOKEN=hf_xxx
```

## Utilisation

```bash
# Backend OpenAI (par défaut)
python3 transcribe.py video.mp4

# Backend local avec le modèle medium
python3 transcribe.py video.mp4 -b local -m medium

# Forcer la langue (sinon auto-détection)
python3 transcribe.py video.mp4 -b local -m medium -l fr

# Spécifier le fichier de sortie
python3 transcribe.py video.mp4 -b local -o sortie.txt
```

### Options

| Option | Description | Défaut |
|---|---|---|
| `-b`, `--backend` | `openai` ou `local` | `openai` |
| `-m`, `--model` | Taille du modèle local : `tiny`, `base`, `small`, `medium`, `large-v2`, `large-v3` | `large-v3` |
| `-l`, `--language` | Code langue (ex: `fr`, `en`) | auto-détection |
| `-o`, `--output` | Chemin du fichier de sortie | `output/<video>.txt` |

### Choix du modèle local

| Modèle | RAM | Vitesse | Qualité |
|---|---|---|---|
| `tiny` | ~1 Go | Très rapide | Basse |
| `base` | ~1 Go | Rapide | Correcte |
| `small` | ~2 Go | Moyen | Bonne |
| `medium` | ~5 Go | Lent | Très bonne |
| `large-v3` | ~10 Go | Très lent | Meilleure |

Avec un GPU CUDA, le backend local est nettement plus rapide. La détection GPU/CPU est automatique.

Par défaut, la transcription est enregistrée dans `output/<video>.txt` et le fichier vidéo source est déplacé dans `output/`.

## Format de sortie

```
[00:00:00] Première phrase de la transcription.
[00:00:05] Deuxième phrase avec horodatage.
[00:01:12] Et ainsi de suite.
```

## Structure du projet

```
transcript_tool/
├── transcribe.py       # Script principal
├── requirements.txt    # Dépendances Python
├── .env                # Clé API OpenAI (non versionné)
├── .gitignore
├── input/              # Dossier pour les fichiers à transcrire (non versionné)
└── output/             # Transcriptions générées (non versionné, créé automatiquement)
```
