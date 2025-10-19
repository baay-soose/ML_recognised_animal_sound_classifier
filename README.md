# Classification de Sons d'Animaux

Système de reconnaissance automatique de sons d'animaux utilisant l'apprentissage automatique.

## Structure du Projet

```
python/
├── run.py
├── AnimalSound.py
├── README.md
└── data_sound/
    ├── Animal_Sound.csv
    └── Animal-Soundprepros/
        ├── Cat_1.wav
        ├── Dog_1.wav
        └── ...
```

## Prérequis

```bash
pip install -r requirements.txt
```

## Utilisation

### 1. Évaluation du Modèle (Validation Croisée 10-fold)

```bash
python run.py -e ./data_sound/Animal_Sound.csv ./data_sound/Animal-Soundprepros
```

**Résultat :** Affiche l'accuracy et la matrice de confusion du modèle.

### 2. Entraînement du Modèle

```bash
python run.py -t ./data_sound/Animal_Sound.csv ./data_sound/Animal-Soundprepros
```

**Résultat :** Sauvegarde les modèles entraînés dans le dossier `models/`.

Fichiers générés :
- `models/scaler.joblib`
- `models/selector.joblib`
- `models/clf.joblib`
- `models/label_encoder.joblib`

### 3. Reconnaissance d'un Animal

```bash
python run.py -r ./data_sound/Animal-Soundprepros/Cat_1.wav
```

**Résultat :** Affiche l'animal reconnu et le niveau de confiance.

**Note :** Vous devez d'abord entraîner le modèle (option `-t`) avant d'utiliser la reconnaissance.

## Animaux Reconnus

Le système peut identifier 13 types d'animaux :
- Bear (Ours)
- Cat (Chat)
- Chicken (Poulet)
- Cow (Vache)
- Dog (Chien)
- Dolphin (Dauphin)
- Donkey (Âne)
- Elephant (Éléphant)
- Frog (Grenouille)
- Horse (Cheval)
- Lion (Lion)
- Monkey (Singe)
- Sheep (Mouton)

## Performances

Accuracy moyenne : **68.00%** (validation croisée 10-fold)

## Arguments de la Ligne de Commande

| Argument | Description | Paramètres |
|----------|-------------|------------|
| `-e` | Évaluer le modèle | `chemin_csv` `chemin_audio` |
| `-t` | Entraîner le modèle | `chemin_csv` `chemin_audio` |
| `-r` | Reconnaître un animal | `chemin_fichier_audio` |

## Exemples Complets

**Workflow complet :**

```bash
# 1. Évaluer les performances
python run.py -e ./data_sound/Animal_Sound.csv ./data_sound/Animal-Soundprepros

# 2. Entraîner et sauvegarder le modèle
python run.py -t ./data_sound/Animal_Sound.csv ./data_sound/Animal-Soundprepros

# 3. Tester la reconnaissance
python run.py -r ./data_sound/Animal-Soundprepros/Dog_5.wav
python run.py -r ./data_sound/Animal-Soundprepros/Elephant_3.wav
python run.py -r ./data_sound/Animal-Soundprepros/Lion_2.wav
```

## Caractéristiques Extraites

Le système extrait automatiquement ces features audio :
- MFCC (Mel-Frequency Cepstral Coefficients)
- Caractéristiques spectrales (centroïde, bandwidth, rolloff, contrast)
- Énergie et Zero-Crossing Rate
- Transformées en ondelettes
- Transformée de Fourier (FFT)
- Chroma features

## Notes

- L'extraction des features peut prendre plusieurs minutes selon le nombre de fichiers
- Le modèle utilise Random Forest avec 100 estimateurs
- La normalisation et la sélection de features sont appliquées automatiquement
