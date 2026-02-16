# T-DEED Futsal - Détection d'Événements Temporels dans les Vidéos de Futsal

## 👥 Contributeurs

- **Wajih Esghayri**
- **Mouad Azentar**
- **Yassin Kaidi**

## 📄 Référence

Ce projet est basé sur le paper T-DEED (référence: `reference.pdf`)

## 🎯 Objectif du Projet

Ce projet implémente un système de détection automatique d'événements sportifs dans des vidéos de futsal en utilisant l'apprentissage profond. L'objectif principal est de détecter et localiser temporellement deux types d'actions clés :
- **PASS** (Passes)
- **DRIVE** (Dribbles)

Le système analyse des clips vidéo de 61 frames et prédit non seulement la classe d'événement mais aussi le frame précis où l'action se produit.

## 🏗️ Architecture du Modèle

Le modèle T-DEED (Temporal Dual-stream Event Encoder-Decoder) utilise :

1. **Backbone CNN** : ResNet-50 pré-entraîné pour l'extraction de features visuelles
2. **SGP (Spatial-Gated Pooling) Layers** : Modules personnalisés qui combinent :
   - Traitement instantané avec mécanisme d'attention
   - Convolutions temporelles multi-échelles (kernels 3x3 et 5x5)
   - Skip connections pour un apprentissage stable
3. **Double sortie** :
   - Classification (PASS / DRIVE / Background)
   - Régression de déplacement temporel (displacement) pour affiner la localisation

### Spécifications Techniques

- **Entrée** : Clips de 61 frames (224×224 pixels)
- **Feature dimension** : 512
- **Hidden dimension** : 256
- **Nombre de blocs encodeur** : 2
- **Downscaling factor** : 2×
- **Dropout** : 0.3

## 📊 Données

### Prétraitement des Données

- **Total des clips** : ~1750 clips
- **Distribution après relabeling** :
  - Clips ≥ 1750 : Relabellés en **NO_EVENT** (événement nul)
  - PASS : ~30-40% des données
  - DRIVE : ~30-40% des données
  - NO_EVENT : ~20-30% des données

### Division des Données

Split stratifié par classe :
- **Entraînement** : 80%
- **Validation** : 10%
- **Test** : 10%

### Augmentation des Données

**Phase d'entraînement** :
- RandomResizedCrop (scale: 0.8-1.0)
- Flip horizontal aléatoire
- ColorJitter (luminosité, contraste, saturation, teinte)
- Normalisation ImageNet
- RandomErasing (p=0.2)

**Phase d'évaluation** : Resize simple et normalisation

## 🔧 Entraînement

### Hyperparamètres

- **Epochs** : 60
- **Batch size** : 8
- **Learning rate** : 3×10⁻⁴
- **Weight decay** : 1×10⁻⁴
- **Optimizer** : AdamW
- **Scheduler** : Cosine Annealing avec Warmup (3 epochs)
- **Early stopping patience** : 19 epochs
- **Label smoothing** : 0.05

### Fonction de Perte

Combinaison de deux pertes :
1. **Classification Loss** : Cross-Entropy avec pondération de classes (pos_weight=3.0) et pondération gaussienne centrée sur le frame d'événement
2. **Displacement Loss** : MSE pour la régression temporelle

### Paramètres d'Annotation Temporelle

- **Radius** : 17 frames (fenêtre autour de l'événement)
- **Gaussian sigma** : 4.0 (pour pondération temporelle)

## 📈 Résultats

### Métriques d'Évaluation

Le modèle est évalué avec la métrique **mAP@δ** (mean Average Precision avec tolérance δ frames) :
- **mAP@1** : Prédiction à ±1 frame
- **mAP@2** : Prédiction à ±2 frames (métrique principale)
- **mAP@3** : Prédiction à ±3 frames
- **mAP@5** : Prédiction à ±5 frames

### Performances Obtenues

Les résultats finaux sur l'ensemble de test incluent :
- Précision de localisation temporelle (frame-wise accuracy)
- mAP par classe (PASS et DRIVE)
- Courbes d'apprentissage montrant :
  - Convergence de la loss (train/val)
  - Évolution de l'accuracy
  - Progression du mAP@δ
  - AP par classe au cours de l'entraînement

### Visualisations

Le notebook génère :
1. **Courbes d'entraînement** : Loss, Accuracy, mAP@1/2, AP par classe
2. **Matrices de confusion** : Sur les ensembles de validation et test
3. **Timeline des prédictions** : Visualisation temporelle des événements détectés sur vidéos complètes

## 🚀 Utilisation

### Prérequis

```bash
pip install torch torchvision numpy matplotlib pillow scikit-learn tqdm gdown
```

### Exécution

1. **Téléchargement des données** : Le notebook télécharge automatiquement les données depuis Google Drive
2. **Configuration** : Tous les hyperparamètres sont définis dans la classe `CFG`
3. **Entraînement** : Exécuter les cellules séquentiellement pour :
   - Charger et prétraiter les données
   - Construire le modèle
   - Entraîner avec early stopping
   - Évaluer sur l'ensemble de test
4. **Sauvegarde** : Le meilleur modèle est sauvegardé dans `tdeed_futsal_v7.pth`

## 📁 Structure des Fichiers

```
Tdeed/
├── tdeed-futsal-v7 done.ipynb    # Notebook principal
├── reference.pdf                  # Paper de référence T-DEED
├── README.md                      # Ce fichier
└── main_data2/                    # Données (téléchargées automatiquement)
    ├── clips/                     # Clips vidéo (61 frames par clip)
    │   ├── clip_1/
    │   ├── clip_2/
    │   └── ...
    └── annotations.json           # Annotations des événements
```

## 🔬 Innovations Techniques

1. **Relabeling automatique** : Clips ≥ 1750 traités comme NO_EVENT pour équilibrer les données
2. **Pondération gaussienne** : Focus sur les frames proches de l'événement réel
3. **Double supervision** : Classification + régression pour localisation précise
4. **Architecture SGP** : Combinaison efficace de traitement instantané et temporel
5. **Augmentation agressive** : Robustesse face aux variations d'éclairage et de perspective

## 📊 Moniteur d'Entraînement

Le système suit en temps réel :
- Loss totale, classification loss, displacement loss
- Accuracy frame-wise
- mAP@1 et mAP@2 sur la validation
- AP par classe (PASS, DRIVE)
- Early stopping basé sur mAP@2

## 🎓 Contexte Académique

Ce projet démontre l'application de l'apprentissage profond pour la compréhension de vidéos sportives, un domaine en plein essor avec des applications en :
- Analyse tactique automatique
- Génération de highlights
- Statistiques sportives avancées
- Systèmes d'assistance à l'arbitrage

---

**Date de dernière mise à jour** : Février 2026  
**Statut** : ✅ Entraînement terminé et évalué
# TDEED-REM
