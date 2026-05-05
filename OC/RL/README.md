# Pilote Automatique Eagle-1 (LunarLander)

Ce projet implémente un agent d'apprentissage par renforcement (DQN) pour l'alunissage autonome du module Eagle-1 (environnement `LunarLander-v3`), en réponse au cahier des charges AstroDynamics.

## Structure
- `src/etape1_baseline.py` : Exploration et entraînement d'un agent de base.
- `src/etape2_optimization.py` : Optimisation des hyperparamètres et entraînement final (score > 200).
- `src/api.py` : API backend (FastAPI) qui expose le modèle entraîné (logique RL).
- `src/dashboard.py` : Frontend (Streamlit) pour visualiser la simulation et le tableau de bord des métriques.
- `models/best_model.zip` : Le modèle DQN optimisé sauvegardé.

## Démarrage Rapide (ÉTAPE 3)

Pour observer l'agent en action et consulter ses performances, vous devez lancer le backend et le frontend.

### 1. Lancer l'API (Backend)
Ouvrez un terminal et exécutez la commande suivante à la racine du projet :
```bash
uv run uvicorn src.api:app --reload
```
L'API sera disponible sur `http://localhost:8000`. Elle est responsable de toute la logique RL (elle instancie l'environnement et génère la vidéo lors d'une simulation).

### 2. Lancer le Dashboard (Frontend)
Ouvrez un *deuxième* terminal et exécutez :
```bash
uv run streamlit run src/dashboard.py
```
Le tableau de bord s'ouvrira automatiquement dans votre navigateur.
Vous pourrez y trouver :
1. **L'onglet Simulation** : Pour lancer une partie complète sur le serveur et la visionner.
2. **L'onglet Métriques** : Pour analyser les courbes TensorBoard de la phase d'optimisation.
