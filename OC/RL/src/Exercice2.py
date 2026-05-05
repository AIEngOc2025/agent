# Exercice 2 - Q-Learning sur FrozenLake-v1
"""
Ce script entraîne un agent Q-Learning dans l'environnement FrozenLake-v1.
Les trois phases :
  1. Préparation de l'environnement et initialisation de la Q-table
  2. Boucle d'entraînement Q-Learning (epsilon-greedy + formule de Bellman)
  3. Évaluation du taux de réussite de l'agent entraîné
"""

# ─────────────────────────────────────────────
# Imports
# ─────────────────────────────────────────────
import numpy as np
import gymnasium as gym
import random

# ══════════════════════════════════════════════════════════════════════════════
# Préparation de l'environnement et initialisation de la Q-table
# ══════════════════════════════════════════════════════════════════════════════

def creer_environnement():
    """
    @definition : Crée l'environnement FrozenLake-v1 (non glissant).
    @args/params : Aucun
    @return : gym.Env — l'environnement FrozenLake-v1 initialisé
    """
    # FrozenLake non glissant pour faciliter l'apprentissage
    env = gym.make("FrozenLake-v1", is_slippery=False)
    return env


def initialiser_q_table(env):
    """
    @definition : Initialise la Q-table à zéro avec les dimensions
                  (nb_états × nb_actions) déduites de l'environnement.
    @args/params : env (gym.Env) — environnement Gymnasium
    @return : np.ndarray de forme (nb_états, nb_actions) rempli de zéros
    """
    nb_etats = env.observation_space.n    # 16 états pour FrozenLake 4×4
    nb_actions = env.action_space.n       # 4 actions : Gauche, Bas, Droite, Haut
    q_table = np.zeros((nb_etats, nb_actions))
    print(f"Q-table initialisée — dimensions : {q_table.shape}")
    return q_table


# ══════════════════════════════════════════════════════════════════════════════
# Boucle d'entraînement Q-Learning
# ══════════════════════════════════════════════════════════════════════════════

def entrainer_agent(env, q_table,
                    nb_episodes=10_000,
                    learning_rate=0.8,
                    discount_factor=0.95,
                    epsilon=1.0,
                    epsilon_min=0.01,
                    epsilon_decay=0.001):
    """
    @definition : Entraîne l'agent Q-Learning avec une stratégie epsilon-greedy
                  et met à jour la Q-table via la formule de Bellman.
    @args/params :
        env            (gym.Env)   — environnement FrozenLake-v1
        q_table        (np.ndarray)— Q-table initialisée (modifiée en place)
        nb_episodes    (int)       — nombre total d'épisodes d'entraînement
        learning_rate  (float)     — taux d'apprentissage α
        discount_factor(float)     — facteur d'actualisation γ
        epsilon        (float)     — probabilité initiale d'exploration
        epsilon_min    (float)     — seuil minimal d'epsilon
        epsilon_decay  (float)     — décroissance d'epsilon par épisode
    @return : np.ndarray — Q-table mise à jour après entraînement
    """
    recompenses_par_episode = []

    for episode in range(nb_episodes):
        # Réinitialiser l'environnement au début de chaque épisode
        state, _ = env.reset()
        episode_termine = False
        recompense_totale = 0

        while not episode_termine:
            # ── Stratégie epsilon-greedy ──────────────────────────────────
            if random.uniform(0, 1) < epsilon:
                # Exploration : action aléatoire
                action = env.action_space.sample()
            else:
                # Exploitation : meilleure action connue
                action = np.argmax(q_table[state, :])

            # Exécuter l'action et observer le résultat
            new_state, recompense, terminated, truncated, _ = env.step(action)
            episode_termine = terminated or truncated

            # ── Formule de Bellman (mise à jour Q-Learning) ───────────────
            # nouvelle_valeur = ancienne_valeur + lr * (reward + γ * max_Q_futur - ancienne_valeur)
            valeur_q_actuelle = q_table[state, action]
            max_q_futur = np.max(q_table[new_state, :])
            nouvelle_valeur_q = valeur_q_actuelle + learning_rate * (
                recompense + discount_factor * max_q_futur - valeur_q_actuelle
            )
            q_table[state, action] = nouvelle_valeur_q

            # Passer à l'état suivant
            recompense_totale += recompense
            state = new_state

        # ── Décroissance d'epsilon après chaque épisode ───────────────────
        epsilon = max(epsilon_min, epsilon - epsilon_decay)
        recompenses_par_episode.append(recompense_totale)

        # Affichage de progression tous les 1000 épisodes
        if (episode + 1) % 1_000 == 0:
            moy = np.mean(recompenses_par_episode[-1_000:])
            print(f"Épisode {episode + 1:>6} / {nb_episodes} — "
                  f"Récompense moy. (1000 der.) : {moy:.3f} — ε={epsilon:.4f}")

    print("\nEntraînement terminé !")
    return q_table


# ══════════════════════════════════════════════════════════════════════════════
# Évaluation de l'agent entraîné
# ══════════════════════════════════════════════════════════════════════════════

def evaluer_agent(env, q_table, nb_episodes_eval=100):
    """
    @definition : Évalue le taux de réussite de l'agent en exploitant
                  uniquement la Q-table (sans exploration, ε=0).
    @args/params :
        env              (gym.Env)    — environnement FrozenLake-v1
        q_table          (np.ndarray) — Q-table entraînée
        nb_episodes_eval (int)        — nombre d'épisodes d'évaluation
    @return : float — taux de réussite en pourcentage
    """
    total_victoires = 0

    for episode in range(nb_episodes_eval):
        # Réinitialiser l'environnement pour chaque épisode d'évaluation
        state, _ = env.reset()
        episode_termine = False

        while not episode_termine:
            # Pure exploitation : toujours choisir la meilleure action connue
            action = np.argmax(q_table[state, :])

            # Exécuter l'action — NE PAS modifier la Q-table !
            state, recompense, terminated, truncated, _ = env.step(action)
            episode_termine = terminated or truncated

        # Une récompense de 1.0 signifie que l'agent a atteint l'objectif
        if recompense == 1.0:
            total_victoires += 1

    taux_reussite = (total_victoires / nb_episodes_eval) * 100
    print(f"\nTaux de réussite sur {nb_episodes_eval} épisodes : {taux_reussite:.1f}%")
    return taux_reussite


# ══════════════════════════════════════════════════════════════════════════════
# Point d'entrée principal
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # ── 1. Préparation ────────────────────────────────────────────────────────
    print("=" * 60)
    print("PHASE 1 — Préparation de l'environnement et de la Q-table")
    print("=" * 60)
    env = creer_environnement()
    q_table = initialiser_q_table(env)
    print(f"Q-table (initiale) :\n{q_table}\n")

    # ── 2. Entraînement ───────────────────────────────────────────────────────
    print("=" * 60)
    print("PHASE 2 — Entraînement Q-Learning")
    print("=" * 60)
    q_table = entrainer_agent(
        env,
        q_table,
        nb_episodes=10_000,
        learning_rate=0.8,
        discount_factor=0.95,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.001,
    )
    print(f"\nQ-table (après entraînement) :\n{np.round(q_table, 3)}\n")

    # ── 3. Évaluation ─────────────────────────────────────────────────────────
    print("=" * 60)
    print("PHASE 3 — Évaluation de l'agent entraîné")
    print("=" * 60)
    evaluer_agent(env, q_table, nb_episodes_eval=100)

    env.close()
