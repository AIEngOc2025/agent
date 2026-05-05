import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.evaluation import evaluate_policy
from rich import print

def explore_environment(env_name: str) -> gym.Env:
    """
    @definition : Crée et explore l'environnement pour afficher ses espaces d'action et d'observation.
    @args/params : 
        env_name (str): Nom de l'environnement Gymnasium.
    @return : 
        gym.Env: Instance de l'environnement Gymnasium initialisé.
    """
    # création de l'environnement
    env = gym.make(env_name)
    
    # affichage des espaces
    print(f"[{env_name}] Espace d'observation : {env.observation_space}")
    print(f"[{env_name}] Espace d'action : {env.action_space}")
    
    return env

def train_baseline_agent(env: gym.Env, total_timesteps: int = 10000) -> DQN:
    """
    @definition : Entraîne un agent de base avec l'algorithme DQN (adapté pour les actions discrètes).
    @args/params : 
        env (gym.Env): L'environnement sur lequel entraîner l'agent.
        total_timesteps (int): Le nombre de pas d'entraînement (timesteps).
    @return : 
        DQN: Le modèle entraîné.
    """
    # initialisation du modèle avec les paramètres par défaut
    model = DQN("MlpPolicy", env, verbose=1)
    
    # entraînement du modèle
    print(f"\nDébut de l'entraînement pour {total_timesteps} pas...")
    model.learn(total_timesteps=total_timesteps)
    print("Entraînement terminé.")
    
    return model

def evaluate_agent(model: DQN, env: gym.Env, n_eval_episodes: int = 50) -> None:
    """
    @definition : Évalue les performances de l'agent sur un nombre défini d'épisodes.
    @args/params : 
        model (DQN): Le modèle entraîné à évaluer.
        env (gym.Env): L'environnement d'évaluation.
        n_eval_episodes (int): Le nombre d'épisodes pour l'évaluation.
    @return : 
        None
    """
    # évaluation du modèle
    print(f"\nÉvaluation du modèle sur {n_eval_episodes} épisodes...")
    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=n_eval_episodes)
    
    # affichage des résultats
    print(f"Résultat de l'évaluation : Récompense moyenne = {mean_reward:.2f} +/- {std_reward:.2f}")

def main():
    """
    @definition : Fonction principale qui exécute l'étape 1 du projet.
    @args/params : None
    @return : None
    """
    # configuration de l'environnement
    env_name = "LunarLander-v3"
    
    # exploration de l'environnement
    env = explore_environment(env_name)
    
    # entraînement d'un modèle baseline
    # On utilise un faible nombre de pas pour ne pas passer trop de temps (cf recommandations)
    model = train_baseline_agent(env, total_timesteps=10000)
    
    # évaluation
    evaluate_agent(model, env, n_eval_episodes=50)

if __name__ == "__main__":
    main()
