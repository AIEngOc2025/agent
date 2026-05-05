import os
import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import EvalCallback
from rich import print

def run_experiment(env_name: str, hyperparams: dict, total_timesteps: int, experiment_name: str) -> float:
    """
    @definition : Entraîne un modèle avec des hyperparamètres spécifiques et l'évalue pour comparer les performances.
    @args/params : 
        env_name (str): Nom de l'environnement.
        hyperparams (dict): Dictionnaire des hyperparamètres pour DQN.
        total_timesteps (int): Nombre de pas d'entraînement.
        experiment_name (str): Nom de l'expérience pour l'affichage et les logs.
    @return : 
        float: La récompense moyenne de l'agent entraîné.
    """
    # création de l'environnement
    env = gym.make(env_name)
    
    print(f"\n--- Expérience : {experiment_name} ---")
    print(f"Hyperparamètres : {hyperparams}")
    
    # initialisation du modèle avec les paramètres spécifiés et logging TensorBoard
    model = DQN("MlpPolicy", env, verbose=0, tensorboard_log=f"./logs/dqn_lunarlander_experiments/{experiment_name}/", **hyperparams)
    
    # entraînement
    model.learn(total_timesteps=total_timesteps, tb_log_name=experiment_name)
    
    # évaluation sur 20 épisodes pour un résultat rapide
    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=20)
    print(f"Résultat {experiment_name} : Récompense moyenne = {mean_reward:.2f} +/- {std_reward:.2f}")
    
    return mean_reward

def train_optimal_agent(env_name: str, total_timesteps: int = 250000) -> None:
    """
    @definition : Entraîne l'agent final avec les meilleurs hyperparamètres (issus de l'optimisation) pour atteindre le score cible > 200.
    @args/params : 
        env_name (str): Nom de l'environnement.
        total_timesteps (int): Nombre de pas d'entraînement pour l'agent final.
    @return : 
        None
    """
    # configuration des hyperparamètres optimaux (inspirés de RL Baselines Zoo pour LunarLander)
    best_hyperparams = {
        "learning_rate": 6.3e-4,
        "batch_size": 128,
        "buffer_size": 50000,
        "learning_starts": 0,
        "gamma": 0.99,
        "target_update_interval": 250,
        "train_freq": 4,
        "gradient_steps": -1,
        "exploration_fraction": 0.12,
        "exploration_final_eps": 0.1,
        "policy_kwargs": dict(net_arch=[256, 256])
    }
    
    # création des environnements
    env = gym.make(env_name)
    eval_env = gym.make(env_name)
    
    # création du dossier pour la sauvegarde
    os.makedirs("models", exist_ok=True)
    
    # définition du callback pour évaluer et sauvegarder le meilleur modèle périodiquement
    eval_callback = EvalCallback(
        eval_env, 
        best_model_save_path='./models/',
        log_path='./logs/', 
        eval_freq=10000,
        deterministic=True, 
        render=False
    )
    
    print("\n--- Entraînement du modèle optimal ---")
    # création du modèle final
    model = DQN("MlpPolicy", env, verbose=1, tensorboard_log="./logs/dqn_lunarlander_optimal/", **best_hyperparams)
    
    # lancement de l'entraînement
    model.learn(total_timesteps=total_timesteps, callback=eval_callback, tb_log_name="optimal_run")
    
    # évaluation finale sur 100 épisodes comme spécifié dans l'ETAPE 2
    print("\nÉvaluation finale du meilleur modèle sur 100 épisodes...")
    best_model = DQN.load("./models/best_model")
    mean_reward, std_reward = evaluate_policy(best_model, eval_env, n_eval_episodes=100)
    
    print(f"Résultat Final : Récompense moyenne = {mean_reward:.2f} +/- {std_reward:.2f}")
    if mean_reward >= 200:
        print("🎯 Objectif atteint : la récompense moyenne est supérieure ou égale à 200 !")
    else:
        print("⚠️ L'objectif n'est pas encore atteint. Plus d'entraînement peut être nécessaire.")

def main():
    """
    @definition : Point d'entrée principal pour l'étape 2 (optimisation et entraînement du modèle final).
    @args/params : None
    @return : None
    """
    env_name = "LunarLander-v3"
    
    # phase d'expérimentation (courte durée pour voir la tendance des hyperparamètres)
    short_timesteps = 30000
    
    # 1. Baseline
    run_experiment(env_name, {}, short_timesteps, "Baseline")
    
    # 2. Test avec un learning rate différent
    run_experiment(env_name, {"learning_rate": 1e-3}, short_timesteps, "LR_1e-3")
    
    # 3. Test avec un réseau de neurones plus profond
    run_experiment(env_name, {"policy_kwargs": dict(net_arch=[256, 256])}, short_timesteps, "NetArch_256_256")
    
    # phase d'entraînement avec les hyperparamètres optimaux
    # 250_000 timesteps sont généralement suffisants pour dépasser 200 de moyenne avec ces hyperparamètres
    train_optimal_agent(env_name, total_timesteps=250000)

if __name__ == "__main__":
    main()
