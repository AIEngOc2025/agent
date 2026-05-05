import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.evaluation import evaluate_policy
import os

def train_sb3_dqn():
    """
    @definition : Entraîne un agent DQN sur CartPole-v1 en utilisant Stable-Baselines3.
    @args/params : None
    @return : None
    """
    # Création de l'environnement
    env = gym.make("CartPole-v1")

    # Instanciation du modèle DQN
    # 'MlpPolicy' indique un réseau de neurones multicouches (Multi-layer Perceptron)
    # verbose=1 permet d'afficher les logs d'entraînement
    print("Initialisation du modèle Stable-Baselines3...")
    model = DQN(
        "MlpPolicy", 
        env, 
        verbose=1, 
        learning_rate=1e-3,
        buffer_size=10000,
        learning_starts=1000,
        batch_size=64,
        tau=0.1,
        gamma=0.99,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=10,
        exploration_fraction=0.1,
        exploration_final_eps=0.05,
        device="auto" # utilisera MPS sur Mac ARM si disponible
    )

    # Entraînement de l'agent
    # 25 000 pas de temps (timesteps) est une valeur standard pour CartPole
    print("\nDébut de l'entraînement SB3 (25 000 pas)...")
    model.learn(total_timesteps=25000, progress_bar=True)

    # Évaluation de la politique entraînée
    print("\nÉvaluation de l'agent sur 100 épisodes...")
    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=100)
    print(f"Récompense moyenne : {mean_reward:.2f} +/- {std_reward:.2f}")

    # Sauvegarde du modèle
    model_path = "dqn_cartpole_sb3"
    model.save(model_path)
    print(f"Modèle sauvegardé sous '{model_path}.zip'.")

    # Nettoyage
    env.close()

if __name__ == "__main__":
    train_sb3_dqn()
