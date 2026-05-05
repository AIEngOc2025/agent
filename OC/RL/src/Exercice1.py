# %%%
#!uv run pip install "gymnasium[classic-control]"
import gymnasium as gym
#%%
# Créer  l'environment -
#  CartPole-v1 est un environnement classique de contrôle où l'objectif est de 
# maintenir un poteau en équilibre sur un chariot en mouvement. 
# L'agent peut pousser le chariot vers la gauche ou la droite pour essayer de garder le poteau droit.
env = gym.make("CartPole-v1", render_mode="human")

# reinitialiser l'environnement pour obtenir la première observation
# observation: ce que l'agent peut "voir"
# - position du chariot ,  
# - sa vitesse 
# - l'angle du poteau 
# - sa vitesse angulaire du poteau
# info: informations de débogage supplémentaires (généralement pas nécessaires pour l'apprentissage
observation, info = env.reset()

# afficher la première observation
print(f"Starting observation: {observation}")

# Exemple: [ 0.01234567 -0.00987654  0.02345678  0.01456789]
# [position du chariot, vitesse du chariot, angle du poteau, vitesse angulaire du poteau]

#%% afficher l'espace des observations
print(f"Espace des observations/états: {env.observation_space}\n")


# esppaces des actions
print(f"Espace des actions: {env.action_space}\n")
# action 0 = push cart left, action 1 = push cart right

#%% Echantillon d'espace et d'action
print(f"échantillon d'espace:,{env.observation_space.sample()}\n")

# échantillon d'action
print(f"échantillon d'action: {env.action_space.sample()}\n")



#%% interagir avec l'environnement
# réaliser 10 episodes d'interaction aléatoire avec l'environnement
episodes=10
for episode in range(episodes):
    # initialisation de l'environnement des paramètres de contrôle pour chaque épisode
    observation, info = env.reset()
    episode_over = False
    total_reward = 0

    # boucle d'interaction pour un épisode
    while not episode_over:
        # Choix aléatoire de l'action: 0 = push cart left, 1 = push cart right
        action = env.action_space.sample() 

        # réaliser l'action et voir ce qui se passe
        observation, reward, terminated, truncated, info = env.step(action)

        # reward: +1 pour chaque étape où le poteau reste droit
        # terminated: True si le poteau tombe trop loin (l'agent a échoué)
        # truncated: True si nous atteignons la limite de temps (500 étapes)

        total_reward += reward
        episode_over = terminated or truncated

    print(f"épisode {episode+1} ---  Total reward: {total_reward}")
print(f"Tous les épisodes sont terminés!\n Total reward = {total_reward}")
env.close()

# %%
# modifying the environment


# %%