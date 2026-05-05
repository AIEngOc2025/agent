import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
import gymnasium as env_lib
import gymnasium as gym
import matplotlib.pyplot as plt
from collections import deque, namedtuple

#%% definition de la classe dqn

class DQN(nn.Module):
    """
    @definition : Réseau de neurones simple pour l'approximation de la Q-function.
    @args/params : state_size (int) - Dimension de l'espace d'état
                  action_size (int) - Nombre d'actions possibles
    @return : Instance du modèle DQN.
    """
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        # première couche linéaire : entrée -> 128 neurones
        self.fc1 = nn.Linear(state_size, 128)
        # deuxième couche linéaire : 128 -> 128 neurones
        self.fc2 = nn.Linear(128, 128)
        # couche de sortie : 128 -> nombre d'actions
        self.fc3 = nn.Linear(128, action_size)

    def forward(self, x):
        """
        @definition : Définit le passage des données à travers le réseau (forward pass).
        @args/params : x (torch.Tensor) - Tenseur d'entrée représentant l'état.
        @return : (torch.Tensor) - Q-values prédites pour chaque action.
        """
        # activation ReLU sur les couches cachées
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        # pas d'activation sur la couche de sortie pour les Q-values
        return self.fc3(x)


#%% Definition de la class replaybuffer
class ReplayBuffer:
    """
    @definition : Buffer pour stocker les transitions d'expérience (S, A, R, S').
    @args/params : capacity (int) - Taille maximale du buffer.
    @return : Instance du ReplayBuffer.
    """
    def __init__(self, capacity):
        # utilisation de deque avec une taille max pour gérer l'effacement automatique
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """
        @definition : Ajoute une nouvelle expérience dans le buffer.
        @args/params : state, action, reward, next_state, done - les éléments d'une transition.
        @return : None
        """
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """
        @definition : Tire aléatoirement un lot d'expériences du buffer.
        @args/params : batch_size (int) - Nombre d'expériences à extraire.
        @return : list - Un lot de transitions échantillonnées.
        """
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        """
        @definition : Retourne le nombre actuel d'éléments dans le buffer.
        @args/params : None
        @return : int - Taille actuelle du buffer.
        """
        return len(self.buffer)

# Définition des hyperparamètres
BATCH_SIZE = 128
GAMMA = 0.99
EPS_START = 0.9
EPS_END = 0.05
EPS_DECAY = 1000
TAU = 0.005
LR = 1e-4

# fonctions utilitaires
def select_action(state, policy_net, steps_done, n_actions):
    """
    @definition : Sélectionne une action en utilisant une stratégie epsilon-greedy.
    @args/params : state (torch.Tensor) - État actuel
                  policy_net (DQN) - Réseau de neurones de politique
                  steps_done (int) - Nombre de pas effectués (pour le decay d'epsilon)
                  n_actions (int) - Nombre d'actions possibles
    @return : torch.Tensor - Action choisie
    """
    sample = random.random()
    eps_threshold = EPS_END + (EPS_START - EPS_END) * \
        np.exp(-1. * steps_done / EPS_DECAY)
    
    if sample > eps_threshold:
        with torch.no_grad():
            # exploitation : on prend l'action avec la plus grande Q-value
            return policy_net(state).max(1)[1].view(1, 1)
    else:
        # exploration : action aléatoire
        return torch.tensor([[random.randrange(n_actions)]], dtype=torch.long)

def optimize_model(policy_net, target_net, memory, optimizer):
    """
    @definition : Effectue une étape d'optimisation du réseau de neurones.
    @args/params : policy_net (DQN) - Réseau actuel
                  target_net (DQN) - Réseau cible
                  memory (ReplayBuffer) - Buffer d'expérience
                  optimizer (torch.optim.Optimizer) - Optimiseur
    @return : None
    """
    if len(memory) < BATCH_SIZE:
        return

    transitions = memory.sample(BATCH_SIZE)
    # transposition du batch (voir tutoriel PyTorch)
    batch = list(zip(*transitions))

    state_batch = torch.cat([torch.from_numpy(s).float().unsqueeze(0) for s in batch[0]])
    action_batch = torch.cat(batch[1])
    reward_batch = torch.cat([torch.tensor([r]) for r in batch[2]])
    next_state_batch = torch.cat([torch.from_numpy(s).float().unsqueeze(0) for s in batch[3]])
    done_batch = torch.tensor(batch[4], dtype=torch.float)

    # Calcul de Q(s_t, a)
    state_action_values = policy_net(state_batch).gather(1, action_batch)

    # Calcul de V(s_{t+1}) pour tous les états suivants
    with torch.no_grad():
        next_state_values = target_net(next_state_batch).max(1)[0]
    
    # Calcul des valeurs Q cibles attendues : R + gamma * max Q(s', a')
    expected_state_action_values = reward_batch + (GAMMA * next_state_values * (1 - done_batch))

    # Calcul de la perte de Huber
    criterion = nn.SmoothL1Loss()
    loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))

    # Optimisation du modèle
    optimizer.zero_grad()
    loss.backward()
    # Gradient clipping pour la stabilité
    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 100)
    optimizer.step()

def train_dqn():
    """
    @definition : Boucle principale d'entraînement pour CartPole-v1.
    @args/params : None
    @return : list - Historique des récompenses par épisode
    """
    env = gym.make("CartPole-v1")
    n_actions = env.action_space.n
    state, _ = env.reset()
    n_observations = len(state)

    # Initialisation des réseaux
    policy_net = DQN(n_observations, n_actions)
    target_net = DQN(n_observations, n_actions)
    target_net.load_state_dict(policy_net.state_dict())

    optimizer = optim.AdamW(policy_net.parameters(), lr=LR, amsgrad=True)
    memory = ReplayBuffer(10000)

    steps_done = 0
    episode_durations = []
    num_episodes = 200

    print(f"Début de l'entraînement sur {num_episodes} épisodes...")

    for i_episode in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0
        
        for t in range(500): # max 500 pas par épisode pour CartPole-v1
            state_tensor = torch.from_numpy(state).float().unsqueeze(0)
            action = select_action(state_tensor, policy_net, steps_done, n_actions)
            steps_done += 1
            
            next_state, reward, terminated, truncated, _ = env.step(action.item())
            done = terminated or truncated
            total_reward += reward
            
            # stockage de la transition
            memory.push(state, action, reward, next_state, done)
            
            # passage à l'état suivant
            state = next_state

            # optimisation
            optimize_model(policy_net, target_net, memory, optimizer)

            # mise à jour "soft" du target network
            target_net_state_dict = target_net.state_dict()
            policy_net_state_dict = policy_net.state_dict()
            for key in policy_net_state_dict:
                target_net_state_dict[key] = policy_net_state_dict[key] * TAU + target_net_state_dict[key] * (1 - TAU)
            target_net.load_state_dict(target_net_state_dict)

            if done:
                episode_durations.append(total_reward)
                break
        
        if (i_episode + 1) % 50 == 0:
            avg_reward = np.mean(episode_durations[-50:])
            print(f"Épisode {i_episode + 1}/{num_episodes} - Récompense moyenne (50 derniers) : {avg_reward:.2f}")

    print("Entraînement terminé.")
    return episode_durations

if __name__ == "__main__":
    rewards = train_dqn()
    
    # Affichage du graphique
    plt.figure(figsize=(10, 5))
    plt.plot(rewards)
    plt.title("Évolution des récompenses (DQN Manuel)")
    plt.xlabel("Épisodes")
    plt.ylabel("Récompense")
    plt.grid(True)
    #plt.savefig("dqn_manual_rewards.png")
    #print("Graphique sauvegardé sous 'dqn_manual_rewards.png'.")
    plt.show()
