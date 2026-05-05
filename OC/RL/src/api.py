from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List
import gymnasium as gym
from stable_baselines3 import DQN
import imageio
import numpy as np
import os
import uuid

app = FastAPI(title="LunarLander RL API", description="API pour interagir avec l'agent DQN entraîné sur LunarLander-v3")

# Chargement du modèle au démarrage de l'API
MODEL_PATH = "models/best_model"
try:
    model = DQN.load(MODEL_PATH)
    print("Modèle chargé avec succès.")
except Exception as e:
    model = None
    print(f"Erreur lors du chargement du modèle : {e}")

class StateInput(BaseModel):
    state: List[float]

@app.post("/predict")
def predict_action(input_data: StateInput):
    """
    @definition : Prédit l'action à prendre à partir d'un état donné.
    @args/params : 
        input_data (StateInput): Vecteur d'état de l'environnement (8 dimensions).
    @return : 
        dict: L'action prédite par le modèle.
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Modèle non chargé.")
    
    # conversion en tableau numpy
    obs = np.array(input_data.state)
    
    # prédiction de l'action de manière déterministe
    action, _ = model.predict(obs, deterministic=True)
    
    return {"action": int(action)}

@app.get("/simulate")
def simulate_episode():
    """
    @definition : Simule un épisode entier, enregistre la vidéo de l'atterrissage et la renvoie.
    @args/params : None
    @return : 
        FileResponse: Fichier MP4 contenant la vidéo de l'épisode.
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Modèle non chargé.")
    
    # Création de l'environnement avec rendu visuel
    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    
    obs, info = env.reset()
    images = []
    
    # Boucle de simulation
    max_steps = 1000
    for _ in range(max_steps):
        # Capture de l'image
        img = env.render()
        images.append(img)
        
        # Prédiction et étape (la logique RL tourne uniquement côté API)
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        
        if terminated or truncated:
            # Capture de la dernière image
            img = env.render()
            images.append(img)
            break
            
    env.close()
    
    # Sauvegarde de la vidéo
    os.makedirs("videos", exist_ok=True)
    filename = f"videos/simulation_{uuid.uuid4().hex[:8]}.mp4"
    
    # Sauvegarde en mp4 à 30 fps (nécessite imageio[ffmpeg])
    imageio.mimsave(filename, images, fps=30)
    
    return FileResponse(filename, media_type="video/mp4", filename="lunar_lander.mp4")
