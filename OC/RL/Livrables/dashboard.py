# Contient l'API et le GUI
import streamlit as st
import requests
import os
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Eagle-1 Dashboard", layout="wide")
st.title("🚀 Pilote Automatique Eagle-1 (LunarLander)")

tab1, tab2 = st.tabs(["🎮 Simulation", "📊 Tableau de Bord (Métriques)"])

with tab1:
    st.header("Simulation de l'atterrissage")
    st.write("Cliquez sur le bouton pour lancer une simulation complète via l'API. L'API exécute le modèle DQN et génère une vidéo (toute la logique RL est côté serveur).")
    
    if st.button("Lancer la simulation"):
        with st.spinner("Simulation en cours sur le serveur..."):
            try:
                # Appel de l'API pour récupérer la vidéo de l'épisode simulé
                response = requests.get(f"{API_URL}/simulate", stream=True)
                if response.status_code == 200:
                    video_path = "temp_sim.mp4"
                    with open(video_path, "wb") as f:
                        for chunk in response.iter_content(chunk_size=1024):
                            f.write(chunk)
                    
                    st.success("Simulation terminée !")
                    # Affichage de la vidéo de la partie
                    st.video(video_path)
                else:
                    st.error(f"Erreur API : {response.status_code} - Assurez-vous que l'API est lancée.")
            except Exception as e:
                st.error(f"Impossible de se connecter à l'API. Est-elle lancée via `uv run uvicorn src.api:app` ? ({e})")

with tab2:
    st.header("Analyse de l'Entraînement")
    
    log_dir = "./logs/dqn_lunarlander_optimal/"
    if not os.path.exists(log_dir):
        st.warning("Les logs TensorBoard n'ont pas encore été trouvés. Veuillez exécuter l'ÉTAPE 2.")
    else:
        # Trouver le dossier de run
        runs = os.listdir(log_dir)
        runs.sort(reverse=True) # Prendre le dernier run
        
        if len(runs) > 0:
            run_path = os.path.join(log_dir, runs[0])
            st.write(f"Affichage des données du dernier run : `{runs[0]}`")
            
            # Chargement des événements TensorBoard
            event_acc = EventAccumulator(run_path)
            event_acc.Reload()
            
            # Récupération des récompenses moyennes
            tag_eval = "eval/mean_reward"
            tag_rollout = "rollout/ep_rew_mean"
            
            col1, col2 = st.columns(2)
            
            if tag_rollout in event_acc.Tags()["scalars"]:
                with col1:
                    st.subheader("Récompense Moyenne (Entraînement)")
                    events = event_acc.Scalars(tag_rollout)
                    df_train = pd.DataFrame([(e.step, e.value) for e in events], columns=["Étape", "Récompense"])
                    st.line_chart(df_train.set_index("Étape"))
            
            if tag_eval in event_acc.Tags()["scalars"]:
                with col2:
                    st.subheader("Récompense Moyenne (Évaluation)")
                    events = event_acc.Scalars(tag_eval)
                    df_eval = pd.DataFrame([(e.step, e.value) for e in events], columns=["Étape", "Récompense"])
                    st.line_chart(df_eval.set_index("Étape"))
            else:
                st.info("Les données d'évaluation ne sont pas encore disponibles.")
