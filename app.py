from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import joblib

st.set_page_config(page_title="TrafiCam", page_icon="🚦", layout="wide")
DOSSIER = Path(__file__).resolve().parent

@st.cache_resource
def charger_modele():
    return joblib.load(DOSSIER / "modele_trafic.pkl")

try:
    model = charger_modele()
    colonnes = list(joblib.load(DOSSIER / "colonnes.pkl"))
except Exception as e:
    st.error("Impossible de charger le modèle ou les colonnes.")
    st.code(str(e))
    st.stop()

if len(colonnes) != model.n_features_in_:
    st.error("Le nombre de colonnes ne correspond pas au modèle entraîné.")
    st.stop()

heure_col = next((c for c in colonnes if c.lower().strip() in ["heure", "hour", "heures"]), None)

st.title(" TrafiCam")
st.caption("Celui-ci est une solution mis en place par CamTechnologie NB:L'Auteur Camille Dambonzo precise que camTechlogie n'a pas utiliser les donnees reel/ camilledambonzo6@gmail.com")

st.sidebar.header("Paramètres de circulation")
st.sidebar.write("Entrer les variables que tu veux prédire, Sachant que tout est numerique")
valeurs = {}
for nom in colonnes:
    if nom == heure_col:
        valeurs[nom] = st.sidebar.number_input(nom, 0, 23, 8, 1, key=f"v_{nom}")
    else:
        valeurs[nom] = st.sidebar.number_input(nom, value=0.0, step=1.0, key=f"v_{nom}")

st.sidebar.subheader("Seuils indicatifs de congestion")
seuil_faible = st.sidebar.number_input("Seuil trafic modéré", min_value=0.0, value=500.0, step=50.0)
seuil_fort = st.sidebar.number_input("Seuil trafic élevé", min_value=0.0, value=1000.0, step=50.0)
if seuil_fort <= seuil_faible:
    st.error("Le seuil élevé doit être supérieur au seuil modéré.")
    st.stop()

# Utiliser les noms et l'ordre exacts des variables de l'entraînement.
def predire(lignes):
    X = pd.DataFrame(lignes, columns=colonnes)
    return np.asarray(model.predict(X)).reshape(-1)

def categorie(valeur):
    if valeur < seuil_faible:
        return "🟢 Faible"
    if valeur < seuil_fort:
        return "🟠 Modérée"
    return "🔴 Élevée"

base = dict(valeurs)
valeur_actuelle = float(predire([base])[0])

t1, t2, t3, t4 = st.tabs(["📊 Tableau de bord", "📈 Courbe horaire", "🗺️ Carte de Kinshasa", "🤖 Prévisions"])

with t1:
    st.subheader("Situation estimée")
    a, b, c = st.columns(3)
    a.metric("Trafic prédit", f"{valeur_actuelle:,.0f}")
    b.metric("Congestion indicative", categorie(valeur_actuelle))
    c.metric("Variables du modèle", len(colonnes))
    st.write("Paramètres utilisés :")
    st.dataframe(pd.DataFrame([base]), hide_index=True)
    st.info("CamTechlogie pour les solutions numerique, Dataset simuler par Camille Dambonzo c ne sont pas les donnees reel")
    if valeur_actuelle < 0:
        st.warning("Le modèle linéaire prédit une valeur négative : revoir l'entraînement et la plage des variables.")

with t2:
    st.subheader("Estimation du trafic par heure")
    if heure_col is None:
        st.warning("Impossible de tracer une prédiction horaire : aucune colonne 'heure' (ou 'hour') dans les variables d'entraînement.")
    else:
        observations = []
        for h in range(24):
            ligne = dict(base)
            ligne[heure_col] = h
            observations.append(ligne)
        horaire = pd.DataFrame({"Heure": list(range(24)), "Trafic prédit": predire(observations)})
        st.line_chart(horaire, x="Heure", y="Trafic prédit")
        st.dataframe(horaire, hide_index=True)
        st.caption("Une seule variable (l'heure) change. Les cinq autres, ou plus, restent fixes. Avec une régression linéaire, la courbe peut être une droite. Il ne s'agit pas de données observées.")

with t3:
    st.subheader("Carte des axes de Kinshasa")
    st.write("La carte affiche les rues du fond cartographique, mais pas des bouchons en temps réel.")
    st.map(pd.DataFrame({"lat": [-4.32758], "lon": [15.31357]}), zoom=11)
    st.markdown("**Axes à explorer sur la carte :** Boulevard du 30 Juin, Boulevard Lumumba. Zoome sur les secteurs concernés.")
    st.caption("Le point central représente Kinshasa, pas une mesure du trafic....")
    fichier = st.file_uploader("Option : coordonnées d'axes (CSV avec colonnes nom, lat, lon)", type="csv")
    if fichier is not None:
        try:
            lieux = pd.read_csv(fichier)
            if not {"nom", "lat", "lon"}.issubset(lieux.columns):
                st.error("Le CSV doit contenir les colonnes nom, lat et lon.")
            else:
                lieux["lat"] = pd.to_numeric(lieux["lat"], errors="coerce")
                lieux["lon"] = pd.to_numeric(lieux["lon"], errors="coerce")
                lieux = lieux.dropna(subset=["lat", "lon"])
                lieux = lieux[lieux["lat"].between(-90, 90) & lieux["lon"].between(-180, 180)]
                if lieux.empty:
                    st.warning("Aucune coordonnée valide dans le CSV.")
                else:
                    st.map(lieux, latitude="lat", longitude="lon", zoom=11)
                    st.dataframe(lieux[["nom", "lat", "lon"]], hide_index=True)
        except Exception as e:
            st.error(f"Lecture du CSV impossible : {e}")

with t4:
    st.subheader("Prévisions selon les heures à venir")
    if heure_col is None:
        st.warning("Prévisions horaires indisponibles sans variable 'heure' dans le modèle.")
    else:
        n = st.slider("Nombre d'heures à simuler", 1, 24, 6)
        debut = int(base[heure_col])
        entrees = []
        for i in range(1, n + 1):
            ligne = dict(base)
            ligne[heure_col] = (debut + i) % 24
            entrees.append(ligne)
        valeurs_prevues = predire(entrees)
        avenir = pd.DataFrame({
            "Dans (heures)": list(range(1, n + 1)),
            "Heure": [(debut + i) % 24 for i in range(1, n + 1)],
            "Trafic prédit": valeurs_prevues,
            "Congestion indicative": [categorie(float(v)) for v in valeurs_prevues]
        })
        st.line_chart(avenir, x="Dans (heures)", y="Trafic prédit")
        st.dataframe(avenir, hide_index=True)
        st.download_button("Télécharger les prévisions CSV", avenir.to_csv(index=False).encode("utf-8-sig"), "previsions_trafic.csv", "text/csv")
        st.warning("Simulation de scénarios horaires seulement : autres variables inchangées, y compris le jour lors du passage à minuit. BA DONNEES TOSALELI EZA REEL TE OOOH.")
