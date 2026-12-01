import os
import joblib
import numpy as np
import streamlit as st

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Iris Species Predictor (K-Means)",
    page_icon="🌸",
    layout="wide",
)

# --- ACADEMIC HEADER ---
col_logo_left, col_header, col_logo_right = st.columns([1, 4, 1])

with col_logo_left:
  if os.path.exists("logo_univ.png"):
    st.image("logo_univ.png", width=110)

with col_header:
  st.markdown(
      """
        <div style="text-align: center; line-height: 1.5; padding-top: 10px;">
            <h3 style="margin: 0; color: #1a5276;">
                Intelligence artificielle appliquée aux sciences et technologies
            </h3>
        </div>
        """,
      unsafe_allow_html=True,
  )

with col_logo_right:
  if os.path.exists("logo_fac.png"):
    st.image("logo_fac.png", width=110)

st.markdown("---")


# --- LOAD MODEL BUNDLE ---
@st.cache_resource
def load_bundle():
  file_path = "iris_kmeans_bundle.pkl"
  if os.path.exists(file_path):
    return joblib.load(file_path)
  return None


bundle = load_bundle()

# --- MAIN INTERFACE ---
st.title("🌸 Outil de Prédiction d'Espèces d'Iris ")

# --- CENTERED BLUE BOX ---
st.markdown(
    """
    <div style="background-color: #e8f4f9; padding: 20px; border-radius: 10px; border-left: 5px solid #007bff; text-align: center; margin-bottom: 20px;">
        <span style="color: #0056b3; font-size: 18px; font-weight: bold;">
            Entrez les mesures de la fleur pour prédire son cluster et son espèce
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

if bundle is None:
  st.error(
      "Erreur : Impossible de trouver 'iris_kmeans_bundle.pkl'. Placez-le dans"
      " le même dossier que tp.py !"
  )
else:
  # Sidebar for Inputs
  with st.sidebar:
    st.header("Mesures de la fleur")
    long_sepale = st.slider("Longueur du sépale (cm)", 4.0, 8.0, 5.8, step=0.1)
    larg_sepale = st.slider("Largeur du sépale (cm)", 2.0, 4.5, 3.0, step=0.1)
    long_petale = st.slider("Longueur du pétale (cm)", 1.0, 7.0, 4.3, step=0.1)
    larg_petale = st.slider("Largeur du pétale (cm)", 0.1, 2.5, 1.3, step=0.1)

    st.markdown("---")
    predict_btn = st.button("Prédire l'espèce")

  # --- PREDICTION LOGIC ---
  if predict_btn:
    # 1. Input array matching num_cols order
    X_new = np.array([[long_sepale, larg_sepale, long_petale, larg_petale]])

    # 2. Scale using the saved StandardScaler
    X_scaled = bundle["scaler"].transform(X_new)

    # 3. Predict cluster and map to species name
    cluster_id = int(bundle["kmeans"].predict(X_scaled)[0])
    predicted_species = bundle["cluster_to_species"][cluster_id]

    # 4. Layout for Results
    st.subheader("Résultats de la prédiction")
    c1, c2 = st.columns(2)
    c1.metric("Cluster K-Means", f"Cluster {cluster_id}")
    c2.metric("Espèce prédite", f"Iris {predicted_species.capitalize()}")

    # --- CENTERED SUCCESS MESSAGE ---
    st.markdown(
        """
            <div style="text-align: center; padding: 10px; color: #155724; background-color: #d4edda; border-radius: 5px; margin-top: 20px;">
                Prédiction calculée avec le modèle K-Means (k = 3) et StandardScaler.
            </div>
            """,
        unsafe_allow_html=True,
    )

st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; font-size: 15px; color: #34495e; line-height: 1.6; padding-top: 5px;">
        <strong>Dr. LAKHDARI Chafika</strong> &nbsp;|&nbsp; Academic year: <strong>2026/2027</strong><br>
        université alger 1 BENYOUCEF BENKHEDDA
    </div>
    """,
    unsafe_allow_html=True,
)