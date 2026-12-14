
# ============================================================
# SISTEMA EIGENFACES - INTERFAZ GRAFICA
# Universidad Nacional del Altiplano - Puno
# PCA + SVM
# ============================================================

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from PIL import Image, ImageOps

# ============================================================
# 1. CONFIGURACION
# ============================================================

st.set_page_config(
    page_title="EigenFaces | Reconocimiento de imagenes",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE = Path(__file__).resolve().parent
MODELOS = BASE / "modelos"
RESULTADOS = BASE / "resultados"

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}
[data-testid="stMetric"] {
    border: 1px solid #64748b55;
    padding: 18px;
    border-radius: 12px;
}
.main-header {
    background: linear-gradient(120deg, #0f172a, #1d4ed8);
    padding: 30px;
    border-radius: 15px;
    color: white;
    margin-bottom: 25px;
}
.main-header h1 {
    color: white;
    margin: 0;
}
.main-header p {
    color: #dbeafe;
    margin-top: 10px;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# 2. CARGA DEL MODELO
# ============================================================

@st.cache_resource
def cargar_modelo():
    return joblib.load(
        MODELOS / "eigenfaces_svm.joblib"
    )

@st.cache_data
def cargar_datos():

    with open(
        RESULTADOS / "metricas.json",
        encoding="utf-8"
    ) as archivo:
        metricas = json.load(archivo)

    datos = np.load(
        MODELOS / "datos_prueba.npz"
    )

    return (
        metricas,
        datos["X_test"],
        datos["y_test"],
        datos["y_pred"]
    )

try:
    modelo = cargar_modelo()
    metricas, X_test, y_test, y_pred = cargar_datos()

except Exception as error:
    st.error(
        "No se encontraron los archivos del entrenamiento."
    )
    st.code("python entrenar.py")
    st.write(error)
    st.stop()

pca = modelo.named_steps["pca"]

# ============================================================
# 3. FUNCIONES AUXILIARES
# ============================================================

def mostrar_grafico(nombre):

    ruta = RESULTADOS / nombre

    if ruta.exists():
        st.image(str(ruta), use_container_width=True)
    else:
        st.warning(f"No se encontro {nombre}")


def mostrar_rostro(vector, titulo):

    fig, ax = plt.subplots(figsize=(4, 4))

    ax.imshow(
        vector.reshape(64, 64),
        cmap="gray",
        vmin=0,
        vmax=1
    )

    ax.set_title(titulo)
    ax.axis("off")

    st.pyplot(fig)
    plt.close(fig)


def reconstruir(vector, k):

    componentes = pca.transform(
        vector.reshape(1, -1)
    )

    componentes[:, k:] = 0

    reconstruccion = pca.inverse_transform(
        componentes
    )

    return reconstruccion.ravel()


# ============================================================
# 4. MENU LATERAL
# ============================================================

with st.sidebar:

    st.title("🧠 EigenFaces")

    st.caption("Sistema de reconocimiento de imagenes")

    st.divider()

    menu = st.radio(
        "MENU PRINCIPAL",
        [
            "Panel principal",
            "Reconocimiento experimental",
            "Explorador EigenFaces",
            "Reconstruccion facial",
            "Evaluacion del modelo"
        ]
    )

    st.divider()

    st.success("Modelo entrenado y disponible")

    st.metric(
        "Exactitud",
        f"{metricas['accuracy'] * 100:.2f}%"
    )

    st.caption("Algoritmo: PCA + SVM")
    st.caption("Dataset: Olivetti Faces")
    st.caption("Universidad Nacional del Altiplano")


# ============================================================
# 5. PANEL PRINCIPAL
# ============================================================

if menu == "Panel principal":

    st.markdown("""
    <div class="main-header">
        <h1>Sistema de reconocimiento EigenFaces</h1>
        <p>Analisis de componentes principales y
        maquinas de vectores de soporte</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Exactitud",
        f"{metricas['accuracy'] * 100:.2f}%"
    )

    c2.metric(
        "Precision",
        f"{metricas['precision_macro'] * 100:.2f}%"
    )

    c3.metric(
        "Recall",
        f"{metricas['recall_macro'] * 100:.2f}%"
    )

    c4.metric(
        "F1-score",
        f"{metricas['f1_macro'] * 100:.2f}%"
    )

    st.divider()

    st.subheader("Acerca del proyecto")

    st.write("""
    Este sistema implementa EigenFaces mediante el
    analisis de componentes principales (PCA).
    Posteriormente, utiliza una maquina de vectores
    de soporte (SVM) para clasificar las imagenes
    del conjunto experimental Olivetti Faces.
    """)

    st.markdown("""
    **Flujo de procesamiento:**

    Imagen de entrada → Vector de pixeles →
    PCA → SVM → Clase predicha
    """)

    c1, c2, c3 = st.columns(3)

    c1.metric("Imagenes totales", 400)
    c2.metric("Clases experimentales", 40)
    c3.metric("Componentes PCA", pca.n_components_)

    st.subheader("Dataset utilizado")

    mostrar_grafico("01_dataset.png")

    st.info("""
    El modelo fue entrenado con 300 imagenes y
    evaluado con 100 imagenes independientes.
    """)


# ============================================================
# 6. RECONOCIMIENTO EXPERIMENTAL
# ============================================================

elif menu == "Reconocimiento experimental":

    st.title("Reconocimiento experimental")

    st.write("""
    Seleccione una imagen del conjunto de prueba
    para comprobar el funcionamiento del clasificador.
    """)

    filtro = st.selectbox(
        "Tipo de muestra",
        [
            "Todas las imagenes",
            "Predicciones correctas",
            "Predicciones incorrectas"
        ]
    )

    if filtro == "Predicciones correctas":
        indices = np.where(y_test == y_pred)[0]

    elif filtro == "Predicciones incorrectas":
        indices = np.where(y_test != y_pred)[0]

    else:
        indices = np.arange(len(X_test))

    if len(indices) == 0:
        st.info("No existen muestras para este filtro.")
        st.stop()

    indice = st.selectbox(
        "Seleccione una imagen",
        indices.tolist(),
        format_func=lambda i: f"Imagen de prueba {i + 1}"
    )

    muestra = X_test[indice]

    c1, c2 = st.columns(2)

    with c1:

        st.subheader("Imagen de entrada")

        mostrar_rostro(
            muestra,
            "Imagen del conjunto de prueba"
        )

    with c2:

        st.subheader("Resultado de clasificacion")

        if st.button(
            "Ejecutar reconocimiento",
            type="primary",
            use_container_width=True
        ):

            prediccion = int(
                modelo.predict(
                    muestra.reshape(1, -1)
                )[0]
            )

            real = int(y_test[indice])

            st.metric(
                "Clase predicha",
                f"Clase {prediccion}"
            )

            st.metric(
                "Clase real",
                f"Clase {real}"
            )

            if prediccion == real:
                st.success("Clasificacion correcta")
            else:
                st.error("Clasificacion incorrecta")

            st.write(
                "Dimensiones originales:",
                len(muestra)
            )

            st.write(
                "Componentes utilizados:",
                pca.n_components_
            )

    st.caption("""
    Demostracion limitada a las clases experimentales
    del dataset. No identifica personas desconocidas.
    """)


# ============================================================
# 7. EXPLORADOR EIGENFACES
# ============================================================

elif menu == "Explorador EigenFaces":

    st.title("Explorador de componentes principales")

    st.write("""
    Los EigenFaces representan patrones de variacion
    obtenidos mediante el algoritmo PCA.
    """)

    c1, c2 = st.columns([1, 2])

    with c1:

        st.subheader("Rostro promedio")

        mostrar_rostro(
            pca.mean_,
            "Media del entrenamiento"
        )

    with c2:

        st.subheader("Componente principal")

        componente = st.slider(
            "Numero de EigenFace",
            1,
            pca.n_components_,
            1
        )

        eigenface = pca.components_[
            componente - 1
        ].reshape(64, 64)

        fig, ax = plt.subplots(figsize=(5, 4))

        ax.imshow(eigenface, cmap="gray")
        ax.set_title(f"EigenFace {componente}")
        ax.axis("off")

        st.pyplot(fig)
        plt.close(fig)

        varianza = (
            pca.explained_variance_ratio_[
                componente - 1
            ] * 100
        )

        st.metric(
            "Varianza del componente",
            f"{varianza:.4f}%"
        )

    st.divider()

    st.subheader("Primeros 20 EigenFaces")

    mostrar_grafico("03_eigenfaces.png")

    st.subheader("Varianza explicada acumulada")

    mostrar_grafico("04_varianza_explicada.png")


# ============================================================
# 8. RECONSTRUCCION FACIAL
# ============================================================

elif menu == "Reconstruccion facial":

    st.title("Reconstruccion de imagenes mediante PCA")

    st.write("""
    Explore como cambia la reconstruccion de una
    imagen al variar el numero de componentes.
    """)

    origen = st.radio(
        "Origen de la imagen",
        [
            "Dataset de prueba",
            "Cargar imagen propia"
        ],
        horizontal=True
    )

    muestra = None

    if origen == "Dataset de prueba":

        indice = st.slider(
            "Imagen de prueba",
            0,
            len(X_test) - 1,
            0
        )

        muestra = X_test[indice]

    else:

        archivo = st.file_uploader(
            "Seleccione una imagen",
            type=["png", "jpg", "jpeg"]
        )

        if archivo is not None:

            imagen = Image.open(archivo)

            imagen = ImageOps.fit(
                imagen.convert("L"),
                (64, 64),
                method=Image.Resampling.LANCZOS
            )

            muestra = (
                np.asarray(
                    imagen,
                    dtype=np.float32
                ) / 255.0
            ).ravel()

            st.info("""
            La imagen se utiliza exclusivamente para
            analizar su reconstruccion mediante PCA.
            """)

    if muestra is not None:

        k = st.slider(
            "Cantidad de componentes principales",
            1,
            pca.n_components_,
            30
        )

        reconstruccion = reconstruir(muestra, k)

        c1, c2 = st.columns(2)

        with c1:
            mostrar_rostro(muestra, "Imagen original")

        with c2:
            mostrar_rostro(
                reconstruccion,
                f"Reconstruccion con {k} componentes"
            )

        mse = np.mean(
            (muestra - reconstruccion) ** 2
        )

        varianza = np.sum(
            pca.explained_variance_ratio_[:k]
        ) * 100

        reduccion = (
            1 - k / len(muestra)
        ) * 100

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Varianza acumulada",
            f"{varianza:.2f}%"
        )

        c2.metric(
            "Error MSE",
            f"{mse:.6f}"
        )

        c3.metric(
            "Reduccion dimensional",
            f"{reduccion:.2f}%"
        )

    st.divider()

    st.subheader("Comparacion de reconstrucciones")

    mostrar_grafico("05_reconstruccion.png")


# ============================================================
# 9. EVALUACION DEL MODELO
# ============================================================

elif menu == "Evaluacion del modelo":

    st.title("Evaluacion del rendimiento")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Accuracy",
        f"{metricas['accuracy'] * 100:.2f}%"
    )

    c2.metric(
        "Precision",
        f"{metricas['precision_macro'] * 100:.2f}%"
    )

    c3.metric(
        "Recall",
        f"{metricas['recall_macro'] * 100:.2f}%"
    )

    c4.metric(
        "F1-score",
        f"{metricas['f1_macro'] * 100:.2f}%"
    )

    st.divider()

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Predicciones correctas",
        metricas["predicciones_correctas"]
    )

    c2.metric(
        "Predicciones incorrectas",
        metricas["predicciones_incorrectas"]
    )

    c3.metric(
        "Validacion cruzada",
        f"{metricas['accuracy_validacion'] * 100:.2f}%"
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Metricas",
        "Matriz de confusion",
        "Predicciones",
        "Reporte detallado"
    ])

    with tab1:

        mostrar_grafico("08_metricas.png")

    with tab2:

        mostrar_grafico("06_matriz_confusion.png")

    with tab3:

        mostrar_grafico("07_predicciones.png")

    with tab4:

        reporte = pd.read_csv(
            RESULTADOS / "reporte_clasificacion.csv",
            index_col=0
        )

        st.dataframe(
            reporte,
            use_container_width=True
        )

        st.download_button(
            "Descargar reporte CSV",
            data=reporte.to_csv(),
            file_name="reporte_eigenfaces.csv",
            mime="text/csv"
        )

    st.subheader("Configuracion del modelo")

    st.json(metricas["mejores_parametros"])

    st.metric(
        "Tiempo de entrenamiento y evaluacion",
        f"{metricas['tiempo_segundos']:.2f} segundos"
    )

# ============================================================
# 10. PIE DE PAGINA
# ============================================================

st.divider()

st.caption(
    "Proyecto academico | Redes Neuronales | "
    "Universidad Nacional del Altiplano - Puno | 2026"
)
