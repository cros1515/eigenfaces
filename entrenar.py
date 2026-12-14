
# ============================================================
# PROYECTO: EIGENFACES - RECONOCIMIENTO DE IMAGENES
# Metodo: PCA + SVM
# Universidad Nacional del Altiplano - Puno
# ============================================================

from pathlib import Path
import time
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ============================================================
# 1. CONFIGURACION
# ============================================================

BASE = Path(__file__).resolve().parent
MODELOS = BASE / "modelos"
RESULTADOS = BASE / "resultados"

MODELOS.mkdir(exist_ok=True)
RESULTADOS.mkdir(exist_ok=True)

SEMILLA = 42
N_COMPONENTES = 100

inicio = time.time()

print("=" * 60)
print("SISTEMA EIGENFACES - PCA + SVM")
print("=" * 60)

# ============================================================
# 2. CARGA DEL DATASET
# ============================================================

print("\n[1/7] Cargando dataset Olivetti Faces...")

dataset = fetch_olivetti_faces(
    data_home=str(BASE / "datos"),
    shuffle=True,
    random_state=SEMILLA
)

X = dataset.data
y = dataset.target
imagenes = dataset.images

print(f"Total de imagenes: {len(X)}")
print(f"Numero de clases: {len(np.unique(y))}")
print(f"Dimension original: {X.shape[1]}")
print(f"Resolucion: {imagenes.shape[1:]}")

# ============================================================
# 3. VISUALIZACION DEL DATASET
# ============================================================

fig, axes = plt.subplots(4, 5, figsize=(11, 9))

for i, ax in enumerate(axes.ravel()):
    ax.imshow(imagenes[i], cmap="gray")
    ax.set_title(f"Clase {y[i]}")
    ax.axis("off")

fig.suptitle("Dataset Olivetti Faces", fontsize=17)
plt.tight_layout()
plt.savefig(
    RESULTADOS / "01_dataset.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# ============================================================
# 4. DIVISION DE DATOS
# ============================================================

print("\n[2/7] Dividiendo datos...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=SEMILLA,
    stratify=y
)

print(f"Entrenamiento: {len(X_train)} imagenes")
print(f"Prueba: {len(X_test)} imagenes")

# ============================================================
# 5. PCA Y ENTRENAMIENTO SVM
# ============================================================

print("\n[3/7] Entrenando PCA y SVM...")

pipeline = Pipeline([
    ("pca", PCA(
        n_components=N_COMPONENTES,
        whiten=True,
        svd_solver="randomized",
        random_state=SEMILLA
    )),
    ("svm", SVC(
        kernel="rbf",
        class_weight="balanced"
    ))
])

parametros = {
    "svm__C": [1, 10, 100, 1000],
    "svm__gamma": ["scale", 0.001, 0.01]
}

busqueda = GridSearchCV(
    pipeline,
    parametros,
    cv=3,
    scoring="accuracy",
    n_jobs=-1,
    verbose=1
)

busqueda.fit(X_train, y_train)

modelo = busqueda.best_estimator_
pca = modelo.named_steps["pca"]

print("\nMejores parametros:")
print(busqueda.best_params_)
print(f"Accuracy validacion: {busqueda.best_score_:.4f}")

# ============================================================
# 6. EVALUACION
# ============================================================

print("\n[4/7] Evaluando modelo...")

y_pred = modelo.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_test, y_pred,
    average="macro",
    zero_division=0
)

print("\n" + "=" * 60)
print("RESULTADOS DEL MODELO")
print("=" * 60)

print(f"Accuracy : {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall   : {recall * 100:.2f}%")
print(f"F1-score : {f1 * 100:.2f}%")

reporte = classification_report(
    y_test,
    y_pred,
    zero_division=0,
    output_dict=True
)

pd.DataFrame(reporte).transpose().to_csv(
    RESULTADOS / "reporte_clasificacion.csv"
)

# ============================================================
# 7. ROSTRO PROMEDIO
# ============================================================

print("\n[5/7] Generando graficos EigenFaces...")

plt.figure(figsize=(5, 5))
plt.imshow(pca.mean_.reshape(64, 64), cmap="gray")
plt.title("Rostro promedio del entrenamiento")
plt.axis("off")
plt.savefig(
    RESULTADOS / "02_rostro_promedio.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# ============================================================
# 8. VISUALIZACION DE EIGENFACES
# ============================================================

fig, axes = plt.subplots(4, 5, figsize=(12, 10))

for i, ax in enumerate(axes.ravel()):
    eigenface = pca.components_[i].reshape(64, 64)

    ax.imshow(eigenface, cmap="gray")
    ax.set_title(f"EigenFace {i + 1}")
    ax.axis("off")

fig.suptitle("Primeros 20 componentes principales", fontsize=17)
plt.tight_layout()
plt.savefig(
    RESULTADOS / "03_eigenfaces.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# ============================================================
# 9. VARIANZA EXPLICADA ACUMULADA
# ============================================================

varianza = np.cumsum(pca.explained_variance_ratio_) * 100

plt.figure(figsize=(10, 6))

plt.plot(
    range(1, N_COMPONENTES + 1),
    varianza,
    color="royalblue",
    linewidth=2.5
)

plt.axhline(
    y=95,
    color="red",
    linestyle="--",
    label="Referencia: 95%"
)

plt.title("Varianza explicada acumulada")
plt.xlabel("Numero de componentes principales")
plt.ylabel("Varianza explicada (%)")
plt.grid(alpha=0.3)
plt.legend()

plt.savefig(
    RESULTADOS / "04_varianza_explicada.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print(f"Varianza conservada: {varianza[-1]:.2f}%")

# ============================================================
# 10. RECONSTRUCCION DE IMAGENES
# ============================================================

cantidades = [5, 15, 30, 60, 100]
muestra = X_test[0]

coeficientes = pca.transform(muestra.reshape(1, -1))

fig, axes = plt.subplots(1, 6, figsize=(15, 4))

axes[0].imshow(muestra.reshape(64, 64), cmap="gray",
               vmin=0, vmax=1)
axes[0].set_title("Original")
axes[0].axis("off")

for i, k in enumerate(cantidades):

    reducidos = coeficientes.copy()
    reducidos[:, k:] = 0

    reconstruccion = pca.inverse_transform(reducidos)

    axes[i + 1].imshow(
        reconstruccion.reshape(64, 64),
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[i + 1].set_title(f"{k} componentes")
    axes[i + 1].axis("off")

fig.suptitle("Reconstruccion mediante PCA", fontsize=16)

plt.tight_layout()
plt.savefig(
    RESULTADOS / "05_reconstruccion.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# ============================================================
# 11. MATRIZ DE CONFUSION
# ============================================================

matriz = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(15, 13))

sns.heatmap(
    matriz,
    cmap="Blues",
    square=True,
    cbar=True,
    xticklabels=np.unique(y),
    yticklabels=np.unique(y)
)

plt.title("Matriz de confusion - EigenFaces + SVM")
plt.xlabel("Clase predicha")
plt.ylabel("Clase real")

plt.savefig(
    RESULTADOS / "06_matriz_confusion.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# ============================================================
# 12. VISUALIZACION DE PREDICCIONES
# ============================================================

fig, axes = plt.subplots(4, 5, figsize=(13, 11))

for i, ax in enumerate(axes.ravel()):

    correcto = y_test[i] == y_pred[i]

    ax.imshow(X_test[i].reshape(64, 64), cmap="gray")

    ax.set_title(
        f"Real: {y_test[i]} | Pred: {y_pred[i]}",
        color="green" if correcto else "red",
        fontsize=10
    )

    ax.axis("off")

fig.suptitle("Evaluacion visual de predicciones", fontsize=17)

plt.tight_layout()
plt.savefig(
    RESULTADOS / "07_predicciones.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# ============================================================
# 13. GRAFICO DE METRICAS
# ============================================================

nombres = ["Accuracy", "Precision", "Recall", "F1-score"]
valores = [accuracy, precision, recall, f1]

plt.figure(figsize=(9, 6))

barras = plt.bar(
    nombres,
    np.array(valores) * 100,
    color=["#2563eb", "#059669", "#d97706", "#7c3aed"]
)

for barra, valor in zip(barras, valores):
    plt.text(
        barra.get_x() + barra.get_width() / 2,
        barra.get_height() + 1,
        f"{valor * 100:.2f}%",
        ha="center",
        fontweight="bold"
    )

plt.ylim(0, 110)
plt.ylabel("Porcentaje (%)")
plt.title("Metricas de rendimiento")
plt.grid(axis="y", alpha=0.2)

plt.savefig(
    RESULTADOS / "08_metricas.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# ============================================================
# 14. GUARDAR MODELO Y RESULTADOS
# ============================================================

print("\n[6/7] Guardando modelo entrenado...")

joblib.dump(
    modelo,
    MODELOS / "eigenfaces_svm.joblib"
)

np.savez_compressed(
    MODELOS / "datos_prueba.npz",
    X_test=X_test,
    y_test=y_test,
    y_pred=y_pred
)

tiempo = time.time() - inicio

metricas = {
    "accuracy": float(accuracy),
    "precision_macro": float(precision),
    "recall_macro": float(recall),
    "f1_macro": float(f1),
    "accuracy_validacion": float(busqueda.best_score_),
    "componentes_pca": N_COMPONENTES,
    "dimension_original": int(X.shape[1]),
    "varianza_explicada": float(varianza[-1]),
    "imagenes_entrenamiento": len(X_train),
    "imagenes_prueba": len(X_test),
    "predicciones_correctas": int(np.sum(y_test == y_pred)),
    "predicciones_incorrectas": int(np.sum(y_test != y_pred)),
    "mejores_parametros": busqueda.best_params_,
    "tiempo_segundos": tiempo
}

with open(
    RESULTADOS / "metricas.json",
    "w",
    encoding="utf-8"
) as archivo:
    json.dump(metricas, archivo, indent=4)

print("\n[7/7] Proceso finalizado correctamente.")

print("=" * 60)
print(f"Tiempo total: {tiempo:.2f} segundos")
print(f"Predicciones correctas: {np.sum(y_test == y_pred)}")
print(f"Predicciones incorrectas: {np.sum(y_test != y_pred)}")
print(f"Modelo guardado en: {MODELOS}")
print(f"Graficos guardados en: {RESULTADOS}")
print("=" * 60)
