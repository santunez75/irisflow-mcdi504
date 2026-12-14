# IrisFlow — MCDI504 Machine Learning I

Avance del proyecto ABP, **Fase 1: definición y orientación de la situación** (Grupo 4).
Universidad Andrés Bello · Magíster en Ciencia de Datos e Inteligencia Artificial · diciembre de 2026.

## Problema

IrisFlow (caso ficticio) recibe flores de iris de tres especies y hoy asigna la especie por inspección visual.
Con un registro histórico de 150 flores medidas (largo y ancho de sépalo y pétalo) y con especie verificada,
se busca definir el enfoque de Machine Learning para asignar la especie de forma automática.

**Decisión de la Fase 1 (D8):** aprendizaje supervisado de **clasificación multiclase** (`Species`, 3 clases).
En esta fase **no se entrena ningún modelo**: se verifica la fuente, la calidad y la señal de los datos.

## Estructura

```
irisflow-mcdi504/
├── README.md
├── requirements.txt
├── data/raw/                  iris.data, bezdekIris.data, iris.names (UCI)
├── notebooks/
│   ├── F1_Definicion.ipynb    Fase 1: definición y exploración
│   └── F2_Regresion.ipynb     Fase 2: modelos de regresión
├── figures/                   Fase 1 (raíz) y Fase 2 (f2/)
├── outputs/                   Fase 1 (raíz) y Fase 2 (f2/)
└── docs/                      MCDI504_S1_1_GRUPO4.pdf, MCDI504_F2_GRUPO4.pdf
```

## Cómo ejecutar

```bash
pip install -r requirements.txt
cd notebooks
jupyter nbconvert --to notebook --execute --inplace F1_Definicion.ipynb
jupyter nbconvert --to notebook --execute --inplace F2_Regresion.ipynb
```

El notebook regenera todo `figures/` y `outputs/`. Semilla única: `SEED = 42`.

## Correspondencia informe – notebook – repositorio

| Apartado del informe | Notebook | Evidencia en el repositorio |
|---|---|---|
| II-III Contexto, problema y objetivos | §1-§2 | este README, notebook |
| IV Tipo de aprendizaje | §8 | `outputs/escenarios_aprendizaje.csv` |
| V Relación ML-KDD | §3-§3.1 | `figures/fig01_kdd.png` |
| VI Resultados técnicos | §5-§7 | `outputs/resumen_estadistico.csv`, `outputs/asociacion_especie.csv`, `figures/` |
| VII Comparación de enfoques | §8 | `outputs/escenarios_aprendizaje.csv`, `outputs/diseno_particion.csv` |
| VIII Documentación | §10 | `outputs/bitacora_decisiones.csv`, `outputs/hallazgos.csv`, historial de commits |
| XI Anexos | §4-§9 | `outputs/*.csv`, `figures/*.png`, `data/raw/` |

## Bitácora de decisiones

| Código | Decisión |
|---|---|
| D1 | Caso IrisFlow con el dataset Iris de scikit-learn. |
| D2 | Usar `load_iris()` (= `bezdekIris.data`); `iris.data` tiene errores en las filas 35 y 38. |
| D3 | Conservar el par duplicado 102/143. |
| D4 | Conservar los atípicos IQR (valores plausibles). |
| D5 | `Species` codificada 1-3 solo para correlación; se complementa con η² de ANOVA. |
| D6 | MinMax exploratorio; en F2 se ajusta solo con entrenamiento dentro de un `Pipeline`. |
| D7 | `SEED = 42` y versiones registradas. |
| D8 | Clasificación supervisada multiclase; partición 80/20 estratificada solo diseñada. |

## Fase 2: modelos de regresión

Objetivo continuo: estimar `Petal.Width` (cm) a partir de `Petal.Length`, `Sepal.Length` y `Sepal.Width`.
Partición 80/20 estratificada (SEED = 42), hiperparámetros por validación cruzada solo en entrenamiento.

| Modelo | Predictores | RMSE prueba (cm) | R² prueba |
|---|---|---|---|
| Línea base (media) | — | 0,761 | −0,001 |
| Regresión lineal simple | Petal.Length | 0,214 | 0,921 |
| Árbol de decisión (max_depth = 4, min_samples_leaf = 10) | 3 medidas | 0,195 | 0,934 |
| **Red neuronal MLP (16 neuronas, alpha = 0,1)** | 3 medidas | **0,184** | **0,941** |

Decisiones R1-R10 en `outputs/f2/bitacora_f2.csv`.

## Fuente de datos

Fisher, R. A. (1936). *Iris* [Conjunto de datos]. UCI Machine Learning Repository. https://doi.org/10.24432/C56C76
