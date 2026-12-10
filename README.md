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
├── notebooks/F1_Definicion.ipynb
├── figures/                   fig01_kdd.png … fig07_pca.png
├── outputs/                   tablas CSV exportadas por el notebook
└── docs/MCDI504_S1_1_GRUPO4.pdf
```

## Cómo ejecutar

```bash
pip install -r requirements.txt
cd notebooks
jupyter nbconvert --to notebook --execute --inplace F1_Definicion.ipynb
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

## Fuente de datos

Fisher, R. A. (1936). *Iris* [Conjunto de datos]. UCI Machine Learning Repository. https://doi.org/10.24432/C56C76
