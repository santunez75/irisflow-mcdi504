# Datos del proyecto IrisFlow

**Fuente:** Fisher, R. A. (1936). *Iris* [Conjunto de datos]. UCI Machine Learning Repository. https://doi.org/10.24432/C56C76
**Unidad de observación:** una flor de iris. **Tamaño:** 150 flores, 50 por especie. **Valores faltantes:** 0.

| Variable | Tipo | Unidad | Rol en la Fase 1 | Rol en la Fase 2 |
|---|---|---|---|---|
| `Sepal.Length` | Numérica continua | cm | Predictor | Predictor |
| `Sepal.Width` | Numérica continua | cm | Predictor | Predictor |
| `Petal.Length` | Numérica continua | cm | Predictor | Predictor (único en la regresión lineal simple) |
| `Petal.Width` | Numérica continua | cm | Predictor | **Variable objetivo** |
| `Species` | Categórica nominal | - | **Variable objetivo** | Solo estratifica la partición |

## Archivos en `raw/`

- `bezdekIris.data`: versión corregida, idéntica a `sklearn.datasets.load_iris()`. Es la que usan los notebooks.
- `iris.data`: versión original de UCI, con diferencias conocidas en las filas 35 y 38. No se usa en los modelos.
- `iris.names`, `Index`: documentación original de UCI.

## Consideraciones de uso

- Hay un par de filas duplicadas (102 y 143) que se conserva (decisión D3).
- Los valores atípicos se conservan porque son plausibles (D4).
- La partición 80/20 estratificada se genera en el notebook con `SEED = 42`; no se guarda como archivo aparte.
- IrisFlow es un caso ficticio: las conclusiones aplican al ejercicio académico.
