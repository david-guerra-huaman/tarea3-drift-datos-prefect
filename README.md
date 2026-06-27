# MLOps Pipeline con Monitoreo de Drift y SHAP

## Alumno: Guerra Huamán, David Alfredo

## Arquitectura

``` text
Datos Raw
   |
Preprocesamiento
   |
Entrenamiento
   |
Modelo
   |
Inferencia
   |
Postprocesamiento
   |
Monitoreo E2E
 |- Raw Drift
 |- Preprocessed Drift
 |- Score Drift
 |- Score Postprocesado
 |- SHAP Drift
 |- Dashboard HTML
```

## Flujo

1.  Lectura de datos.
2.  Preprocesamiento.
3.  Entrenamiento.
4.  Inferencia.
5.  Postprocesamiento.
6.  Monitoreo.
7.  Dashboard.

## Tecnologías

-   Python
-   Prefect
-   Pandas
-   NumPy
-   Scikit-learn
-   SHAP
-   Plotly
-   Joblib

## Ejecución

``` python
payload = {...}
mlops_pipeline(payload)
```

## Estrategia de monitoreo

### Data Drift

Se calcula sobre: - Raw - Preprocesado - Score - Score postprocesado

Usando Population Stability Index (PSI).

### Concept Drift

Se compara mensualmente la importancia de variables mediante SHAP.

### Dashboard

Incluye: - PSI por variable - Distribución de variables - Distribución
de scores - Ranking SHAP - Variación mensual de SHAP - Alertas

## Paralelismo

El monitoreo utiliza ProcessPoolExecutor con al menos dos workers para
acelerar el cálculo de métricas.

## Salidas

``` text
models/
scores/
monitoring/dashboard/
reports/
```

## Aporte realizado

-   Integración del monitoreo E2E.
-   Data Drift en cuatro etapas.
-   Concept Drift mediante SHAP.
-   Dashboard HTML.
-   Procesamiento paralelo.
-   Implementación modificando únicamente monitoring_utils.py.

## Autor

David Guevara