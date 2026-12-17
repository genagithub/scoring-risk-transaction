### ⚠️ Scoring de riesgo sobre planificaciones comerciales

#### 🎯 Contexto del problema de negocio 
Los sectores de Ventas y Operaciones ejecutan sus múltiples transacciones sin saber con certeza la probabilidad real de concreción y los riesgos asociados a cada nuevo contrato, al operar bajo un baseline reactivo y conservador debido a que las pérdidas transaccionales y los fallos logísticos representan una pequeña proporción del total de las ventas, la gestión interna los asume como eventos poco probables, fortuitos o inherentemente difíciles de anticipar. 

Como etapa previa, desde el data warehouse se seleccionaron los atributos clave y se agruparon estratégicamente los datos requeridos para el proyecto. Por lo que el objetivo es transformar la previsión comercial tradicional en una herramienta prescriptiva capaz de anticipar riesgos operativos y asegurar la viabilidad de la ejecución antes de la conclusión transaccional.

---

#### 🛠️  Enfoque técnico y modelado
Se diseñó un modelo prescriptivo de scoring enfocado en la detección precisa de anomalías y toma de decisiones basada en la probabilidad y la pérdida estimada. La arquitectura interna del sistema se construyó bajo un enfoque de metamodelado, utilizando como algoritmo base K-Nearest Neighbors y Random Forest para el metaaprendizaje:

- **Definición de variable objetivo:** Se unificaron y simplificaron múltiples motivos de pérdida operativa (cancelaciones, fraudes o fallos logísticos) en una única variable objetivo binaria (0 : Fracaso / 1 : Cierre exitoso).
- **Numerización y estandarización de variables:** Se implementaron pipelines de codificación Target para las variables cualitativas y estandarización para las continuas (con acotamiento de outliers en ambas), evitando un sesgo de influencia.
- **Calibración de probabilidades:** Se aplicó una capa de calibración (CalibratedClassifierCV) sobre el meta-modelo para alinear las probabilidades estimadas con la frecuencia real de fracaso del negocio (optimizando el Brier Score).


---

#### 🚀 Solución analítica: Simulador operativo de ventas
El resultado final es una aplicación interactiva basada en un asistente inteligente que estructura la evaluación de cada órden a través de los siguientes pilares:
- **Procesamiento de inputs y registro:** Permite ingresar combinaciones comerciales y logísticas (región de destino, categoría, precio, descuento y modalidad de envío), generando simulaciones en tiempo real y almacenando el historial de planificaciones evaluadas.
- **Recomendación operativa :** Evalúa la probabilidad de fracaso de la transacción y cuantifica el ingreso en riesgo (pérdida esperada), categorizando la severidad en cuatro niveles de alerta y sugiriendo la acción operativa exacta (aprobación automática, validación preventiva, auditoría comercial o bloqueo de despacho).
- **Visualización What-If para descuentos:** Evalúa simultáneamente el impacto de distintos niveles de descuento (de 0% a 20%) manteniendo fijas las demás variables de la orden, permitiendo identificar el límite comercial antes de superar el umbral crítico de riesgo del 40%.
  
---

#### 📌 Propósito: Impacto directo

- **Mitigación preventiva y protección de margen:** Integrado como una herramienta de control previo al despacho, asiste a los equipos de Ventas y Operaciones para decidir bajo evidencia estadística antes de comprometer recursos logísticos. Al combinar niveles de riesgo calibrados con la exposición monetaria de cada orden y la sensibilidad al descuento, reemplaza la gestión reactiva por protocolos diferenciados: agiliza sin fricción las ventas seguras, focaliza la auditoría comercial únicamente en operaciones de alto impacto financiero y permite ajustar incentivos comerciales a tiempo para blindar el margen.
