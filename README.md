# Proyecto: Detección de Síndrome de Bayés en ECG

Este proyecto contiene el entorno de desarrollo y código fuente para la detección del síndrome de Bayés utilizando electrocardiogramas (ECG) y Machine Learning.

## Requisitos Previos

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) instalado y en ejecución en tu Mac.

## ¿Cómo levantar el entorno?

Abre una terminal en esta misma carpeta y ejecuta el siguiente comando:

```bash
docker compose up -d --build
```

- `-d`: Ejecuta los contenedores en segundo plano (detached mode), para que puedas seguir usando tu terminal.
- `--build`: Fuerza a Docker a reconstruir las imágenes si hubo algún cambio en los archivos `Dockerfile` o en el `requirements.txt`.

## Accesos a las herramientas

Una vez que termine de ejecutarse el comando (tardará unos minutos la primera vez mientras descarga PyTorch y otras librerías), podrás acceder a tus herramientas desde el navegador:

1. **Jupyter Lab (Análisis y Modelado)**
   - **URL:** [http://localhost:8888](http://localhost:8888)
   - **Contraseña:** `bayes`

2. **Dagster (Orquestación del Pipeline)**
   - **URL:** [http://localhost:3000](http://localhost:3000)

3. **MLflow (Trackeo de Modelos y Experimentos)**
   - **URL:** [http://localhost:5001](http://localhost:5001)

## ¿Cómo apagar el entorno?

Cuando termines de trabajar y quieras liberar la memoria de tu Mac, ejecuta:

```bash
docker compose down
```

*Nota: Al apagar el entorno **no pierdes nada**. Tu código, los notebooks, y los datos guardados en la base de datos de PostgreSQL (como el historial de Dagster y MLflow) permanecen guardados en los volúmenes de Docker y en tus carpetas locales.*

## Flujo de Trabajo (Notebooks)

Todo el código analítico, simulación de datos y modelado predictivo se encuentra en la carpeta [`notebooks/`](notebooks/). 

Para entender la secuencia lógica del proyecto, qué hace cada laboratorio y en qué orden ejecutarlos, por favor lee el **[README de los Notebooks](notebooks/README.md)**.
