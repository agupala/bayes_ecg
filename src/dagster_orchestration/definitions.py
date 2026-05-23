from dagster import Definitions, asset

@asset
def hello_dagster():
    return "¡Hola! Dagster está funcionando. Aquí irán tus procesos de ECG."

defs = Definitions(
    assets=[hello_dagster],
)
