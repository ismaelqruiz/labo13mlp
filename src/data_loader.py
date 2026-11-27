import pandas as pd


def load_data(path):
    """
    Carga el dataset de clientes desde un archivo CSV.
    """
    df = pd.read_csv(path)

    # Eliminar espacios en blanco de TotalCharges
    df["TotalCharges"] = df["TotalCharges"].replace(" ", pd.NA)

    # Convertir TotalCharges a valores numéricos
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    # Eliminar registros con valores faltantes
    df = df.dropna()

    return df