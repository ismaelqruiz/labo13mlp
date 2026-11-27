
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.data_loader import load_data
from src.model import build_model
from src.evaluate import evaluate


# 1. Cargar el dataset
df = load_data("data/customer_churn.csv")

print("Dataset cargado correctamente")
print("Registros:", len(df))
print("Columnas:", len(df.columns))

print("\nPrimeros registros:")
print(df.head())

print("\nValores faltantes:")
print(df.isnull().sum().sum())


# 2. Codificar las variables categóricas
encoder = LabelEncoder()

for column in df.select_dtypes(include="object").columns:
    df[column] = encoder.fit_transform(df[column])


# 3. Separar características y variable objetivo
X = df.drop(["Churn", "customerID"], axis=1)
y = df["Churn"]


# 4. Dividir los datos en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)


# 5. Crear y entrenar el modelo MLP
model = build_model()
model.fit(X_train, y_train)

print("\nModelo MLP entrenado correctamente")
print("Datos de entrenamiento:", len(X_train))
print("Datos de prueba:", len(X_test))


# 6. Evaluar el modelo
accuracy = evaluate(model, X_test, y_test)

print(f"\nPrecisión del modelo: {accuracy:.4f}")
print(f"Precisión porcentual: {accuracy * 100:.2f}%")


# 7. Mostrar resumen de resultados
print("\n========== RESUMEN DE RESULTADOS ==========")
print(f"{'Indicador':<30} {'Resultado':>15}")
print("-" * 47)
print(f"{'Registros procesados':<30} {len(df):>15}")
print(f"{'Datos de entrenamiento':<30} {len(X_train):>15}")
print(f"{'Datos de prueba':<30} {len(X_test):>15}")
print(f"{'Precisión (Accuracy)':<30} {accuracy * 100:>14.2f}%")
print("=" * 47)
