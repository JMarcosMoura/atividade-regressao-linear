"""
Script principal para executar a regressão linear simples.
Lê um arquivo CSV, treina o modelo e exibe os resultados.
"""

import os
from models.SimpleLinearRegression import SimpleLinearRegression


def ler_csv(caminho):
    """
    Lê um arquivo CSV contendo duas colunas: horas_estudo e nota.
    Args:
        caminho (str): Caminho do arquivo CSV.
    Returns:
        tuple: Duas listas (X, y) com os valores extraídos do CSV.
    """
    X, y = [], []
    with open(caminho, "r", encoding="utf-8") as arquivo:
        linhas = arquivo.readlines()[1:]  # Ignora o cabeçalho
        for linha in linhas:
            partes = linha.strip().split(",")
            X.append(float(partes[0]))
            y.append(float(partes[1]))
    return X, y


if __name__ == "__main__":
    # Caminho dinâmico para o CSV (funciona em qualquer sistema operacional)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    caminho_csv = os.path.join(base_dir, "../data/estudo_nota.csv")

    # 1️⃣ Ler os dados
    X, y = ler_csv(caminho_csv)

    # 2️⃣ Criar e treinar o modelo
    model = SimpleLinearRegression()
    model.fit(X, y)

    # 3️⃣ Fazer previsões e calcular R²
    y_pred = model.predict(X)
    r2 = model.r2_score(y, y_pred)

    # 4️⃣ Exibir resultados
    print("=" * 45)
    print("   REGRESSÃO LINEAR SIMPLES - RESULTADOS")
    print("=" * 45)
    print(f"Intercepto (b0): {model.b0:.4f}")
    print(f"Inclinação (b1): {model.b1:.4f}")
    print(f"Coeficiente de determinação (R²): {r2:.4f}")
    print("=" * 45)
