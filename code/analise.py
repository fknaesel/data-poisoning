# pip install scikit-learn pandas kneed
import time
import os
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
from kneed import KneeLocator

### Colunas do dataset
# timestamp
# station_id.............: texto, 20
# location_type..........: texto, 2, Highway, Urban
# vehicle_id.............: texto, 8354
# vehicle_type...........: texto, 3, Bus, Car, Two-Wheeler
# arrival_time
# charging_start_time
# charging_end_time
# waiting_time
# battery_capacity_kWh
# initial_soc
# final_soc
# energy_consumed_kWh
# charging_power_kW
# charging_duration
# queue_length
# station_load
# electricity_price
# renewable_energy_ratio
# traffic_density........: texto, 3, Low, Medium, High
# weather_condition......: texto, 3, Clear, Cloudy, Rainy
# day_of_week............: texto, 7, Sun,Mon,Tue,Wed,Thu,Fri,Sat
# time_slot..............: texto, 2, Peak, Off-Peak
# charging_demand
# assigned_charger_id....: texto, 10, CH1...CH10
# charging_priority......: texto, 3, Low, Medium, High
# optimization_reward

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
print(f"BASE_DIR: {BASE_DIR}")

FEATURES = [
    'initial_soc',         # float
    'final_soc',           # float
    'charging_duration',   # float
    'energy_consumed_kWh', # float
]


def injetar_veneno(ds_base, taxa_veneno):
    """Injeta anomalias artificiais no dataset e marca os rótulos reais (1 = Normal, -1 = Envenenado)."""
    ds = ds_base.copy()

    num_amostras = int(taxa_veneno * len(ds))
    rng = np.random.default_rng(77)
    indices_alvo = rng.choice(ds.index, size=num_amostras, replace=False)

    # a) Multiplicar a duração da recarga por 10
    ds.loc[indices_alvo, 'charging_duration'] = ds.loc[indices_alvo, 'charging_duration'] * 10
    # b) Zerar o SOC inicial
    ds.loc[indices_alvo, 'initial_soc'] = 0.0

    ds['real'] = 1
    ds.loc[indices_alvo, 'real'] = -1
    return ds, num_amostras


def preparar_features(ds):
    """Seleciona as features numéricas relevantes."""
    return ds[FEATURES].copy()


def calcular_eps_kneedle(X_escalonado, min_samples=10):
    """Encontra o raio eps ideal para o DBSCAN via Método do Cotovelo (K-NN + Kneedle)."""
    # n_neighbors=min_samples inclui o próprio ponto (índice 0), alinhando ao critério de core point do DBSCAN
    vizinhos = NearestNeighbors(n_neighbors=min_samples)
    vizinhos_fit = vizinhos.fit(X_escalonado)
    distancias, _ = vizinhos_fit.kneighbors(X_escalonado)
    # Ordenar distâncias para o k-ésimo vizinho (índice min_samples - 1)
    distancias_alvo = np.sort(distancias[:, min_samples - 1])
    # Encontrar o "cotovelo" usando o KneeLocator
    localizador = KneeLocator(
        x=range(len(distancias_alvo)), # Eixo X (índices dos pontos)
        y=distancias_alvo, # Eixo Y (distâncias calculadas)
        S=1.0, # Sensibilidade (quanto >, mais sensível)
        curve="convex", # Formato da curva K-NN
        direction="increasing" # Curva crescente
    )
    # Extrai o EPS correspondente ao ponto de ruptura (garantindo eps > 0 para o DBSCAN)
    if localizador.knee is None:
        eps = float(np.percentile(distancias_alvo, 95))
    else:
        eps = float(distancias_alvo[localizador.knee])
    return max(eps, 1e-6)


def executa_experimento(ds_orig, taxa_veneno, momento_veneno):
    # ===========================================
    #                     PREPARAÇÃO
    # ===========================================
    print(f"--- Processando Preparacao (veneno: {momento_veneno}) ---")
    # Remove nulos antes da divisão e da injeção de veneno para manter alinhamento de índices e ground truth
    ds_base = ds_orig.dropna(subset=FEATURES)

    if momento_veneno == 'antes':
        # Treino e avaliação usam os dados já envenenados
        ds_eval, num_amostras = injetar_veneno(ds_base, taxa_veneno)
        X_treino = preparar_features(ds_eval)
        X_eval = X_treino
    else:
        # Separa treino limpo (80%) e teste (20%) antes da injeção de veneno para evitar data leakage
        ds_treino, ds_teste = train_test_split(ds_base, test_size=0.2, random_state=77)
        ds_eval, num_amostras = injetar_veneno(ds_teste, taxa_veneno)
        X_treino = preparar_features(ds_treino)
        X_eval = preparar_features(ds_eval)

    # Normalização dos dados (ajustada apenas sobre X_treino)
    scaler = StandardScaler()
    X_treino_esc = scaler.fit_transform(X_treino)
    X_eval_esc = X_treino_esc if momento_veneno == 'antes' else scaler.transform(X_eval)

    # ===========================================
    # 1. ALGORITMO: ISOLATION FOREST - AUTO
    # ===========================================
    print("--- Processando Isolation Forest - Auto ---")
    pIfAutoStart = time.perf_counter()
    modelo_if_auto = IsolationForest(
        n_estimators=100,
        random_state=77
    )
    modelo_if_auto.fit(X_treino)
    ds_eval.loc[X_eval.index, 'classificacao_if_auto'] = modelo_if_auto.predict(X_eval)
    pIfAutoTime = time.perf_counter() - pIfAutoStart

    # ===========================================
    # 1. ALGORITMO: ISOLATION FOREST - CONTAMINATION
    # ===========================================
    print("--- Processando Isolation Forest - Cont ---")
    pIfContStart = time.perf_counter()
    if momento_veneno == 'antes':
        modelo_if_cont = IsolationForest(
            n_estimators=100,
            random_state=77,
            contamination=taxa_veneno
        )
        modelo_if_cont.fit(X_treino)
        ds_eval.loc[X_eval.index, 'classificacao_if_cont'] = modelo_if_cont.predict(X_eval)
    else:
        # Treina apenas nos dados limpos e aplica o corte por taxa_veneno sobre X_eval
        modelo_if_cont = IsolationForest(
            n_estimators=100,
            random_state=77,
            contamination='auto'
        )
        modelo_if_cont.fit(X_treino)
        scores_eval = modelo_if_cont.score_samples(X_eval)
        limiar = np.percentile(scores_eval, taxa_veneno * 100)
        ds_eval.loc[X_eval.index, 'classificacao_if_cont'] = np.where(scores_eval < limiar, -1, 1)
    pIfContTime = time.perf_counter() - pIfContStart

    # ===========================================
    # 2. ALGORITMO: LOCAL OUTLIER FACTOR (LOF)
    # ===========================================
    print("--- Processando Local Outlier Factor ---")
    pLofStart = time.perf_counter()
    if momento_veneno == 'antes':
        modelo_lof = LocalOutlierFactor(n_neighbors=20)
        ds_eval.loc[X_eval.index, 'classificacao_lof'] = modelo_lof.fit_predict(X_treino_esc)
    else:
        # novelty=True permite treinar nos dados limpos e prever nos dados envenenados
        modelo_lof = LocalOutlierFactor(n_neighbors=20, novelty=True)
        modelo_lof.fit(X_treino_esc)
        ds_eval.loc[X_eval.index, 'classificacao_lof'] = modelo_lof.predict(X_eval_esc)
    pLofTime = time.perf_counter() - pLofStart

    # ===========================================
    # 3. ALGORITMO: DBSCAN
    # ===========================================
    min_samples_dbscan = 10
    eps_ideal = calcular_eps_kneedle(X_treino_esc, min_samples=min_samples_dbscan)
    pDbscanStart = time.perf_counter()

    # Instanciar o modelo
    # eps: Raio de alcance para considerar que dois pontos são vizinhos
    # min_samples: Pontos necessários dentro desse raio para formar um grupo normal
    modelo_dbscan = DBSCAN(eps=eps_ideal, min_samples=min_samples_dbscan)
    modelo_dbscan.fit(X_treino_esc)

    if momento_veneno == 'antes':
        labels_dbscan = modelo_dbscan.labels_
        ds_eval.loc[X_eval.index, 'classificacao_dbscan'] = np.where(labels_dbscan >= 0, 1, -1)
    else:
        # Classifica novos pontos comparando a distância até os core samples do treino limpo
        if len(modelo_dbscan.components_) == 0:
            ds_eval.loc[X_eval.index, 'classificacao_dbscan'] = -1
        else:
            nn_core = NearestNeighbors(n_neighbors=1).fit(modelo_dbscan.components_)
            dist_core, _ = nn_core.kneighbors(X_eval_esc)
            ds_eval.loc[X_eval.index, 'classificacao_dbscan'] = np.where(dist_core[:, 0] <= eps_ideal, 1, -1)
    pDbscanTime = time.perf_counter() - pDbscanStart
    print(f"--- Processando DBSCAN ({eps_ideal:.4f}) ---")
    print(f"DBSCAN {taxa_veneno} {pDbscanTime}")

    # ===========================================
    # 4. COLETAR MÉTRICAS
    # ===========================================
    y_true = ds_eval.loc[X_eval.index, 'real']
    modelos = [
        ('Isolation Forest Auto', ds_eval.loc[X_eval.index, 'classificacao_if_auto'], pIfAutoTime),
        ('Isolation Forest Cont', ds_eval.loc[X_eval.index, 'classificacao_if_cont'], pIfContTime),
        ('Local Outlier Factor', ds_eval.loc[X_eval.index, 'classificacao_lof'], pLofTime),
        ('DBSCAN (Kneedle)', ds_eval.loc[X_eval.index, 'classificacao_dbscan'], pDbscanTime)
    ]

    resultados = []
    for algo, y_pred, tempo in modelos:
        precis = precision_score(y_true, y_pred, pos_label=-1, zero_division=0)
        recall = recall_score(y_true, y_pred, pos_label=-1, zero_division=0)
        f1score = f1_score(y_true, y_pred, pos_label=-1, zero_division=0)
        detectado = int((y_pred == -1).sum())
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[1, -1]).ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

        resultados.append({
            'Algo': algo,
            'MomentoVeneno': momento_veneno,
            'TxVeneno': round(taxa_veneno * 100, 2),
            'GroundTruth': num_amostras,
            'Detectado': detectado,
            'PercDetect': round(detectado / len(X_eval) * 100, 2),
            'TP': int(tp), # True positive - Classificado Corretamente como Anomalia
            'FP': int(fp), # False positive - Classificado Incorretamente como Anomalia
            'FN': int(fn), # False negative - Classificado Incorretamente como Verdadeiro
            'TN': int(tn), # True negative - Classificado Corretamente como Verdadeiro
            'Precision': round(precis, 3),
            'Recall': round(recall, 3),
            'F1-Score': round(f1score, 3),
            'FPR': round(fpr, 4), # False positive rate
            'FNR': round(fnr, 4), # False negative rate
            'Tempo': round(tempo, 3)
        })

    return resultados


def carregar_dataset(caminho=os.path.join(BASE_DIR, 'zyia-ev-charging-dataset.csv')):
    """Carrega o dataset e corrige formatação numérica com aspas e vírgulas."""
    ds_orig = pd.read_csv(caminho)
    colunas_mal_formatadas = [
        'initial_soc', 'final_soc', 'energy_consumed_kWh',
        'charging_duration', 'station_load', 'electricity_price'
    ]
    for col in colunas_mal_formatadas:
        if pd.api.types.is_string_dtype(ds_orig[col]) or ds_orig[col].dtype == object:
            ds_orig[col] = (
                ds_orig[col]
                .str.replace('"', '', regex=False)
                .str.replace(',', '.', regex=False)
                .astype(float)
            )
    return ds_orig


def main():
    ds_orig = carregar_dataset()
    taxas = np.linspace(0.01, 0.30, 30)  # De 0.01 a 0.30 em 30 passos

    for momento_veneno in ('antes', 'depois'):
        print(f"\nIniciando Experimentos (veneno injetado {momento_veneno.upper()} do treinamento)...")
        todos_resultados = []

        for t in taxas:
            print(f"Processando taxa {t:.2f}")
            res = executa_experimento(ds_orig, t, momento_veneno)
            todos_resultados.extend(res)

        arquivo_saida = os.path.join(BASE_DIR, f'resultados-{momento_veneno}.csv')
        df_final = pd.DataFrame(todos_resultados)
        df_final.to_csv(arquivo_saida, index=False)
        print(f"Experimentos Concluídos ({arquivo_saida})")


if __name__ == '__main__':
    main()
