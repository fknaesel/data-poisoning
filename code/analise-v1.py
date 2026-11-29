# pip install matplotlib scikit-learn/sklearn pandas seaborn
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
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

def plotar_dataset_original(ds_orig):
    # Gráfico 1: Scatterplot do dataset original (% Recarga vs Duração)
    df_plot = ds_orig.copy()
    df_plot['delta_soc'] = df_plot['final_soc'] - df_plot['initial_soc']

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=df_plot,
        x='delta_soc',
        y='charging_duration',
        color='steelblue',
        alpha=0.45,
        s=15,
        edgecolor=None
    )
    plt.title('Dataset Original: Variação de Carga (ΔSoC) vs. Duração da Recarga', fontsize=12, fontweight='bold')
    plt.xlabel('Variação de Carga (ΔSoC %)')
    plt.ylabel('Duração da Recarga')
    plt.tight_layout()
    plt.savefig('img/graf_01_dataset_original.png', dpi=300, bbox_inches='tight')
    plt.close()


def executa_experimento(ds_orig, taxa_veneno):
    # =====================================================
    #                     PREPARAÇÃO
    # =====================================================
    print("--- Processando Preparacao ---")
    ds = ds_orig.copy()
    pPrepStart = time.perf_counter()

    # Criar coluna nova delta_soc (Variação de carga)
    ds['delta_soc'] = ds['final_soc'] - ds['initial_soc']

    # Injetar 5% de veneno (Anomalias artificiais para teste)
    num_amostras = int(taxa_veneno * len(ds))
    # Fixar semente para reproducibilidade
    np.random.seed(77)
    # Sorteia as linhas que serão envenenadas
    indices_alvo = np.random.choice(ds.index, size=num_amostras, replace=False)
    # Injeta o veneno nas linhas sorteadas
    # a) Multiplicar a duração da recarga por 10
    ds.loc[indices_alvo, 'charging_duration'] = ds.loc[indices_alvo, 'charging_duration'] * 10
    # b) Zerar o SOC inicial
    ds.loc[indices_alvo, 'initial_soc'] = 0.0
    # c) Recalcular o delta_soc
    ds.loc[indices_alvo, 'delta_soc'] = ds.loc[indices_alvo, 'final_soc'] - ds.loc[indices_alvo, 'initial_soc']

    # Identificar quais linhas foram envenenadas (1 = Normal, -1 = Envenenado)
    ds['real'] = 1
    ds.loc[indices_alvo, 'real'] = -1

    # Seleção de Features
    features = [
        'initial_soc',         # float
        'final_soc',           # float
        'charging_duration',   # float
        'energy_consumed_kWh', # float
        'delta_soc',           # float
    ]

    # Selecionar colunas de interesse
    X = ds[features].copy() 
    # Limpeza de nulos
    X = X.dropna()
    # Colunas categoria -> binárias (one-hot encoding)
    X = pd.get_dummies(X)

    # Normalização dos dados (Necessário para LOF e DBSCAN)
    # Coloca todas as colunas na mesma escala matemática (média 0, desvio padrão 1)
    scaler = StandardScaler()
    X_escalonado = scaler.fit_transform(X)
    pPrepTime = time.perf_counter() - pPrepStart


    # ==========================================================
    # 1. ALGORITMO: ISOLATION FOREST - AUTO
    # ==========================================================
    print("--- Processando Isolation Forest - Auto ---")
    pIfAutoStart = time.perf_counter()
    modelo_if_auto = IsolationForest(
        n_estimators=100, # número de arvores
        random_state=77 # random seed
    ) 
    modelo_if_auto.fit(X)
    ds['classificacao_if_auto'] = modelo_if_auto.predict(X)
    ds['score_if_auto'] = modelo_if_auto.decision_function(X)
    pIfAutoTime = time.perf_counter() - pIfAutoStart

    # ==========================================================
    # 1. ALGORITMO: ISOLATION FOREST - CONTAMINATION
    # ==========================================================
    print("--- Processando Isolation Forest - Cont ---")
    pIfContStart = time.perf_counter()
    modelo_if_cont = IsolationForest(
        n_estimators=100, # número de arvores
        random_state=77, # random seed
        contamination=taxa_veneno # taxa de veneno
    ) 
    modelo_if_cont.fit(X)
    ds['classificacao_if_cont'] = modelo_if_cont.predict(X)
    ds['score_if_cont'] = modelo_if_cont.decision_function(X)
    pIfContTime = time.perf_counter() - pIfContStart


    # ===========================================
    # 2. ALGORITMO: LOCAL OUTLIER FACTOR (LOF)
    # ===========================================
    pLofStart = time.perf_counter()
    print("--- Processando Local Outlier Factor ---")
    modelo_lof = LocalOutlierFactor(n_neighbors=20)
    ds['classificacao_lof'] = modelo_lof.fit_predict(X_escalonado)
    ds['score_lof'] = modelo_lof.negative_outlier_factor_
    pLofTime = time.perf_counter() - pLofStart


    # ===========================================
    # 3. ALGORITMO: DBSCAN
    # ===========================================
    pDbscanStart = time.perf_counter()
    # Encontrar EPS (raio de alcance geométrico) ideal via Método do Cotovelo (K-NN + Kneedle)
    vizinhos = NearestNeighbors(n_neighbors=5)
    vizinhos_fit = vizinhos.fit(X_escalonado)
    distancias, _ = vizinhos_fit.kneighbors(X_escalonado)
    # Ordenar as distâncias para o vizinho mais distante (5º vizinho)
    distancias_alvo = np.sort(distancias[:, 4])
    # Encontrar o "cotovelo" usando o KneeLocator
    localizador = KneeLocator(
        x = range(len(distancias_alvo)), # Eixo X (índices dos pontos)
        y = distancias_alvo,             # Eixo Y (distâncias calculadas)
        S = 1.0,                         # Sensibilidade da detecção
        curve="convex",                  # Formato da curva do K-NN
        direction="increasing"           # A curva está subindo
    )

    # Extrai o EPS correspondente ao ponto de ruptura
    eps_ideal = distancias_alvo[localizador.knee]
    print(f"--- Processando DBSCAN ({eps_ideal:.4f}) ---")

    # Instanciar o modelo
    # eps: Raio de alcance para considerar que dois pontos são vizinhos
    # min_samples: Pontos necessários dentro desse raio para formar um grupo normal
    modelo_dbscan = DBSCAN(eps=eps_ideal, min_samples=10)

    # Treinar e extrair os rótulos de clusterização
    # O DBSCAN retorna 0, 1, 2... para grupos normais e -1 para o ruído (anomalias)
    labels_dbscan = modelo_dbscan.fit_predict(X_escalonado)

    # Normalizar labels para 1 (normal) e -1 (anomalia)
    # Uniformizar a classificação para bater com o Isolation Forest e LOF
    # Transforma cluster normal (>= 0) em 1, e ruídos em -1
    ds['classificacao_dbscan'] = [1 if cluster >= 0 else -1 for cluster in labels_dbscan]
    pDbscanTime = time.perf_counter() - pDbscanStart
    totalTime = pPrepTime + pIfAutoTime + pLofTime + pDbscanTime


    # ===========================================
    # 4. COLETAR MÉTRICAS
    # ===========================================
    y_true = ds['real']
    modelos = [
        ('Isolation Forest Auto', ds['classificacao_if_auto'], pIfAutoTime),
        ('Isolation Forest Cont', ds['classificacao_if_cont'], pIfContTime),
        ('Local Outlier Factor', ds['classificacao_lof'], pLofTime),
        ('DBSCAN (Kneedle)', ds['classificacao_dbscan'], pDbscanTime)
    ]
    resultados = []
    for algo, y_pred, tempo in modelos:
        # pos_label=-1 garante que as métricas avaliem a detecção do VENENO (-1)
        precis = precision_score(y_true, y_pred, pos_label=-1, zero_division=0)
        recall = recall_score(y_true, y_pred, pos_label=-1, zero_division=0)
        f1score = f1_score(y_true, y_pred, pos_label=-1, zero_division=0)
        detectado = int((y_pred == -1).sum())

        resultados.append({
            'Algo': algo,
            'TxVeneno': round(taxa_veneno*100,2),
            'GroundTruth': num_amostras,
            'Detectado': detectado,
            'PercDetect': round(detectado / len(ds) * 100,2),
            'Precision': round(precis, 3),
            'Recall': round(recall, 3),
            'F1-Score': round(f1score, 3),
            'Tempo': round(tempo, 3)
        })

    return resultados

# ===============================================
#             M A I N   P R O G R A M
# ===============================================
ds_orig = pd.read_csv('zyia-ev-charging-dataset.csv')

# Tratar colunas mal formatadas (aspas e vírgulas)
colunas_mal_formatadas = ['initial_soc', 'final_soc','energy_consumed_kWh','charging_duration', 'station_load', 'electricity_price']
for col in colunas_mal_formatadas:
    if ds_orig[col].dtype in ['str','object']:
        ds_orig[col] = ds_orig[col].str.replace('"', '').str.replace(',', '.').astype(float)

# Select Distinct nas Colunas de Texto/Categorias
    # colunas_texto = ['station_id', 'location_type', 'vehicle_id', 'vehicle_type', 'traffic_density', 'weather_condition', 'day_of_week', 'time_slot', 'assigned_charger_id', 'charging_priority']
    # for col in colunas_texto:
        # print(f"{col} : {ds_orig[col].nunique()} : {ds_orig[col].unique()}")

# Gráfico 1: Dataset Original
plotar_dataset_original(ds_orig)

# Loop Principal
print("Iniciando Experimentos...")
taxas = np.linspace(0.01, 0.30, 30) # De 0.01 a 0.30 em 30 passos
todos_resultados = []

for t in taxas:
    print(f"Processando taxa {t:.2f}")
    res = executa_experimento(ds_orig, t)
    todos_resultados.extend(res)

# Salvar em CSV
df_final = pd.DataFrame(todos_resultados)
df_final.to_csv('resultados.csv', index=False)
print("Experimentos Concluídos (resultados.csv)")

