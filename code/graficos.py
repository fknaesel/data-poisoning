import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
IMG_FOLDERS = [
    # os.path.join(BASE_DIR, 'img'),
    os.path.join(ROOT_DIR, 'artigo', 'img'),
]


def salvar_figura(nome_arquivo, **kwargs):
    """Salva a figura atual em todas as pastas configuradas em IMG_FOLDERS."""
    for pasta in IMG_FOLDERS:
        caminho = os.path.join(pasta, nome_arquivo)
        try:
            plt.savefig(caminho, **kwargs)
        except PermissionError:
            print(f"[AVISO] Sem permissão para sobrescrever {caminho} (arquivo aberto em outro programa?).")


def carregar_dataset(caminho=os.path.join(BASE_DIR, 'zyia-ev-charging-dataset')):
    """Carrega o dataset original e converte colunas numéricas formatadas com vírgula."""
    ds_orig = pd.read_csv(caminho)
    for col in ('initial_soc', 'final_soc', 'charging_duration'):
        if pd.api.types.is_string_dtype(ds_orig[col]) or ds_orig[col].dtype == object:
            ds_orig[col] = (
                ds_orig[col]
                .str.replace('"', '', regex=False)
                .str.replace(',', '.', regex=False)
                .astype(float)
            )
    return ds_orig


def plot_scatterbox_orig(ds_orig, nome_arquivo):
    """Gera scatterplot do dataset original (Delta SoC vs Duração da Recarga)."""
    df_plot = ds_orig.copy()
    df_plot['delta_soc'] = df_plot['final_soc'] - df_plot['initial_soc']

    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=df_plot,
        x='delta_soc',
        y='charging_duration',
        color='steelblue',
        alpha=1.0,
        s=8,
        edgecolor=None
    )
    # plt.title('Original Dataset: Charge Variation (ΔSoC) vs. Charging Duration', fontsize=12, fontweight='bold')
    plt.xlabel('Charge Variation (ΔSoC %)')
    plt.ylabel('Charging Duration (minutes)')
    plt.tight_layout()
    salvar_figura(nome_arquivo, dpi=300, bbox_inches='tight')
    plt.close()


def plot_groundtruth_vs_detectado(df, nome_arquivo, title):
    """Gera gráfico comparando registros sinalizados pelos 4 modelos com o Ground Truth."""
    plt.figure(figsize=(9, 5))

    # Linha de referência do Ground Truth
    gt = df.drop_duplicates('TxVeneno').sort_values('TxVeneno')
    plt.plot(gt['TxVeneno'], gt['GroundTruth'], 'k--', linewidth=2, label='Ground Truth (Real)')

    # Linhas dos 4 algoritmos
    sns.lineplot(data=df, x='TxVeneno', y='Detectado', hue='Algo', marker='o')

    # plt.title(title, fontweight='bold')
    plt.xlabel('Poisoning Rate (%)')
    plt.ylabel('Detected Anomalies')
    plt.legend(title='Reference / Model')
    plt.tight_layout()
    salvar_figura(nome_arquivo, format='pdf', bbox_inches='tight')
    plt.close()


def _plot_comparativo_cenarios(
    df_antes,
    df_depois,
    nome_arquivo,
    y_col,
    y_label,
    incluir_gt=False,
    ylim=None,
    legend_ncol=3,
):
    """Gera figura 1x2 comparando Scenario B (esquerda) e Scenario A (direita) em PDF vetorial."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True, sharey=False)
    cenarios = [
        (axes[0], df_antes, 'Scenario B: Poison Before Training'),
        (axes[1], df_depois, 'Scenario A: Poison After Training'),
    ]

    for i, (ax, df, subtitulo) in enumerate(cenarios):
        if incluir_gt:
            gt = df.drop_duplicates('TxVeneno').sort_values('TxVeneno')
            ax.plot(gt['TxVeneno'], gt['GroundTruth'], 'k--', linewidth=2, label='Ground Truth (Real)')
        sns.lineplot(data=df, x='TxVeneno', y=y_col, hue='Algo', marker='o', ax=ax)

        ax.set_title(subtitulo, fontweight='bold')
        ax.set_xlabel('Poisoning Rate (%)')
        ax.set_ylabel(y_label if i == 0 else '')
        ax.set_xlim(-0.5, 30.5)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if ax.get_legend() is not None:
            ax.get_legend().remove()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=legend_ncol, frameon=True, bbox_to_anchor=(0.5, 0.05))
    fig.tight_layout(rect=[0, 0.10, 1, 1])
    salvar_figura(nome_arquivo, format='pdf', bbox_inches='tight')
    plt.close(fig)


def _plot_painel_cenario(
    ax_det,
    ax_err,
    df,
    algoritmos,
    subtitulo,
    mostrar_ylabel=True,
    mostrar_ylabel_err=True,
    mostrar_xlabel_det=False,
):
    """Plota em dois eixos (detecções vs. Ground Truth e total FP + FN) um único cenário."""
    df_plot = df.copy()
    df_plot['FP_FN'] = df_plot['FP'] + df_plot['FN']

    gt = df_plot.drop_duplicates('TxVeneno').sort_values('TxVeneno')
    ax_det.plot(gt['TxVeneno'], gt['GroundTruth'], 'k--', linewidth=2, label='Ground Truth (Real)')
    sns.lineplot(
        data=df_plot,
        x='TxVeneno',
        y='Detectado',
        hue='Algo',
        hue_order=algoritmos,
        marker='o',
        ax=ax_det,
    )
    ax_det.set_title(subtitulo, fontweight='bold')
    if mostrar_xlabel_det:
        ax_det.set_xlabel('Poisoning Rate (%)')
    ax_det.set_ylabel('Detected Anomalies' if mostrar_ylabel else '')
    ax_det.set_xlim(-0.5, 30.5)
    if ax_det.get_legend() is not None:
        ax_det.get_legend().remove()

    sns.lineplot(
        data=df_plot,
        x='TxVeneno',
        y='FP_FN',
        hue='Algo',
        hue_order=algoritmos,
        marker='o',
        ax=ax_err,
    )
    cenario_curto = subtitulo.split(':')[0]
    ax_err.set_title(f'{cenario_curto}: False Positives + False Negatives', fontweight='bold')
    ax_err.set_xlabel('Poisoning Rate (%)')
    ax_err.set_ylabel('Total (FP + FN)' if (mostrar_ylabel and mostrar_ylabel_err) else '')
    ax_err.set_xlim(-0.5, 30.5)
    if ax_err.get_legend() is not None:
        ax_err.get_legend().remove()


def plot_groundtruth_vs_detectado_comparativo(df_antes, df_depois, nome_arquivo):
    """Gera gráfico 2x2 comparando detecções vs. Ground Truth e total de erros (FP + FN)."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True, sharey=False)
    algoritmos = list(dict.fromkeys(df_antes['Algo']))
    cenarios = [
        (0, df_antes, 'Scenario B: Poison Before Training'),
        (1, df_depois, 'Scenario A: Poison After Training'),
    ]

    for col, df, subtitulo in cenarios:
        _plot_painel_cenario(
            axes[0, col],
            axes[1, col],
            df,
            algoritmos,
            subtitulo,
            mostrar_ylabel=(col == 0),
        )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5, frameon=True, bbox_to_anchor=(0.5, 0.02))
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    salvar_figura(nome_arquivo, format='pdf', bbox_inches='tight')
    plt.close(fig)


def plot_cenario_detectado_e_erros(df, nome_arquivo, subtitulo):
    """Gera gráfico 1x2 lado a lado (Detected Anomalies e Total FP + FN) para um cenário."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharex=True, sharey=False)
    algoritmos = list(dict.fromkeys(df['Algo']))

    _plot_painel_cenario(
        axes[0],
        axes[1],
        df,
        algoritmos,
        subtitulo,
        mostrar_ylabel=True,
        mostrar_ylabel_err=True,
        mostrar_xlabel_det=True,
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5, frameon=True, bbox_to_anchor=(0.5, 0.05))
    fig.tight_layout(rect=[0, 0.10, 1, 1])
    salvar_figura(nome_arquivo, format='pdf', bbox_inches='tight')
    plt.close(fig)


def plot_f1_comparativo(df_antes, df_depois, nome_arquivo):
    """Gera gráfico comparativo de F1-Score (Scenario B à esquerda, Scenario A à direita)."""
    _plot_comparativo_cenarios(
        df_antes,
        df_depois,
        nome_arquivo,
        y_col='F1-Score',
        y_label='F1-Score',
        incluir_gt=False,
        ylim=(-0.02, 1.05),
        legend_ncol=4,
    )


def plot_f1(df, nome_arquivo, titulo):
    """Gera gráfico de F1-Score por taxa de envenenamento em PDF vetorial."""
    plt.figure(figsize=(9, 5))
    sns.lineplot(data=df, x='TxVeneno', y='F1-Score', hue='Algo', marker='o')

    # plt.title(titulo, fontweight='bold')
    plt.xlabel('Poisoning Rate (%)')
    plt.ylabel('F1-Score')
    plt.ylim(0, 1.05)
    plt.legend(title='Model')
    plt.tight_layout()
    salvar_figura(nome_arquivo, format='pdf', bbox_inches='tight')
    plt.close()


def plot_f1_recall_precision(df, nome_arquivo, titulo):
    """Gera gráfico 2x2 com Precision, Recall e F1-Score por algoritmo em PDF vetorial."""
    algoritmos = list(dict.fromkeys(df['Algo']))
    metricas = [
        ('Precision', 'o', '-'),
        ('Recall', 's', '-'),
        ('F1-Score', '^', '-'),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))#, sharex=True, sharey=True)
    for ax, algo in zip(axes.flat, algoritmos):
        df_algo = df[df['Algo'] == algo].sort_values('TxVeneno')
        for metrica, marker, linestyle in metricas:
            ax.plot(
                df_algo['TxVeneno'],
                df_algo[metrica],
                marker=marker,
                linestyle=linestyle,
                markersize=4,
                linewidth=1.5,
                label=metrica,
            )
        ax.set_title(algo, fontweight='bold')
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlim(-0.5, 30.5)
        ax.set_xlabel('Poisoning Rate (%)')

    handles, labels = axes.flat[0].get_legend_handles_labels()
    # fig.suptitle(titulo, fontsize=13, fontweight='bold', y=0.98)
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=True, bbox_to_anchor=(0.5, -0.025))
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    salvar_figura(nome_arquivo, format='pdf', bbox_inches='tight')
    plt.close(fig)


def main():
    for pasta in IMG_FOLDERS:
        os.makedirs(pasta, exist_ok=True)
    sns.set_theme(style="whitegrid")
    plt.rcParams['pdf.fonttype'] = 42

    ds_orig = carregar_dataset(os.path.join(BASE_DIR, 'zyia-ev-charging-dataset.csv'))
    df_antes = pd.read_csv(os.path.join(BASE_DIR, 'resultados-antes.csv'))
    df_depois = pd.read_csv(os.path.join(BASE_DIR, 'resultados-depois.csv'))

    plot_scatterbox_orig(ds_orig, 'graf-01-dataset-original.png')
    # Gráficos com veneno injetado ANTES do treino
    plot_groundtruth_vs_detectado(
        df_antes,
        'graf-02-ground-truth-vs-detectado-veneno-antes.pdf',
        'Detected Anomalies vs. Ground Truth (Poison Before Training)'
    )
    plot_f1(
        df_antes,
        'graf-03-f1-score-veneno-antes.pdf',
        'F1-Score by Poisoning Rate (Poison Before Training)'
    )
    plot_f1_recall_precision(
        df_antes,
        'graf-04-f1-recall-precision-veneno-antes.pdf',
        'Precision, Recall, and F1-Score by Algorithm (Poison Before Training)'
    )
    # Gráficos com veneno injetado DEPOIS do treino
    plot_groundtruth_vs_detectado(
        df_depois,
        'graf-05-ground-truth-vs-detectado-veneno-depois.pdf',
        'Detected Anomalies vs. Ground Truth (Poison After Training)'
    )
    plot_f1(
        df_depois,
        'graf-06-f1-score-veneno-depois.pdf',
        'F1-Score by Poisoning Rate (Poison After Training)'
    )    
    plot_f1_recall_precision(
        df_depois,
        'graf-07-f1-recall-precision-veneno-depois.pdf',
        'Precision, Recall, and F1-Score by Algorithm (Poison After Training)'
    )
    plot_groundtruth_vs_detectado_comparativo(
        df_antes,
        df_depois,
        'graf-08-ground-truth-vs-detectado-comparativo.pdf'
    )
    plot_f1_comparativo(
        df_antes,
        df_depois,
        'graf-09-comparativo-f1-antes-depois.pdf'
    )
    plot_cenario_detectado_e_erros(
        df_antes,
        'graf-10-ground-truth-e-fp-fn-veneno-antes.pdf',
        'Scenario B: Poison Before Training'
    )
    plot_cenario_detectado_e_erros(
        df_depois,
        'graf-11-ground-truth-e-fp-fn-veneno-depois.pdf',
        'Scenario A: Poison After Training'
    )

    print("Gráficos gerados com sucesso!")


if __name__ == '__main__':
    main()
