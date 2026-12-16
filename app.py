import glob
import os
import shutil
import zipfile
from functools import lru_cache

import dash
import dash_bootstrap_components as dbc
import gdown
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, State, callback_context, dash_table, dcc, html
from sklearn.decomposition import PCA
from sklearn.metrics import (
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
    roc_auc_score,
)

# ==========================================
# 0. DOWNLOAD ROBUSTO VIA GDOWN (GOOGLE DRIVE)
# ==========================================
DRIVE_FILE_ID = '125OsCXEBfGhiLNXyjBULAJKKbVvUNr7Q'

# Método XAI sintético que combina todos os métodos XAI
METODO_COMBINADO = 'MEDIA_GERAL'
LABEL_COMBINADO = 'MÉDIA GERAL (todos os XAI)'

# Paleta usada no gráfico de estabilidade (um método por cor)
PALETA_METODOS = [
    '#2563eb',
    '#f97316',
    '#059669',
    '#a855f7',
    '#e11d48',
    '#0891b2',
    '#ca8a04',
]
COR_COMBINADO = '#111827'

# Paleta para classes (suporta binário, multiclasse 3+ e faixas de regressão)
PALETA_CLASSES = [
    '#2563eb',  # Classe 0 - Azul
    '#f97316',  # Classe 1 - Laranja
    '#059669',  # Classe 2 - Esmeralda
    '#9333ea',  # Classe 3 - Roxo
    '#e11d48',  # Classe 4 - Rosa
    '#0891b2',  # Classe 5 - Ciano
]

# Paleta para Features Dominantes no Sankey (Top 5 + Outras features)
PALETA_FEATURES_SANKEY = [
    '#2563eb',  # Top 1 - Azul
    '#d97706',  # Top 2 - Laranja/Âmbar
    '#0d9488',  # Top 3 - Verde-água
    '#9333ea',  # Top 4 - Roxo
    '#e11d48',  # Top 5 - Rosa
    '#64748b',  # 6ª (Outras features) - Cinza ardósia
]
COR_OUTRAS_FEATURES = '#64748b'
LABEL_OUTRAS_FEATURES = 'Outras features'
TOP_N_FEATURES_SANKEY = 5

# Limites de opacidade (alpha) mapeados à concordância entre métodos XAI
ALPHA_MIN_SANKEY = 0.40  # Translúcido: alta divergência entre explicadores
ALPHA_MAX_SANKEY = 1.00  # Opaco: concordância total entre métodos XAI

COL_VALOR_FEATURE = 'valor_feature'

COLUNAS_CONHECIDAS = {
    'metodo_xai',
    'epoca',
    'alvo',
    'instancia_id',
    'instance_id',
    'id',
    'sample_id',
    'feature',
    'valor_atribuicao',
    'importancia_absoluta',
    'modelo_id',
    'dataset_name',
    'classe_real',
    'classe_predita',
    'erro_predicao',
    'confianca',
    'confianca_media',
}

# Máximo de features exibidas no beeswarm
MAX_FEATURES_BEESWARM = 15

# Altura do gráfico expansível de performance abaixo do Sankey
ALTURA_SANKEY_PERF = 240


def hex_to_rgb_str(hex_color):
    hex_color = hex_color.lstrip('#')
    r, g, b = tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
    return f'{r}, {g}, {b}'


def concordancia_para_alpha(
    concordancia, alpha_min=ALPHA_MIN_SANKEY, alpha_max=ALPHA_MAX_SANKEY
):
    if concordancia is None or not np.isfinite(concordancia):
        return float((alpha_min + alpha_max) / 2.0)
    c_clip = float(np.clip(concordancia, 0.0, 1.0))
    return float(alpha_min + (alpha_max - alpha_min) * c_clip)


def preparar_dados():
    if not glob.glob('**/*.csv', recursive=True):
        print('[Início] Baixando arquivo ZIP do Google Drive via gdown...')
        try:
            zip_path = 'dados_xai.zip'
            url = f'https://drive.google.com/uc?id={DRIVE_FILE_ID}'
            gdown.download(url, zip_path, quiet=False)

            print('[Extraindo] Descompactando arquivos...')
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall('.')

            for root, dirs, files in os.walk('.'):
                for file in files:
                    if file.endswith('.csv'):
                        src_path = os.path.join(root, file)
                        dst_path = file
                        if src_path != dst_path and not os.path.exists(dst_path):
                            shutil.move(src_path, dst_path)

            print('[Sucesso] Dados baixados e organizados na raiz com sucesso!')
        except Exception as e:
            print(f'[Erro] Falha grave no download/extração: {e}')


preparar_dados()

COLORSCALE_REDS_20 = [
    [0.0, 'rgb(254, 224, 210)'],
    [0.25, 'rgb(252, 146, 114)'],
    [0.5, 'rgb(251, 106, 74)'],
    [0.75, 'rgb(222, 45, 38)'],
    [1.0, 'rgb(165, 15, 21)'],
]

COLORSCALE_BLUES_20 = [
    [0.0, 'rgb(222, 235, 247)'],
    [0.25, 'rgb(158, 202, 225)'],
    [0.5, 'rgb(66, 146, 198)'],
    [0.75, 'rgb(33, 113, 181)'],
    [1.0, 'rgb(8, 48, 107)'],
]

# Escala azul -> vermelho no estilo do beeswarm do SHAP (usada também na RD ao selecionar uma feature)
COLORSCALE_BEESWARM = [[0.0, '#008bfb'], [1.0, '#ff0051']]

# ==========================================
# 1. MAPEAMENTO, NORMALIZAÇÃO E CARREGAMENTO
# ==========================================
MAPA_DATASET = {
    'breast_cancer': {
        'arquivo_d6': 'projecao_tsne_epocas_breast_cancer.csv',
        'arquivo_d3': 'explicacoes_instancias_breast_cancer.csv',
        'label': 'Breast Cancer Wisconsin',
        'modelo_id': 'MLP_5L_BREAST_CANCER',
        'task': 'binary',
    },
    'wine': {
        'arquivo_d6': 'projecao_tsne_epocas_wine.csv',
        'arquivo_d3': 'explicacoes_instancias_wine.csv',
        'label': 'Wine (UCI)',
        'modelo_id': 'MLP_5L_WINE_MULTICLASS',
        'task': 'multiclass',
    },
    'vertebral_column': {
        'arquivo_d6': 'projecao_tsne_epocas_vertebral_column.csv',
        'arquivo_d3': 'explicacoes_instancias_vertebral_column.csv',
        'label': 'Vertebral Column (UCI)',
        'modelo_id': 'MLP_5L_VERTEBRAL_COLUMN',
        'task': 'multiclass',
    },
    'seeds': {
        'arquivo_d6': 'projecao_tsne_epocas_seeds.csv',
        'arquivo_d3': 'explicacoes_instancias_seeds.csv',
        'label': 'Seeds (UCI)',
        'modelo_id': 'MLP_5L_SEEDS',
        'task': 'multiclass',
    },
    'energy_efficiency': {
        'arquivo_d6': 'projecao_tsne_epocas_energy_efficiency.csv',
        'arquivo_d3': 'explicacoes_instancias_energy_efficiency.csv',
        'label': 'Energy Efficiency (UCI)',
        'modelo_id': 'MLP_5L_ENERGY_EFFICIENCY',
        'task': 'regression_multi',
    },
}


def is_dataset_regressao(dataset_name):
    return MAPA_DATASET.get(dataset_name, {}).get('task') == 'regression_multi'


def Mapeamento_classes_dataset(dataset_name, alvo_sel='Y1'):
    if dataset_name == 'breast_cancer':
        return {0: 'Maligno', 1: 'Benigno'}
    elif dataset_name == 'wine':
        return {
            0: 'Cultivar 1 (Barolo)',
            1: 'Cultivar 2 (Grignolino)',
            2: 'Cultivar 3 (Barbera)',
        }
    elif dataset_name == 'vertebral_column':
        return {
            0: 'Hérnia de Disco',
            1: 'Normal',
            2: 'Espondilolistese',
        }
    elif dataset_name == 'seeds':
        return {0: 'Kama', 1: 'Rosa', 2: 'Canadian'}
    elif dataset_name == 'energy_efficiency':
        alvo_norm = str(alvo_sel or 'Y1').upper()
        if alvo_norm == 'Y2':
            return {
                0: 'Resfriamento Baixo (Y2)',
                1: 'Resfriamento Médio (Y2)',
                2: 'Resfriamento Alto (Y2)',
            }
        return {
            0: 'Aquecimento Baixo (Y1)',
            1: 'Aquecimento Médio (Y1)',
            2: 'Aquecimento Alto (Y1)',
        }
    return {0: 'Classe 0', 1: 'Classe 1'}


def normalizar_coluna_por_grupo(df, col_valor, cols_grupo=['metodo_xai']):
    """Aplica normalização Min-Max por método XAI ao longo de todas as épocas."""
    if df.empty or col_valor not in df.columns:
        return df

    df = df.copy()
    grupos_validos = [c for c in cols_grupo if c in df.columns]

    if not grupos_validos:
        v_min = df[col_valor].min()
        v_max = df[col_valor].max()
        denom = (v_max - v_min) if (v_max - v_min) > 1e-12 else 1.0
        df[col_valor] = (df[col_valor] - v_min) / denom
        return df

    def _minmax(s):
        s_min = s.min()
        s_max = s.max()
        denom = s_max - s_min
        if denom <= 1e-12:
            return pd.Series(np.where(s > 0, 1.0, 0.0), index=s.index)
        return (s - s_min) / denom

    df[col_valor] = df.groupby(grupos_validos)[col_valor].transform(_minmax)
    return df


def combinar_metodos_xai(df, chaves, cols_media):
    """Cria o método XAI combinado (METODO_COMBINADO)."""
    if df.empty or 'metodo_xai' not in df.columns:
        return df

    df = df.copy()
    df['metodo_xai'] = df['metodo_xai'].astype(str)
    df = df[df['metodo_xai'] != METODO_COMBINADO]
    chaves_validas = [c for c in chaves if c in df.columns]
    if df.empty or not chaves_validas:
        return df

    agg = {}
    for c in df.columns:
        if c in chaves_validas or c == 'metodo_xai':
            continue
        if c in cols_media and pd.api.types.is_numeric_dtype(df[c]):
            agg[c] = 'mean'
        else:
            agg[c] = 'first'

    comb = df.groupby(chaves_validas, as_index=False).agg(agg)
    comb['metodo_xai'] = METODO_COMBINADO
    return pd.concat([df, comb[df.columns]], ignore_index=True)


def carregar_csv_seguro(nome_base, dataset_sel):
    padroes = [f'**/{nome_base}_{dataset_sel}.csv', f'**/{nome_base}.csv']
    for padrao in padroes:
        arquivos = glob.glob(padrao, recursive=True)
        if arquivos:
            try:
                df = pd.read_csv(arquivos[0])
                df.columns = (
                    df.columns.astype(str)
                    .str.replace('\ufeff', '')
                    .str.replace('ï»¿', '')
                    .str.strip()
                    .str.lower()
                )
                if 'dataset_name' in df.columns:
                    df = df[
                        df['dataset_name'].astype(str).str.strip().str.lower()
                        == dataset_sel.lower()
                    ]

                for col_id in ['instancia_id', 'instance_id', 'id', 'sample_id']:
                    if col_id in df.columns:
                        df['instancia_id'] = df[col_id].astype(str)
                        break
                return df
            except Exception as e:
                print(f'Erro ao ler {arquivos[0]}: {e}')
    return pd.DataFrame()


def detectar_col_valor_feature(df_cru, dataset_sel):
    """Descobre a coluna com o valor ORIGINAL da feature nos dados crus."""
    if df_cru.empty:
        return None

    if COL_VALOR_FEATURE:
        if COL_VALOR_FEATURE in df_cru.columns:
            return COL_VALOR_FEATURE
        return None

    candidatas = [
        c
        for c in df_cru.columns
        if c not in COLUNAS_CONHECIDAS
        and pd.api.types.is_numeric_dtype(df_cru[c])
    ]
    if len(candidatas) == 1:
        return candidatas[0]
    return None


def _filtrar_alvo(df, dataset_sel, alvo_sel):
    """Filtra o DataFrame pelo alvo ('Y1'/'Y2') quando em regressão multissaída."""
    if df is None or df.empty or 'alvo' not in df.columns:
        return df
    alvos_disp = df['alvo'].astype(str).str.upper().str.strip().unique()
    if is_dataset_regressao(dataset_sel):
        alvo_norm = str(alvo_sel or 'Y1').upper().strip()
        if alvo_norm in alvos_disp:
            return df[df['alvo'].astype(str).str.upper().str.strip() == alvo_norm].copy()
        return df[df['alvo'].astype(str).str.upper().str.strip() == alvos_disp[0]].copy()
    if 'UNICO' in alvos_disp:
        return df[df['alvo'].astype(str).str.upper().str.strip() == 'UNICO'].copy()
    return df.copy()


def _dispersar_pontos_sobrepostos(df_sub, x_col, y_col):
    """Evita que instâncias com vetores de explicação idênticos (ex.: PFI ou épocas iniciais)
    fiquem empilhadas em um único ponto invisível no gráfico 2D."""
    if df_sub.empty or x_col not in df_sub.columns or y_col not in df_sub.columns:
        return df_sub

    df = df_sub.copy()
    xs = pd.to_numeric(df[x_col], errors='coerce').fillna(0.0).to_numpy(dtype=float)
    ys = pd.to_numeric(df[y_col], errors='coerce').fillna(0.0).to_numpy(dtype=float)
    n = len(xs)
    if n < 2:
        return df

    coords_round = np.column_stack([np.round(xs, 5), np.round(ys, 5)])
    _, inv_idx, counts = np.unique(
        coords_round, axis=0, return_inverse=True, return_counts=True
    )

    if np.any(counts > 1):
        span_x = max(float(np.ptp(xs)), 1.0)
        span_y = max(float(np.ptp(ys)), 1.0)
        rng = np.random.RandomState(42)
        for grp_id, cnt in enumerate(counts):
            if cnt > 1:
                mask = np.where(inv_idx == grp_id)[0]
                angles = np.linspace(0, 2 * np.pi, cnt, endpoint=False)
                radii = 0.015 * np.sqrt(np.arange(1, cnt + 1) / cnt)
                xs[mask] += radii * span_x * np.cos(angles) + rng.normal(0, 1e-4, cnt)
                ys[mask] += radii * span_y * np.sin(angles) + rng.normal(0, 1e-4, cnt)

        df[x_col] = xs
        df[y_col] = ys

    return df


def _preparar_d6_tarefa(df_d6, dataset_sel):
    """Adapta df_d6 para suportar classificação binária, multiclasse e regressão.
    Em regressão (energy_efficiency), preserva valores contínuos em
    `valor_real_cont`/`valor_predito_cont` e discretiza em 3 faixas (tercis)
    para compatibilidade com Sankey, matriz de confusão e métricas por faixa."""
    if df_d6.empty:
        return df_d6

    df = df_d6.copy()
    is_reg = is_dataset_regressao(dataset_sel)

    if 'classe_real' in df.columns and 'classe_predita' in df.columns:
        c_real_num = pd.to_numeric(df['classe_real'], errors='coerce')
        c_pred_num = pd.to_numeric(df['classe_predita'], errors='coerce')

        if is_reg:
            df['valor_real_cont'] = c_real_num
            df['valor_predito_cont'] = c_pred_num
            if 'erro_predicao' in df.columns:
                df['erro_continuo'] = pd.to_numeric(
                    df['erro_predicao'], errors='coerce'
                ).fillna((c_real_num - c_pred_num).abs())
            else:
                df['erro_continuo'] = (c_real_num - c_pred_num).abs()

            valid_vals = c_real_num.dropna()
            if len(valid_vals) > 0:
                q33, q66 = np.nanpercentile(valid_vals, [33.33, 66.67])
                if q66 - q33 < 1e-9:
                    med = float(np.nanmedian(valid_vals))
                    bins = [-np.inf, med, np.inf]
                    labels = [0, 1]
                else:
                    bins = [-np.inf, q33, q66, np.inf]
                    labels = [0, 1, 2]
                df['classe_real'] = (
                    pd.cut(c_real_num, bins=bins, labels=labels)
                    .astype(float)
                    .fillna(0)
                    .astype(int)
                )
                df['classe_predita'] = (
                    pd.cut(c_pred_num, bins=bins, labels=labels)
                    .astype(float)
                    .fillna(0)
                    .astype(int)
                )
            else:
                df['classe_real'] = 0
                df['classe_predita'] = 0

            df['erro_predicao'] = (
                df['classe_real'] != df['classe_predita']
            ).astype(int)
        else:
            df['classe_real'] = c_real_num.round().fillna(0).astype(int)
            df['classe_predita'] = c_pred_num.round().fillna(0).astype(int)
            if 'erro_predicao' in df.columns:
                df['erro_predicao'] = (
                    pd.to_numeric(df['erro_predicao'], errors='coerce')
                    .round()
                    .fillna((df['classe_real'] != df['classe_predita']).astype(int))
                    .astype(int)
                )
            else:
                df['erro_predicao'] = (
                    df['classe_real'] != df['classe_predita']
                ).astype(int)

    return df


def _d6_combinado(df_d6, df_d3):
    """Projeção 2D do método combinado."""
    req = ['metodo_xai', 'epoca', 'instancia_id']
    if df_d6.empty or any(c not in df_d6.columns for c in req):
        return df_d6

    base = df_d6[df_d6['metodo_xai'].astype(str) != METODO_COMBINADO].copy()
    if base.empty:
        return df_d6
    base['instancia_id'] = base['instancia_id'].astype(str)
    base['epoca'] = pd.to_numeric(base['epoca'], errors='coerce')
    base = base.dropna(subset=['epoca'])

    coords = [c for c in ['tsne_dim_1', 'tsne_dim_2'] if c in base.columns]
    comb = base.drop_duplicates(['epoca', 'instancia_id']).copy()
    comb['metodo_xai'] = METODO_COMBINADO

    if len(coords) == 2:
        medias = base.groupby(['epoca', 'instancia_id'], as_index=False)[coords].mean()
        comb = comb.drop(columns=coords).merge(
            medias, on=['epoca', 'instancia_id'], how='left'
        )

        cols_d3 = {'metodo_xai', 'epoca', 'instancia_id', 'feature', 'valor_atribuicao'}
        if not df_d3.empty and cols_d3.issubset(df_d3.columns):
            d3c = df_d3[df_d3['metodo_xai'] == METODO_COMBINADO].copy()
            d3c['epoca'] = pd.to_numeric(d3c['epoca'], errors='coerce')
            d3c['instancia_id'] = d3c['instancia_id'].astype(str)
            piv = d3c.pivot_table(
                index=['epoca', 'instancia_id'],
                columns='feature',
                values='valor_atribuicao',
                aggfunc='mean',
            ).fillna(0)
            if len(piv) >= 2 and piv.shape[1] >= 2:
                res = PCA(n_components=2).fit_transform(piv.values)
                pca_df = pd.DataFrame(res, index=piv.index, columns=coords).reset_index()
                comb = comb.drop(columns=coords).merge(
                    pca_df, on=['epoca', 'instancia_id'], how='left'
                )
        comb = comb.dropna(subset=coords)

    return pd.concat([base, comb[base.columns]], ignore_index=True)


@lru_cache(maxsize=24)
def carregar_bundle(dataset_sel, alvo_sel='Y1'):
    """Carrega e prepara todos os dados do dataset e alvo (com o método combinado)."""
    df_d2 = carregar_csv_seguro('metricas_epocas', dataset_sel)
    df_d3 = carregar_csv_seguro('explicacoes_instancias', dataset_sel)
    df_d4 = carregar_csv_seguro('resumo_explicacoes', dataset_sel)
    df_d5 = carregar_csv_seguro('metricas_estabilidade_concordancia', dataset_sel)
    df_d6 = carregar_csv_seguro('projecao_tsne_epocas', dataset_sel)

    df_d3 = _filtrar_alvo(df_d3, dataset_sel, alvo_sel)
    df_d4 = _filtrar_alvo(df_d4, dataset_sel, alvo_sel)
    df_d5 = _filtrar_alvo(df_d5, dataset_sel, alvo_sel)
    df_d6 = _filtrar_alvo(df_d6, dataset_sel, alvo_sel)

    col_valor_feature = detectar_col_valor_feature(df_d3, dataset_sel)

    if not df_d3.empty and 'valor_atribuicao' in df_d3.columns:
        df_d3 = df_d3.copy()
        df_d3['valor_atribuicao_bruto'] = pd.to_numeric(
            df_d3['valor_atribuicao'], errors='coerce'
        )

    # D3: normalização por método (preservando evolução temporal) + combinado
    if not df_d3.empty:
        df_d3 = df_d3.copy()
        if 'valor_atribuicao' in df_d3.columns:
            df_d3['valor_atribuicao_abs'] = df_d3['valor_atribuicao'].abs()
            df_d3 = normalizar_coluna_por_grupo(
                df_d3, 'valor_atribuicao_abs', ['metodo_xai']
            )
            df_d3['valor_atribuicao'] = (
                np.sign(df_d3['valor_atribuicao']) * df_d3['valor_atribuicao_abs']
            )
            df_d3 = df_d3.drop(columns=['valor_atribuicao_abs'])
        if 'importancia_absoluta' in df_d3.columns:
            df_d3 = normalizar_coluna_por_grupo(
                df_d3, 'importancia_absoluta', ['metodo_xai']
            )
        df_d3 = combinar_metodos_xai(
            df_d3,
            ['epoca', 'instancia_id', 'feature'],
            ['valor_atribuicao', 'importancia_absoluta'],
        )

    # D4 (heatmap): |importância| normalizada por método + combinado
    if (
        not df_d4.empty
        and {'metodo_xai', 'feature', 'epoca'}.issubset(df_d4.columns)
    ):
        val_col = (
            'importancia_media'
            if 'importancia_media' in df_d4.columns
            else df_d4.columns[-1]
        )
        df_h = df_d4.copy()
        if val_col != 'importancia_media':
            df_h = df_h.rename(columns={val_col: 'importancia_media'})
        df_h['importancia_media'] = pd.to_numeric(
            df_h['importancia_media'], errors='coerce'
        ).abs()
        df_h['epoca'] = pd.to_numeric(df_h['epoca'], errors='coerce')
        df_h = df_h.dropna(
            subset=['importancia_media', 'epoca', 'metodo_xai', 'feature']
        )
        df_h['metodo_xai'] = df_h['metodo_xai'].astype(str).str.upper().str.strip()
        df_h = normalizar_coluna_por_grupo(df_h, 'importancia_media', ['metodo_xai'])
        df_h = combinar_metodos_xai(
            df_h, ['feature', 'epoca'], ['importancia_media']
        )
        df_d4 = df_h

    # D6: prepara classes/faixas + projeção do método combinado
    df_d6 = _preparar_d6_tarefa(df_d6, dataset_sel)
    df_d6 = _d6_combinado(df_d6, df_d3)

    return {
        'd2': df_d2,
        'd3': df_d3,
        'd4': df_d4,
        'd5': df_d5,
        'd6': df_d6,
        'col_valor_feature': col_valor_feature,
    }


def serie_estabilidade(df_d5, metodo_sel, metrica_sel, metodos_xai):
    """Série de estabilidade; para o método combinado, média entre os métodos."""
    if df_d5.empty or 'tipo_metrica' not in df_d5.columns:
        return pd.DataFrame()

    if 'metrica' in df_d5.columns:
        mask_metrica = (
            df_d5['metrica'].astype(str).str.lower() == str(metrica_sel).lower()
        )
    else:
        mask_metrica = pd.Series(True, index=df_d5.index)

    def _prep(df_m):
        df_m = df_m.copy()
        if metrica_sel != 'spearman' and 'valor_metrica' in df_m.columns:
            s_min = df_m['valor_metrica'].min()
            s_max = df_m['valor_metrica'].max()
            if (s_max - s_min) > 1e-12:
                df_m['valor_metrica'] = (df_m['valor_metrica'] - s_min) / (s_max - s_min)
        if {'epoca_destino', 'valor_metrica'}.issubset(df_m.columns):
            df_m = df_m.groupby('epoca_destino', as_index=False)['valor_metrica'].mean()
        return df_m

    tipo_upper = df_d5['tipo_metrica'].astype(str).str.upper()

    if metodo_sel == METODO_COMBINADO:
        alvo = {str(m).upper() for m in metodos_xai}
        df_m = df_d5[mask_metrica & tipo_upper.isin(alvo)]
        if df_m.empty or not {'epoca_destino', 'valor_metrica'}.issubset(df_m.columns):
            return pd.DataFrame()
        partes = [_prep(g) for _, g in df_m.groupby('tipo_metrica')]
        df_all = pd.concat(partes, ignore_index=True)
        return df_all.groupby('epoca_destino', as_index=False)['valor_metrica'].mean()

    df_m = df_d5[mask_metrica & (tipo_upper == str(metodo_sel).upper())]
    if df_m.empty:
        return pd.DataFrame()
    return _prep(df_m)


# ------------------------------------------
# BEESWARM (estilo SHAP) EM PLOTLY
# ------------------------------------------
def _jitter_beeswarm(x, n_bins=30, largura_max=0.38):
    """Deslocamento vertical (jitter) proporcional à densidade local de x."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    y = np.zeros(n)
    if n == 0:
        return y

    amplitude = np.ptp(x)
    if amplitude < 1e-12:
        bins = np.zeros(n, dtype=int)
    else:
        bins = np.minimum(
            ((x - x.min()) / amplitude * n_bins).astype(int), n_bins - 1
        )

    rng = np.random.RandomState(0)
    for b in np.unique(bins):
        idx = np.where(bins == b)[0]
        k = len(idx)
        if k == 1:
            continue
        offs = np.arange(k) - (k - 1) / 2.0
        offs = offs / ((k - 1) / 2.0) * min(largura_max, 0.015 * k)
        y[idx] = offs[rng.permutation(k)]
    return y


def _calcular_cor_beeswarm_valores(valores, fallback_x):
    """Calcula a cor normalizada [0, 1] na mesma lógica visual do Beeswarm:
    quando há valor original da feature, usa percentis [5, 95] (com fallback p/ min/max se colapsar)."""
    if valores is not None:
        v = np.asarray(valores, dtype=float)
        if np.isfinite(v).any():
            lo, hi = np.nanpercentile(v, [5, 95])
            if hi - lo < 1e-12:
                v_min = float(np.nanmin(v))
                v_max = float(np.nanmax(v))
                if v_max - v_min < 1e-12:
                    c = np.full(len(v), 0.5)
                else:
                    c = np.clip((v - v_min) / (v_max - v_min), 0.0, 1.0)
            else:
                c = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
            c = np.where(np.isfinite(c), c, 0.5)
            v_txt = np.array(
                [f'{a:.4f}' if np.isfinite(a) else 'n/d' for a in v], dtype=object
            )
            return c, v_txt, True

    x = np.asarray(fallback_x, dtype=float)
    m = float(np.abs(x).max()) if len(x) > 0 else 0.0
    c = np.abs(x) / m if m > 1e-12 else np.zeros(len(x))
    v_txt = np.full(len(x), 'n/d', dtype=object)
    return c, v_txt, False


def construir_beeswarm(
    df_d3,
    metodo_sel,
    epoca_alvo,
    selecionadas,
    label_metodo,
    label_ds,
    col_valor_feature=None,
    feature_ativa=None,
    map_cls=None,
    task='binary',
    alvo_sel='Y1',
):
    """Beeswarm das atribuições XAI por feature para um método e uma época."""
    fig = go.Figure()
    sufixo_alvo = f' [{alvo_sel}]' if task == 'regression_multi' else ''
    titulo = f'Beeswarm de Atribuições XAI - {label_metodo}{sufixo_alvo} - Época {epoca_alvo}'
    map_cls = map_cls or {0: 'Classe 0', 1: 'Classe 1'}
    lbl_c0 = map_cls.get(0, 'Classe 0')
    lbl_c1 = map_cls.get(1, 'Classe 1')

    def _vazio(msg):
        fig.update_layout(
            title=titulo,
            annotations=[dict(
                text=msg, x=0.5, y=0.5, xref='paper', yref='paper',
                showarrow=False,
            )],
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            template='plotly_white',
        )
        return fig

    req = {'metodo_xai', 'epoca', 'instancia_id', 'feature', 'valor_atribuicao'}
    if df_d3.empty or not req.issubset(df_d3.columns):
        return _vazio('Dados de explicação por instância indisponíveis.')

    df = df_d3[
        (df_d3['metodo_xai'].astype(str).str.upper() == str(metodo_sel).upper())
        & (pd.to_numeric(df_d3['epoca'], errors='coerce') == int(epoca_alvo))
    ].copy()
    if df.empty:
        return _vazio('Sem dados para o método/época selecionados.')

    is_comb = str(metodo_sel) == METODO_COMBINADO
    if not is_comb and 'valor_atribuicao_bruto' in df.columns:
        col_x = 'valor_atribuicao_bruto'
        rotulo_escala = 'valor bruto'
    else:
        col_x = 'valor_atribuicao'
        rotulo_escala = 'normalizado'

    df['instancia_id'] = df['instancia_id'].astype(str)
    df[col_x] = pd.to_numeric(df[col_x], errors='coerce')
    df = df.dropna(subset=[col_x])
    if df.empty:
        return _vazio('Sem valores de atribuição válidos.')

    col_val = (
        col_valor_feature
        if (col_valor_feature and col_valor_feature in df.columns)
        else None
    )

    imp = (
        df.groupby('feature')[col_x]
        .apply(lambda s: s.abs().mean())
        .sort_values(ascending=False)
    )
    top = list(imp.index[:MAX_FEATURES_BEESWARM])[::-1]

    xs, ys, cores, cds, insts = [], [], [], [], []
    usou_valor_feature = False
    for i, feat in enumerate(top):
        sub = df[df['feature'] == feat]
        x = sub[col_x].to_numpy(dtype=float)
        y = i + _jitter_beeswarm(x)

        v_raw = (
            pd.to_numeric(sub[col_val], errors='coerce').to_numpy(dtype=float)
            if col_val is not None
            else None
        )
        c, v_txt, tem_v = _calcular_cor_beeswarm_valores(v_raw, x)
        if tem_v:
            usou_valor_feature = True

        xs.append(x)
        ys.append(y)
        cores.append(c)
        insts.append(sub['instancia_id'].to_numpy(dtype=object))
        cds.append(
            np.column_stack([
                sub['instancia_id'].to_numpy(dtype=object),
                np.full(len(x), feat, dtype=object),
                v_txt,
            ])
        )

    x_all = np.concatenate(xs)
    y_all = np.concatenate(ys)
    c_all = np.concatenate(cores)
    cd_all = np.vstack(cds)
    inst_all = np.concatenate(insts)

    if feature_ativa and feature_ativa in top:
        idx_ativa = top.index(feature_ativa)
        fig.add_hrect(
            y0=idx_ativa - 0.45,
            y1=idx_ativa + 0.45,
            fillcolor='rgba(37, 99, 235, 0.10)',
            line_width=1,
            line_color='rgba(37, 99, 235, 0.35)',
        )

    x_min_pad = float(x_all.min()) - 0.08 * max(float(np.ptp(x_all)), 1e-3)
    fig.add_trace(
        go.Scatter(
            x=[x_min_pad] * len(top),
            y=list(range(len(top))),
            mode='markers',
            marker=dict(
                size=16,
                symbol='diamond',
                color=[
                    '#2563eb' if f == feature_ativa else 'rgba(148, 163, 184, 0.35)'
                    for f in top
                ],
                line=dict(width=1, color='#475569'),
            ),
            customdata=[['__FEATURE_ONLY__', f] for f in top],
            showlegend=False,
            hovertemplate=(
                '<b>Feature:</b> %{customdata[1]}<br>'
                '<i>Clique para pintar o gráfico 2D com a paleta de valores desta feature</i><extra></extra>'
            ),
        )
    )

    titulo_cor = 'Valor da feature' if usou_valor_feature else '|Atribuição|'
    fig.add_trace(
        go.Scattergl(
            x=x_all,
            y=y_all,
            mode='markers',
            customdata=cd_all,
            marker=dict(
                size=6,
                opacity=0.8,
                color=c_all,
                colorscale=COLORSCALE_BEESWARM,
                cmin=0,
                cmax=1,
                colorbar=dict(
                    title=titulo_cor,
                    tickvals=[0, 1],
                    ticktext=['Baixo', 'Alto'],
                    len=0.7,
                    thickness=12,
                ),
            ),
            showlegend=False,
            hovertemplate=(
                '<b>Instância ID:</b> #%{customdata[0]}<br>'
                '<b>Feature:</b> %{customdata[1]}<br>'
                '<b>Atribuição:</b> %{x:.4f}<br>'
                '<b>Valor da feature:</b> %{customdata[2]}<extra></extra>'
            ),
        )
    )

    if selecionadas:
        mask = np.isin(inst_all, list(selecionadas))
        if mask.any():
            fig.add_trace(
                go.Scattergl(
                    x=x_all[mask],
                    y=y_all[mask],
                    mode='markers',
                    marker=dict(
                        size=11,
                        color='rgba(0,0,0,0)',
                        line=dict(color='#eab308', width=2),
                    ),
                    showlegend=False,
                    hoverinfo='skip',
                )
            )

    tick_labels = [
        f'<b>▶ {f}</b>' if f == feature_ativa else f for f in top
    ]

    if task == 'regression_multi':
        nome_alvo_eixo = (
            'Aquecimento (Y1)' if str(alvo_sel).upper() == 'Y1' else 'Resfriamento (Y2)'
        )
        eixo_x_titulo = (
            f'Atribuição XAI - {rotulo_escala} (← Menor {nome_alvo_eixo} | Maior {nome_alvo_eixo} →)'
        )
    elif task == 'multiclass':
        eixo_x_titulo = (
            f'Atribuição XAI - {rotulo_escala} (Magnitude média entre classes)'
        )
    else:
        eixo_x_titulo = (
            f'Atribuição XAI - {rotulo_escala} (← {lbl_c0} | {lbl_c1} →)'
        )

    fig.add_vline(x=0, line_width=1, line_color='#94a3b8')
    fig.update_layout(
        title=titulo,
        xaxis=dict(
            title=eixo_x_titulo,
            zeroline=False,
        ),
        yaxis=dict(
            tickmode='array',
            tickvals=list(range(len(top))),
            ticktext=tick_labels,
            automargin=True,
            tickfont=dict(size=10),
        ),
        margin=dict(l=20, r=20, t=40, b=40),
        template='plotly_white',
        clickmode='event',
    )
    return fig


def processar_dados_sankey(df_d6, df_d3, df_d2, normalizar=True):
    """Constrói transições do Sankey a partir de df_d6 enriquecidas com df_d3."""
    req_d6 = {'epoca', 'instancia_id', 'classe_real', 'classe_predita'}
    if df_d6 is None or df_d6.empty or not req_d6.issubset(df_d6.columns):
        return pd.DataFrame(), [], pd.DataFrame()

    df_base = df_d6.copy()
    df_base['instancia_id'] = df_base['instancia_id'].astype(str)
    df_base['epoca'] = pd.to_numeric(df_base['epoca'], errors='coerce')
    df_base['classe_real'] = pd.to_numeric(df_base['classe_real'], errors='coerce')
    df_base['classe_predita'] = pd.to_numeric(df_base['classe_predita'], errors='coerce')
    df_base = df_base.dropna(subset=['epoca', 'classe_real', 'classe_predita'])
    df_base['epoca'] = df_base['epoca'].astype(int)
    df_base['classe_real'] = df_base['classe_real'].astype(int)
    df_base['classe_predita'] = df_base['classe_predita'].astype(int)

    metodos_d6 = (
        sorted(df_base['metodo_xai'].astype(str).str.upper().str.strip().unique())
        if 'metodo_xai' in df_base.columns
        else []
    )

    metodos_d3 = []
    df_imp_inst = pd.DataFrame(
        columns=[
            'metodo_xai_norm',
            'epoca',
            'instancia_id',
            'importancia_total',
            'feature_dominante',
            'peso_feature_dom',
        ]
    )
    df_conc_ep_inst = pd.DataFrame(
        columns=['epoca', 'instancia_id', 'concordancia_metodos']
    )

    if (
        df_d3 is not None
        and not df_d3.empty
        and {'epoca', 'instancia_id'}.issubset(df_d3.columns)
    ):
        d3_tmp = df_d3.copy()
        d3_tmp['instancia_id'] = d3_tmp['instancia_id'].astype(str)
        d3_tmp['epoca'] = pd.to_numeric(d3_tmp['epoca'], errors='coerce')
        d3_tmp = d3_tmp.dropna(subset=['epoca'])
        d3_tmp['epoca'] = d3_tmp['epoca'].astype(int)

        if 'importancia_absoluta' in d3_tmp.columns:
            col_imp = 'importancia_absoluta'
        elif 'valor_atribuicao' in d3_tmp.columns:
            col_imp = 'valor_atribuicao'
        else:
            col_imp = None

        if col_imp is not None:
            d3_tmp['_imp'] = (
                pd.to_numeric(d3_tmp[col_imp], errors='coerce').abs().fillna(0.0)
            )
            if 'metodo_xai' in d3_tmp.columns:
                d3_tmp['metodo_xai_norm'] = (
                    d3_tmp['metodo_xai'].astype(str).str.upper().str.strip()
                )
            else:
                d3_tmp['metodo_xai_norm'] = METODO_COMBINADO

            metodos_d3 = sorted(d3_tmp['metodo_xai_norm'].unique())

            df_soma = (
                d3_tmp.groupby(
                    ['metodo_xai_norm', 'epoca', 'instancia_id'], as_index=False
                )['_imp']
                .sum()
                .rename(columns={'_imp': 'importancia_total'})
            )

            if 'feature' in d3_tmp.columns:
                d3_feat_agg = (
                    d3_tmp.groupby(
                        ['metodo_xai_norm', 'epoca', 'instancia_id', 'feature'],
                        as_index=False,
                    )['_imp']
                    .sum()
                )
                d3_feat_sorted = d3_feat_agg.sort_values(
                    ['metodo_xai_norm', 'epoca', 'instancia_id', '_imp'],
                    ascending=[True, True, True, False],
                )
                df_dom = (
                    d3_feat_sorted.drop_duplicates(
                        ['metodo_xai_norm', 'epoca', 'instancia_id'], keep='first'
                    )
                    .rename(
                        columns={
                            'feature': 'feature_dominante',
                            '_imp': 'peso_feature_dom',
                        }
                    )
                )
                df_imp_inst = df_soma.merge(
                    df_dom[
                        [
                            'metodo_xai_norm',
                            'epoca',
                            'instancia_id',
                            'feature_dominante',
                            'peso_feature_dom',
                        ]
                    ],
                    on=['metodo_xai_norm', 'epoca', 'instancia_id'],
                    how='left',
                )

                dom_indiv = df_dom[
                    df_dom['metodo_xai_norm'] != METODO_COMBINADO
                ].copy()
                if not dom_indiv.empty:
                    n_metodos_ep = dom_indiv.groupby(
                        ['epoca', 'instancia_id']
                    )['metodo_xai_norm'].nunique()
                    cont_feat = dom_indiv.groupby(
                        ['epoca', 'instancia_id', 'feature_dominante']
                    )['metodo_xai_norm'].nunique()
                    max_acordo = cont_feat.groupby(
                        level=['epoca', 'instancia_id']
                    ).max()
                    df_conc_ep_inst = (
                        (max_acordo / n_metodos_ep.replace(0, 1))
                        .rename('concordancia_metodos')
                        .reset_index()
                    )
            else:
                df_imp_inst = df_soma
                df_imp_inst['feature_dominante'] = 'N/D'
                df_imp_inst['peso_feature_dom'] = 0.0

                soma_indiv = df_soma[
                    df_soma['metodo_xai_norm'] != METODO_COMBINADO
                ].copy()
                if not soma_indiv.empty:
                    stats_c = soma_indiv.groupby(['epoca', 'instancia_id'])[
                        'importancia_total'
                    ].agg(['mean', 'std'])
                    cv = (
                        stats_c['std'].fillna(0.0)
                        / stats_c['mean'].replace(0, np.nan)
                    ).fillna(0.0)
                    df_conc_ep_inst = (
                        (1.0 / (1.0 + cv))
                        .rename('concordancia_metodos')
                        .reset_index()
                    )

            df_imp_inst['feature_dominante'] = (
                df_imp_inst['feature_dominante'].fillna('N/D').astype(str)
            )
            if normalizar and not df_imp_inst.empty:
                df_imp_inst = normalizar_coluna_por_grupo(
                    df_imp_inst, 'importancia_total', ['metodo_xai_norm']
                )

    metodos = sorted(set(metodos_d6) | set(metodos_d3))
    if not metodos:
        metodos = [METODO_COMBINADO]
    elif METODO_COMBINADO not in metodos and metodos_d3:
        metodos.append(METODO_COMBINADO)

    df_acc_ep = pd.DataFrame(columns=['epoca', 'accuracy_epoca'])
    if df_d2 is not None and not df_d2.empty and 'epoca' in df_d2.columns:
        acc_col = (
            'accuracy'
            if 'accuracy' in df_d2.columns
            else (df_d2.columns[1] if len(df_d2.columns) > 1 else None)
        )
        if acc_col:
            df_acc_ep = df_d2[['epoca', acc_col]].copy()
            df_acc_ep['epoca'] = pd.to_numeric(df_acc_ep['epoca'], errors='coerce')
            df_acc_ep['accuracy_epoca'] = pd.to_numeric(
                df_acc_ep[acc_col], errors='coerce'
            )
            df_acc_ep = df_acc_ep.dropna(subset=['epoca', 'accuracy_epoca'])
            df_acc_ep['epoca'] = df_acc_ep['epoca'].astype(int)
            df_acc_ep = df_acc_ep.groupby('epoca', as_index=False)[
                'accuracy_epoca'
            ].mean()

    epocas = sorted(df_base['epoca'].unique().tolist())
    transicoes = []

    for m in metodos:
        if 'metodo_xai' in df_base.columns and m in metodos_d6:
            df_m_base = df_base[
                df_base['metodo_xai'].astype(str).str.upper().str.strip() == m
            ].copy()
            if df_m_base.empty:
                df_m_base = df_base.drop_duplicates(['epoca', 'instancia_id']).copy()
        else:
            df_m_base = df_base.drop_duplicates(['epoca', 'instancia_id']).copy()

        df_m_base = df_m_base.drop_duplicates(['epoca', 'instancia_id'], keep='first')

        if not df_imp_inst.empty:
            if m in metodos_d3:
                imp_m = df_imp_inst[df_imp_inst['metodo_xai_norm'] == m][
                    [
                        'epoca',
                        'instancia_id',
                        'importancia_total',
                        'feature_dominante',
                        'peso_feature_dom',
                    ]
                ]
            else:
                imp_m = df_imp_inst.drop_duplicates(
                    ['epoca', 'instancia_id'], keep='first'
                )[
                    [
                        'epoca',
                        'instancia_id',
                        'importancia_total',
                        'feature_dominante',
                        'peso_feature_dom',
                    ]
                ]

            df_m_base = df_m_base.merge(
                imp_m, on=['epoca', 'instancia_id'], how='left'
            )

        if not df_conc_ep_inst.empty:
            df_m_base = df_m_base.merge(
                df_conc_ep_inst, on=['epoca', 'instancia_id'], how='left'
            )
        if 'concordancia_metodos' not in df_m_base.columns:
            df_m_base['concordancia_metodos'] = 1.0
        else:
            df_m_base['concordancia_metodos'] = pd.to_numeric(
                df_m_base['concordancia_metodos'], errors='coerce'
            ).fillna(1.0)

        if 'importancia_total' not in df_m_base.columns:
            df_m_base['importancia_total'] = 0.0
        else:
            df_m_base['importancia_total'] = pd.to_numeric(
                df_m_base['importancia_total'], errors='coerce'
            ).fillna(0.0)

        if 'feature_dominante' not in df_m_base.columns:
            df_m_base['feature_dominante'] = 'N/D'
        else:
            df_m_base['feature_dominante'] = (
                df_m_base['feature_dominante'].fillna('N/D').astype(str)
            )

        if 'peso_feature_dom' not in df_m_base.columns:
            df_m_base['peso_feature_dom'] = 0.0
        else:
            df_m_base['peso_feature_dom'] = pd.to_numeric(
                df_m_base['peso_feature_dom'], errors='coerce'
            ).fillna(0.0)

        if not df_acc_ep.empty:
            df_m_base = df_m_base.merge(df_acc_ep, on='epoca', how='left')

        if 'confianca' in df_m_base.columns:
            df_m_base['conf_inst'] = pd.to_numeric(
                df_m_base['confianca'], errors='coerce'
            )
        elif 'confianca_media' in df_m_base.columns:
            df_m_base['conf_inst'] = pd.to_numeric(
                df_m_base['confianca_media'], errors='coerce'
            )
        elif 'accuracy_epoca' in df_m_base.columns:
            df_m_base['conf_inst'] = df_m_base['accuracy_epoca']
        else:
            df_m_base['conf_inst'] = np.nan

        for i in range(len(epocas) - 1):
            ep_origem = epocas[i]
            ep_destino = epocas[i + 1]

            df_orig = df_m_base[df_m_base['epoca'] == ep_origem].set_index('instancia_id')
            df_dest = df_m_base[df_m_base['epoca'] == ep_destino].set_index('instancia_id')

            common_insts = df_orig.index.intersection(df_dest.index)
            if common_insts.empty:
                continue

            for inst_id in common_insts:
                row_o = df_orig.loc[inst_id]
                row_d = df_dest.loc[inst_id]

                val_o = float(row_o['importancia_total'])
                val_d = float(row_d['importancia_total'])
                peso_dom_o = float(row_o['peso_feature_dom'])
                peso_dom_d = float(row_d['peso_feature_dom'])
                c_orig = int(row_o['classe_predita'])
                c_dest = int(row_d['classe_predita'])
                c_real = int(row_d['classe_real'])

                conc_o = float(row_o['concordancia_metodos'])
                conc_d = float(row_d['concordancia_metodos'])
                conc_inst = float((conc_o + conc_d) / 2.0)

                feat_dom_o = str(row_o['feature_dominante'])
                feat_dom_d = str(row_d['feature_dominante'])
                lider_mudou = int(
                    feat_dom_o != feat_dom_d
                    and feat_dom_o != 'N/D'
                    and feat_dom_d != 'N/D'
                )

                acerto_o = 1.0 if c_orig == int(row_o['classe_real']) else 0.0
                acerto_d = 1.0 if c_dest == c_real else 0.0
                taxa_erro_inst = 1.0 - ((acerto_o + acerto_d) / 2.0)

                conf_o = (
                    row_o['conf_inst']
                    if pd.notna(row_o['conf_inst'])
                    else (acerto_o * 0.9 + 0.05)
                )
                conf_d = (
                    row_d['conf_inst']
                    if pd.notna(row_d['conf_inst'])
                    else (acerto_d * 0.9 + 0.05)
                )

                transicoes.append({
                    'metodo_xai': m,
                    'epoca_origem': ep_origem,
                    'epoca_destino': ep_destino,
                    'instancia_id': str(inst_id),
                    'classe_origem': c_orig,
                    'classe_destino': c_dest,
                    'classe_real': c_real,
                    'feature_dominante_origem': feat_dom_o,
                    'feature_dominante_destino': feat_dom_d,
                    'peso_feature_dom_origem': peso_dom_o,
                    'peso_feature_dom_destino': peso_dom_d,
                    'importancia_feature_dom_inst': float(
                        (peso_dom_o + peso_dom_d) / 2.0
                    ),
                    'lider_mudou': lider_mudou,
                    'concordancia_xai': conc_inst,
                    'confianca_media': float((float(conf_o) + float(conf_d)) / 2.0),
                    'taxa_erro': float(taxa_erro_inst),
                    'importancia_media': float((val_o + val_d) / 2.0),
                })

    df_trans = pd.DataFrame(transicoes)
    if df_trans.empty:
        return pd.DataFrame(), epocas, pd.DataFrame()

    df_sankey = (
        df_trans.groupby([
            'metodo_xai',
            'epoca_origem',
            'epoca_destino',
            'classe_origem',
            'classe_destino',
            'classe_real',
        ])
        .agg(
            qtd_instancias=('instancia_id', 'count'),
            soma_importancia=('importancia_media', 'sum'),
            concordancia_xai=('concordancia_xai', 'mean'),
            confianca_media=('confianca_media', 'mean'),
            taxa_erro=('taxa_erro', 'mean'),
            importancia_media=('importancia_media', 'mean'),
            exemplo_instancia=('instancia_id', 'first'),
            lista_instancias=('instancia_id', lambda x: [str(i) for i in list(x)]),
        )
        .reset_index()
    )

    return df_sankey, epocas, df_trans


@lru_cache(maxsize=24)
def obter_sankey(dataset_sel, alvo_sel='Y1'):
    """Sankey processado a partir do bundle unificado do dataset e alvo."""
    bundle = carregar_bundle(dataset_sel, alvo_sel)
    return processar_dados_sankey(
        bundle['d6'], bundle['d3'], bundle['d2'], normalizar=True
    )


def agregar_sankey_feature_dominante(df_trans_filtrado, top_n=TOP_N_FEATURES_SANKEY):
    """Agrupa transições por par (classe_origem, classe_destino) e subdivide pelas
    Top 5 features dominantes + 'Outras features'."""
    if df_trans_filtrado is None or df_trans_filtrado.empty:
        return pd.DataFrame(), []

    df_work = df_trans_filtrado.copy()

    if 'peso_feature_dom_origem' in df_work.columns:
        df_work['_imp_feat_inst'] = pd.to_numeric(
            df_work['peso_feature_dom_origem'], errors='coerce'
        ).fillna(0.0)
    elif 'importancia_feature_dom_inst' in df_work.columns:
        df_work['_imp_feat_inst'] = pd.to_numeric(
            df_work['importancia_feature_dom_inst'], errors='coerce'
        ).fillna(0.0)
    else:
        df_work['_imp_feat_inst'] = pd.to_numeric(
            df_work['importancia_media'], errors='coerce'
        ).fillna(0.0)

    if 'concordancia_xai' not in df_work.columns:
        df_work['concordancia_xai'] = 1.0

    df_valid_feats = df_work[df_work['feature_dominante_origem'] != 'N/D']
    if not df_valid_feats.empty:
        ranking_feats = (
            df_valid_feats.groupby('feature_dominante_origem')
            .agg(
                soma_imp=('_imp_feat_inst', 'sum'),
                qtd_inst=('instancia_id', 'count'),
            )
            .sort_values(['soma_imp', 'qtd_inst'], ascending=[False, False])
        )
        top_features = list(ranking_feats.index[:top_n])
    else:
        top_features = []

    top_set = set(top_features)
    df_work['feature_grupo'] = df_work['feature_dominante_origem'].apply(
        lambda f: f if f in top_set else LABEL_OUTRAS_FEATURES
    )

    def _codigo_macro_fluxo(row):
        c0 = int(row['classe_origem'])
        c1 = int(row['classe_destino'])
        return (0, c0, c1) if c0 == c1 else (1, c0, c1)

    df_work['macro_fluxo_id'] = df_work.apply(_codigo_macro_fluxo, axis=1)

    df_ag = (
        df_work.groupby(
            [
                'metodo_xai',
                'epoca_origem',
                'epoca_destino',
                'classe_origem',
                'classe_destino',
                'macro_fluxo_id',
                'feature_grupo',
            ],
            as_index=False,
        )
        .agg(
            qtd_instancias=('instancia_id', 'count'),
            soma_imp_feature_dom=('_imp_feat_inst', 'sum'),
            imp_feature_dom_media=('_imp_feat_inst', 'mean'),
            qtd_lider_mudou=('lider_mudou', 'sum'),
            concordancia_xai=('concordancia_xai', 'mean'),
            confianca_media=('confianca_media', 'mean'),
            taxa_erro=('taxa_erro', 'mean'),
            importancia_media=('importancia_media', 'mean'),
            exemplo_instancia=('instancia_id', 'first'),
            lista_instancias=('instancia_id', lambda x: [str(i) for i in list(x)]),
        )
    )

    ordem_feats = {f: idx for idx, f in enumerate(top_features)}
    ordem_feats[LABEL_OUTRAS_FEATURES] = len(top_features)
    df_ag['_feat_ord'] = df_ag['feature_grupo'].map(ordem_feats).fillna(len(top_features))

    df_ag = (
        df_ag.sort_values(
            ['epoca_origem', 'epoca_destino', 'macro_fluxo_id', '_feat_ord'],
            ascending=[True, True, True, True],
        )
        .drop(columns=['_feat_ord'])
        .reset_index(drop=True)
    )

    return df_ag, top_features


def construir_legenda_sankey(
    cor_sankey_sel, df_fluxos_exibidos=None, top_features=None, map_cls=None
):
    """Constrói a barra de legenda dinâmica abaixo do gráfico Sankey."""
    estilo_container = {
        'display': 'flex',
        'flexWrap': 'wrap',
        'alignItems': 'center',
        'gap': '14px',
        'padding': '8px 12px',
        'marginTop': '6px',
        'backgroundColor': '#f8fafc',
        'borderRadius': '6px',
        'border': '1px solid #e2e8f0',
        'fontSize': '12px',
        'color': '#334155',
    }
    estilo_item = {
        'display': 'inline-flex',
        'alignItems': 'center',
        'gap': '6px',
    }

    def _swatch(cor_hex, alpha=1.0):
        rgb = hex_to_rgb_str(cor_hex)
        return html.Span(
            style={
                'display': 'inline-block',
                'width': '12px',
                'height': '12px',
                'borderRadius': '3px',
                'backgroundColor': f'rgba({rgb}, {alpha:.2f})',
                'border': '1px solid rgba(51, 65, 85, 0.25)',
                'flexShrink': '0',
            }
        )

    indicador_opacidade = html.Span(
        [
            html.Span(
                '|',
                style={'color': '#cbd5e1', 'marginRight': '4px'},
            ),
            _swatch('#334155', ALPHA_MAX_SANKEY),
            html.Span(
                f'Opaco (α={ALPHA_MAX_SANKEY:.2f}): alta concordância XAI',
                style={'fontSize': '11px', 'color': '#475569'},
            ),
            _swatch('#334155', ALPHA_MIN_SANKEY),
            html.Span(
                f'Translúcido (α={ALPHA_MIN_SANKEY:.2f}): divergência entre explicadores',
                style={'fontSize': '11px', 'color': '#475569'},
            ),
        ],
        style={**estilo_item, 'marginLeft': 'auto'},
    )

    if cor_sankey_sel == 'feature_dominante':
        if (
            df_fluxos_exibidos is None
            or df_fluxos_exibidos.empty
            or 'feature_grupo' not in df_fluxos_exibidos.columns
        ):
            return html.Div(
                'Sem features dominantes para exibir neste intervalo.',
                style=estilo_container,
            ), {}

        totais_feat = (
            df_fluxos_exibidos.groupby('feature_grupo')['qtd_instancias']
            .sum()
        )
        imp_media_feat = (
            df_fluxos_exibidos.groupby('feature_grupo')['imp_feature_dom_media']
            .mean()
            if 'imp_feature_dom_media' in df_fluxos_exibidos.columns
            else pd.Series(dtype=float)
        )
        total_geral = max(1, int(totais_feat.sum()))

        lista_ordenada = list(top_features or [])
        if (
            LABEL_OUTRAS_FEATURES in totais_feat.index
            and LABEL_OUTRAS_FEATURES not in lista_ordenada
        ):
            lista_ordenada.append(LABEL_OUTRAS_FEATURES)
        for f_extra in totais_feat.index:
            if f_extra not in lista_ordenada:
                lista_ordenada.append(f_extra)

        mapa_cores = {}
        itens = []
        idx_cor = 0
        for feat_nome in lista_ordenada:
            if feat_nome not in totais_feat.index:
                continue
            qtd = int(totais_feat[feat_nome])
            if feat_nome == LABEL_OUTRAS_FEATURES:
                cor_hex = COR_OUTRAS_FEATURES
            else:
                cor_hex = PALETA_FEATURES_SANKEY[idx_cor % TOP_N_FEATURES_SANKEY]
                idx_cor += 1
            mapa_cores[feat_nome] = cor_hex

            pct = (qtd / total_geral) * 100.0
            imp_val = float(imp_media_feat.get(feat_nome, 0.0))
            itens.append(
                html.Span(
                    [
                        _swatch(cor_hex),
                        html.Span(
                            f'{feat_nome} ({pct:.1f}% | imp. {imp_val:.3f})'
                        ),
                    ],
                    style=estilo_item,
                )
            )
        itens.append(indicador_opacidade)
        return html.Div(itens, style=estilo_container), mapa_cores

    if cor_sankey_sel == 'assertividade':
        itens_assert = [
            ('#10b981', 'Acerto Mantido'),
            ('#f59e0b', 'Instabilidade / Novo Erro'),
            ('#ef4444', 'Erro Persistente'),
        ]
        itens = [
            html.Span([_swatch(cor), html.Span(lbl)], style=estilo_item)
            for cor, lbl in itens_assert
        ]
        itens.append(indicador_opacidade)
        return html.Div(itens, style=estilo_container), {}

    if cor_sankey_sel == 'classe':
        cls_keys = sorted((map_cls or {0: 'Classe 0', 1: 'Classe 1'}).keys())
        itens = [
            html.Span(
                [
                    _swatch(PALETA_CLASSES[idx % len(PALETA_CLASSES)]),
                    html.Span(f'Origem: {map_cls.get(k, f"Classe {k}")}'),
                ],
                style=estilo_item,
            )
            for idx, k in enumerate(cls_keys)
        ]
        itens.append(indicador_opacidade)
        return html.Div(itens, style=estilo_container), {}

    if cor_sankey_sel == 'confianca':
        itens = [
            html.Span(
                [_swatch('#e11d48'), html.Span('Baixa Confiança')],
                style=estilo_item,
            ),
            html.Span(
                [_swatch('#10b981'), html.Span('Alta Confiança')],
                style=estilo_item,
            ),
            indicador_opacidade,
        ]
        return html.Div(itens, style=estilo_container), {}

    itens = [
        html.Span(
            [_swatch('#323232'), html.Span('Baixa Taxa de Erro')],
            style=estilo_item,
        ),
        html.Span(
            [_swatch('#ef4444'), html.Span('Alta Taxa de Erro')],
            style=estilo_item,
        ),
        indicador_opacidade,
    ]
    return html.Div(itens, style=estilo_container), {}


# ==========================================
# 2. INICIALIZAÇÃO DA APLICAÇÃO DASH (LAYOUT)
# ==========================================
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
server = app.server

ESTILO_HEADER = {
    'backgroundColor': '#f8fafc',
    'fontWeight': 'bold',
    'color': '#1e293b',
}
ESTILO_CARD = {'borderRadius': '8px', 'border': '1px solid #e2e8f0'}
ESTILO_LABEL = {'fontSize': '11px', 'fontWeight': 'bold', 'color': '#334155'}


def campo_dropdown(label, dd_id, options, value=None, mb='12px'):
    return html.Div([
        html.Label(label, style=ESTILO_LABEL),
        dcc.Dropdown(
            id=dd_id,
            options=options,
            value=value,
            clearable=False,
            style={'fontSize': '11px', 'marginBottom': mb},
        ),
    ])


def card_grafico(
    titulo,
    graph_id,
    altura,
    config=None,
    header_extra=None,
    corpo_extra=None,
    rodape_extra=None,
):
    if header_extra is None:
        header = dbc.CardHeader(titulo, style=ESTILO_HEADER)
    else:
        header = dbc.CardHeader(
            [html.Span(titulo), html.Div(header_extra)],
            className='d-flex justify-content-between align-items-center',
            style=ESTILO_HEADER,
        )
    kwargs = {
        'id': graph_id,
        'style': {'height': altura, 'minHeight': altura, 'flex': '1 1 auto'},
    }
    if config:
        kwargs['config'] = config
    corpo = [dcc.Graph(**kwargs)]
    if corpo_extra is not None:
        corpo = [corpo_extra] + corpo
    if rodape_extra is not None:
        corpo = corpo + [rodape_extra]
    return dbc.Card(
        [
            header,
            dbc.CardBody(
                corpo,
                className='d-flex flex-column',
                style={'height': '100%', 'overflow': 'visible'},
            ),
        ],
        className='shadow-sm mb-4 h-100',
        style=ESTILO_CARD,
    )


def coluna(conteudo, lg=None, largura_pct=None):
    if largura_pct:
        return dbc.Col(
            [conteudo],
            width=12,
            className='mb-4',
            style={'flex': f'0 0 {largura_pct}', 'maxWidth': largura_pct},
        )
    if lg:
        return dbc.Col([conteudo], width=12, lg=lg, className='mb-4')
    return dbc.Col([conteudo], width=12, className='mb-4')


CONFIG_SCATTER = {
    'modeBarButtonsToAdd': ['select2d', 'lasso2d'],
    'displayModeBar': True,
    'scrollZoom': True,
    'doubleClick': 'reset',
}

BADGE_LIMPAR = dbc.Badge(
    id='badge-limpar-sankey',
    color='danger',
    className='ms-2',
    style={
        'cursor': 'pointer',
        'fontSize': '11px',
        'padding': '5px 9px',
        'borderRadius': '12px',
        'boxShadow': '0 2px 4px rgba(0,0,0,0.1)',
        'display': 'none',
    },
)

BADGE_LIMPAR_FEATURE = dbc.Badge(
    id='badge-limpar-feature',
    color='primary',
    className='ms-2',
    style={
        'cursor': 'pointer',
        'fontSize': '11px',
        'padding': '5px 9px',
        'borderRadius': '12px',
        'boxShadow': '0 2px 4px rgba(0,0,0,0.1)',
        'display': 'none',
    },
)

BOTOES_MODO_SANKEY = dbc.ButtonGroup(
    [
        dbc.Button(
            'Assertividade',
            id='btn-sankey-assertividade',
            size='sm',
            style={
                'fontSize': '12px',
                'fontWeight': '500',
                'borderRadius': '6px 0 0 6px',
            },
        ),
        dbc.Button(
            'Feature dominante',
            id='btn-sankey-feature-dom',
            size='sm',
            style={
                'fontSize': '12px',
                'fontWeight': '500',
                'borderRadius': '0 6px 6px 0',
            },
        ),
    ],
    size='sm',
)

CONTROLE_HEATMAP_ORDEM = html.Div(
    [
        html.Label('Ordenar features por:', style=ESTILO_LABEL),
        dcc.RadioItems(
            id='heatmap-ordem',
            options=[
                {
                    'label': 'Média geral (todas as épocas)',
                    'value': 'media',
                },
                {
                    'label': 'Maior importância na última época',
                    'value': 'ultima',
                },
            ],
            value='media',
            inline=True,
            inputStyle={'marginLeft': '12px', 'marginRight': '4px'},
            style={'fontSize': '11px', 'color': '#334155'},
        ),
    ],
    style={'marginBottom': '8px'},
)

TABELA_INSTANCIAS = dash_table.DataTable(
    id='dim-tabela-instancias',
    columns=[
        {'name': 'Instância ID', 'id': 'instancia_id'},
        {'name': 'Época', 'id': 'epoca'},
        {'name': 'Método XAI', 'id': 'metodo_xai'},
        {'name': 'Classe / Alvo Real', 'id': 'classe_real'},
        {'name': 'Classe / Alvo Predito', 'id': 'classe_predita'},
        {'name': 'Erro Predição', 'id': 'erro_predicao'},
        {'name': 'Coord X', 'id': 'tsne_dim_1'},
        {'name': 'Coord Y', 'id': 'tsne_dim_2'},
    ],
    data=[],
    page_size=6,
    row_selectable='multi',
    selected_rows=[],
    style_table={'overflowX': 'auto'},
    style_cell={
        'textAlign': 'left',
        'fontFamily': 'sans-serif',
        'fontSize': '12px',
    },
    style_header={
        'backgroundColor': '#f1f5f9',
        'fontWeight': 'bold',
        'color': '#1e293b',
    },
)

SIDEBAR = dbc.Col(
    [
        html.Div(
            [
                html.H5(
                    'Controles',
                    style={
                        'fontWeight': 'bold',
                        'color': '#1e293b',
                        'marginBottom': '15px',
                        'fontSize': '15px',
                    },
                ),
                campo_dropdown(
                    'Dataset:',
                    'dropdown-dataset',
                    [
                        {'label': 'Breast Cancer (Binário)', 'value': 'breast_cancer'},
                        {'label': 'Wine (3 Cultivares)', 'value': 'wine'},
                        {
                            'label': 'Vertebral Column (3 Patologias)',
                            'value': 'vertebral_column',
                        },
                        {'label': 'Seeds (3 Variedades)', 'value': 'seeds'},
                        {
                            'label': 'Energy Efficiency (Regressão Y1/Y2)',
                            'value': 'energy_efficiency',
                        },
                    ],
                    'breast_cancer',
                ),
                html.Div(
                    id='container-seletor-alvo',
                    children=[
                        campo_dropdown(
                            'Alvo (Regressão Multissaída):',
                            'dropdown-alvo-regressao',
                            [
                                {
                                    'label': 'Y1 — Aquecimento (Heating Load)',
                                    'value': 'Y1',
                                },
                                {
                                    'label': 'Y2 — Resfriamento (Cooling Load)',
                                    'value': 'Y2',
                                },
                            ],
                            'Y1',
                        )
                    ],
                    style={'display': 'none'},
                ),
                campo_dropdown('Método XAI:', 'dropdown-metodo', [], None),
                campo_dropdown(
                    'Métrica Estabilidade:',
                    'dropdown-metrica-estabilidade',
                    [
                        {'label': 'Spearman', 'value': 'spearman'},
                        {'label': 'MAD Absoluto', 'value': 'mad_importancia'},
                        {
                            'label': 'Variância',
                            'value': 'variancia_importancia',
                        },
                    ],
                    'spearman',
                ),
                campo_dropdown(
                    'Cores / Fluxos (Sankey):',
                    'dropdown-cor-metrica',
                    [
                        {
                            'label': 'Assertividade (Matriz de Confusão)',
                            'value': 'assertividade',
                        },
                        {
                            'label': 'Feature Dominante (Top 5 + Outras)',
                            'value': 'feature_dominante',
                        },
                        {'label': 'Classe Predita', 'value': 'classe'},
                        {'label': 'Confiança', 'value': 'confianca'},
                        {'label': 'Taxa de Erro', 'value': 'erro'},
                    ],
                    'assertividade',
                ),
                html.Hr(style={'borderColor': '#cbd5e1', 'margin': '10px 0'}),
                html.Div(
                    [
                        html.Label('Épocas (Sankey):', style=ESTILO_LABEL),
                        dcc.RangeSlider(
                            id='slider-epocas',
                            min=1,
                            max=40,
                            step=None,
                            marks={1: '1', 40: '40'},
                            value=[1, 40],
                        ),
                    ],
                    style={'paddingBottom': '10px'},
                ),
                html.Hr(style={'borderColor': '#cbd5e1', 'margin': '10px 0'}),
                html.H6(
                    'Controles por Épocas Individuais',
                    style={
                        'fontWeight': 'bold',
                        'color': '#1e293b',
                        'marginTop': '10px',
                        'marginBottom': '8px',
                        'fontSize': '13px',
                    },
                ),
                campo_dropdown(
                    'Época 2D / Análise:', 'dim-dropdown-epoca', [], None, '10px'
                ),
                campo_dropdown(
                    'Algoritmo Espacial:',
                    'dim-dropdown-algo',
                    [
                        {'label': 't-SNE', 'value': 'TSNE'},
                        {'label': 'PCA', 'value': 'PCA'},
                    ],
                    'TSNE',
                    '10px',
                ),
                campo_dropdown(
                    'Colorir 2D Por:',
                    'dim-dropdown-cor',
                    [
                        {'label': 'Classe Predita', 'value': 'classe_predita'},
                        {'label': 'Classe Real', 'value': 'classe_real'},
                        {'label': 'Erro Predição', 'value': 'erro_predicao'},
                    ],
                    'classe_predita',
                    '10px',
                ),
            ],
            style={
                'backgroundColor': '#ffffff',
                'padding': '15px',
                'borderRadius': '8px',
                'boxShadow': '0 4px 6px -1px rgba(0, 0, 0, 0.05)',
                'border': '1px solid #e2e8f0',
                'marginBottom': '20px',
            },
        )
    ],
    width=2,
)

RODAPE_SANKEY = html.Div([
    html.Div(id='sankey-legenda-container'),
    html.Div(
        [
            html.Div(
                id='sankey-performance-toggle',
                n_clicks=0,
                children=[
                    html.Span(
                        '▾',
                        id='sankey-performance-arrow',
                        style={
                            'fontSize': '13px',
                            'fontWeight': 'bold',
                            'color': '#1e293b',
                            'marginRight': '8px',
                        },
                    ),
                    html.Span(
                        'Evolução da Performance do Modelo (Desempenho & Loss)',
                        style={
                            'fontSize': '12px',
                            'fontWeight': '600',
                            'color': '#1e293b',
                        },
                    ),
                    html.Span(
                        'clique para recolher / expandir',
                        id='sankey-performance-hint',
                        style={
                            'fontSize': '11px',
                            'color': '#64748b',
                            'marginLeft': 'auto',
                        },
                    ),
                ],
                style={
                    'display': 'flex',
                    'alignItems': 'center',
                    'padding': '7px 12px',
                    'backgroundColor': '#f1f5f9',
                    'borderRadius': '6px',
                    'border': '1px solid #cbd5e1',
                    'cursor': 'pointer',
                    'userSelect': 'none',
                },
            ),
            html.Div(
                id='sankey-performance-collapse',
                children=[
                    dcc.Graph(
                        id='sankey-performance-graph',
                        style={
                            'height': f'{ALTURA_SANKEY_PERF}px',
                            'minHeight': f'{ALTURA_SANKEY_PERF}px',
                        },
                        config={'displayModeBar': False},
                    )
                ],
                style={
                    'display': 'block',
                    'marginTop': '6px',
                    'paddingTop': '4px',
                },
            ),
        ],
        style={'marginTop': '8px'},
    ),
])

ABA_XAI = dbc.Tab(
    label='Explicabilidade Temporal',
    tab_id='tab-explicabilidade',
    children=[
        html.Div(
            [
                dbc.Row([
                    coluna(
                        card_grafico(
                            'Fluxos Temporais de Transição de Classe (Sankey'
                            ' Reativo ao XAI)',
                            'sankey-graph',
                            '560px',
                            header_extra=BOTOES_MODO_SANKEY,
                            rodape_extra=RODAPE_SANKEY,
                        )
                    )
                ]),
                dbc.Row([
                    coluna(
                        card_grafico(
                            'Redução de Dimensionalidade 2D (t-SNE / PCA)',
                            'dim-scatter-graph',
                            '520px',
                            config=CONFIG_SCATTER,
                            header_extra=[BADGE_LIMPAR_FEATURE, BADGE_LIMPAR],
                        ),
                        largura_pct='53.33%',
                    ),
                    coluna(
                        card_grafico(
                            'Beeswarm de Atribuições XAI por Feature'
                            ' (clique na feature para colorir o 2D)',
                            'beeswarm-graph',
                            '520px',
                        ),
                        largura_pct='46.67%',
                    ),
                ]),
                dbc.Row([
                    coluna(
                        card_grafico(
                            'Resumo Global / Heatmap de Importância Temporal',
                            'heatmap-graph',
                            '500px',
                            corpo_extra=CONTROLE_HEATMAP_ORDEM,
                        ),
                        largura_pct='53.33%',
                    ),
                    coluna(
                        card_grafico(
                            'Estabilidade das Explicações (XAI)',
                            'stability-graph',
                            '538px',
                        ),
                        largura_pct='46.67%',
                    ),
                ]),
                dbc.Row([
                    coluna(
                        dbc.Card(
                            [
                                dbc.CardHeader(
                                    'Tabela Auxiliar de Instâncias (Seleção por'
                                    ' Brushing) ',
                                    style=ESTILO_HEADER,
                                ),
                                dbc.CardBody([TABELA_INSTANCIAS]),
                            ],
                            className='shadow-sm mb-4',
                            style=ESTILO_CARD,
                        )
                    )
                ]),
            ],
            style={'paddingTop': '15px'},
        )
    ],
)

ABA_VALIDACAO = dbc.Tab(
    label='Validação e Desempenho do Modelo',
    tab_id='tab-validacao',
    children=[
        html.Div(
            [
                dbc.Row([
                    coluna(
                        card_grafico(
                            'Evolução da Performance do Modelo (Desempenho &'
                            ' Loss)',
                            'performance-graph',
                            '400px',
                        )
                    )
                ]),
                dbc.Row([
                    coluna(
                        card_grafico(
                            'Matriz de Confusão / Faixas (Época Selecionada)',
                            'confusion-matrix-graph',
                            '360px',
                        ),
                        lg=6,
                    ),
                    coluna(
                        card_grafico(
                            'Métricas por Classe / Faixa (Precision, Recall, F1'
                            ' & AUC)',
                            'class-metrics-graph',
                            '360px',
                        ),
                        lg=6,
                    ),
                ]),
                dbc.Row([
                    coluna(
                        card_grafico(
                            'Distribuição dos Erros de Predição Por Classe /'
                            ' Faixa',
                            'error-distribution-graph',
                            '380px',
                        )
                    )
                ]),
            ],
            style={'paddingTop': '15px'},
        )
    ],
)

app.layout = html.Div([
    dcc.Store(id='store-instancias-selecionadas', data=[]),
    dcc.Store(id='store-ultimo-click-box', data=None),
    dcc.Store(id='store-feature-selecionada', data=None),
    dbc.NavbarSimple(
        brand='Dashboard Analítico XAI - Diagnóstico Temporal por Épocas',
        color='dark',
        dark=True,
        fluid=True,
        style={'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'},
    ),
    dbc.Container(
        [
            dbc.Row([
                SIDEBAR,
                dbc.Col(
                    [
                        dbc.Tabs(
                            [ABA_XAI, ABA_VALIDACAO],
                            id='tabs-main',
                            active_tab='tab-explicabilidade',
                        )
                    ],
                    width=10,
                ),
            ])
        ],
        fluid=True,
        style={
            'backgroundColor': '#f4f7f9',
            'padding': '20px',
            'minHeight': '100vh',
        },
    ),
])


# ==========================================
# 3. CALLBACKS DE ATUALIZAÇÃO
# ==========================================


@app.callback(
    [
        Output('sankey-performance-collapse', 'style'),
        Output('sankey-performance-arrow', 'children'),
        Output('sankey-performance-hint', 'children'),
    ],
    [Input('sankey-performance-toggle', 'n_clicks')],
)
def alternar_expansao_performance_sankey(n_clicks):
    expandido = ((n_clicks or 0) % 2) == 0
    if expandido:
        return (
            {'display': 'block', 'marginTop': '6px', 'paddingTop': '4px'},
            '▾',
            'clique para recolher',
        )
    return (
        {'display': 'none'},
        '▸',
        'clique para expandir',
    )


@app.callback(
    Output('container-seletor-alvo', 'style'),
    [Input('dropdown-dataset', 'value')],
)
def alternar_visibilidade_alvo(dataset_sel):
    if is_dataset_regressao(dataset_sel):
        return {'display': 'block'}
    return {'display': 'none'}


@app.callback(
    [
        Output('dropdown-cor-metrica', 'value'),
        Output('btn-sankey-assertividade', 'style'),
        Output('btn-sankey-feature-dom', 'style'),
    ],
    [
        Input('btn-sankey-assertividade', 'n_clicks'),
        Input('btn-sankey-feature-dom', 'n_clicks'),
        Input('dropdown-cor-metrica', 'value'),
    ],
)
def sincronizar_modo_sankey(n_assert, n_feat, cor_atual):
    ctx = callback_context
    triggered_id = (
        ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else None
    )

    modo = cor_atual or 'assertividade'
    if triggered_id == 'btn-sankey-assertividade':
        modo = 'assertividade'
    elif triggered_id == 'btn-sankey-feature-dom':
        modo = 'feature_dominante'

    estilo_base_esq = {
        'fontSize': '12px',
        'fontWeight': '500',
        'borderRadius': '6px 0 0 6px',
        'border': '1px solid #cbd5e1',
    }
    estilo_base_dir = {
        'fontSize': '12px',
        'fontWeight': '500',
        'borderRadius': '0 6px 6px 0',
        'border': '1px solid #cbd5e1',
    }
    estilo_ativo = {
        'backgroundColor': '#111827',
        'color': '#ffffff',
        'borderColor': '#111827',
    }
    estilo_inativo = {
        'backgroundColor': '#ffffff',
        'color': '#1e293b',
    }

    if modo == 'feature_dominante':
        st_esq = {**estilo_base_esq, **estilo_inativo}
        st_dir = {**estilo_base_dir, **estilo_ativo}
    elif modo == 'assertividade':
        st_esq = {**estilo_base_esq, **estilo_ativo}
        st_dir = {**estilo_base_dir, **estilo_inativo}
    else:
        st_esq = {**estilo_base_esq, **estilo_inativo}
        st_dir = {**estilo_base_dir, **estilo_inativo}

    return modo, st_esq, st_dir


@app.callback(
    [
        Output('dropdown-metodo', 'options'),
        Output('dropdown-metodo', 'value'),
        Output('dim-dropdown-epoca', 'options'),
        Output('dim-dropdown-epoca', 'value'),
        Output('slider-epocas', 'min'),
        Output('slider-epocas', 'max'),
        Output('slider-epocas', 'marks'),
        Output('slider-epocas', 'value'),
    ],
    [
        Input('dropdown-dataset', 'value'),
        Input('dropdown-alvo-regressao', 'value'),
    ],
)
def update_options(dataset_sel, alvo_sel):
    bundle = carregar_bundle(dataset_sel, alvo_sel)
    df_d3 = bundle['d3']
    df_d6 = bundle['d6']

    metodos = ['SHAP', 'PFI', 'LIME', 'IG']
    if not df_d3.empty and 'metodo_xai' in df_d3.columns:
        metodos = sorted(
            str(m)
            for m in df_d3['metodo_xai'].dropna().unique()
            if str(m) != METODO_COMBINADO
        )

    epocas = [1, 10, 20, 30, 40]
    if not df_d6.empty and 'epoca' in df_d6.columns:
        epocas = sorted([int(x) for x in df_d6['epoca'].dropna().unique()])
    elif not df_d3.empty and 'epoca' in df_d3.columns:
        epocas = sorted([int(x) for x in df_d3['epoca'].dropna().unique()])

    options_metodo = [{'label': str(m).upper(), 'value': m} for m in metodos]
    options_metodo.append({'label': LABEL_COMBINADO, 'value': METODO_COMBINADO})
    val_metodo = metodos[0] if metodos else 'SHAP'

    opt_epocas = [{'label': f'Época {ep}', 'value': ep} for ep in epocas]
    val_epoca = epocas[0] if epocas else 1

    min_ep = min(epocas) if epocas else 1
    max_ep = max(epocas) if epocas else 40
    marks_ep = {int(ep): f'{ep}' for ep in epocas} if epocas else {1: '1'}

    return (
        options_metodo,
        val_metodo,
        opt_epocas,
        val_epoca,
        min_ep,
        max_ep,
        marks_ep,
        [min_ep, max_ep],
    )


@app.callback(
    Output('store-feature-selecionada', 'data'),
    [
        Input('beeswarm-graph', 'clickData'),
        Input('badge-limpar-feature', 'n_clicks'),
        Input('dim-dropdown-cor', 'value'),
        Input('dropdown-dataset', 'value'),
        Input('dropdown-alvo-regressao', 'value'),
        Input('dropdown-metodo', 'value'),
    ],
    [State('store-feature-selecionada', 'data')],
)
def gerenciar_feature_selecionada(
    clickDataBeeswarm,
    btn_limpar_feature,
    cor_proj_sel,
    dataset_sel,
    alvo_sel,
    metodo_sel,
    feature_atual,
):
    ctx = callback_context
    triggered_id = (
        ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else None
    )

    if triggered_id in [
        'badge-limpar-feature',
        'dim-dropdown-cor',
        'dropdown-dataset',
        'dropdown-alvo-regressao',
        'dropdown-metodo',
    ]:
        return None

    if (
        triggered_id == 'beeswarm-graph'
        and clickDataBeeswarm
        and 'points' in clickDataBeeswarm
        and len(clickDataBeeswarm['points']) > 0
    ):
        pt_b = clickDataBeeswarm['points'][0]
        cd = pt_b.get('customdata')
        if isinstance(cd, list) and len(cd) >= 2 and cd[1] is not None:
            feat_str = str(cd[1])
            return None if feature_atual == feat_str else feat_str

    return feature_atual


def _obter_fluxos_sankey_filtrados(
    dataset_sel, alvo_sel, metodo_sel, epocas_sel, cor_sankey_sel
):
    df_sankey_proc, _, df_trans_proc = obter_sankey(dataset_sel, alvo_sel)
    m_alvo_norm = str(metodo_sel or METODO_COMBINADO).upper().strip()

    if cor_sankey_sel == 'feature_dominante':
        if df_trans_proc.empty:
            return pd.DataFrame(), m_alvo_norm, []
        metodos_t = (
            df_trans_proc['metodo_xai'].astype(str).str.upper().str.strip()
        )
        m_alvo = (
            m_alvo_norm
            if m_alvo_norm in metodos_t.unique()
            else metodos_t.iloc[0]
        )
        df_t_fil = df_trans_proc[metodos_t == m_alvo].copy()
        if epocas_sel:
            df_t_fil = df_t_fil[
                (df_t_fil['epoca_origem'] >= epocas_sel[0])
                & (df_t_fil['epoca_destino'] <= epocas_sel[1])
            ]
        df_ag, top_feats = agregar_sankey_feature_dominante(
            df_t_fil, top_n=TOP_N_FEATURES_SANKEY
        )
        return df_ag, m_alvo, top_feats

    if df_sankey_proc.empty:
        return pd.DataFrame(), m_alvo_norm, []

    metodos_s = (
        df_sankey_proc['metodo_xai'].astype(str).str.upper().str.strip()
    )
    m_alvo = (
        m_alvo_norm
        if m_alvo_norm in metodos_s.unique()
        else metodos_s.iloc[0]
    )
    df_s_fil = df_sankey_proc[metodos_s == m_alvo].copy()
    if epocas_sel:
        df_s_fil = df_s_fil[
            (df_s_fil['epoca_origem'] >= epocas_sel[0])
            & (df_s_fil['epoca_destino'] <= epocas_sel[1])
        ]
    return df_s_fil, m_alvo, []


@app.callback(
    [
        Output('store-instancias-selecionadas', 'data'),
        Output('store-ultimo-click-box', 'data'),
    ],
    [
        Input('dim-scatter-graph', 'selectedData'),
        Input('dim-scatter-graph', 'clickData'),
        Input('sankey-graph', 'clickData'),
        Input('beeswarm-graph', 'clickData'),
        Input('dim-tabela-instancias', 'selected_rows'),
        Input('badge-limpar-sankey', 'n_clicks'),
        Input('dropdown-dataset', 'value'),
        Input('dropdown-alvo-regressao', 'value'),
        Input('dropdown-metodo', 'value'),
        Input('dim-dropdown-epoca', 'value'),
        Input('slider-epocas', 'value'),
        Input('dropdown-cor-metrica', 'value'),
    ],
    [
        State('store-instancias-selecionadas', 'data'),
        State('store-ultimo-click-box', 'data'),
        State('dim-tabela-instancias', 'data'),
    ],
)
def gerenciar_estado_selecao(
    selectedDataScatter,
    clickDataScatter,
    clickDataSankey,
    clickDataBeeswarm,
    selected_rows_table,
    btn_badge_clicks,
    dataset_sel,
    alvo_sel,
    metodo_sel,
    epoca_proj_sel,
    epocas_sel,
    cor_sankey_sel,
    state_selected_ids,
    state_last_box,
    table_data,
):
    ctx = callback_context
    triggered_id = (
        ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else None
    )

    if triggered_id in [
        'badge-limpar-sankey',
        'dropdown-dataset',
        'dropdown-alvo-regressao',
        'dropdown-metodo',
        'dim-dropdown-epoca',
        'dropdown-cor-metrica',
    ]:
        return [], None

    if (
        triggered_id == 'dim-scatter-graph'
        and selectedDataScatter is None
        and clickDataScatter is None
    ):
        return [], None

    selected_ids = []

    if (
        triggered_id == 'beeswarm-graph'
        and clickDataBeeswarm
        and 'points' in clickDataBeeswarm
        and len(clickDataBeeswarm['points']) > 0
    ):
        p_bee = clickDataBeeswarm['points'][0]
        if 'customdata' in p_bee and len(p_bee['customdata']) > 0:
            if str(p_bee['customdata'][0]) == '__FEATURE_ONLY__':
                return state_selected_ids or [], state_last_box
            inst_id = str(p_bee['customdata'][0])
            if state_last_box == inst_id:
                return [], None
            else:
                return [inst_id], inst_id

    if (
        triggered_id == 'sankey-graph'
        and clickDataSankey
        and 'points' in clickDataSankey
        and len(clickDataSankey['points']) > 0
    ):
        pt_s = clickDataSankey['points'][0]
        if 'pointNumber' in pt_s:
            df_fil, _, _ = _obter_fluxos_sankey_filtrados(
                dataset_sel, alvo_sel, metodo_sel, epocas_sel, cor_sankey_sel
            )
            if not df_fil.empty and pt_s['pointNumber'] < len(df_fil):
                row_flow = df_fil.iloc[pt_s['pointNumber']]
                ids_sankey = [str(x) for x in row_flow['lista_instancias']]

                df_d6 = carregar_bundle(dataset_sel, alvo_sel)['d6']
                if not df_d6.empty and 'classe_predita' in df_d6.columns:
                    epoca_check = row_flow['epoca_origem']
                    classe_origem_alvo = row_flow['classe_origem']

                    df_d6_sub = df_d6[
                        (df_d6['epoca'] == int(epoca_check))
                        & (df_d6['classe_predita'] == int(classe_origem_alvo))
                    ]
                    valid_ids_set = set(df_d6_sub['instancia_id'].astype(str))
                    ids_sankey = [i for i in ids_sankey if i in valid_ids_set]

                return ids_sankey, None

    if triggered_id == 'dim-scatter-graph':
        if (
            selectedDataScatter is not None
            and 'points' in selectedDataScatter
            and len(selectedDataScatter['points']) > 0
        ):
            for pt in selectedDataScatter['points']:
                if (
                    'customdata' in pt
                    and isinstance(pt['customdata'], list)
                    and len(pt['customdata']) > 0
                ):
                    selected_ids.append(str(pt['customdata'][0]))
            selected_ids = list(dict.fromkeys(selected_ids))
            return selected_ids, None
        elif (
            clickDataScatter
            and 'points' in clickDataScatter
            and len(clickDataScatter['points']) > 0
        ):
            p_click = clickDataScatter['points'][0]
            if 'customdata' in p_click and len(p_click['customdata']) > 0:
                inst_id = str(p_click['customdata'][0])
                if state_selected_ids == [inst_id]:
                    return [], None
                return [inst_id], None

    if (
        triggered_id == 'dim-tabela-instancias'
        and selected_rows_table
        and table_data
    ):
        for r_idx in selected_rows_table:
            if r_idx < len(table_data):
                selected_ids.append(str(table_data[r_idx]['instancia_id']))
        return selected_ids, None

    return state_selected_ids or [], state_last_box


@app.callback(
    [
        Output('performance-graph', 'figure'),
        Output('stability-graph', 'figure'),
        Output('heatmap-graph', 'figure'),
        Output('dim-scatter-graph', 'figure'),
        Output('beeswarm-graph', 'figure'),
        Output('sankey-graph', 'figure'),
        Output('sankey-legenda-container', 'children'),
        Output('sankey-performance-graph', 'figure'),
        Output('confusion-matrix-graph', 'figure'),
        Output('class-metrics-graph', 'figure'),
        Output('error-distribution-graph', 'figure'),
        Output('badge-limpar-sankey', 'children'),
        Output('badge-limpar-sankey', 'style'),
        Output('badge-limpar-feature', 'children'),
        Output('badge-limpar-feature', 'style'),
    ],
    [
        Input('dropdown-dataset', 'value'),
        Input('dropdown-alvo-regressao', 'value'),
        Input('dropdown-metodo', 'value'),
        Input('dropdown-metrica-estabilidade', 'value'),
        Input('dropdown-cor-metrica', 'value'),
        Input('slider-epocas', 'value'),
        Input('dim-dropdown-epoca', 'value'),
        Input('dim-dropdown-algo', 'value'),
        Input('dim-dropdown-cor', 'value'),
        Input('heatmap-ordem', 'value'),
        Input('store-instancias-selecionadas', 'data'),
        Input('store-feature-selecionada', 'data'),
        Input('sankey-graph', 'clickData'),
        Input('badge-limpar-sankey', 'n_clicks'),
    ],
)
def update_all_graphs(
    dataset_sel,
    alvo_sel,
    metodo_sel,
    metrica_est_sel,
    cor_sankey_sel,
    epocas_sel,
    epoca_proj_sel,
    algo_sel,
    cor_proj_sel,
    heatmap_ordem,
    instancias_selecionadas_store,
    feature_selecionada,
    clickDataSankey,
    btn_badge_clicks,
):
    bundle = carregar_bundle(dataset_sel, alvo_sel)
    df_d2 = bundle['d2']
    df_d3 = bundle['d3']
    df_d4 = bundle['d4']
    df_d5 = bundle['d5']
    df_d6 = bundle['d6']
    col_valor_feature = bundle['col_valor_feature']

    df_d6_orig = (
        df_d6[df_d6['metodo_xai'].astype(str) != METODO_COMBINADO]
        if (not df_d6.empty and 'metodo_xai' in df_d6.columns)
        else df_d6
    )

    df_pred_ep = (
        df_d6_orig.drop_duplicates(['epoca', 'instancia_id'])
        if (not df_d6_orig.empty and 'instancia_id' in df_d6_orig.columns)
        else df_d6_orig
    )

    ds_info = MAPA_DATASET.get(dataset_sel, {})
    label_ds = ds_info.get('label', dataset_sel.upper())
    task_ds = ds_info.get('task', 'binary')
    is_reg = is_dataset_regressao(dataset_sel)
    alvo_norm = str(alvo_sel or 'Y1').upper()
    map_cls = Mapeamento_classes_dataset(dataset_sel, alvo_norm)
    sufixo_alvo_titulo = f' [{alvo_norm}]' if is_reg else ''

    is_comb = metodo_sel == METODO_COMBINADO

    if not df_d3.empty and 'metodo_xai' in df_d3.columns:
        metodos_xai = sorted(
            str(m) for m in df_d3['metodo_xai'].dropna().unique()
            if str(m) != METODO_COMBINADO
        )
    else:
        metodos_xai = []

    ctx = callback_context
    triggered_id = (
        ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else None
    )

    # ----------------------------------------------------
    # 1. GRAPH 1: PERFORMANCE DO MODELO
    # ----------------------------------------------------
    fig_perf = go.Figure()
    nome_metrica_perf = (
        'R² Médio Validação (Y1 & Y2)' if is_reg else 'Acurácia Validação'
    )
    eixo_y1_perf = 'R² Médio (Y1/Y2)' if is_reg else 'Acurácia'
    eixo_y2_perf = 'MSE Multissaída (Loss)' if is_reg else 'Loss (Perda)'

    acc_col = (
        'accuracy'
        if (not df_d2.empty and 'accuracy' in df_d2.columns)
        else (
            df_d2.columns[1]
            if (not df_d2.empty and len(df_d2.columns) > 1)
            else None
        )
    )
    loss_col = (
        'loss_validacao'
        if (not df_d2.empty and 'loss_validacao' in df_d2.columns)
        else None
    )

    if not df_d2.empty:
        if acc_col and 'epoca' in df_d2.columns:
            fig_perf.add_trace(
                go.Scatter(
                    x=df_d2['epoca'],
                    y=df_d2[acc_col],
                    mode='lines+markers',
                    name=nome_metrica_perf,
                    line=dict(color='#059669', width=2.5),
                )
            )
        if loss_col and 'epoca' in df_d2.columns:
            fig_perf.add_trace(
                go.Scatter(
                    x=df_d2['epoca'],
                    y=df_d2[loss_col],
                    mode='lines+markers',
                    name='Loss Validação',
                    yaxis='y2',
                    line=dict(color='#dc2626', width=2.5),
                )
            )

    fig_perf.update_layout(
        title=f'Desempenho Preditivo do Modelo - {label_ds}',
        xaxis=dict(title='Época'),
        yaxis=dict(title=eixo_y1_perf, rangemode='tozero' if not is_reg else 'normal'),
        yaxis2=dict(
            title=eixo_y2_perf,
            overlaying='y',
            side='right',
            showgrid=False,
            rangemode='tozero',
        ),
        margin=dict(t=40, b=90, l=40, r=40),
        legend=dict(
            orientation='h',
            x=0.5,
            xanchor='center',
            y=-0.25,
            yanchor='top',
        ),
        template='plotly_white',
    )

    # ----------------------------------------------------
    # 2. GRAPH 2: ESTABILIDADE DAS EXPLICAÇÕES
    # ----------------------------------------------------
    fig_stab = go.Figure()

    cores_metodos = {
        m: PALETA_METODOS[i % len(PALETA_METODOS)]
        for i, m in enumerate(metodos_xai)
    }
    cores_metodos[METODO_COMBINADO] = COR_COMBINADO

    linhas_estab = [(m, str(m).upper()) for m in metodos_xai]
    linhas_estab.append((METODO_COMBINADO, 'MÉDIA GERAL'))
    linhas_estab.sort(key=lambda t: t[0] == metodo_sel)

    for m_key, m_nome in linhas_estab:
        df_m = serie_estabilidade(df_d5, m_key, metrica_est_sel, metodos_xai)
        if (
            df_m.empty
            or 'epoca_destino' not in df_m.columns
            or 'valor_metrica' not in df_m.columns
        ):
            continue
        df_m = df_m.sort_values('epoca_destino')
        destaque = m_key == metodo_sel
        fig_stab.add_trace(
            go.Scatter(
                x=df_m['epoca_destino'],
                y=df_m['valor_metrica'],
                mode='lines+markers',
                name=f'{m_nome} ★' if destaque else m_nome,
                opacity=1.0 if destaque else 0.45,
                line=dict(
                    color=cores_metodos.get(m_key, '#64748b'),
                    width=4.5 if destaque else 1.5,
                    dash='dot' if m_key == METODO_COMBINADO else 'solid',
                ),
                marker=dict(size=8 if destaque else 4),
                hovertemplate=(
                    f'<b>{m_nome}</b><br><b>Época:</b> %{{x}}<br>'
                    f'<b>{metrica_est_sel}:</b> %{{y:.4f}}<extra></extra>'
                ),
            )
        )

    fig_stab.update_layout(
        height=538,
        title=(
            f'Consistência Temporal{sufixo_alvo_titulo}'
            f' ({metrica_est_sel.upper()}) - Destaque:'
            f' {"MÉDIA GERAL" if is_comb else str(metodo_sel).upper()}'
        ),
        xaxis=dict(title='Época'),
        yaxis=dict(title=f'Índice ({metrica_est_sel})', rangemode='tozero'),
        margin=dict(t=40, b=70, l=40, r=40),
        legend=dict(x=0.5, y=-0.2, xanchor='center', orientation='h'),
        template='plotly_white',
    )

    # ----------------------------------------------------
    # 3. HEATMAP DE IMPORTÂNCIA (Utiliza valores normalizados)
    # ----------------------------------------------------
    fig_heat = go.Figure()
    heat_label = 'MÉDIA GERAL' if is_comb else str(metodo_sel).upper()
    ordem_label = (
        'ordenado pela média de todas as épocas'
        if heatmap_ordem == 'media'
        else 'ordenado pela última época'
    )

    if not df_d4.empty and 'importancia_media' in df_d4.columns:
        df_h_sub = df_d4[
            df_d4['metodo_xai'].astype(str).str.upper() == str(metodo_sel).upper()
        ]

        if not df_h_sub.empty:
            piv = df_h_sub.pivot_table(
                index='feature',
                columns='epoca',
                values='importancia_media',
                aggfunc='mean',
                fill_value=0,
            )

            if not piv.empty:
                piv = piv.reindex(sorted(piv.columns), axis=1)

                if heatmap_ordem == 'media':
                    chave_ordem = piv.mean(axis=1)
                else:
                    chave_ordem = piv[piv.columns[-1]]
                ordem_ranking = chave_ordem.sort_values(ascending=True).index
                piv = piv.reindex(ordem_ranking)

                df_ranks = piv.rank(ascending=False, method='min', axis=0)
                num_features = len(piv)

                custom_text = np.empty((piv.shape[0], piv.shape[1], 2), dtype=object)
                cols_list = list(piv.columns)
                for i_feat, feat_name in enumerate(piv.index):
                    for j_ep, ep_val in enumerate(cols_list):
                        rank_atual = int(df_ranks.loc[feat_name, ep_val])
                        if j_ep > 0:
                            ep_ant = cols_list[j_ep - 1]
                            rank_ant = int(df_ranks.loc[feat_name, ep_ant])
                            diff = rank_ant - rank_atual
                            if diff > 0:
                                var_str = f'▲ Subiu {diff} posição(ões)'
                            elif diff < 0:
                                var_str = f'▼ Caiu {abs(diff)} posição(ões)'
                            else:
                                var_str = '▶ Estável'
                        else:
                            var_str = '—'

                        custom_text[i_feat, j_ep, 0] = f'{rank_atual}º de {num_features}'
                        custom_text[i_feat, j_ep, 1] = var_str

                fig_heat = go.Figure(
                    data=go.Heatmap(
                        z=piv.values,
                        x=piv.columns,
                        y=piv.index,
                        zmin=0.0,
                        zmax=1.0,
                        customdata=custom_text,
                        colorscale=COLORSCALE_REDS_20,
                        colorbar=dict(title='Importância (Norm.)'),
                        hovertemplate=(
                            '<b>Época:</b> %{x}<br><b>Feature:</b> %{y}<br>'
                            '<b>Importância XAI (Norm.):</b> %{z:.4f}'
                            '<br>----------------------------------<br><b>Ranking:</b>'
                            ' %{customdata[0]}<br><b>Evolução:</b>'
                            ' %{customdata[1]}<extra></extra>'
                        ),
                    )
                )

                tick_labels_heat = [
                    f'<b>▶ {f}</b>' if f == feature_selecionada else f
                    for f in piv.index
                ]

                fig_heat.update_layout(
                    height=500,
                    title=(
                        f'Heatmap de Importância Normalizada ({heat_label}{sufixo_alvo_titulo})'
                        f' - {ordem_label}'
                    ),
                    xaxis=dict(title='Época'),
                    yaxis=dict(
                        tickmode='array',
                        tickvals=list(range(len(piv.index))),
                        ticktext=tick_labels_heat,
                        automargin=True,
                        tickfont=dict(size=10),
                    ),
                    margin=dict(t=40, b=30, l=150, r=20),
                    template='plotly_white',
                )
    if not fig_heat.data:
        fig_heat.update_layout(
            height=500,
            title=f'Heatmap de Importância ({heat_label}{sufixo_alvo_titulo})',
            annotations=[dict(
                text='Não há dados suficientes para o método selecionado.',
                x=0.5, y=0.5, xref='paper', yref='paper', showarrow=False
            )],
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            template='plotly_white',
        )

    instancias_selecionadas_tabela = [
        str(x) for x in (instancias_selecionadas_store or [])
    ]
    instancias_destaque_sankey = []

    df_filtered_s, m_alvo, top_feats_sankey = _obter_fluxos_sankey_filtrados(
        dataset_sel, alvo_norm, metodo_sel, epocas_sel, cor_sankey_sel
    )

    if (
        triggered_id != 'badge-limpar-sankey'
        and not instancias_selecionadas_tabela
        and clickDataSankey
        and 'points' in clickDataSankey
        and len(clickDataSankey['points']) > 0
    ):
        pt_s = clickDataSankey['points'][0]
        if 'pointNumber' in pt_s and not df_filtered_s.empty:
            flow_idx = pt_s['pointNumber']
            if flow_idx < len(df_filtered_s):
                row_flow = df_filtered_s.iloc[flow_idx]
                lista_raw = row_flow['lista_instancias']
                instancias_destaque_sankey = [str(x) for x in lista_raw]

                if not df_d6.empty and 'classe_predita' in df_d6.columns:
                    df_d6_ep = df_d6[
                        (df_d6['epoca'] == int(row_flow['epoca_origem']))
                        & (df_d6['classe_predita'] == int(row_flow['classe_origem']))
                    ]
                    valid_ids_set = set(df_d6_ep['instancia_id'].astype(str))
                    instancias_destaque_sankey = [
                        i for i in instancias_destaque_sankey if i in valid_ids_set
                    ]

    if instancias_destaque_sankey and triggered_id != 'badge-limpar-sankey':
        badge_children = [
            f'Instâncias do Fluxo Sankey ({len(instancias_destaque_sankey)}) ',
            html.Span('✕', style={'fontWeight': 'bold', 'marginLeft': '4px'}),
        ]
        badge_style = {
            'cursor': 'pointer',
            'fontSize': '11px',
            'padding': '5px 9px',
            'borderRadius': '12px',
            'boxShadow': '0 2px 4px rgba(0,0,0,0.1)',
            'display': 'inline-block',
        }
    else:
        badge_children = []
        badge_style = {'display': 'none'}

    # ----------------------------------------------------
    # 4. REDUÇÃO DE DIMENSIONALIDADE (t-SNE / PCA)
    # ----------------------------------------------------
    fig_tsne = go.Figure()
    feat_aplicada = None

    if not df_d6.empty:
        epoca_alvo = (
            epoca_proj_sel
            if epoca_proj_sel
            else (df_d6['epoca'].min() if 'epoca' in df_d6.columns else 1)
        )
        df_sub = df_d6[
            (df_d6['metodo_xai'].astype(str).str.upper() == str(metodo_sel).upper())
            & (df_d6['epoca'] == int(epoca_alvo))
        ].drop_duplicates('instancia_id').copy()

        algo_label = 'PCA conjunto' if (is_comb and algo_sel != 'PCA') else algo_sel

        if not df_sub.empty:
            df_sub['instancia_id'] = df_sub['instancia_id'].astype(str)
            df_sub['classe_real_nome'] = (
                pd.to_numeric(df_sub['classe_real'], errors='coerce')
                .map(map_cls)
                .fillna(df_sub['classe_real'].astype(str))
            )
            df_sub['classe_predita_nome'] = (
                pd.to_numeric(df_sub['classe_predita'], errors='coerce')
                .map(map_cls)
                .fillna(df_sub['classe_predita'].astype(str))
            )

            df_exp_ep = pd.DataFrame()
            if not df_d3.empty:
                df_exp_ep = df_d3[
                    (
                        df_d3['metodo_xai'].astype(str).str.upper()
                        == str(metodo_sel).upper()
                    )
                    & (pd.to_numeric(df_d3['epoca'], errors='coerce') == int(epoca_alvo))
                ].copy()
                if not df_exp_ep.empty:
                    df_exp_ep['instancia_id'] = df_exp_ep['instancia_id'].astype(str)

            if algo_sel == 'PCA' and not df_exp_ep.empty:
                pivot_pca = df_exp_ep.pivot_table(
                    index='instancia_id', columns='feature', values='valor_atribuicao'
                ).fillna(0)
                if len(pivot_pca) >= 2 and pivot_pca.shape[1] >= 2:
                    pca = PCA(n_components=2)
                    res_pca = pca.fit_transform(pivot_pca.values)
                    pca_df = pd.DataFrame(
                        res_pca, index=pivot_pca.index, columns=['dim_1', 'dim_2']
                    ).reset_index()
                    df_sub = df_sub.merge(pca_df, on='instancia_id', how='left')
                    x_col, y_col = 'dim_1', 'dim_2'
                else:
                    x_col, y_col = 'tsne_dim_1', 'tsne_dim_2'
            else:
                x_col, y_col = 'tsne_dim_1', 'tsne_dim_2'

            df_sub = _dispersar_pontos_sobrepostos(df_sub, x_col, y_col)
            qtd_inst_2d = len(df_sub)

            if (
                feature_selecionada
                and not df_exp_ep.empty
                and 'feature' in df_exp_ep.columns
            ):
                df_feat_ep = df_exp_ep[
                    df_exp_ep['feature'].astype(str) == str(feature_selecionada)
                ].copy()

                if not df_feat_ep.empty:
                    feat_aplicada = str(feature_selecionada)
                    col_attr = (
                        'valor_atribuicao_bruto'
                        if (
                            not is_comb
                            and 'valor_atribuicao_bruto' in df_feat_ep.columns
                        )
                        else 'valor_atribuicao'
                    )
                    df_feat_ep['attr_feature_sel'] = pd.to_numeric(
                        df_feat_ep[col_attr], errors='coerce'
                    ).fillna(0.0)

                    cols_merge = ['instancia_id', 'attr_feature_sel']
                    has_val_orig = (
                        col_valor_feature
                        and col_valor_feature in df_feat_ep.columns
                    )
                    if has_val_orig:
                        df_feat_ep['val_orig_feature_sel'] = pd.to_numeric(
                            df_feat_ep[col_valor_feature], errors='coerce'
                        )
                        cols_merge.append('val_orig_feature_sel')

                    df_feat_ep = df_feat_ep[cols_merge].drop_duplicates('instancia_id')
                    df_sub = df_sub.merge(df_feat_ep, on='instancia_id', how='left')
                    df_sub['attr_feature_sel'] = df_sub['attr_feature_sel'].fillna(0.0)

                    v_orig_arr = (
                        df_sub['val_orig_feature_sel'].to_numpy(dtype=float)
                        if has_val_orig
                        else None
                    )
                    cor_norm_2d, v_txt_arr, tem_val_orig_2d = (
                        _calcular_cor_beeswarm_valores(
                            v_orig_arr, df_sub['attr_feature_sel'].to_numpy(dtype=float)
                        )
                    )
                    df_sub['cor_beeswarm_2d'] = cor_norm_2d
                    df_sub['val_orig_txt'] = v_txt_arr

                    fig_tsne = px.scatter(
                        df_sub,
                        x=x_col,
                        y=y_col,
                        color='cor_beeswarm_2d',
                        color_continuous_scale=COLORSCALE_BEESWARM,
                        range_color=[0.0, 1.0],
                        custom_data=[
                            'instancia_id',
                            'classe_real_nome',
                            'classe_predita_nome',
                            'erro_predicao',
                            'attr_feature_sel',
                            'val_orig_txt',
                        ],
                    )
                    titulo_barra_2d = (
                        f'Valor da feature<br>({feat_aplicada})'
                        if tem_val_orig_2d
                        else f'|Atribuição|<br>({feat_aplicada})'
                    )
                    fig_tsne.update_coloraxes(
                        colorbar=dict(
                            title=titulo_barra_2d,
                            tickvals=[0.0, 1.0],
                            ticktext=['Baixo', 'Alto'],
                            len=0.75,
                            thickness=12,
                        )
                    )
                    fig_tsne.update_traces(
                        marker=dict(
                            size=8,
                            opacity=0.9,
                            line=dict(width=0.5, color='#334155'),
                        ),
                        hovertemplate=(
                            '<b>Instância ID:</b> #%{customdata[0]}<br>'
                            f'<b>Feature:</b> {feat_aplicada}<br>'
                            '<b>Valor da feature (cor):</b> %{customdata[5]}<br>'
                            '<b>Atribuição XAI:</b> %{customdata[4]:.4f}<br>'
                            '<b>Classe Real:</b> %{customdata[1]} | '
                            '<b>Predita:</b> %{customdata[2]}<extra></extra>'
                        ),
                    )

            if feat_aplicada is None:
                cls_keys_sorted = sorted(map_cls.keys())
                ordem_nomes_cls = [map_cls[k] for k in cls_keys_sorted]
                mapa_cores_classes = {
                    map_cls[k]: PALETA_CLASSES[idx % len(PALETA_CLASSES)]
                    for idx, k in enumerate(cls_keys_sorted)
                }

                if cor_proj_sel == 'erro_predicao':
                    df_sub['cor_label'] = df_sub['erro_predicao'].map(
                        {0: 'Acerto', 1: 'Erro'}
                    )
                    fig_tsne = px.scatter(
                        df_sub,
                        x=x_col,
                        y=y_col,
                        color='cor_label',
                        color_discrete_map={'Acerto': '#059669', 'Erro': '#dc2626'},
                        labels={'cor_label': 'Resultado da predição'},
                        category_orders={'cor_label': ['Acerto', 'Erro']},
                        custom_data=[
                            'instancia_id',
                            'classe_real_nome',
                            'classe_predita_nome',
                            'erro_predicao',
                        ],
                    )
                elif cor_proj_sel == 'classe_real':
                    fig_tsne = px.scatter(
                        df_sub,
                        x=x_col,
                        y=y_col,
                        color='classe_real_nome',
                        color_discrete_map=mapa_cores_classes,
                        labels={'classe_real_nome': 'Classe real'},
                        category_orders={'classe_real_nome': ordem_nomes_cls},
                        custom_data=[
                            'instancia_id',
                            'classe_real_nome',
                            'classe_predita_nome',
                            'erro_predicao',
                        ],
                    )
                else:
                    fig_tsne = px.scatter(
                        df_sub,
                        x=x_col,
                        y=y_col,
                        color='classe_predita_nome',
                        color_discrete_map=mapa_cores_classes,
                        labels={'classe_predita_nome': 'Classe predita'},
                        category_orders={'classe_predita_nome': ordem_nomes_cls},
                        custom_data=[
                            'instancia_id',
                            'classe_real_nome',
                            'classe_predita_nome',
                            'erro_predicao',
                        ],
                    )

                fig_tsne.update_traces(
                    marker=dict(
                        size=8, opacity=0.85, line=dict(width=0.5, color='#334155')
                    ),
                    hovertemplate=(
                        '<b>Instância ID:</b> #%{customdata[0]}<br><b>Classe Real:</b>'
                        ' %{customdata[1]}<br><b>Classe Predita:</b>'
                        ' %{customdata[2]}<br><b>Erro:</b> %{customdata[3]}<br><b>X:</b>'
                        ' %{x:.3f} | <b>Y:</b> %{y:.3f}<extra></extra>'
                    ),
                )

            if instancias_destaque_sankey and triggered_id != 'badge-limpar-sankey':
                df_sankey_pts = df_sub[
                    df_sub['instancia_id'].isin(instancias_destaque_sankey)
                ]
                if not df_sankey_pts.empty:
                    fig_tsne.add_trace(
                        go.Scatter(
                            x=df_sankey_pts[x_col],
                            y=df_sankey_pts[y_col],
                            mode='markers',
                            marker=dict(
                                size=14,
                                color='rgba(0,0,0,0)',
                                line=dict(color='#ec4899', width=2.5),
                            ),
                            showlegend=False,
                            hoverinfo='skip',
                        )
                    )

            if instancias_selecionadas_tabela:
                pontos_clicados = df_sub[
                    df_sub['instancia_id'].isin(instancias_selecionadas_tabela)
                ]
                if not pontos_clicados.empty:
                    fig_tsne.add_trace(
                        go.Scatter(
                            x=pontos_clicados[x_col],
                            y=pontos_clicados[y_col],
                            mode='markers',
                            marker=dict(
                                size=18,
                                color='rgba(0,0,0,0)',
                                line=dict(color='#eab308', width=3),
                            ),
                            showlegend=False,
                            hoverinfo='skip',
                        )
                    )

            subtitulo_cor = (
                f' | Valor de {feat_aplicada}' if feat_aplicada else ''
            )
            fig_tsne.update_layout(
                title=(
                    f'Espaço 2D ({algo_label}) - Época {epoca_alvo}'
                    f' ({"MÉDIA GERAL" if is_comb else metodo_sel}{sufixo_alvo_titulo})'
                    f' · {qtd_inst_2d} instâncias{subtitulo_cor}'
                ),
                xaxis=dict(showticklabels=False, title=''),
                yaxis=dict(showticklabels=False, title=''),
                margin=dict(l=20, r=20, t=40, b=20),
                template='plotly_white',
                dragmode='select',
                clickmode='event+select',
            )

    if feat_aplicada:
        badge_feat_children = [
            f'Feature: {feat_aplicada} ',
            html.Span('✕', style={'fontWeight': 'bold', 'marginLeft': '4px'}),
        ]
        badge_feat_style = {
            'cursor': 'pointer',
            'fontSize': '11px',
            'padding': '5px 9px',
            'borderRadius': '12px',
            'boxShadow': '0 2px 4px rgba(0,0,0,0.1)',
            'display': 'inline-block',
        }
    else:
        badge_feat_children = []
        badge_feat_style = {'display': 'none'}

    # ----------------------------------------------------
    # 5. BEESWARM DE ATRIBUIÇÕES XAI
    # ----------------------------------------------------
    epoca_beeswarm = epoca_proj_sel if epoca_proj_sel else 1
    fig_beeswarm = construir_beeswarm(
        df_d3,
        metodo_sel,
        epoca_beeswarm,
        instancias_selecionadas_tabela,
        'MÉDIA GERAL' if is_comb else str(metodo_sel).upper(),
        label_ds,
        col_valor_feature=col_valor_feature,
        feature_ativa=feat_aplicada,
        map_cls=map_cls,
        task=task_ds,
        alvo_sel=alvo_norm,
    )

    # ----------------------------------------------------
    # 6. SANKEY TEMPORAL + EVOLUÇÃO DA PERFORMANCE (DESEMPENHO & LOSS)
    # ----------------------------------------------------
    fig_sankey = go.Figure()
    fig_sankey_perf = go.Figure()
    legenda_sankey_ui, mapa_cores_features = construir_legenda_sankey(
        cor_sankey_sel,
        df_filtered_s,
        top_features=top_feats_sankey,
        map_cls=map_cls,
    )

    if not df_filtered_s.empty:
        epocas_unicas = sorted(
            list(
                set(df_filtered_s['epoca_origem']).union(
                    set(df_filtered_s['epoca_destino'])
                )
            )
        )
        classes_presentes = (
            set(df_filtered_s['classe_origem'].astype(int))
            .union(set(df_filtered_s['classe_destino'].astype(int)))
            .union(set(map_cls.keys()))
        )
        classes_unicas = sorted(classes_presentes)

        perf_por_epoca = {}
        loss_por_epoca = {}
        if not df_d2.empty and 'epoca' in df_d2.columns:
            df_d2_tmp = df_d2.copy()
            df_d2_tmp['epoca'] = pd.to_numeric(df_d2_tmp['epoca'], errors='coerce')
            df_d2_tmp = df_d2_tmp.dropna(subset=['epoca'])
            df_d2_tmp['epoca'] = df_d2_tmp['epoca'].astype(int)

            if acc_col:
                df_d2_tmp[acc_col] = pd.to_numeric(
                    df_d2_tmp[acc_col], errors='coerce'
                )
                perf_por_epoca = (
                    df_d2_tmp.dropna(subset=[acc_col])
                    .groupby('epoca')[acc_col]
                    .mean()
                    .to_dict()
                )
            if loss_col:
                df_d2_tmp[loss_col] = pd.to_numeric(
                    df_d2_tmp[loss_col], errors='coerce'
                )
                loss_por_epoca = (
                    df_d2_tmp.dropna(subset=[loss_col])
                    .groupby('epoca')[loss_col]
                    .mean()
                    .to_dict()
                )

        if not perf_por_epoca and not df_pred_ep.empty and {
            'epoca',
            'classe_real',
            'classe_predita',
        }.issubset(df_pred_ep.columns):
            for ep_val, grp_ep in df_pred_ep.groupby('epoca'):
                y_r = pd.to_numeric(grp_ep['classe_real'], errors='coerce')
                y_p = pd.to_numeric(grp_ep['classe_predita'], errors='coerce')
                valido = y_r.notna() & y_p.notna()
                if valido.any():
                    perf_por_epoca[int(ep_val)] = float(
                        (y_r[valido] == y_p[valido]).mean()
                    )

        node_labels, node_x = [], []
        node_dict = {}
        anotacoes_epocas = []

        n_ep = len(epocas_unicas)
        x_coords_ep = [
            0.03 + 0.94 * (i_ep / max(1, n_ep - 1)) for i_ep in range(n_ep)
        ]

        for i_ep, ep in enumerate(epocas_unicas):
            x_pos = x_coords_ep[i_ep]
            for i_cl, cl in enumerate(classes_unicas):
                node_id = len(node_labels)
                node_dict[f'E{ep}_C{cl}'] = node_id
                nome_classe = map_cls.get(cl, f'Classe {cl}')
                node_labels.append(f'Ép {ep}<br>{nome_classe}')
                node_x.append(x_pos)

            val_perf_ep = perf_por_epoca.get(int(ep))
            angulo_txt = -25 if n_ep >= 6 else 0
            y_offset = -0.025 if (n_ep >= 8 and i_ep % 2 == 1) else -0.02
            if val_perf_ep is not None and np.isfinite(val_perf_ep):
                if not is_reg and float(val_perf_ep) <= 1.0:
                    txt_rodape_ep = f'Ép {ep} ({float(val_perf_ep)*100:.0f}%)'
                else:
                    txt_rodape_ep = f'Ép {ep} ({float(val_perf_ep):.2f})'
            else:
                txt_rodape_ep = f'Ép {ep}'

            anotacoes_epocas.append(
                dict(
                    x=x_pos,
                    y=y_offset,
                    xref='paper',
                    yref='paper',
                    xanchor='center',
                    yanchor='top',
                    text=txt_rodape_ep,
                    textangle=angulo_txt,
                    showarrow=False,
                    font=dict(size=10, color='#475569'),
                )
            )

        if 'concordancia_xai' in df_filtered_s.columns:
            conc_series = pd.to_numeric(
                df_filtered_s['concordancia_xai'], errors='coerce'
            ).fillna(1.0)
        else:
            conc_series = pd.Series(1.0, index=df_filtered_s.index)

        c_min = float(conc_series.min())
        c_max = float(conc_series.max())
        if (c_max - c_min) > 1e-12:
            conc_norm_series = (conc_series - c_min) / (c_max - c_min)
        else:
            conc_norm_series = conc_series.clip(0.0, 1.0)

        sources, targets, values, link_colors, hover_texts = [], [], [], [], []
        for idx_row, row in df_filtered_s.iterrows():
            src_key = f"E{row['epoca_origem']}_C{row['classe_origem']}"
            tgt_key = f"E{row['epoca_destino']}_C{row['classe_destino']}"

            if src_key not in node_dict or tgt_key not in node_dict:
                continue

            sources.append(node_dict[src_key])
            targets.append(node_dict[tgt_key])
            val_fluxo = int(row['qtd_instancias'])
            values.append(val_fluxo)

            conf = float(row['confianca_media'])
            c_orig = int(row['classe_origem'])
            c_dest = int(row['classe_destino'])

            conc_bruta = float(conc_series.loc[idx_row])
            conc_norm = float(conc_norm_series.loc[idx_row])
            alpha = concordancia_para_alpha(conc_norm)

            if cor_sankey_sel == 'feature_dominante':
                feat_grp = str(row['feature_grupo'])
                cor_hex = mapa_cores_features.get(feat_grp, COR_OUTRAS_FEATURES)
                rgb_str = hex_to_rgb_str(cor_hex)

                nome_c_orig = map_cls.get(c_orig, f'Classe {c_orig}')
                nome_c_dest = map_cls.get(c_dest, f'Classe {c_dest}')
                if c_orig == c_dest:
                    rotulo_macro_fluxo = f'Escolheu {nome_c_orig} e se manteve'
                else:
                    rotulo_macro_fluxo = (
                        f'Escolheu {nome_c_orig} e alterou ({nome_c_orig} &rarr; {nome_c_dest})'
                    )

                imp_feat_media = float(row.get('imp_feature_dom_media', 0.0))
                soma_imp_feat = float(row.get('soma_imp_feature_dom', 0.0))
                qtd_mudou = int(row.get('qtd_lider_mudou', 0))
                pct_mudou_fluxo = (qtd_mudou / max(1, val_fluxo)) * 100.0
                link_colors.append(f'rgba({rgb_str}, {alpha:.2f})')

                hover_text = (
                    f'<b>Dataset:</b> {dataset_sel.upper()}{sufixo_alvo_titulo}<br>'
                    f'<b>Método XAI:</b> {m_alvo}<br>'
                    f'<b>Transição:</b> Época {row["epoca_origem"]}'
                    f' &rarr; Época {row["epoca_destino"]}<br>'
                    f'<b>Fluxo de Decisão:</b> {rotulo_macro_fluxo}<br>'
                    f'<b>Subfluxo:</b> {feat_grp}<br>'
                    f'<b>Qtd Instâncias:</b> {val_fluxo}<br>'
                    f'<b>Concordância Métodos XAI:</b> {conc_bruta*100:.1f}%'
                    f' (opacidade α = {alpha:.2f})<br>'
                    f'<b>Importância da Feature / Instância (Média):</b>'
                    f' {imp_feat_media:.4f} (Soma: {soma_imp_feat:.2f})<br>'
                    f'<b>Mudança de Feature Líder:</b> {pct_mudou_fluxo:.1f}%<br>'
                    f'<b>Exemplo ID:</b> #{row["exemplo_instancia"]}<br>'
                    f'<b>Importância Total Média XAI:</b>'
                    f' {row["importancia_media"]:.4f}'
                )
                hover_texts.append(hover_text)
            else:
                c_real = int(row['classe_real'])
                acertou_orig = c_orig == c_real
                acertou_dest = c_dest == c_real

                if acertou_dest:
                    status_assert = 'Acerto Mantido'
                    rgb_assert = '16, 185, 129'
                elif acertou_orig and not acertou_dest:
                    status_assert = 'Instabilidade / Novo Erro'
                    rgb_assert = '245, 158, 11'
                else:
                    status_assert = 'Erro Persistente'
                    rgb_assert = '239, 68, 68'

                if cor_sankey_sel == 'assertividade':
                    base_rgb = rgb_assert
                elif cor_sankey_sel == 'classe':
                    cor_cls_hex = PALETA_CLASSES[c_orig % len(PALETA_CLASSES)]
                    base_rgb = hex_to_rgb_str(cor_cls_hex)
                elif cor_sankey_sel == 'confianca':
                    base_rgb = f'{int(255*(1-conf))}, {int(200*conf)}, 150'
                else:
                    err = float(row['taxa_erro'])
                    base_rgb = f'{int(255*err)}, 50, 50'

                link_colors.append(f'rgba({base_rgb}, {alpha:.2f})')

                hover_text = (
                    f'<b>Dataset:</b> {dataset_sel.upper()}{sufixo_alvo_titulo}<br>'
                    f'<b>Método XAI:</b> {m_alvo}<br>'
                    f'<b>Transição:</b> Época {row["epoca_origem"]}'
                    f' &rarr; Época {row["epoca_destino"]}<br>'
                    f'<b>Classe Real:</b> {map_cls.get(c_real)}<br>'
                    f'<b>Classe Predita:</b> {map_cls.get(c_orig)} &rarr;'
                    f' {map_cls.get(c_dest)}<br>'
                    f'<b>Assertividade:</b> {status_assert}<br>'
                    f'<b>Qtd Instâncias:</b> {val_fluxo}<br>'
                    f'<b>Concordância Métodos XAI:</b> {conc_bruta*100:.1f}%'
                    f' (opacidade α = {alpha:.2f})<br>'
                    f'<b>Exemplo ID:</b> #{row["exemplo_instancia"]}<br>'
                    f'<b>Confiança Média:</b> {conf*100:.1f}%<br>'
                    f'<b>Importância Média XAI:</b>'
                    f' {row["importancia_media"]:.4f}'
                )
                hover_texts.append(hover_text)

        modo_titulo = (
            'Feature Dominante (Top 5 + Outras)'
            if cor_sankey_sel == 'feature_dominante'
            else 'Assertividade'
            if cor_sankey_sel == 'assertividade'
            else cor_sankey_sel.capitalize()
        )

        fig_sankey = go.Figure(
            data=[
                go.Sankey(
                    arrangement='perpendicular',
                    node=dict(
                        pad=18,
                        thickness=18,
                        line=dict(color='#334155', width=0.5),
                        label=node_labels,
                        x=node_x,
                        color='#e2e8f0',
                    ),
                    link=dict(
                        source=sources,
                        target=targets,
                        value=values,
                        color=link_colors,
                        customdata=hover_texts,
                        hovertemplate='%{customdata}<extra></extra>',
                    ),
                )
            ]
        )
        fig_sankey.update_layout(
            height=560,
            title_text=(
                'Transições Temporais de Explicações'
                f' ({"MÉDIA GERAL" if m_alvo == METODO_COMBINADO else m_alvo})'
                f' - {label_ds}{sufixo_alvo_titulo} [{modo_titulo}]'
            ),
            font_size=11,
            margin=dict(l=20, r=20, t=65, b=85),
            annotations=anotacoes_epocas,
            template='plotly_white',
        )

        # Gráfico expansível abaixo do Sankey: Evolução da Performance (Desempenho & Loss)
        y_perf_vals = [
            float(perf_por_epoca[int(ep)])
            if int(ep) in perf_por_epoca and np.isfinite(perf_por_epoca[int(ep)])
            else np.nan
            for ep in epocas_unicas
        ]
        y_loss_vals = [
            float(loss_por_epoca[int(ep)])
            if int(ep) in loss_por_epoca and np.isfinite(loss_por_epoca[int(ep)])
            else np.nan
            for ep in epocas_unicas
        ]
        rotulos_ep = [f'Ép {ep}' for ep in epocas_unicas]

        tracos_sankey_perf = []
        if np.isfinite(y_perf_vals).any():
            tracos_sankey_perf.append(
                go.Scatter(
                    x=x_coords_ep,
                    y=y_perf_vals,
                    mode='lines+markers',
                    name=nome_metrica_perf,
                    line=dict(color='#059669', width=2.4),
                    marker=dict(size=7, color='#059669'),
                    customdata=list(zip(rotulos_ep, y_perf_vals)),
                    hovertemplate=(
                        '<b>%{customdata[0]}</b><br>'
                        f'<b>{nome_metrica_perf}:</b> %{{customdata[1]:.4f}}<extra></extra>'
                    ),
                )
            )
        if np.isfinite(y_loss_vals).any():
            tracos_sankey_perf.append(
                go.Scatter(
                    x=x_coords_ep,
                    y=y_loss_vals,
                    mode='lines+markers',
                    name='Loss Validação',
                    yaxis='y2',
                    line=dict(color='#dc2626', width=2.4),
                    marker=dict(size=7, color='#dc2626'),
                    customdata=list(zip(rotulos_ep, y_loss_vals)),
                    hovertemplate=(
                        '<b>%{customdata[0]}</b><br>'
                        '<b>Loss Validação:</b> %{customdata[1]:.4f}<extra></extra>'
                    ),
                )
            )

        if tracos_sankey_perf:
            max_y1 = (
                float(np.nanmax(y_perf_vals))
                if np.isfinite(y_perf_vals).any()
                else 1.0
            )
            max_y2 = (
                float(np.nanmax(y_loss_vals))
                if np.isfinite(y_loss_vals).any()
                else 1.0
            )
            top_y1 = max(max_y1 * 1.12, 1e-3)
            top_y2 = max(max_y2 * 1.12, 1e-3)

            fig_sankey_perf = go.Figure(data=tracos_sankey_perf)
            fig_sankey_perf.update_layout(
                height=ALTURA_SANKEY_PERF,
                title=dict(
                    text=f'Evolução da Performance do Modelo (Desempenho & Loss) - {label_ds}',
                    font=dict(size=11, color='#334155'),
                    x=0.01,
                    xanchor='left',
                ),
                xaxis=dict(
                    range=[0.0, 1.0],
                    tickmode='array',
                    tickvals=x_coords_ep,
                    ticktext=rotulos_ep,
                    tickfont=dict(size=10, color='#475569'),
                    showgrid=True,
                    gridcolor='#f1f5f9',
                    zeroline=False,
                ),
                yaxis=dict(
                    range=[0.0, top_y1],
                    rangemode='tozero',
                    title=dict(text=eixo_y1_perf, font=dict(size=10, color='#059669')),
                    tickfont=dict(size=10, color='#059669'),
                    gridcolor='#f1f5f9',
                    zeroline=False,
                ),
                yaxis2=dict(
                    range=[0.0, top_y2],
                    rangemode='tozero',
                    title=dict(text='Loss', font=dict(size=10, color='#dc2626')),
                    tickfont=dict(size=10, color='#dc2626'),
                    overlaying='y',
                    side='right',
                    showgrid=False,
                    zeroline=False,
                ),
                legend=dict(
                    orientation='h',
                    x=0.99,
                    xanchor='right',
                    y=1.15,
                    yanchor='bottom',
                    font=dict(size=10),
                ),
                margin=dict(l=48, r=48, t=36, b=30),
                template='plotly_white',
            )
        else:
            fig_sankey_perf.update_layout(
                height=ALTURA_SANKEY_PERF,
                annotations=[dict(
                    text='Sem métricas de desempenho/loss para o filtro selecionado.',
                    x=0.5, y=0.5, xref='paper', yref='paper', showarrow=False,
                    font=dict(size=11, color='#64748b'),
                )],
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                margin=dict(l=20, r=20, t=10, b=10),
                template='plotly_white',
            )
    else:
        fig_sankey_perf.update_layout(
            height=ALTURA_SANKEY_PERF,
            annotations=[dict(
                text='Sem dados de performance para o filtro selecionado.',
                x=0.5, y=0.5, xref='paper', yref='paper', showarrow=False,
                font=dict(size=11, color='#64748b'),
            )],
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            margin=dict(l=20, r=20, t=10, b=10),
            template='plotly_white',
        )

    # ----------------------------------------------------
    # 7. MATRIZ DE CONFUSÃO (2x2 OU NxN)
    # ----------------------------------------------------
    fig_cm = go.Figure()
    epoca_alvo_val = epoca_proj_sel if epoca_proj_sel else 1
    if not df_pred_ep.empty:
        df_ep_val = df_pred_ep[df_pred_ep['epoca'] == int(epoca_alvo_val)].copy()
        if (
            not df_ep_val.empty
            and 'classe_real' in df_ep_val.columns
            and 'classe_predita' in df_ep_val.columns
        ):
            y_true = df_ep_val['classe_real'].astype(int)
            y_pred = df_ep_val['classe_predita'].astype(int)
            cls_ids = sorted(
                set(map_cls.keys()).union(set(y_true)).union(set(y_pred))
            )
            cm = confusion_matrix(y_true, y_pred, labels=cls_ids)
            labels_cls = [map_cls.get(k, f'Classe {k}') for k in cls_ids]

            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=labels_cls,
                y=labels_cls,
                color_continuous_scale='Blues',
                zmin=0,
                labels=dict(
                    x='Predição' if not is_reg else f'Faixa Predita ({alvo_norm})',
                    y='Real' if not is_reg else f'Faixa Real ({alvo_norm})',
                    color='Frequência',
                ),
            )
            fig_cm.update_layout(
                title=f'Matriz de Confusão (Época {epoca_alvo_val}{sufixo_alvo_titulo})',
                margin=dict(t=40, b=30, l=60, r=20),
                template='plotly_white',
            )

    # ----------------------------------------------------
    # 8. MÉTRICAS POR CLASSE / FAIXA
    # ----------------------------------------------------
    fig_class_metrics = go.Figure()
    if not df_pred_ep.empty:
        df_ep_val = df_pred_ep[df_pred_ep['epoca'] == int(epoca_alvo_val)].copy()
        if (
            not df_ep_val.empty
            and 'classe_real' in df_ep_val.columns
            and 'classe_predita' in df_ep_val.columns
        ):
            y_true = df_ep_val['classe_real'].astype(int)
            y_pred = df_ep_val['classe_predita'].astype(int)
            cls_ids = sorted(
                set(map_cls.keys()).union(set(y_true)).union(set(y_pred))
            )

            p, r, f1, _ = precision_recall_fscore_support(
                y_true, y_pred, average=None, labels=cls_ids, zero_division=0
            )

            if is_reg and {'valor_real_cont', 'valor_predito_cont'}.issubset(
                df_ep_val.columns
            ):
                y_r_c = df_ep_val['valor_real_cont'].dropna()
                y_p_c = df_ep_val.loc[y_r_c.index, 'valor_predito_cont']
                r2_ep = r2_score(y_r_c, y_p_c) if len(y_r_c) > 1 else 0.0
                mae_ep = mean_absolute_error(y_r_c, y_p_c) if len(y_r_c) > 0 else 0.0
                rmse_ep = (
                    float(np.sqrt(mean_squared_error(y_r_c, y_p_c)))
                    if len(y_r_c) > 0
                    else 0.0
                )
                titulo_metricas = (
                    f'Métricas por Faixa (Época {epoca_alvo_val}{sufixo_alvo_titulo}) | '
                    f'R²({alvo_norm}): {r2_ep:.3f} | MAE: {mae_ep:.2f} | RMSE: {rmse_ep:.2f}'
                )
            else:
                auc_val = None
                if not df_d2.empty and {'epoca', 'auc'}.issubset(df_d2.columns):
                    row_d2_ep = df_d2[df_d2['epoca'] == int(epoca_alvo_val)]
                    if not row_d2_ep.empty:
                        auc_val = float(row_d2_ep['auc'].iloc[0])
                if auc_val is None and len(cls_ids) == 2:
                    try:
                        auc_val = roc_auc_score(y_true, y_pred)
                    except Exception:
                        auc_val = 0.5
                auc_str = f' | AUC-ROC: {auc_val:.3f}' if auc_val is not None else ''
                titulo_metricas = f'Métricas por Classe (Época {epoca_alvo_val}){auc_str}'

            categories = ['Precision', 'Recall', 'F1-Score']
            for idx, cid in enumerate(cls_ids):
                fig_class_metrics.add_trace(
                    go.Bar(
                        name=map_cls.get(cid, f'Classe {cid}'),
                        x=categories,
                        y=[p[idx], r[idx], f1[idx]],
                        marker_color=PALETA_CLASSES[idx % len(PALETA_CLASSES)],
                    )
                )

            fig_class_metrics.update_layout(
                title=titulo_metricas,
                barmode='group',
                yaxis=dict(range=[0, 1.05], title='Score'),
                margin=dict(t=40, b=30, l=40, r=20),
                template='plotly_white',
            )

    # ----------------------------------------------------
    # 9. DISTRIBUIÇÃO DOS ERROS DE PREDIÇÃO (COM DELIMITADORES POR CLASSE)
    # ----------------------------------------------------
    fig_err_dist = go.Figure()
    if not df_pred_ep.empty and 'erro_predicao' in df_pred_ep.columns:
        df_d6_copy = df_pred_ep.copy()
        df_d6_copy['status_pred'] = df_d6_copy['erro_predicao'].map(
            {0: 'Acerto', 1: 'Erro'}
        )

        epocas_err = sorted(pd.to_numeric(df_d6_copy['epoca'], errors='coerce').dropna().unique().astype(int))
        cls_ids_err = sorted(map_cls.keys())
        nomes_cls_err = [map_cls[k] for k in cls_ids_err]

        grade = pd.MultiIndex.from_product(
            [epocas_err, cls_ids_err, ['Acerto', 'Erro']],
            names=['epoca', 'classe_real', 'status_pred'],
        ).to_frame(index=False)

        cont_real = (
            df_d6_copy.groupby(['epoca', 'classe_real', 'status_pred'])
            .size()
            .reset_index(name='contagem')
        )
        df_err_summary = grade.merge(
            cont_real, on=['epoca', 'classe_real', 'status_pred'], how='left'
        )
        df_err_summary['contagem'] = df_err_summary['contagem'].fillna(0).astype(int)
        df_err_summary['nome_classe'] = df_err_summary['classe_real'].map(map_cls)

        fig_err_dist = px.bar(
            df_err_summary,
            x='epoca',
            y='contagem',
            color='status_pred',
            facet_col='nome_classe',
            category_orders={'nome_classe': nomes_cls_err},
            color_discrete_map={'Acerto': '#059669', 'Erro': '#dc2626'},
            labels={
                'contagem': 'Qtd Instâncias',
                'epoca': 'Época',
                'status_pred': 'Resultado',
            },
        )
        fig_err_dist.update_traces(
            marker_line_width=0.6,
            marker_line_color='#1e293b',
        )
        fig_err_dist.update_yaxes(
            rangemode='tozero',
            showline=True,
            linewidth=1.5,
            linecolor='#94a3b8',
            mirror=True,
        )
        fig_err_dist.update_xaxes(
            showline=True,
            linewidth=1.5,
            linecolor='#94a3b8',
            mirror=True,
        )
        for idx_col in range(1, len(nomes_cls_err)):
            xref_name = 'x domain' if idx_col == 1 else f'x{idx_col} domain'
            yref_name = 'y domain' if idx_col == 1 else f'y{idx_col} domain'
            fig_err_dist.add_shape(
                type='line',
                xref=xref_name,
                yref=yref_name,
                x0=0.0,
                x1=0.0,
                y0=0.0,
                y1=1.08,
                line=dict(color='#475569', width=2.5),
            )

        fig_err_dist.update_layout(
            title=(
                'Evolução da Distribuição de Erros x Acertos por Classe Real'
                f'{sufixo_alvo_titulo}'
            ),
            margin=dict(t=55, b=35, l=45, r=25),
            template='plotly_white',
        )

    return (
        fig_perf,
        fig_stab,
        fig_heat,
        fig_tsne,
        fig_beeswarm,
        fig_sankey,
        legenda_sankey_ui,
        fig_sankey_perf,
        fig_cm,
        fig_class_metrics,
        fig_err_dist,
        badge_children,
        badge_style,
        badge_feat_children,
        badge_feat_style,
    )


@app.callback(
    Output('dim-tabela-instancias', 'data'),
    [
        Input('store-instancias-selecionadas', 'data'),
        Input('dropdown-dataset', 'value'),
        Input('dropdown-alvo-regressao', 'value'),
        Input('dropdown-metodo', 'value'),
        Input('dim-dropdown-epoca', 'value'),
        Input('dim-dropdown-algo', 'value'),
    ],
)
def update_table_from_store(
    instancias_selecionadas,
    dataset_sel,
    alvo_sel,
    metodo_sel,
    epoca_proj_sel,
    algo_sel,
):
    bundle = carregar_bundle(dataset_sel, alvo_sel)
    df_d6 = bundle['d6']
    df_d3 = bundle['d3']
    if df_d6.empty:
        return []

    is_reg = is_dataset_regressao(dataset_sel)
    alvo_norm = str(alvo_sel or 'Y1').upper()
    map_cls = Mapeamento_classes_dataset(dataset_sel, alvo_norm)

    epoca_alvo = (
        epoca_proj_sel
        if epoca_proj_sel
        else (df_d6['epoca'].min() if 'epoca' in df_d6.columns else 1)
    )
    df_sub = df_d6[
        (df_d6['metodo_xai'].astype(str).str.upper() == str(metodo_sel).upper())
        & (pd.to_numeric(df_d6['epoca'], errors='coerce') == int(epoca_alvo))
    ].drop_duplicates('instancia_id').copy()

    if df_sub.empty:
        return []

    df_sub['instancia_id'] = df_sub['instancia_id'].astype(str)

    if algo_sel == 'PCA' and not df_d3.empty:
        df_exp = df_d3[
            (df_d3['metodo_xai'].astype(str).str.upper() == str(metodo_sel).upper())
            & (pd.to_numeric(df_d3['epoca'], errors='coerce') == int(epoca_alvo))
        ].copy()
        if not df_exp.empty:
            df_exp['instancia_id'] = df_exp['instancia_id'].astype(str)
            pivot = df_exp.pivot_table(
                index='instancia_id',
                columns='feature',
                values='valor_atribuicao',
                fill_value=0,
            )
            if len(pivot) >= 2 and pivot.shape[1] >= 2:
                pca = PCA(n_components=2)
                resultado = pca.fit_transform(pivot.values)
                pca_df = pd.DataFrame(resultado, columns=['dim_1', 'dim_2'])
                pca_df['instancia_id'] = pivot.index.astype(str)
                df_sub = df_sub.merge(pca_df, on='instancia_id', how='inner')
                df_sub['tsne_dim_1'] = df_sub['dim_1']
                df_sub['tsne_dim_2'] = df_sub['dim_2']

    if is_reg and {'valor_real_cont', 'valor_predito_cont'}.issubset(df_sub.columns):
        df_sub['classe_real'] = df_sub.apply(
            lambda r: f"{r['valor_real_cont']:.2f} ({map_cls.get(int(r['classe_real']), '')})",
            axis=1,
        )
        df_sub['classe_predita'] = df_sub.apply(
            lambda r: f"{r['valor_predito_cont']:.2f} ({map_cls.get(int(r['classe_predita']), '')})",
            axis=1,
        )
        if 'erro_continuo' in df_sub.columns:
            df_sub['erro_predicao'] = df_sub['erro_continuo'].round(3)
    else:
        df_sub['classe_real'] = df_sub['classe_real'].map(
            lambda c: map_cls.get(int(c), str(c))
        )
        df_sub['classe_predita'] = df_sub['classe_predita'].map(
            lambda c: map_cls.get(int(c), str(c))
        )

    for col_coord in ['tsne_dim_1', 'tsne_dim_2']:
        if col_coord in df_sub.columns:
            df_sub[col_coord] = pd.to_numeric(
                df_sub[col_coord], errors='coerce'
            ).round(4)

    if instancias_selecionadas and len(instancias_selecionadas) > 0:
        inst_str_list = [str(x) for x in instancias_selecionadas]
        df_tabela = df_sub[df_sub['instancia_id'].isin(inst_str_list)]
    else:
        df_tabela = df_sub

    return df_tabela.to_dict('records')


if __name__ == '__main__':
    app.run(debug=False)
