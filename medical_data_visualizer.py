
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np


# 1. Importar los datos
df = pd.read_csv('medical_examination.csv')


# 2. Agregar la columna overweight
df['overweight'] = (
    df['weight'] / (df['height'] / 100) ** 2 > 25
).astype(int)


# 3. Normalizar colesterol y glucosa
df['cholesterol'] = (
    df['cholesterol'] > 1
).astype(int)

df['gluc'] = (
    df['gluc'] > 1
).astype(int)


# 4. Funcion del grafico categorico
def draw_cat_plot():

    # 5. Transformar los datos a formato largo
    df_cat = pd.melt(
        df,
        id_vars=['cardio'],
        value_vars=[
            'cholesterol',
            'gluc',
            'smoke',
            'alco',
            'active',
            'overweight'
        ]
    )

    # 6. Agrupar y contar los registros
    df_cat = (
        df_cat
        .groupby(['cardio', 'variable', 'value'])
        .size()
        .reset_index(name='total')
    )

    # 7. Crear el grafico categorico
    cat_plot = sns.catplot(
        data=df_cat,
        x='variable',
        y='total',
        hue='value',
        col='cardio',
        kind='bar',
        order=[
            'active',
            'alco',
            'cholesterol',
            'gluc',
            'overweight',
            'smoke'
        ]
    )

    # 8. Obtener la figura
    fig = cat_plot.figure

    # 9. Guardar y devolver la figura
    fig.savefig('catplot.png')
    return fig


# 10. Funcion del mapa de calor
def draw_heat_map():

    # 11. Limpiar los datos
    df_heat = df[
        (df['ap_lo'] <= df['ap_hi']) &
        (df['height'] >= df['height'].quantile(0.025)) &
        (df['height'] <= df['height'].quantile(0.975)) &
        (df['weight'] >= df['weight'].quantile(0.025)) &
        (df['weight'] <= df['weight'].quantile(0.975))
    ]

    # 12. Calcular la matriz de correlacion
    corr = df_heat.corr()

    # 13. Crear la mascara triangular
    mask = np.triu(
        np.ones_like(corr, dtype=bool)
    )

    # 14. Configurar la figura
    fig, ax = plt.subplots(figsize=(12, 10))

    # 15. Dibujar el mapa de calor
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt='.1f',
        cmap='coolwarm',
        center=0,
        vmin=-0.1,
        vmax=0.25,
        square=True,
        linewidths=0.5,
        cbar_kws={'shrink': 0.5},
        xticklabels=True,
        yticklabels=True,
        ax=ax
    )

    # 16. Guardar y devolver la figura
    fig.savefig('heatmap.png')
    return fig
