#!/usr/bin/env python3
"""
Análise dos resultados MPI e MPI + OpenMP da AP3.

Uso, a partir da raiz do projeto:
    .venv/bin/python src/analisar_mpi_omp_1.1.py

O script agrupa as cinco repetições por (N, P, T, modo), calcula médias,
desvios-padrão, speedup, eficiência e métricas energéticas. O speedup usa
P=1, T=1 como referência dentro de cada combinação (N, modo).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def carregar_csv(caminho):
    df = pd.read_csv(caminho, sep=";", decimal=".")
    df.columns = df.columns.str.strip()
    obrigatorias = {
        "N", "P", "T", "modo", "rep", "iters", "tempo_s",
        "comm_s", "energia_J", "potencia_W", "mflops",
    }
    faltantes = obrigatorias - set(df.columns)
    if faltantes:
        raise ValueError(
            "Colunas ausentes no CSV: " + ", ".join(sorted(faltantes))
        )

    numericas = sorted(obrigatorias)
    for coluna in numericas:
        df[coluna] = pd.to_numeric(df[coluna], errors="coerce")
    return df.dropna(subset=["N", "P", "T", "modo", "tempo_s"])


def resumir(df):
    chaves = ["N", "P", "T", "modo"]
    agregacao = {
        "tempo_s": ["mean", "std"],
        "comm_s": "mean",
        "energia_J": "mean",
        "potencia_W": "mean",
        "mflops": "mean",
        "rep": "count",
    }
    res = df.groupby(chaves).agg(agregacao).reset_index()
    res.columns = [
        "_".join(coluna).strip("_") if isinstance(coluna, tuple) else coluna
        for coluna in res.columns
    ]
    res = res.rename(columns={
        "tempo_s_mean": "tempo_s",
        "tempo_s_std": "tempo_std",
        "rep_count": "repeticoes",
    })

    for coluna in ["energia_J_mean", "potencia_W_mean", "mflops_mean",
                   "comm_s_mean"]:
        if coluna in res.columns:
            res[coluna.replace("_mean", "")] = res[coluna]

    res["workers"] = res["P"] * res["T"]
    res["speedup"] = float("nan")
    res["eficiencia"] = float("nan")

    for (n, modo), grupo in res.groupby(["N", "modo"]):
        indices = grupo.index
        base = grupo[(grupo["P"] == 1) & (grupo["T"] == 1)]
        if base.empty:
            base = grupo.sort_values(["workers", "tempo_s"]).head(1)
        tempo_base = float(base.iloc[0]["tempo_s"])
        res.loc[indices, "speedup"] = tempo_base / res.loc[indices, "tempo_s"]
        res.loc[indices, "eficiencia"] = (
            res.loc[indices, "speedup"] / res.loc[indices, "workers"]
        )

    res["MFLOPS_por_W"] = res["mflops"] / res["potencia_W"].where(
        res["potencia_W"] > 0
    )
    res["MFLOPS_por_J"] = res["mflops"] / res["energia_J"].where(
        res["energia_J"] > 0
    )
    res["pixels_por_J"] = (
        res["N"] ** 2
    ) / res["energia_J"].where(res["energia_J"] > 0)

    return res.sort_values(["N", "modo", "P", "T"]).reset_index(drop=True)


def configurar_grafico(titulo, eixo_x, eixo_y):
    plt.figure(figsize=(9, 5.5))
    plt.title(titulo)
    plt.xlabel(eixo_x)
    plt.ylabel(eixo_y)
    plt.grid(alpha=0.3)


def salvar_grafico(caminho):
    plt.tight_layout()
    plt.savefig(caminho, dpi=180, bbox_inches="tight")
    plt.close()


def plotar_metricas(res, pasta):
    series = [
        ("tempo_s", "Tempo de execução", "Tempo por execução (s)", "ap3_tempo"),
        ("speedup", "Speedup", "Speedup em relação a P=1, T=1", "ap3_speedup"),
        ("eficiencia", "Eficiência paralela", "Speedup / (P × T)", "ap3_eficiencia"),
        ("mflops", "Desempenho computacional", "MFLOPS", "ap3_mflops"),
        ("comm_s", "Tempo médio de comunicação", "Tempo de comunicação (s)", "ap3_comunicacao"),
        ("energia_J", "Energia por execução", "Energia (J)", "ap3_energia"),
        ("potencia_W", "Potência média", "Potência (W)", "ap3_potencia"),
        ("MFLOPS_por_W", "Eficiência energética por potência", "MFLOPS/W", "ap3_mflops_w"),
        ("MFLOPS_por_J", "Eficiência energética por energia", "MFLOPS/J", "ap3_mflops_j"),
        ("pixels_por_J", "Pixels processados por Joule", "pixels/J", "ap3_pixels_j"),
    ]

    for coluna, titulo, ylabel, arquivo in series:
        if coluna not in res.columns:
            continue
        configurar_grafico(titulo, "Configuração P × T", ylabel)

        pares = (
            res[["P", "T"]]
            .drop_duplicates()
            .assign(workers=lambda df: df["P"] * df["T"])
            .sort_values(["workers", "P", "T"])
        )
        etiquetas = [
            f"P={int(row.P)} × T={int(row.T)}"
            for row in pares.itertuples(index=False)
        ]
        mapa = {
            (int(row.P), int(row.T)): etiqueta
            for row, etiqueta in zip(pares.itertuples(index=False), etiquetas)
        }

        grupos = list(res.groupby(["N", "modo"]))
        largura = 0.8 / max(len(grupos), 1)

        for indice_grupo, ((n, modo), grupo) in enumerate(grupos):
            grupo = grupo.copy()
            grupo["configuracao"] = [
                mapa[(int(row.P), int(row.T))]
                for row in grupo.itertuples(index=False)
            ]

            posicoes = {
                configuracao: indice
                for indice, configuracao in enumerate(etiquetas)
            }
            x = [
                posicoes[configuracao] + (indice_grupo - (len(grupos) - 1) / 2) * largura
                for configuracao in grupo["configuracao"]
            ]
            plt.bar(
                x,
                grupo[coluna],
                width=largura,
                label=f"N={int(n)}, modo={int(modo)}",
            )
        plt.xticks(range(len(etiquetas)), etiquetas, rotation=45, ha="right")
        plt.legend(fontsize=8)
        salvar_grafico(pasta / f"{arquivo}.png")

    # Escalonamento MPI em N=8192, mantendo T fixo.
    n_mpi = res[res["N"] == res["N"].min()]
    configurar_grafico(
        "Escalonamento MPI puro para N=8192",
        "Processos MPI (P)",
        "Tempo de execução (s)",
    )
    mpi_puro = n_mpi[n_mpi["T"] == 1]
    grupos = list(mpi_puro.groupby("modo"))
    processos = sorted(mpi_puro["P"].unique())
    largura = 0.8 / max(len(grupos), 1)
    for indice, (modo, grupo) in enumerate(grupos):
        grupo = grupo.sort_values("P").set_index("P")
        valores = [grupo.loc[p, "tempo_s"] if p in grupo.index else 0 for p in processos]
        x = [
            p + (indice - (len(grupos) - 1) / 2) * largura
            for p in processos
        ]
        plt.bar(x, valores, width=largura, label=f"modo={int(modo)}")
    plt.xticks(processos)
    plt.legend(fontsize=8)
    salvar_grafico(pasta / "ap3_tempo_mpi_puro.png")

    # Escalonamento OpenMP em P=1 para ambos os modos.
    configurar_grafico(
        "Escalonamento OpenMP para P=1",
        "Threads OpenMP (T)",
        "Tempo de execução (s)",
    )
    openmp = res[res["P"] == 1]
    grupos = list(openmp.groupby(["N", "modo"]))
    threads = sorted(openmp["T"].unique())
    largura = 0.8 / max(len(grupos), 1)
    for indice, ((n, modo), grupo) in enumerate(grupos):
        grupo = grupo.sort_values("T")
        grupo = grupo.set_index("T")
        valores = [grupo.loc[t, "tempo_s"] if t in grupo.index else 0 for t in threads]
        x = [
            t + (indice - (len(grupos) - 1) / 2) * largura
            for t in threads
        ]
        plt.bar(
            x, valores, width=largura,
            label=f"N={int(n)}, modo={int(modo)}",
        )
    plt.xticks(threads)
    plt.legend(fontsize=8)
    salvar_grafico(pasta / "ap3_tempo_openmp.png")

    # Comparação direta dos dois modos em P=1.
    configurar_grafico(
        "Modo bloqueante versus comunicação sobreposta",
        "Threads OpenMP (T)",
        "Tempo de execução (s)",
    )
    grupos = []
    for n in sorted(res["N"].unique()):
        grupo_n = res[(res["N"] == n) & (res["P"] == 1)]
        for modo in sorted(grupo_n["modo"].unique()):
            grupo = grupo_n[grupo_n["modo"] == modo].sort_values("T")
            grupos.append((n, modo, grupo))
    threads = sorted(res[res["P"] == 1]["T"].unique())
    largura = 0.8 / max(len(grupos), 1)
    for indice, (n, modo, grupo) in enumerate(grupos):
        grupo = grupo.set_index("T")
        valores = [grupo.loc[t, "tempo_s"] if t in grupo.index else 0 for t in threads]
        x = [
            t + (indice - (len(grupos) - 1) / 2) * largura
            for t in threads
        ]
        plt.bar(
            x, valores, width=largura,
            label=f"N={int(n)}, modo={int(modo)}",
        )
    plt.xticks(threads)
    plt.legend(fontsize=8)
    salvar_grafico(pasta / "ap3_comparacao_modos.png")


def main():
    raiz = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Analisa escalabilidade MPI e MPI+OpenMP da AP3."
    )
    parser.add_argument(
        "csv",
        nargs="?",
        default=raiz / "src/csv_time/6_conv_mpi_omp.csv",
    )
    parser.add_argument(
        "--imagens",
        default=raiz / "relatorio/imagens",
        help="pasta de saída dos gráficos",
    )
    parser.add_argument(
        "--tabela",
        default=raiz / "relatorio/graficos/resumo_mpi_omp_1.1.csv",
        help="arquivo CSV resumido",
    )
    args = parser.parse_args()

    pasta_imagens = Path(args.imagens)
    arquivo_tabela = Path(args.tabela)
    pasta_imagens.mkdir(parents=True, exist_ok=True)
    arquivo_tabela.parent.mkdir(parents=True, exist_ok=True)

    df = carregar_csv(Path(args.csv))
    res = resumir(df)
    res.to_csv(arquivo_tabela, sep=";", index=False, float_format="%.6g")
    plotar_metricas(res, pasta_imagens)

    print(res.round(6).to_string(index=False))
    print(f"\nGráficos: {pasta_imagens}")
    print(f"Tabela: {arquivo_tabela}")


if __name__ == "__main__":
    main()
