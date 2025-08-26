import os
import re
import argparse
import pandas as pd
import numpy as np


try:
    import matplotlib
    matplotlib.use('TkAgg')
except Exception:
    pass
import matplotlib.pyplot as plt

DATA_DIR_DEFAULT = r'C:\Users\emman\Downloads'

# ----------------- Utilidades -----------------
def _pretty_int_list(values):
    out = []
    for v in values:
        try:
            out.append(int(v))
        except Exception:
            out.append(v)
    return out

def _mostrar_muestras(tabla: pd.DataFrame, nombre: str, filas: int = 10):
    print(f"\n=== {nombre} (shape={tabla.shape}) ===")
    try:
        print(tabla.head(filas).to_string(index=False))
    except Exception:
        print(tabla.head(filas))

def _exportar_archivos(filtrado, largo_validas, resumen, excel_path, muestras):
    base_dir = os.path.dirname(excel_path) or "."
    export_filtrado = os.path.join(base_dir, "emisiones_filtrado.csv")
    export_largo = os.path.join(base_dir, "emisiones_long_validas.csv")
    export_resumen = os.path.join(base_dir, "resumen_estacion_contaminante.csv")

    filtrado.to_csv(export_filtrado, index=False, encoding="utf-8")
    largo_validas.to_csv(export_largo, index=False, encoding="utf-8")
    resumen.to_csv(export_resumen, index=False, encoding="utf-8")

    with pd.ExcelWriter(excel_path, engine="xlsxwriter") as xw:
        for sheet, df in muestras.items():
            df.to_excel(xw, sheet_name=sheet, index=False)
        resumen.to_excel(xw, sheet_name="resumen", index=False)

    print("\nArchivos exportados:")
    print(" -", export_filtrado)
    print(" -", export_largo)
    print(" -", export_resumen)
    print(" -", excel_path)

# ----------------- Lectura y transformación -----------------
def read_emisiones_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, sep=";", low_memory=False)

def cargar_todo(data_dir: str) -> pd.DataFrame:
    files = sorted([f for f in os.listdir(data_dir)
                    if f.startswith("emisiones-") and f.endswith(".csv")])
    if not files:
        raise RuntimeError(f"No se encontraron archivos emisiones-*.csv en: {data_dir}")
    dfs = []
    for fn in files:
        full = os.path.join(data_dir, fn)
        df = read_emisiones_csv(full)
        df["_ARCHIVO_"] = fn
        dfs.append(df)
        print(f"Leído {fn}: {df.shape}")
    raw = pd.concat(dfs, ignore_index=True)
    print("Concatenado:", raw.shape)
    return raw

def filtrar_columnas(emisiones_raw: pd.DataFrame) -> pd.DataFrame:
    base_cols = ["ESTACION", "MAGNITUD", "ANO", "MES"]
    day_cols = [c for c in emisiones_raw.columns if re.fullmatch(r"D\d{2}", c)]
    day_cols = sorted(day_cols, key=lambda x: int(x[1:]))
    missing = [c for c in base_cols if c not in emisiones_raw.columns]
    if missing:
        raise KeyError(f"Faltan columnas base: {missing}")
    return emisiones_raw[base_cols + day_cols].copy()

def a_formato_largo(emisiones_filtrado: pd.DataFrame) -> pd.DataFrame:
    base_cols = ["ESTACION", "MAGNITUD", "ANO", "MES"]
    day_cols = [c for c in emisiones_filtrado.columns if re.fullmatch(r"D\d{2}", c)]
    long_df = emisiones_filtrado.melt(
        id_vars=base_cols,
        value_vars=day_cols,
        var_name="DIA_STR",
        value_name="VALOR"
    )
    long_df["DIA"] = long_df["DIA_STR"].str[1:].astype(int)
    for col in ["ANO", "MES"]:
        long_df[col] = pd.to_numeric(long_df[col], errors="coerce").astype("Int64")
    long_df["FECHA"] = pd.to_datetime(
        dict(year=long_df["ANO"].astype(float),
             month=long_df["MES"].astype(float),
             day=long_df["DIA"].astype(float)),
        errors="coerce"
    )
    long_df["VALOR"] = pd.to_numeric(long_df["VALOR"], errors="coerce")
    return long_df

def limpiar_y_ordenar(long_df: pd.DataFrame) -> pd.DataFrame:
    df = long_df.dropna(subset=["FECHA"]).copy()
    df.sort_values(by=["ESTACION", "MAGNITUD", "FECHA"], inplace=True)
    return df

def resumen_estadistico(df: pd.DataFrame) -> pd.DataFrame:
    out = (
        df.groupby(["ESTACION", "MAGNITUD"])["VALOR"]
        .agg(["count", "mean", "std", "min", "max"])
        .reset_index()
        .rename(columns={"mean": "promedio", "std": "desv_std"})
    )
    return out

# ----------------- Funciones #9 y #10 + gráficas -----------------
def medias_mensuales_por_contaminante_y_ano(df_long, contaminante, ano):
    tmp = df_long[(df_long["MAGNITUD"] == contaminante) & (df_long["ANO"] == ano)]
    out = (
        tmp.groupby(["ESTACION", "MES"])["VALOR"]
        .mean()
        .reset_index()
        .pivot(index="ESTACION", columns="MES", values="VALOR")
        .sort_index()
    )
    return out

def medidas_mensuales_por_estacion(df_long, estacion_codigo, ano=None):
    tmp = df_long[df_long["ESTACION"] == estacion_codigo]
    if ano is not None:
        tmp = tmp[tmp["ANO"] == ano]
    out = (
        tmp.groupby(["ANO", "MES", "MAGNITUD"])["VALOR"]
        .mean()
        .reset_index()
        .pivot_table(index=["ANO", "MES"], columns="MAGNITUD", values="VALOR")
        .sort_index()
    )
    return out

def graficar_medias_mensuales_contaminante(df_long, contaminante, ano):
    tab = medias_mensuales_por_contaminante_y_ano(df_long, contaminante, ano)
    if tab.empty:
        print(f"Sin datos para MAGNITUD={contaminante} en AÑO={ano}")
        return tab
    plt.figure()
    for est in tab.index:
        serie = tab.loc[est]
        plt.plot(serie.index, serie.values, marker='o', label=str(est))
    plt.title(f"Medias mensuales por estación - MAGNITUD {contaminante}, AÑO {ano}")
    plt.xlabel("Mes")
    plt.ylabel("Valor medio")
    plt.legend(loc='best')
    plt.tight_layout()
    plt.show()
    return tab

def graficar_mensual_por_estacion(df_long, estacion_codigo, ano=None):
    tab = medidas_mensuales_por_estacion(df_long, estacion_codigo, ano=ano)
    if tab.empty:
        print(f"Sin datos para ESTACION={estacion_codigo} (año={ano})")
        return tab
    plot_df = tab.mean(axis=1).reset_index()
    plot_df["MES"] = plot_df["MES"].astype(int)
    plt.figure()
    plt.plot(plot_df["MES"], plot_df[0], marker='o')
    ti = f"Promedio mensual (todas las magnitudes) - Estación {estacion_codigo}"
    if ano is not None:
        ti += f" (AÑO {ano})"
    plt.title(ti)
    plt.xlabel("Mes")
    plt.ylabel("Valor medio")
    plt.tight_layout()
    plt.show()
    return tab

# ----------------- CLI -----------------
def parse_args():
    p = argparse.ArgumentParser(description="Procesamiento de emisiones CDMX (D01..D31)")
    p.add_argument("--data-dir", type=str, default=DATA_DIR_DEFAULT,
                   help="Carpeta que contiene emisiones-*.csv (por defecto C:\\PROYECOS\\DB)")
    p.add_argument("--rows", type=int, default=15,
                   help="Filas a mostrar en tablas de ejemplo (default: 15)")
    p.add_argument("--no-plots", action="store_true",
                   help="No mostrar gráficas")
    p.add_argument("--excel", type=str, default=None,
                   help="Nombre del Excel de salida (por defecto: resumen_emisiones.xlsx en DATA_DIR)")
    p.add_argument("--example-year", type=int, default=None,
                   help="Año para los ejemplos de funciones 9 y 10")
    p.add_argument("--example-cont", type=int, default=None,
                   help="Contaminante (MAGNITUD) para el ejemplo de la función 9")
    p.add_argument("--example-est", type=int, default=None,
                   help="Estación para el ejemplo de la función 10")
    return p.parse_args()

def main():
    args = parse_args()
    raw = cargar_todo(args.data_dir)
    filtrado = filtrar_columnas(raw)
    _mostrar_muestras(filtrado, "Paso 3 - Columnas filtradas", filas=args.rows)
    largo = a_formato_largo(filtrado)
    _mostrar_muestras(largo, "Paso 4-5 - Formato largo con FECHA", filas=args.rows)
    validas = limpiar_y_ordenar(largo)
    _mostrar_muestras(validas, "Paso 6 - Limpio + ordenado", filas=args.rows)

    estaciones = _pretty_int_list(sorted(validas['ESTACION'].dropna().unique()))
    magnitudes = _pretty_int_list(sorted(validas['MAGNITUD'].dropna().unique()))
    anos = _pretty_int_list(sorted(set(int(a) for a in validas['ANO'].dropna().unique())))
    print("\n=== Paso 7 - Estaciones y contaminantes disponibles ===")
    print("Estaciones:", estaciones)
    print("Contaminantes (MAGNITUD):", magnitudes)
    print("Años disponibles:", anos)

    desc = resumen_estadistico(validas)
    _mostrar_muestras(desc, "Paso 8 - Resumen por estación y contaminante", filas=args.rows)

    excel_name = args.excel or "resumen_emisiones.xlsx"
    excel_path = os.path.join(args.data_dir, excel_name)
    muestras_excel = {
        "filtrado": filtrado.head(5000),
        "largo": largo.head(5000),
        "validas": validas.head(5000),
    }
    _exportar_archivos(filtrado, validas, desc, excel_path, muestras_excel)

    e_year = args.example_year if args.example_year is not None else (anos[0] if anos else None)
    e_cont = args.example_cont if args.example_cont is not None else (magnitudes[0] if magnitudes else None)
    e_est = args.example_est if args.example_est is not None else (estaciones[0] if estaciones else None)

    if not args.no_plots:
        if e_year is not None and e_cont is not None:
            print(f"\n[Gráfica] Medias mensuales por estación - MAGNITUD {e_cont}, AÑO {e_year}")
            graficar_medias_mensuales_contaminante(validas, e_cont, e_year)
        if e_est is not None:
            print(f"\n[Gráfica] Promedio mensual (todas las magnitudes) - ESTACIÓN {e_est}, AÑO {e_year}")
            graficar_mensual_por_estacion(validas, e_est, ano=e_year)

    print("\nProceso completo.")

if __name__ == "__main__":
    main()
