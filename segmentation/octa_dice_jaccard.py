#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================
 OCTA - Comparación de máscaras: Dice / Jaccard
 (prediction vs onetruth, inicial vs onetruth)
============================================================

Compara pixel a pixel las máscaras ya generadas por
octa_batch_grupos.py (archivos "<num>_vasos.png" y "<num>_FAZ.png"
dentro de cada carpeta de grupo) usando el coeficiente de Dice y el
índice de Jaccard (IoU), tanto para la máscara de vasos como para la
de FAZ.

Además genera, para cada imagen y cada máscara, una imagen de
diferencia:
    - Verde: píxeles donde coinciden ambas máscaras (acierto)
    - Rojo:  píxeles solo en la máscara de referencia (onetruth) → el
             grupo comparado se los ha "perdido"
    - Azul:  píxeles solo en la máscara comparada (p.ej. prediction) →
             el grupo comparado los ha "inventado"

CONFIGURACIÓN RÁPIDA
--------------------
Edita BASE_PATH más abajo (o pásalo con --base-path). Debe apuntar a
la misma carpeta base que usaste en octa_batch_grupos.py (la que
contiene "resultados_octa" con las subcarpetas inicial/onetruth/
prediction ya generadas).

USO
----
    python octa_dice_jaccard.py
    python octa_dice_jaccard.py --base-path "./data/testing"
    python octa_dice_jaccard.py --referencia onetruth --comparar inicial,prediction
"""

import argparse
import os
import re
from typing import Tuple

import cv2
import numpy as np
import pandas as pd

# ────────────────────────────────────────────────────────────
#  RUTA BASE (edítala aquí para no tener que pasarla por CLI)
# ────────────────────────────────────────────────────────────
BASE_PATH = "./data/testing"
# En Mac/Linux:
# BASE_PATH = "/Users/tu_usuario/Downloads/prueba con FAZ y density"

MASKS_SUBDIR = "resultados_octa"   # carpeta creada por octa_batch_grupos.py
GRUPO_REFERENCIA = "onetruth"
GRUPOS_A_COMPARAR = ("inicial", "prediction")
TIPOS_MASCARA = ("vasos", "FAZ")   # sufijos de archivo: <num>_vasos.png, <num>_FAZ.png


# ────────────────────────────────────────────────────────────
#  UTILIDADES
# ────────────────────────────────────────────────────────────
def cargar_mascara_binaria(ruta: str) -> np.ndarray:
    img = cv2.imread(ruta, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"No se pudo leer la máscara: {ruta}")
    return img > 127


def dice_jaccard(mask_ref: np.ndarray, mask_comp: np.ndarray):
    """Devuelve (dice, jaccard, area_ref_px, area_comp_px, interseccion_px, union_px)."""
    if mask_ref.shape != mask_comp.shape:
        # Reescala la comparada al tamaño de la referencia si difieren
        mask_comp = cv2.resize(
            mask_comp.astype(np.uint8), (mask_ref.shape[1], mask_ref.shape[0]),
            interpolation=cv2.INTER_NEAREST
        ).astype(bool)

    inter = np.logical_and(mask_ref, mask_comp).sum()
    union = np.logical_or(mask_ref, mask_comp).sum()
    area_ref = mask_ref.sum()
    area_comp = mask_comp.sum()

    if area_ref == 0 and area_comp == 0:
        dice, jaccard = 1.0, 1.0  # ambas vacías: acuerdo perfecto
    elif (area_ref + area_comp) == 0:
        dice, jaccard = 1.0, 1.0
    else:
        dice = (2.0 * inter) / (area_ref + area_comp) if (area_ref + area_comp) > 0 else 0.0
        jaccard = (inter / union) if union > 0 else 0.0

    return dice, jaccard, int(area_ref), int(area_comp), int(inter), int(union)


def generar_imagen_diferencia(mask_ref: np.ndarray, mask_comp: np.ndarray) -> np.ndarray:
    """Verde = coincide, Rojo = solo referencia (perdido), Azul = solo comparada (inventado)."""
    if mask_ref.shape != mask_comp.shape:
        mask_comp = cv2.resize(
            mask_comp.astype(np.uint8), (mask_ref.shape[1], mask_ref.shape[0]),
            interpolation=cv2.INTER_NEAREST
        ).astype(bool)

    h, w = mask_ref.shape
    diff = np.zeros((h, w, 3), dtype=np.uint8)  # BGR

    coincide = mask_ref & mask_comp
    solo_ref = mask_ref & ~mask_comp
    solo_comp = ~mask_ref & mask_comp

    diff[coincide] = (0, 200, 0)     # verde
    diff[solo_ref] = (0, 0, 220)     # rojo  (perdido por la comparada)
    diff[solo_comp] = (220, 120, 0)  # azul  (inventado por la comparada)

    return diff


def extraer_num_imagen(nombre_archivo: str) -> str:
    m = re.search(r"(\d+)", nombre_archivo)
    return m.group(1) if m else nombre_archivo


# ────────────────────────────────────────────────────────────
#  PROCESAMIENTO
# ────────────────────────────────────────────────────────────
def listar_numeros_disponibles(carpeta_ref: str, tipo: str) -> list:
    sufijo = f"_{tipo}.png"
    if not os.path.isdir(carpeta_ref):
        return []
    archivos = [f for f in os.listdir(carpeta_ref) if f.endswith(sufijo)]
    return sorted(extraer_num_imagen(f) for f in archivos)


def comparar_grupos(masks_dir: str, referencia: str, grupos_comparar: Tuple[str, ...],
                     tipos: Tuple[str, ...], outdir_diff: str) -> pd.DataFrame:
    carpeta_ref = os.path.join(masks_dir, referencia)
    filas = []

    for tipo in tipos:
        numeros = listar_numeros_disponibles(carpeta_ref, tipo)
        if not numeros:
            print(f"AVISO: no se encontraron máscaras '_{tipo}.png' en '{carpeta_ref}'.")
            continue

        for num in numeros:
            ruta_ref = _buscar_archivo(carpeta_ref, num, tipo)
            if ruta_ref is None:
                continue
            mask_ref = cargar_mascara_binaria(ruta_ref)

            for grupo in grupos_comparar:
                carpeta_comp = os.path.join(masks_dir, grupo)
                ruta_comp = _buscar_archivo(carpeta_comp, num, tipo)
                if ruta_comp is None:
                    print(f"  AVISO: no existe máscara '{tipo}' nº {num} en '{grupo}', se omite.")
                    continue
                mask_comp = cargar_mascara_binaria(ruta_comp)

                dice, jacc, area_ref, area_comp, inter, union = dice_jaccard(mask_ref, mask_comp)

                filas.append({
                    "N Imagen": num,
                    "Tipo Máscara": tipo,
                    "Grupo Comparado": grupo,
                    "Referencia": referencia,
                    "Dice": dice,
                    "Jaccard (IoU)": jacc,
                    f"Área {referencia} (px)": area_ref,
                    f"Área {grupo} (px)": area_comp,
                    "Intersección (px)": inter,
                    "Unión (px)": union,
                })

                if outdir_diff:
                    sub = os.path.join(outdir_diff, grupo, tipo)
                    os.makedirs(sub, exist_ok=True)
                    diff_img = generar_imagen_diferencia(mask_ref, mask_comp)
                    cv2.imwrite(os.path.join(sub, f"{num}_{tipo}_diff_vs_{referencia}.png"), diff_img)

                print(
                    f"[{tipo}] nº {num} — {grupo} vs {referencia}: "
                    f"Dice={dice:.3f} Jaccard={jacc:.3f}"
                )

    return pd.DataFrame(filas)


def _buscar_archivo(carpeta: str, num: str, tipo: str):
    """Busca un archivo '<algo con num>_<tipo>.png' en la carpeta dada."""
    if not os.path.isdir(carpeta):
        return None
    sufijo = f"_{tipo}.png"
    for f in os.listdir(carpeta):
        if f.endswith(sufijo) and extraer_num_imagen(f) == num:
            return os.path.join(carpeta, f)
    return None


# ────────────────────────────────────────────────────────────
#  CLI
# ────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="OCTA - Dice/Jaccard entre máscaras de distintos grupos"
    )
    parser.add_argument("--base-path", default=BASE_PATH,
                         help="Carpeta base (la misma que usaste en octa_batch_grupos.py)")
    parser.add_argument("--masks-subdir", default=MASKS_SUBDIR,
                         help=f"Subcarpeta con las máscaras generadas (por defecto '{MASKS_SUBDIR}')")
    parser.add_argument("--referencia", default=GRUPO_REFERENCIA,
                         help=f"Grupo de referencia / ground truth (por defecto '{GRUPO_REFERENCIA}')")
    parser.add_argument("--comparar", default=",".join(GRUPOS_A_COMPARAR),
                         help=f"Grupos a comparar contra la referencia, separados por comas "
                              f"(por defecto '{','.join(GRUPOS_A_COMPARAR)}')")
    parser.add_argument("--tipos", default=",".join(TIPOS_MASCARA),
                         help=f"Tipos de máscara a comparar, separados por comas "
                              f"(por defecto '{','.join(TIPOS_MASCARA)}')")
    parser.add_argument("--outdir", default=None,
                         help="Carpeta de salida (por defecto <base-path>/comparacion_dice_jaccard)")
    parser.add_argument("--no-diff-images", action="store_true",
                         help="No generar las imágenes de diferencia verde/rojo/azul")
    args = parser.parse_args()

    base_path = args.base_path
    masks_dir = os.path.join(base_path, args.masks_subdir)
    grupos_comparar = tuple(g.strip() for g in args.comparar.split(",") if g.strip())
    tipos = tuple(t.strip() for t in args.tipos.split(",") if t.strip())
    outdir = args.outdir or os.path.join(base_path, "comparacion_dice_jaccard")

    if not os.path.isdir(masks_dir):
        print(f"ERROR: no existe la carpeta de máscaras: {masks_dir}")
        print("Asegúrate de haber ejecutado antes octa_batch_grupos.py, o ajusta --base-path / --masks-subdir.")
        return

    os.makedirs(outdir, exist_ok=True)
    outdir_diff = None if args.no_diff_images else outdir

    df = comparar_grupos(masks_dir, args.referencia, grupos_comparar, tipos, outdir_diff)

    if df.empty:
        print("\nNo se generaron resultados. Revisa que existan las máscaras _vasos.png / _FAZ.png.")
        return

    excel_path = os.path.join(outdir, "Dice_Jaccard_Resultados.xlsx")
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        df.sort_values(["Tipo Máscara", "Grupo Comparado", "N Imagen"]).to_excel(
            writer, sheet_name="Dice_Jaccard", index=False)

        resumen = (
            df.groupby(["Tipo Máscara", "Grupo Comparado"])[["Dice", "Jaccard (IoU)"]]
            .agg(["mean", "std", "min", "max"])
        )
        resumen.to_excel(writer, sheet_name="Resumen")

    print(f"\nResultados guardados en: {excel_path}")
    if outdir_diff:
        print(f"Imágenes de diferencia (verde=acierto, rojo=perdido, azul=inventado) en: {outdir_diff}")

    print("\nResumen (media Dice / Jaccard por tipo y grupo):")
    print(df.groupby(["Tipo Máscara", "Grupo Comparado"])[["Dice", "Jaccard (IoU)"]].mean())


if __name__ == "__main__":
    main()
