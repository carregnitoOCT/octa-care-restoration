#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================
 OCTA - Análisis completo por grupos:
 Densidad Vascular Total + FAZ + Dice/Jaccard
 (inicial / onetruth / prediction)
============================================================

Une en un solo script y una sola ejecución:

  1) El algoritmo MEJORADO de octa_faz_analysis.py:
       - Preprocesado (Subtract Background + CLAHE + Mediana para
         vasos; sin CLAHE para FAZ)
       - Segmentación de vasos por vesselness (Sato/Frangi) o umbral
       - Detección de FAZ por Active Contour (Chan-Vese) + fallback de
         umbral adaptativo, con la mejora de selección de candidato:
         se prioriza el contorno que CONTIENE el punto de la fóvea
         (evita falsos positivos tipo sombra en una esquina), y opción
         de FAZ sin límite de círculo de búsqueda (faz_sin_limite).
       - Densidad Vascular TOTAL (no se calculan aquí central/
         parafoveal/círculos extra, solo lo pedido: total + FAZ).

  2) El recorrido por grupos (inicial / onetruth / prediction) de
     octa_batch_grupos.py, guardando máscaras de vasos y de FAZ por
     imagen.

  3) La comparación Dice/Jaccard de octa_dice_jaccard.py, calculada
     DIRECTAMENTE en memoria contra las máscaras recién generadas
     (sin releer nada de disco), comparando cada grupo contra el
     grupo de referencia (por defecto "onetruth").

TODO el resultado queda en UN SOLO Excel
(OCTA_Analisis_Completo.xlsx) con las hojas:
    - "Resultados"    -> densidad total + FAZ, una fila por imagen
    - "Comparativa"   -> densidad total y FAZ área en columnas
                         paralelas por grupo (una fila por nº imagen)
    - "Dice_Jaccard"  -> Dice/Jaccard de vasos y FAZ, por imagen y
                         grupo comparado
    - "Resumen"       -> medias/desviaciones de Dice/Jaccard por grupo

CONFIGURACIÓN RÁPIDA
--------------------
Edita BASE_PATH más abajo (o pásalo con --base-path) apuntando a la
carpeta "prueba con FAZ y density".

USO
----
    python octa_analisis_completo.py
    python octa_analisis_completo.py --base-path "./data/testing"
"""

import argparse
import os
import re
from dataclasses import dataclass, replace as dc_replace
from typing import Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, label
from skimage.draw import disk as draw_disk
from skimage.exposure import equalize_adapthist
from skimage.filters import median as sk_median
from skimage.filters import (
    apply_hysteresis_threshold,
    frangi,
    sato,
    threshold_li,
    threshold_mean,
    threshold_otsu,
    threshold_triangle,
    threshold_yen,
)
from skimage.morphology import disk as footprint_disk
from skimage.morphology import opening as binary_opening
from skimage.morphology import remove_small_objects
from skimage.restoration import rolling_ball
from skimage.segmentation import morphological_chan_vese

# ────────────────────────────────────────────────────────────
#  RUTA BASE Y GRUPOS (edítalo aquí para no pasarlo por CLI)
# ────────────────────────────────────────────────────────────
BASE_PATH = "./data/testing"
# En Mac/Linux:
# BASE_PATH = "/Users/tu_usuario/Downloads/prueba con FAZ y density"

GRUPOS = ("inicial", "onetruth", "prediction")
GRUPO_REFERENCIA = "onetruth"
GRUPOS_A_COMPARAR = ("inicial", "prediction")

# Comparaciones ADICIONALES entre dos grupos que NO son el de referencia
# (además de inicial-vs-onetruth y prediction-vs-onetruth). Cada par es
# (grupo_A, grupo_B); grupo_A hace de "referencia" solo a efectos de qué
# lado se revisa para detectar franjas/artefactos alargados (ver
# detectar_artefacto_franjas) — el Dice/Jaccard en sí es simétrico, así
# que el orden no cambia el valor de las métricas, solo cuál de los dos
# se usa como base para buscar "inventado".
PARES_ADICIONALES = (("inicial", "prediction"),)

UMBRAL_FUNCS = {
    "otsu": threshold_otsu,
    "triangle": threshold_triangle,
    "li": threshold_li,
    "yen": threshold_yen,
    "mean": threshold_mean,
}

EXTENSIONES_VALIDAS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}


# ────────────────────────────────────────────────────────────
#  CONFIGURACIÓN DEL ALGORITMO (igual que octa_faz_analysis.py,
#  sin las densidades central/parafoveal/círculos extra porque
#  aquí solo se pide densidad total)
# ────────────────────────────────────────────────────────────
@dataclass
class Config:
    escala_um_px: Optional[float] = None
    fov_mm: float = 6.0

    # Normalización de contraste por percentiles, aplicada a cada imagen
    # ANTES de cualquier otro procesado (ver normalizar_contraste()).
    # Corrige imágenes sueltas del lote que salen más oscuras o con menos
    # contraste que el resto (causa típica de que la FAZ no se detecte bien
    # en esa imagen concreta aunque el resto del lote vaya bien).
    normalizar_contraste: bool = True
    contraste_percentil_bajo: float = 1.0
    contraste_percentil_alto: float = 99.0

    faz_radio_busqueda_um: float = 2500.0
    faz_sin_limite_circulo: bool = False
    faz_min_area_mm2: float = 0.005
    faz_max_area_mm2: float = 4.0
    faz_circularidad_min: float = 0.1

    metodo_vasos: str = "sato"
    metodo_umbral: str = "otsu"
    rolling_ball_px: int = 20
    opening_radius_px: int = 1

    vesselness_sigmas: Tuple[float, ...] = (1.0, 2.0, 3.0)
    vesselness_hyst_low_percentil: float = 60.0
    vesselness_hyst_high_percentil: float = 85.0
    vesselness_min_object_px: int = 6

    clahe_kernel_size: int = 63
    clahe_clip_limit: float = 0.01

    usar_active_contour: bool = True
    ac_radio_inicial_um: float = 200.0
    ac_num_iter: int = 150
    ac_smoothing: int = 1
    ac_lambda1: float = 1.0
    ac_lambda2: float = 1.0

    # Reintento con más suavizado: si con ac_smoothing (bajo, para seguir
    # bien FAZ irregulares) el contorno se FRAGMENTA en motas diminutas en
    # vez de converger en una región coherente -típico cuando la FAZ tiene
    # poco contraste local frente al tejido circundante, aunque el resto de
    # la imagen esté bien expuesta- se reintenta una vez con más suavizado
    # (más peso a la regularización de curvatura, fuerza a fusionar las
    # motas). Solo se usa como reintento tras un fallo, no por defecto, para
    # no perder precisión de contorno en imágenes que ya funcionan bien.
    ac_reintentar_con_mas_suavizado: bool = True
    ac_smoothing_reintento: int = 3

    # Estiramiento de contraste LOCAL: calcula percentiles solo dentro de la
    # zona de búsqueda de la FAZ (no de toda la imagen) y estira con eso.
    # Complementa a normalizar_contraste (que es global): ayuda cuando el
    # contraste FAZ/tejido es bajo específicamente en una imagen, aunque su
    # brillo global sea normal.
    contraste_local_faz: bool = True
    contraste_local_percentil_bajo: float = 1.0
    contraste_local_percentil_alto: float = 99.0

    faz_umbral_fraccion: float = 0.70

    guardar_resultados: bool = True

    # ── Detección de fóvea ──
    # "fijo"      -> centro geométrico de la imagen (ancho/2, alto/2), sin
    #                buscar nada. En OCTA la adquisición ya centra la fóvea
    #                por el punto de fijación del paciente.
    # "refinado"  -> busca el píxel más oscuro (tras suavizado), pero solo
    #                dentro de una ventana PEQUEÑA alrededor del centro
    #                (fovea_refino_frac). Corrige un pequeño descentrado del
    #                escaneo sin arriesgarse a engancharse a una sombra u
    #                otra zona oscura lejana. MODO POR DEFECTO.
    # "auto"      -> búsqueda en una ventana grande (center_search_frac).
    #                Puede irse a zonas oscuras no relacionadas con la fóvea
    #                (sombras, cruces de vasos grandes); se mantiene por
    #                compatibilidad pero no es el recomendado.
    fovea_modo: str = "refinado"
    center_search_frac: float = 0.5     # solo si fovea_modo="auto"
    fovea_refino_frac: float = 0.15     # solo si fovea_modo="refinado"
    fovea_blur_sigma: float = 15.0


# ────────────────────────────────────────────────────────────
#  UTILIDADES DE IMAGEN
# ────────────────────────────────────────────────────────────
def _a_8bit_gris(raw: np.ndarray) -> np.ndarray:
    if raw.ndim == 3:
        raw = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    if raw.dtype != np.uint8:
        raw = cv2.normalize(raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return raw


def normalizar_contraste(gray: np.ndarray, p_low: float, p_high: float) -> np.ndarray:
    """
    Estiramiento de contraste ROBUSTO por percentiles: lleva los percentiles
    p_low/p_high de intensidad de la imagen a 0/255.

    Corrige diferencias de exposición o contraste ENTRE imágenes del mismo
    lote (p. ej. una imagen que sale sistemáticamente más oscura o con menos
    rango dinámico que el resto) sin las cuales el Active Contour y el
    fallback de umbral fallan: ambos comparan intensidades dentro de la
    propia imagen, así que si el "negro" de una imagen concreta no es tan
    negro como en las demás, la FAZ no destaca lo suficiente y el contorno
    no converge (o el umbral local, calculado como fracción de la media
    local, sale mal calibrado).

    Se usan percentiles (por defecto 1/99) en vez de min/max para no dejar
    que un puñado de píxeles extremos (ruido puntual, artefacto de borde)
    distorsione el estiramiento.
    """
    lo = np.percentile(gray, p_low)
    hi = np.percentile(gray, p_high)
    if hi <= lo:
        return gray.copy()
    stretched = (gray.astype(np.float64) - lo) * (255.0 / (hi - lo))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def normalizar_contraste_local(proc: np.ndarray, mask_roi: np.ndarray,
                                p_low: float, p_high: float) -> np.ndarray:
    """
    Igual que normalizar_contraste(), pero calcula los percentiles SOLO con
    los píxeles dentro de mask_roi (la zona de búsqueda de la FAZ alrededor
    de la fóvea) y estira TODA la imagen con esos percentiles.

    Es el complemento necesario a normalizar_contraste(): esa función corrige
    diferencias de exposición/contraste ENTRE imágenes completas, pero no
    ayuda cuando el problema es que, DENTRO de una imagen concreta, la FAZ
    tiene poca diferencia de intensidad respecto al tejido que la rodea
    (contraste local bajo, aunque el resto de la imagen esté bien expuesto).
    En ese caso ni el contorno activo ni el umbral de respaldo tienen
    suficiente separación para funcionar. Al calcular el estiramiento solo
    con los píxeles de la zona relevante (no de toda la imagen, que puede
    incluir vasos muy brillantes u otras zonas que no aportan información
    sobre el contraste FAZ/tejido), se amplifica específicamente esa
    diferencia local antes de pasarla a ambos métodos de detección.
    """
    valores_roi = proc[mask_roi]
    if valores_roi.size == 0:
        return proc.copy()
    lo = np.percentile(valores_roi, p_low)
    hi = np.percentile(valores_roi, p_high)
    if hi <= lo:
        return proc.copy()
    stretched = (proc.astype(np.float64) - lo) * (255.0 / (hi - lo))
    return np.clip(stretched, 0, 255).astype(np.uint8)


def detectar_fovea_auto(gray: np.ndarray, cfg: Config):
    """
    Localización de la fóvea. Tres modos (ver Config.fovea_modo):
      - "fijo": centro geométrico de la imagen, sin buscar nada.
      - "refinado" (por defecto): busca el píxel más oscuro (tras
        suavizado) dentro de una ventana pequeña alrededor del centro
        (fovea_refino_frac).
      - "auto": búsqueda en una ventana grande (center_search_frac).
    """
    h, w = gray.shape
    cy0, cx0 = h / 2.0, w / 2.0

    if cfg.fovea_modo == "fijo":
        return float(cx0), float(cy0)

    frac = cfg.fovea_refino_frac if cfg.fovea_modo == "refinado" else cfg.center_search_frac

    blurred = gaussian_filter(gray.astype(np.float64), sigma=cfg.fovea_blur_sigma)

    wy = int(h * frac / 2.0)
    wx = int(w * frac / 2.0)
    y0, y1 = max(0, int(cy0 - wy)), min(h, int(cy0 + wy))
    x0, x1 = max(0, int(cx0 - wx)), min(w, int(cx0 + wx))

    sub = blurred[y0:y1, x0:x1]
    idx = np.unravel_index(np.argmin(sub), sub.shape)
    fy, fx = y0 + idx[0], x0 + idx[1]
    return float(fx), float(fy)


# ────────────────────────────────────────────────────────────
#  PREPROCESAMIENTO
# ────────────────────────────────────────────────────────────
def preprocesar(gray: np.ndarray, cfg: Config) -> np.ndarray:
    background = rolling_ball(gray, radius=cfg.rolling_ball_px)
    sub = gray.astype(np.int16) - background.astype(np.int16)
    sub = np.clip(sub, 0, 255).astype(np.uint8)

    clahe = equalize_adapthist(
        sub, kernel_size=cfg.clahe_kernel_size, clip_limit=cfg.clahe_clip_limit
    )
    clahe_u8 = (clahe * 255.0).astype(np.uint8)
    proc = sk_median(clahe_u8, footprint=footprint_disk(1))
    return proc


def preprocesar_faz(gray: np.ndarray, cfg: Config) -> np.ndarray:
    """Sin CLAHE: evita que el ruido de contraste local atasque el
    contorno activo dentro de la FAZ (ver notas en octa_faz_analysis.py)."""
    background = rolling_ball(gray, radius=cfg.rolling_ball_px)
    sub = gray.astype(np.int16) - background.astype(np.int16)
    sub = np.clip(sub, 0, 255).astype(np.uint8)
    proc_faz = sk_median(sub, footprint=footprint_disk(2))
    return proc_faz


# ────────────────────────────────────────────────────────────
#  SEGMENTACIÓN DE VASOS
# ────────────────────────────────────────────────────────────
def segmentar_vasos_umbral(proc: np.ndarray, cfg: Config) -> np.ndarray:
    thresh_func = UMBRAL_FUNCS[cfg.metodo_umbral.lower()]
    t = thresh_func(proc)
    mask = proc > t
    mask = binary_opening(mask, footprint=footprint_disk(cfg.opening_radius_px))
    return mask


def segmentar_vasos_vesselness(proc: np.ndarray, cfg: Config) -> np.ndarray:
    img_float = proc.astype(np.float64) / 255.0
    filtro = frangi if cfg.metodo_vasos == "frangi" else sato
    resp = filtro(img_float, sigmas=cfg.vesselness_sigmas, black_ridges=False)

    low = np.percentile(resp, cfg.vesselness_hyst_low_percentil)
    high = np.percentile(resp, cfg.vesselness_hyst_high_percentil)
    mask = apply_hysteresis_threshold(resp, low, high)

    mask = remove_small_objects(mask, max_size=cfg.vesselness_min_object_px)
    mask = binary_opening(mask, footprint=footprint_disk(cfg.opening_radius_px))
    return mask


def segmentar_vasos(proc: np.ndarray, cfg: Config) -> np.ndarray:
    if cfg.metodo_vasos == "umbral":
        return segmentar_vasos_umbral(proc, cfg)
    elif cfg.metodo_vasos in ("frangi", "sato"):
        return segmentar_vasos_vesselness(proc, cfg)
    else:
        raise ValueError(f"metodo_vasos desconocido: {cfg.metodo_vasos!r}")


def calcular_densidad_total(mask: np.ndarray) -> float:
    return mask.mean() * 100.0


# ────────────────────────────────────────────────────────────
#  DETECCIÓN DE FAZ (con las mejoras: prioriza candidato que contiene
#  la fóvea, y opción de búsqueda sin límite de círculo)
# ────────────────────────────────────────────────────────────
def _buscar_candidatos(mask, faz_min_px2, faz_max_px2, circ_min):
    mask_u8 = (mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    candidatos = []
    for c in contours:
        area_px = cv2.contourArea(c)
        if area_px < faz_min_px2 or area_px > faz_max_px2:
            continue
        perim_px = cv2.arcLength(c, True)
        if perim_px <= 0:
            continue
        circ = min(1.0, 4 * np.pi * area_px / (perim_px ** 2))
        if circ < circ_min:
            continue
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        candidatos.append({
            "contour": c, "area_px": area_px, "perim_px": perim_px, "circ": circ,
            "cx": M["m10"] / M["m00"], "cy": M["m01"] / M["m00"],
        })
    return candidatos


def _empaquetar(cand, cfg):
    px2_por_mm2 = 1e6 / (cfg.escala_um_px ** 2)
    return {
        "encontrada": True,
        "area_mm2": cand["area_px"] / px2_por_mm2,
        "perim_mm": cand["perim_px"] * cfg.escala_um_px / 1000.0,
        "circ": cand["circ"],
        "contour": cand["contour"],
    }


def _contiene_fovea(contour, fx: float, fy: float) -> bool:
    return cv2.pointPolygonTest(contour, (float(fx), float(fy)), False) >= 0


def _elegir_candidato(candidatos: list, fx: float, fy: float,
                       criterio_secundario: str):
    if not candidatos:
        return None
    contienen = [c for c in candidatos if _contiene_fovea(c["contour"], fx, fy)]
    pool = contienen if contienen else candidatos
    if criterio_secundario == "area":
        return max(pool, key=lambda c: c["area_px"])
    return min(pool, key=lambda c: (c["cx"] - fx) ** 2 + (c["cy"] - fy) ** 2)


_NO_ENCONTRADA = {"encontrada": False, "area_mm2": 0.0, "perim_mm": 0.0,
                   "circ": 0.0, "contour": None}


def detectar_faz_active_contour(proc, fx, fy, r_faz_px, cfg, faz_min_px2, faz_max_px2):
    def _evolucionar(smoothing):
        radio_inicial_px = cfg.ac_radio_inicial_um / cfg.escala_um_px
        init_ls = np.zeros(proc.shape, dtype=bool)
        rr, cc = draw_disk((fy, fx), radio_inicial_px, shape=proc.shape)
        init_ls[rr, cc] = True

        img_float = proc.astype(np.float64) / 255.0
        evolved = morphological_chan_vese(
            img_float, num_iter=cfg.ac_num_iter, init_level_set=init_ls,
            smoothing=smoothing, lambda1=cfg.ac_lambda1, lambda2=cfg.ac_lambda2,
        ).astype(bool)

        mask_busqueda = np.zeros(proc.shape, dtype=bool)
        rr2, cc2 = draw_disk((fy, fx), r_faz_px, shape=proc.shape)
        mask_busqueda[rr2, cc2] = True
        evolved &= mask_busqueda
        return evolved

    evolved = _evolucionar(cfg.ac_smoothing)
    candidatos = _buscar_candidatos(evolved, faz_min_px2, faz_max_px2, cfg.faz_circularidad_min)
    elegido = _elegir_candidato(candidatos, fx, fy, criterio_secundario="distancia")
    reintento_usado = False

    if elegido is None and cfg.ac_reintentar_con_mas_suavizado \
            and cfg.ac_smoothing_reintento != cfg.ac_smoothing:
        evolved = _evolucionar(cfg.ac_smoothing_reintento)
        candidatos = _buscar_candidatos(evolved, faz_min_px2, faz_max_px2, cfg.faz_circularidad_min)
        elegido = _elegir_candidato(candidatos, fx, fy, criterio_secundario="distancia")
        reintento_usado = elegido is not None

    if elegido is None:
        return dict(_NO_ENCONTRADA)
    resultado = _empaquetar(elegido, cfg)
    resultado["reintento_suavizado"] = reintento_usado
    return resultado


def detectar_faz_fallback(proc, fx, fy, r_faz_px, cfg, faz_min_px2, faz_max_px2):
    mask_busqueda = np.zeros(proc.shape, dtype=bool)
    rr, cc = draw_disk((fy, fx), r_faz_px, shape=proc.shape)
    mask_busqueda[rr, cc] = True

    media_local = proc[mask_busqueda].mean()
    umbral = media_local * cfg.faz_umbral_fraccion

    mask_faz = (proc < umbral) & mask_busqueda
    mask_faz = binary_opening(mask_faz, footprint=footprint_disk(cfg.opening_radius_px))

    candidatos = _buscar_candidatos(mask_faz, faz_min_px2, faz_max_px2, cfg.faz_circularidad_min)
    elegido = _elegir_candidato(candidatos, fx, fy, criterio_secundario="area")
    if elegido is None:
        return dict(_NO_ENCONTRADA)
    return _empaquetar(elegido, cfg)


# ────────────────────────────────────────────────────────────
#  OVERLAY Y MÁSCARAS
# ────────────────────────────────────────────────────────────
def generar_overlay(gray, fx, fy, r_faz_px, faz_result, mostrar_circulo_busqueda: bool):
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    centro = (int(round(fx)), int(round(fy)))
    if mostrar_circulo_busqueda:
        cv2.circle(overlay, centro, int(round(r_faz_px)), (255, 220, 0), 1)
    if faz_result["encontrada"] and faz_result["contour"] is not None:
        cv2.drawContours(overlay, [faz_result["contour"]], -1, (80, 80, 255), 2)
    cv2.circle(overlay, centro, 5, (0, 255, 0), -1)
    return overlay


def generar_mascara_faz(shape, faz_result):
    mask = np.zeros(shape, dtype=np.uint8)
    if faz_result["encontrada"] and faz_result["contour"] is not None:
        cv2.drawContours(mask, [faz_result["contour"]], -1, 255, thickness=cv2.FILLED)
    return mask


# ────────────────────────────────────────────────────────────
#  PROCESAMIENTO DE UNA IMAGEN
#  Devuelve (fila_resultado, mask_vasos, mask_faz) para poder usar las
#  máscaras directamente en el cálculo de Dice/Jaccard sin releer disco.
# ────────────────────────────────────────────────────────────
def procesar_imagen(ruta_imagen: str, cfg: Config, outdir_grupo: str, grupo: str):
    nombre = os.path.basename(ruta_imagen)
    nombre_base = os.path.splitext(nombre)[0]

    raw = cv2.imread(ruta_imagen, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
    if raw is None:
        raise FileNotFoundError(f"No se pudo leer la imagen: {ruta_imagen}")
    gray = _a_8bit_gris(raw)

    if cfg.normalizar_contraste:
        gray = normalizar_contraste(gray, cfg.contraste_percentil_bajo, cfg.contraste_percentil_alto)

    ancho_px = gray.shape[1]
    if cfg.escala_um_px is not None:
        escala_efectiva = cfg.escala_um_px
    else:
        escala_efectiva = (cfg.fov_mm * 1000.0) / ancho_px
    cfg = dc_replace(cfg, escala_um_px=escala_efectiva)

    fx, fy = detectar_fovea_auto(gray, cfg)

    if cfg.faz_sin_limite_circulo:
        r_faz_px = float(np.hypot(*gray.shape))
    else:
        r_faz_px = cfg.faz_radio_busqueda_um / cfg.escala_um_px

    proc = preprocesar(gray, cfg)
    mask_vasos = segmentar_vasos(proc, cfg)
    dens_total = calcular_densidad_total(mask_vasos)

    proc_faz = preprocesar_faz(gray, cfg)

    if cfg.contraste_local_faz:
        mask_busqueda_faz = np.zeros(proc_faz.shape, dtype=bool)
        rr_b, cc_b = draw_disk((fy, fx), r_faz_px, shape=proc_faz.shape)
        mask_busqueda_faz[rr_b, cc_b] = True
        proc_faz = normalizar_contraste_local(
            proc_faz, mask_busqueda_faz,
            cfg.contraste_local_percentil_bajo, cfg.contraste_local_percentil_alto
        )

    px2_por_mm2 = 1e6 / (cfg.escala_um_px ** 2)
    faz_min_px2 = cfg.faz_min_area_mm2 * px2_por_mm2
    faz_max_px2 = cfg.faz_max_area_mm2 * px2_por_mm2

    faz_result = None
    metodo_usado = None
    if cfg.usar_active_contour:
        faz_result = detectar_faz_active_contour(proc_faz, fx, fy, r_faz_px, cfg, faz_min_px2, faz_max_px2)
        metodo_usado = "Active Contour (Chan-Vese)"
        if faz_result.get("reintento_suavizado"):
            metodo_usado += " + reintento suavizado"
    if faz_result is None or not faz_result["encontrada"]:
        faz_result = detectar_faz_fallback(proc_faz, fx, fy, r_faz_px, cfg, faz_min_px2, faz_max_px2)
        metodo_usado = "Umbral adaptativo (fallback)"

    m = re.search(r"(\d+)", nombre_base)
    num_imagen = m.group(1) if m else nombre_base

    fila = {
        "Grupo": grupo,
        "N Imagen": num_imagen,
        "Imagen": nombre,
        "Escala (µm/px)": cfg.escala_um_px,
        "Fóvea X (px)": fx,
        "Fóvea Y (px)": fy,
        "Densidad Vascular Total (%)": dens_total,
        "FAZ Método": metodo_usado,
        "FAZ Encontrada": faz_result["encontrada"],
        "FAZ Área (mm²)": faz_result["area_mm2"],
        "FAZ Perímetro (mm)": faz_result["perim_mm"],
        "FAZ Circularidad": faz_result["circ"],
    }

    mask_faz_img = generar_mascara_faz(gray.shape, faz_result) > 0

    if cfg.guardar_resultados and outdir_grupo:
        os.makedirs(outdir_grupo, exist_ok=True)
        cv2.imwrite(os.path.join(outdir_grupo, f"{nombre_base}_vasos.png"),
                    (mask_vasos.astype(np.uint8)) * 255)
        cv2.imwrite(os.path.join(outdir_grupo, f"{nombre_base}_FAZ.png"),
                    (mask_faz_img.astype(np.uint8)) * 255)
        overlay = generar_overlay(gray, fx, fy, r_faz_px, faz_result,
                                   mostrar_circulo_busqueda=not cfg.faz_sin_limite_circulo)
        cv2.imwrite(os.path.join(outdir_grupo, f"{nombre_base}_overlay.png"), overlay)

    print(
        f"[{grupo}] {nombre}: densidad total={dens_total:.1f}% | "
        f"FAZ[{metodo_usado}]="
        f"{'%.3f mm² (circ=%.2f)' % (faz_result['area_mm2'], faz_result['circ']) if faz_result['encontrada'] else 'NO encontrada'}"
    )

    return fila, mask_vasos, mask_faz_img


# ────────────────────────────────────────────────────────────
#  DICE / JACCARD
# ────────────────────────────────────────────────────────────
def dice_jaccard(mask_ref: np.ndarray, mask_comp: np.ndarray):
    if mask_ref.shape != mask_comp.shape:
        mask_comp = cv2.resize(
            mask_comp.astype(np.uint8), (mask_ref.shape[1], mask_ref.shape[0]),
            interpolation=cv2.INTER_NEAREST
        ).astype(bool)

    inter = np.logical_and(mask_ref, mask_comp).sum()
    union = np.logical_or(mask_ref, mask_comp).sum()
    area_ref = int(mask_ref.sum())
    area_comp = int(mask_comp.sum())

    if area_ref == 0 and area_comp == 0:
        dice, jaccard = 1.0, 1.0
    else:
        dice = (2.0 * inter) / (area_ref + area_comp) if (area_ref + area_comp) > 0 else 0.0
        jaccard = (inter / union) if union > 0 else 0.0

    return dice, jaccard, area_ref, area_comp, int(inter), int(union)


def detectar_artefacto_franjas(mask_ref: np.ndarray, mask_comp: np.ndarray,
                                ancho_min_px: int = 25, aspecto_min: float = 4.0) -> np.ndarray:
    """
    Detecta píxeles "inventados" (presentes en mask_comp pero no en mask_ref)
    que forman componentes alargados y aproximadamente horizontales — la
    firma geométrica de artefactos de movimiento/escaneo en la imagen de
    ENTRADA (rayas horizontales de ruido), no de una diferencia real de
    segmentación entre algoritmos.

    Devuelve una máscara booleana con esos píxeles, para poder excluirlos
    del cálculo de Dice/Jaccard (ver dice_jaccard_ajustado).

    NOTA: es una heurística geométrica (ancho de la caja envolvente y
    relación ancho/alto), no una detección de la raya en la imagen original.
    Con los valores por defecto detecta específicamente tramos rectos de
    al menos 25 px de ancho y al menos 4x más anchos que altos; si tu OCTA
    tiene vasos grandes muy horizontales, revisa los resultados con la
    imagen de diferencia antes de confiar ciegamente en el ajuste.
    """
    solo_comp = mask_ref.astype(bool) ^ mask_comp.astype(bool)
    solo_comp = solo_comp & mask_comp.astype(bool)  # solo lo "inventado", no lo "perdido"

    lab, n = label(solo_comp)
    artefacto = np.zeros_like(solo_comp)
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        if len(ys) == 0:
            continue
        h = ys.max() - ys.min() + 1
        w = xs.max() - xs.min() + 1
        if w >= ancho_min_px and (w / max(1, h)) >= aspecto_min:
            artefacto[ys, xs] = True
    return artefacto


def dice_jaccard_ajustado(mask_ref: np.ndarray, mask_comp: np.ndarray, mask_artefacto: np.ndarray):
    """Igual que dice_jaccard, pero excluyendo del cálculo los píxeles
    marcados como artefacto (no cuentan ni como acierto ni como error)."""
    area_ref = int(mask_ref.sum())
    area_comp_ajustada = int((mask_comp & ~mask_artefacto).sum())
    inter = int(np.logical_and(mask_ref, mask_comp & ~mask_artefacto).sum())
    union = int(np.logical_or(mask_ref, mask_comp & ~mask_artefacto).sum())

    if area_ref == 0 and area_comp_ajustada == 0:
        return 1.0, 1.0
    dice = (2.0 * inter) / (area_ref + area_comp_ajustada) if (area_ref + area_comp_ajustada) > 0 else 0.0
    jaccard = (inter / union) if union > 0 else 0.0
    return dice, jaccard


def generar_imagen_diferencia(mask_ref: np.ndarray, mask_comp: np.ndarray) -> np.ndarray:
    if mask_ref.shape != mask_comp.shape:
        mask_comp = cv2.resize(
            mask_comp.astype(np.uint8), (mask_ref.shape[1], mask_ref.shape[0]),
            interpolation=cv2.INTER_NEAREST
        ).astype(bool)

    h, w = mask_ref.shape
    diff = np.zeros((h, w, 3), dtype=np.uint8)
    coincide = mask_ref & mask_comp
    solo_ref = mask_ref & ~mask_comp
    solo_comp = ~mask_ref & mask_comp
    diff[coincide] = (0, 200, 0)     # verde
    diff[solo_ref] = (0, 0, 220)     # rojo  (perdido)
    diff[solo_comp] = (220, 120, 0)  # azul  (inventado)
    return diff


# ────────────────────────────────────────────────────────────
#  BATCH POR GRUPOS + DICE/JACCARD EN MEMORIA
# ────────────────────────────────────────────────────────────
def procesar_todo(base_path: str, grupos: Tuple[str, ...], cfg: Config, outdir: str,
                   referencia: str, grupos_comparar: Tuple[str, ...],
                   guardar_diff: bool, pares_adicionales: Tuple[Tuple[str, str], ...] = ()):
    filas_resultados = []
    # mascaras[grupo][num_imagen] = {"vasos": mask, "faz": mask}
    mascaras = {g: {} for g in grupos}

    for grupo in grupos:
        carpeta_grupo = os.path.join(base_path, grupo)
        if not os.path.isdir(carpeta_grupo):
            print(f"AVISO: no existe la carpeta '{carpeta_grupo}', se omite.")
            continue

        outdir_grupo = os.path.join(outdir, grupo)
        archivos = sorted(
            f for f in os.listdir(carpeta_grupo)
            if os.path.splitext(f)[1].lower() in EXTENSIONES_VALIDAS
        )
        if not archivos:
            print(f"AVISO: no se encontraron imágenes válidas en '{carpeta_grupo}'.")
            continue

        print(f"\n── Procesando grupo '{grupo}' ({len(archivos)} imágenes) ──")
        for nombre in archivos:
            ruta = os.path.join(carpeta_grupo, nombre)
            try:
                fila, mask_vasos, mask_faz = procesar_imagen(ruta, cfg, outdir_grupo, grupo)
            except Exception as e:
                print(f"  ERROR procesando {nombre} en '{grupo}': {e}")
                continue
            filas_resultados.append(fila)
            mascaras[grupo][fila["N Imagen"]] = {"vasos": mask_vasos, "faz": mask_faz}

    df_resultados = pd.DataFrame(filas_resultados)

    # ── Dice / Jaccard en memoria ──
    filas_dj = []
    outdir_diff = os.path.join(outdir, "comparacion_dice_jaccard") if guardar_diff else None

    def _comparar_par(grupo_ref: str, grupo_comp: str):
        for num, ref_masks in mascaras.get(grupo_ref, {}).items():
            if num not in mascaras.get(grupo_comp, {}):
                print(f"  AVISO: no hay máscaras para nº {num} en '{grupo_comp}', se omite en Dice/Jaccard.")
                continue
            comp_masks = mascaras[grupo_comp][num]

            for tipo in ("vasos", "faz"):
                mask_ref = ref_masks[tipo]
                mask_comp = comp_masks[tipo]
                dice, jacc, area_ref, area_comp, inter, union = dice_jaccard(mask_ref, mask_comp)

                mask_artefacto = detectar_artefacto_franjas(mask_ref, mask_comp)
                px_artefacto = int(mask_artefacto.sum())
                if px_artefacto > 0:
                    dice_adj, jacc_adj = dice_jaccard_ajustado(mask_ref, mask_comp, mask_artefacto)
                else:
                    dice_adj, jacc_adj = dice, jacc

                filas_dj.append({
                    "N Imagen": num,
                    "Tipo Máscara": "vasos" if tipo == "vasos" else "FAZ",
                    "Grupo Comparado": grupo_comp,
                    "Referencia": grupo_ref,
                    "Dice": dice,
                    "Jaccard (IoU)": jacc,
                    "Dice ajustado (excl. franjas)": dice_adj,
                    "Jaccard ajustado (excl. franjas)": jacc_adj,
                    "Px excluidos (franjas artefacto)": px_artefacto,
                    f"Área {grupo_ref} (px)": area_ref,
                    f"Área {grupo_comp} (px)": area_comp,
                    "Intersección (px)": inter,
                    "Unión (px)": union,
                })

                if outdir_diff:
                    sub = os.path.join(outdir_diff, f"{grupo_comp}_vs_{grupo_ref}", tipo)
                    os.makedirs(sub, exist_ok=True)
                    diff_img = generar_imagen_diferencia(mask_ref, mask_comp)
                    cv2.imwrite(os.path.join(sub, f"{num}_{tipo}_diff_vs_{grupo_ref}.png"), diff_img)

                print(f"  [Dice/Jaccard] {tipo} nº {num} — {grupo_comp} vs {grupo_ref}: "
                      f"Dice={dice:.3f} Jaccard={jacc:.3f}")

    for grupo in grupos_comparar:
        _comparar_par(referencia, grupo)

    for grupo_a, grupo_b in pares_adicionales:
        if grupo_a not in grupos or grupo_b not in grupos:
            print(f"AVISO: par adicional '{grupo_a}' vs '{grupo_b}' se omite "
                  f"(alguno de los dos no está en --grupos).")
            continue
        print(f"\n── Comparación adicional: '{grupo_b}' vs '{grupo_a}' ──")
        _comparar_par(grupo_a, grupo_b)

    df_dice_jaccard = pd.DataFrame(filas_dj)
    return df_resultados, df_dice_jaccard


def construir_tabla_comparativa(df: pd.DataFrame, grupos: Tuple[str, ...]) -> pd.DataFrame:
    if df.empty:
        return df
    piv_dens = df.pivot_table(index="N Imagen", columns="Grupo",
                               values="Densidad Vascular Total (%)", aggfunc="first")
    piv_faz_area = df.pivot_table(index="N Imagen", columns="Grupo",
                                   values="FAZ Área (mm²)", aggfunc="first")

    piv_dens = piv_dens.reindex(columns=[g for g in grupos if g in piv_dens.columns])
    piv_faz_area = piv_faz_area.reindex(columns=[g for g in grupos if g in piv_faz_area.columns])

    piv_dens.columns = [f"Densidad Total (%) - {c}" for c in piv_dens.columns]
    piv_faz_area.columns = [f"FAZ Área (mm²) - {c}" for c in piv_faz_area.columns]

    comparativa = piv_dens.join(piv_faz_area).reset_index().sort_values("N Imagen")
    return comparativa


# ────────────────────────────────────────────────────────────
#  CLI
# ────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="OCTA - Densidad Total + FAZ + Dice/Jaccard por grupos, todo en un Excel"
    )
    parser.add_argument("--base-path", default=BASE_PATH,
                         help="Carpeta que contiene las subcarpetas de grupo")
    parser.add_argument("--grupos", default=",".join(GRUPOS),
                         help=f"Subcarpetas de grupo, separadas por comas (por defecto '{','.join(GRUPOS)}')")
    parser.add_argument("--referencia", default=GRUPO_REFERENCIA,
                         help=f"Grupo de referencia/ground truth para Dice-Jaccard (por defecto '{GRUPO_REFERENCIA}')")
    parser.add_argument("--comparar", default=",".join(GRUPOS_A_COMPARAR),
                         help=f"Grupos a comparar contra la referencia (por defecto '{','.join(GRUPOS_A_COMPARAR)}')")
    parser.add_argument("--pares-extra",
                         default=",".join(f"{a}:{b}" for a, b in PARES_ADICIONALES),
                         help="Comparaciones adicionales Dice/Jaccard entre dos grupos que NO "
                              "son la referencia, como 'grupoA:grupoB' separados por comas "
                              f"(por defecto '{','.join(f'{a}:{b}' for a, b in PARES_ADICIONALES)}'). "
                              "Usa una cadena vacía '' para no calcular ninguno.")
    parser.add_argument("--outdir", default=None,
                         help="Carpeta de salida (por defecto <base-path>/resultados_octa)")
    parser.add_argument("--scale", type=float, default=None,
                         help="Escala µm/pixel (si se omite, se calcula automáticamente)")
    parser.add_argument("--fov", type=float, default=6.0)
    parser.add_argument("--metodo-vasos", default="sato", choices=["umbral", "frangi", "sato"])
    parser.add_argument("--umbral", default="otsu", choices=list(UMBRAL_FUNCS.keys()))
    parser.add_argument("--no-overlays", action="store_true",
                         help="No guardar overlays/máscaras individuales (solo el Excel)")
    parser.add_argument("--no-normalizar-contraste", action="store_true",
                         help="No aplicar el estiramiento de contraste por percentiles "
                              "(por defecto SÍ se aplica, corrige imágenes sueltas del "
                              "lote que salen más oscuras/con menos contraste)")
    parser.add_argument("--contraste-percentiles", default="1.0,99.0",
                         help="Percentiles bajo,alto para el estiramiento de contraste "
                              "(por defecto '1.0,99.0')")
    parser.add_argument("--no-diff-images", action="store_true",
                         help="No generar las imágenes de diferencia verde/rojo/azul del Dice/Jaccard")
    parser.add_argument("--no-active-contour", action="store_true")
    parser.add_argument("--faz-max-area", type=float, default=4.0)
    parser.add_argument("--faz-radio-busqueda", type=float, default=2500.0)
    parser.add_argument("--faz-sin-limite", action="store_true",
                         help="No recortar la FAZ a ningún círculo de búsqueda")
    parser.add_argument("--no-contraste-local-faz", action="store_true",
                         help="No aplicar el estiramiento de contraste local dentro de la "
                              "zona de búsqueda de la FAZ (por defecto SÍ se aplica)")
    parser.add_argument("--no-reintento-suavizado", action="store_true",
                         help="No reintentar con más suavizado cuando el contorno activo "
                              "se fragmenta (por defecto SÍ se reintenta)")
    parser.add_argument("--fovea-modo", default="refinado",
                         choices=["fijo", "refinado", "auto"],
                         help="Cómo localizar la fóvea: 'refinado' (por defecto) = "
                              "busca el punto más oscuro cerca del centro geométrico "
                              "(corrige pequeños descentrados sin irse a sombras "
                              "lejanas); 'fijo' = siempre el centro geométrico, sin "
                              "buscar nada; 'auto' = búsqueda en ventana grande "
                              "(puede irse a sombras lejanas)")
    args = parser.parse_args()

    base_path = args.base_path
    grupos = tuple(g.strip() for g in args.grupos.split(",") if g.strip())
    grupos_comparar = tuple(g.strip() for g in args.comparar.split(",") if g.strip())
    outdir = args.outdir or os.path.join(base_path, "resultados_octa")
    p_lo, p_hi = (float(x.strip()) for x in args.contraste_percentiles.split(","))

    pares_adicionales = []
    for par in args.pares_extra.split(","):
        par = par.strip()
        if not par:
            continue
        if ":" not in par:
            print(f"AVISO: '--pares-extra' ignorando '{par}' (formato esperado 'grupoA:grupoB').")
            continue
        a, b = (x.strip() for x in par.split(":", 1))
        pares_adicionales.append((a, b))
    pares_adicionales = tuple(pares_adicionales)

    if not os.path.isdir(base_path):
        print(f"ERROR: la carpeta base no existe: {base_path}")
        print("Edita la variable BASE_PATH al principio del script, o usa --base-path.")
        return

    cfg = Config(
        escala_um_px=args.scale,
        fov_mm=args.fov,
        normalizar_contraste=not args.no_normalizar_contraste,
        contraste_percentil_bajo=p_lo,
        contraste_percentil_alto=p_hi,
        metodo_vasos=args.metodo_vasos,
        metodo_umbral=args.umbral,
        guardar_resultados=not args.no_overlays,
        usar_active_contour=not args.no_active_contour,
        faz_max_area_mm2=args.faz_max_area,
        faz_radio_busqueda_um=args.faz_radio_busqueda,
        faz_sin_limite_circulo=args.faz_sin_limite,
        contraste_local_faz=not args.no_contraste_local_faz,
        ac_reintentar_con_mas_suavizado=not args.no_reintento_suavizado,
        fovea_modo=args.fovea_modo,
    )

    os.makedirs(outdir, exist_ok=True)

    df_resultados, df_dice_jaccard = procesar_todo(
        base_path, grupos, cfg, outdir, args.referencia, grupos_comparar,
        guardar_diff=not args.no_diff_images,
        pares_adicionales=pares_adicionales,
    )

    if df_resultados.empty:
        print("\nNo se generaron resultados.")
        return

    comparativa = construir_tabla_comparativa(df_resultados, grupos)

    excel_path = os.path.join(outdir, "OCTA_Analisis_Completo.xlsx")
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        df_resultados.sort_values(["Grupo", "N Imagen"]).to_excel(
            writer, sheet_name="Resultados", index=False)

        if not comparativa.empty:
            comparativa.to_excel(writer, sheet_name="Comparativa", index=False)

        if not df_dice_jaccard.empty:
            df_dice_jaccard.sort_values(["Tipo Máscara", "Referencia", "Grupo Comparado", "N Imagen"]).to_excel(
                writer, sheet_name="Dice_Jaccard", index=False)

            resumen = (
                df_dice_jaccard.groupby(["Tipo Máscara", "Referencia", "Grupo Comparado"])[
                    ["Dice", "Jaccard (IoU)", "Dice ajustado (excl. franjas)",
                     "Jaccard ajustado (excl. franjas)", "Px excluidos (franjas artefacto)"]
                ].agg(["mean", "std", "min", "max"])
            )
            resumen.to_excel(writer, sheet_name="Resumen")

    print(f"\nTodo listo. Resultados guardados en: {excel_path}")
    print(f"Máscaras/overlays en subcarpetas dentro de: {outdir}")
    if not args.no_diff_images:
        print(f"Imágenes de diferencia Dice/Jaccard en: {os.path.join(outdir, 'comparacion_dice_jaccard')}")

    if not df_dice_jaccard.empty:
        print("\nResumen (media Dice / Jaccard por tipo y grupo):")
        print(df_dice_jaccard.groupby(["Tipo Máscara", "Referencia", "Grupo Comparado"])[
            ["Dice", "Jaccard (IoU)", "Dice ajustado (excl. franjas)", "Jaccard ajustado (excl. franjas)"]
        ].mean())


if __name__ == "__main__":
    main()
