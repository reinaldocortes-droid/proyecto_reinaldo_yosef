"""Modelado simbólico del acondicionador TL084 (SymPy) y conversión ADC (NumPy).

Deriva exactamente la función de transferencia directa e inversa del circuito
sumador-atenuador con amplificador operacional TL084 y provee funciones
vectorizadas para convertir cuentas ADC de 10 bits y pulsos INT0 a unidades
físicas de ingeniería.
"""

from __future__ import annotations

import numpy as np
import sympy as sp

# --- Constantes del hardware (Arduino UNO + TL084 + LM35 + Caudalímetro) ---
V_REF_ADC: float = 5.0          # Voltaje de referencia del ADC [V]
ADC_MAX_CUENTAS: int = 1023     # Resolución 10 bits (2^10 - 1)

# Resistencias del sumador-atenuador inversor TL084 [Ohmios]
R_IN_OHM: float = 1_600_000.0   # 1.6 MOhm (entrada AC de red)
R_OFF_OHM: float = 20_000.0     # 20 kOhm (entrada de offset V_ref = -5 V)
R_F_OHM: float = 10_000.0       # 10 kOhm (realimentación)
V_REF_OFF: float = -5.0         # Tensión de desplazamiento DC [V]

# Sensores auxiliares
LM35_ESCALA_C_POR_V: float = 100.0  # 10 mV/°C -> 100 °C/V
CAUDAL_FACTOR_K: float = 7.5        # Pulsos/s por cada L/min (estándar YF-S201)


def derivar_circuito_tl084(
    r_in: float = R_IN_OHM,
    r_off: float = R_OFF_OHM,
    r_f: float = R_F_OHM,
    v_ref_off: float = V_REF_OFF,
) -> dict[str, object]:
    """Deriva simbólicamente con SymPy la ecuación directa e inversa del TL084.

    Por Ley de Corrientes de Kirchhoff (LCK) en el nodo inversor (tierra virtual):
        V_red / R_in + V_ref / R_off + V_adc / R_f = 0

    Retorna un diccionario con las expresiones simbólicas y los parámetros
    numéricos exactos (ganancia, offset DC y rango de tensión soportado).
    """
    v_red, v_adc, sym_rin, sym_roff, sym_rf, sym_vref = sp.symbols(
        "V_red V_adc R_in R_off R_f V_ref"
    )

    # Ecuación nodal del sumador inversor ideal
    eq_lck = sp.Eq(v_red / sym_rin + sym_vref / sym_roff + v_adc / sym_rf, 0)

    # Solución simbólica directa V_adc(V_red) e inversa V_red(V_adc)
    expr_v_adc = sp.simplify(sp.solve(eq_lck, v_adc)[0])
    expr_v_red = sp.simplify(sp.solve(eq_lck, v_red)[0])

    # Evaluación numérica con los valores de diseño
    valores = {
        sym_rin: sp.Rational(int(r_in)),
        sym_roff: sp.Rational(int(r_off)),
        sym_rf: sp.Rational(int(r_f)),
        sym_vref: sp.nsimplify(v_ref_off),
    }

    expr_v_adc_num = sp.simplify(expr_v_adc.subs(valores))
    expr_v_red_num = sp.simplify(expr_v_red.subs(valores))

    offset_dc = float(expr_v_adc_num.subs(v_red, 0))
    ganancia_directa = float(sp.diff(expr_v_adc_num, v_red))
    ganancia_inversa = float(sp.diff(expr_v_red_num, v_adc))

    v_red_en_0v = float(expr_v_red_num.subs(v_adc, 0))
    v_red_en_5v = float(expr_v_red_num.subs(v_adc, V_REF_ADC))

    return {
        "eq_lck": eq_lck,
        "expr_v_adc": expr_v_adc,
        "expr_v_red": expr_v_red,
        "expr_v_adc_num": expr_v_adc_num,
        "expr_v_red_num": expr_v_red_num,
        "offset_dc_v": offset_dc,
        "ganancia_directa": ganancia_directa,
        "ganancia_inversa": ganancia_inversa,
        "v_red_max_pico_v": max(abs(v_red_en_0v), abs(v_red_en_5v)),
    }


# Parámetros numéricos precalculados desde SymPy al importar el módulo
_MODELO_TL084 = derivar_circuito_tl084()
OFFSET_DC_V: float = float(_MODELO_TL084["offset_dc_v"])
GANANCIA_DIRECTA: float = float(_MODELO_TL084["ganancia_directa"])
GANANCIA_INVERSA: float = float(_MODELO_TL084["ganancia_inversa"])


def adc_a_voltaje_adc(cuentas: np.ndarray | float) -> np.ndarray | float:
    """Convierte cuentas ADC (0..1023) a tensión en el pin analógico [0..5 V]."""
    return np.asarray(cuentas, dtype=float) * (V_REF_ADC / ADC_MAX_CUENTAS)


def adc_a_voltaje_red(cuentas: np.ndarray | float) -> np.ndarray:
    """Reconstruye la tensión real de red [V] a partir de cuentas ADC (A0)."""
    v_adc = adc_a_voltaje_adc(cuentas)
    return GANANCIA_INVERSA * (v_adc - OFFSET_DC_V)


def voltaje_red_a_adc(v_red: np.ndarray | float) -> np.ndarray:
    """Modelo directo: convierte tensión de red [V] a cuentas ADC (0..1023).

    Útil para el emulador UART (scripts/emulador_planta.py) y pruebas unitarias.
    """
    v_adc = OFFSET_DC_V + GANANCIA_DIRECTA * np.asarray(v_red, dtype=float)
    cuentas = np.rint(v_adc * (ADC_MAX_CUENTAS / V_REF_ADC))
    return np.clip(cuentas, 0, ADC_MAX_CUENTAS).astype(int)


def adc_a_temperatura_lm35(cuentas: np.ndarray | float) -> np.ndarray:
    """Convierte cuentas ADC del sensor LM35 (A1) a grados Celsius [°C]."""
    v_adc = adc_a_voltaje_adc(cuentas)
    return v_adc * LM35_ESCALA_C_POR_V


def temperatura_lm35_a_adc(temp_c: np.ndarray | float) -> np.ndarray:
    """Modelo directo: convierte temperatura [°C] a cuentas ADC del LM35."""
    v_adc = np.asarray(temp_c, dtype=float) / LM35_ESCALA_C_POR_V
    cuentas = np.rint(v_adc * (ADC_MAX_CUENTAS / V_REF_ADC))
    return np.clip(cuentas, 0, ADC_MAX_CUENTAS).astype(int)


def pulsos_a_caudal_lpm(
    pulsos: np.ndarray | float,
    dt_s: float,
    factor_k: float = CAUDAL_FACTOR_K,
) -> np.ndarray | float:
    """Convierte pulsos acumulados en INT0 durante dt_s segundos a caudal [L/min]."""
    if dt_s <= 0.0:
        raise ValueError(f"dt_s debe ser positivo, se recibió: {dt_s}")
    frecuencia_hz = np.asarray(pulsos, dtype=float) / dt_s
    return frecuencia_hz / factor_k


if __name__ == "__main__":
    modelo = derivar_circuito_tl084()
    print("=== Verificación Simbólica Acondicionador TL084 (SymPy) ===")
    print(f"Ecuación LCK   : {modelo['eq_lck']}")
    print(f"Directa V_adc  : V_adc = {modelo['expr_v_adc']}")
    print(f"Inversa V_red  : V_red = {modelo['expr_v_red']}")
    print(f"Numérica V_adc : V_adc = {modelo['expr_v_adc_num']}")
    print(f"Numérica V_red : V_red = {modelo['expr_v_red_num']}")
    print(
        f"Offset DC      : {modelo['offset_dc_v']:.2f} V | "
        f"Rango AC pico  : +/-{modelo['v_red_max_pico_v']:.1f} V"
    )

    print("\n=== Pruebas de Ida y Vuelta (ADC <-> Unidades Físicas) ===")
    v_prueba = np.array([-311.13, 0.0, 311.13])
    cuentas_ac = voltaje_red_a_adc(v_prueba)
    v_reconstruido = adc_a_voltaje_red(cuentas_ac)
    print(f"V_red original     : {np.round(v_prueba, 2)} V")
    print(f"Cuentas ADC (A0)   : {cuentas_ac}")
    print(f"V_red reconstruido : {np.round(v_reconstruido, 2)} V")

    cuentas_t = temperatura_lm35_a_adc(np.array([25.0, 60.0]))
    print(
        f"LM35 (25°C, 60°C)  : cuentas={cuentas_t} -> "
        f"{np.round(adc_a_temperatura_lm35(cuentas_t), 2)} °C"
    )
    print(f"Caudal (15 pulsos en 0.2 s): {pulsos_a_caudal_lpm(15, 0.2):.2f} L/min")