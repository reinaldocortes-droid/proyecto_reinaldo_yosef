"""Protocolo serial ASCII con verificación de integridad XOR y secuencia de 16 bits.

Formato de trama:
    $EST,<seq>,<t_ms>,<adc_ac>,<adc_temp>,<pulsos>*<CS_HEX>

Donde:
    - seq      : contador modular de 16 bits (0..65535)
    - t_ms     : marca de tiempo del microcontrolador [ms] (>= 0)
    - adc_ac   : lectura cruda ADC del canal A0 (0..1023)
    - adc_temp : lectura cruda ADC del canal A1 / LM35 (0..1023)
    - pulsos   : pulsos acumulados en INT0 desde la trama anterior (>= 0)
    - CS_HEX   : checksum XOR en hexadecimal (2 dígitos) del cuerpo entre '$' y '*'
"""

from __future__ import annotations

ENCABEZADO: str = "EST"
MODULO_SEQ: int = 65536
ADC_MIN: int = 0
ADC_MAX: int = 1023


class TramaInvalida(Exception):
    """Excepción lanzada cuando una trama serial no cumple el protocolo."""


def calcular_checksum(cuerpo: str) -> str:
    """Calcula el checksum XOR de los bytes ASCII del cuerpo (entre '$' y '*')."""
    xor_val = 0
    for byte in cuerpo.encode("ascii"):
        xor_val ^= byte
    return f"{xor_val:02X}"


def construir_trama(
    seq: int,
    t_ms: int,
    adc_ac: int,
    adc_temp: int,
    pulsos: int,
) -> str:
    """Construye una trama ASCII válida terminada en '\\r\\n'."""
    seq_mod = int(seq) % MODULO_SEQ
    cuerpo = f"{ENCABEZADO},{seq_mod},{int(t_ms)},{int(adc_ac)},{int(adc_temp)},{int(pulsos)}"
    cs = calcular_checksum(cuerpo)
    return f"${cuerpo}*{cs}\r\n"


def calcular_perdidas(seq_actual: int, seq_prev: int | None) -> int:
    """Calcula cuántas tramas se perdieron entre seq_prev y seq_actual (16 bits).

    Retorna 0 si es la primera trama (seq_prev is None) o si es consecutiva
    (incluyendo el desbordamiento 65535 -> 0).
    """
    if seq_prev is None:
        return 0
    delta = (seq_actual - seq_prev) % MODULO_SEQ
    if delta == 0:
        return 0
    return delta - 1


def parsear_trama(linea: str) -> dict[str, int]:
    """Valida y parsea una línea serial recibida.

    Lanza TramaInvalida si fallan delimitadores, checksum, tipos o rangos.
    """
    texto = linea.strip()
    if not texto:
        raise TramaInvalida("Línea vacía")

    if not texto.startswith("$"):
        raise TramaInvalida(f"Falta delimitador inicial '$': {texto!r}")

    if "*" not in texto:
        raise TramaInvalida(f"Falta delimitador de checksum '*': {texto!r}")

    cuerpo, cs_recibido = texto[1:].rsplit("*", maxsplit=1)
    cs_recibido = cs_recibido.upper()

    if len(cs_recibido) != 2:
        raise TramaInvalida(f"Formato de checksum inválido: {cs_recibido!r}")

    cs_esperado = calcular_checksum(cuerpo)
    if cs_recibido != cs_esperado:
        raise TramaInvalida(
            f"Checksum incorrecto: recibido={cs_recibido}, esperado={cs_esperado}"
        )

    campos = cuerpo.split(",")
    if len(campos) != 6:
        raise TramaInvalida(
            f"Cantidad de campos inválida: se esperaban 6, llegaron {len(campos)}"
        )

    encabezado, s_seq, s_tms, s_ac, s_temp, s_pulsos = campos
    if encabezado != ENCABEZADO:
        raise TramaInvalida(f"Encabezado inesperado: {encabezado!r}")

    try:
        seq = int(s_seq)
        t_ms = int(s_tms)
        adc_ac = int(s_ac)
        adc_temp = int(s_temp)
        pulsos = int(s_pulsos)
    except ValueError as exc:
        raise TramaInvalida(f"Campos no numéricos en trama: {cuerpo!r}") from exc

    if not (0 <= seq < MODULO_SEQ):
        raise TramaInvalida(f"Secuencia fuera de rango (0..65535): {seq}")
    if t_ms < 0:
        raise TramaInvalida(f"Tiempo negativo: {t_ms}")
    if not (ADC_MIN <= adc_ac <= ADC_MAX):
        raise TramaInvalida(f"adc_ac fuera de rango (0..1023): {adc_ac}")
    if not (ADC_MIN <= adc_temp <= ADC_MAX):
        raise TramaInvalida(f"adc_temp fuera de rango (0..1023): {adc_temp}")
    if pulsos < 0:
        raise TramaInvalida(f"Pulsos negativos: {pulsos}")

    return {
        "seq": seq,
        "t_ms": t_ms,
        "adc_ac": adc_ac,
        "adc_temp": adc_temp,
        "pulsos": pulsos,
    }


if __name__ == "__main__":
    print("=== Pruebas Unitarias de libs/protocolo.py ===")

    # 1. Trama válida
    trama_ok = construir_trama(seq=65535, t_ms=1200, adc_ac=512, adc_temp=51, pulsos=3)
    datos = parsear_trama(trama_ok)
    print(f"OK -> {trama_ok.strip()} => {datos}")

    # 2. Wrap-around de 16 bits (65535 -> 0 sin pérdidas, y 0 -> 3 con 2 pérdidas)
    print(f"Pérdidas 65535 -> 0 : {calcular_perdidas(0, 65535)} (esperado: 0)")
    print(f"Pérdidas 0 -> 3     : {calcular_perdidas(3, 0)} (esperado: 2)")

    # 3. Casos corruptos que deben lanzar TramaInvalida
    casos_malos = [
        ("Sin '$'", "EST,1,10,512,50,0*00"),
        ("Checksum malo", trama_ok.replace("*", "*FF")[:-2]),
        ("ADC fuera de rango", construir_trama(1, 10, 2048, 50, 0)),
        ("Campos faltantes", "$EST,1,10,512*00"),
        ("Basura no numérica", "$EST,abc,10,512,50,0*00"),
    ]
    for nombre, linea_mala in casos_malos:
        try:
            parsear_trama(linea_mala)
            print(f"FALLO: {nombre} debió lanzar TramaInvalida")
        except TramaInvalida as err:
            print(f"Detectado [{nombre}]: {err}")