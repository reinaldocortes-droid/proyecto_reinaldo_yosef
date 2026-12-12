"""Lógica pura de protección eléctrica y térmica con histéresis (sin MQTT).

Evalúa THD [%], tensión eficaz fundamental V_rms [V] y temperatura [°C] contra
umbrales configurables en caliente. Emite comandos TRIP o RESET únicamente
cuando ocurre una transición de estado, evitando disparos oscilatorios.
"""

from __future__ import annotations

from typing import Any


class ControladorProteccion:
    """Máquina de estados de protección (NORMAL <-> DISPARADO) con histéresis."""

    def __init__(
        self,
        thd_max: float = 8.0,
        thd_reset: float = 6.5,
        v_nom: float = 220.0,
        v_tol_pct: float = 10.0,
        v_tol_reset_pct: float = 7.0,
        temp_max: float = 60.0,
        temp_reset: float = 55.0,
    ) -> None:
        self.thd_max = float(thd_max)
        self.thd_reset = float(thd_reset)
        self.v_nom = float(v_nom)
        self.v_tol_pct = float(v_tol_pct)
        self.v_tol_reset_pct = float(v_tol_reset_pct)
        self.temp_max = float(temp_max)
        self.temp_reset = float(temp_reset)

        self.disparado: bool = False
        self.ultimo_motivo: str = "NORMAL"

    @property
    def v_min_trip(self) -> float:
        return self.v_nom * (1.0 - self.v_tol_pct / 100.0)

    @property
    def v_max_trip(self) -> float:
        return self.v_nom * (1.0 + self.v_tol_pct / 100.0)

    @property
    def v_min_reset(self) -> float:
        return self.v_nom * (1.0 - self.v_tol_reset_pct / 100.0)

    @property
    def v_max_reset(self) -> float:
        return self.v_nom * (1.0 + self.v_tol_reset_pct / 100.0)

    def obtener_umbrales(self) -> dict[str, float]:
        """Retorna una copia de los umbrales vigentes."""
        return {
            "thd_max": self.thd_max,
            "thd_reset": self.thd_reset,
            "v_nom": self.v_nom,
            "v_tol_pct": self.v_tol_pct,
            "v_tol_reset_pct": self.v_tol_reset_pct,
            "temp_max": self.temp_max,
            "temp_reset": self.temp_reset,
        }

    def actualizar_umbrales(self, config: dict[str, Any]) -> dict[str, float]:
        """Actualiza umbrales en caliente garantizando coherencia de histéresis."""
        claves_validas = (
            "thd_max",
            "thd_reset",
            "v_nom",
            "v_tol_pct",
            "v_tol_reset_pct",
            "temp_max",
            "temp_reset",
        )
        for clave in claves_validas:
            if clave in config:
                try:
                    valor = float(config[clave])
                except (TypeError, ValueError):
                    continue
                if valor > 0.0:
                    setattr(self, clave, valor)

        # Garantizar que las bandas de reposición sean estrictamente menores al disparo
        if self.thd_reset >= self.thd_max:
            self.thd_reset = round(max(0.5, self.thd_max - 1.5), 2)
        if self.v_tol_reset_pct >= self.v_tol_pct:
            self.v_tol_reset_pct = round(max(1.0, self.v_tol_pct - 3.0), 2)
        if self.temp_reset >= self.temp_max:
            self.temp_reset = round(max(5.0, self.temp_max - 5.0), 2)

        return self.obtener_umbrales()

    def evaluar(
        self,
        thd: float | None,
        vrms: float | None,
        temp: float | None,
    ) -> dict[str, Any] | None:
        """Evalúa las variables actuales y retorna un comando solo si cambia el estado.

        Retorna:
            {"comando": "TRIP"|"RESET", "motivo": str, "umbrales": dict} o None.
        """
        if not self.disparado:
            motivos: list[str] = []
            if thd is not None and thd > self.thd_max:
                motivos.append(f"THD alto ({thd:.2f}% > {self.thd_max:.1f}%)")
            if vrms is not None:
                if vrms < self.v_min_trip:
                    motivos.append(
                        f"Subtension ({vrms:.1f} V < {self.v_min_trip:.1f} V)"
                    )
                elif vrms > self.v_max_trip:
                    motivos.append(
                        f"Sobretension ({vrms:.1f} V > {self.v_max_trip:.1f} V)"
                    )
            if temp is not None and temp > self.temp_max:
                motivos.append(
                    f"Sobretemperatura ({temp:.1f} C > {self.temp_max:.1f} C)"
                )

            if motivos:
                self.disparado = True
                self.ultimo_motivo = "; ".join(motivos)
                return {
                    "comando": "TRIP",
                    "motivo": self.ultimo_motivo,
                    "umbrales": self.obtener_umbrales(),
                }
            return None

        # Estado DISPARADO: exigir que TODAS las variables disponibles vuelvan a zona segura
        thd_ok = thd is None or thd <= self.thd_reset
        v_ok = vrms is None or (self.v_min_reset <= vrms <= self.v_max_reset)
        temp_ok = temp is None or temp <= self.temp_reset

        if thd_ok and v_ok and temp_ok:
            self.disparado = False
            self.ultimo_motivo = "Variables en zona segura (histeresis cumplida)"
            return {
                "comando": "RESET",
                "motivo": self.ultimo_motivo,
                "umbrales": self.obtener_umbrales(),
            }
        return None


if __name__ == "__main__":
    ctrl = ControladorProteccion()
    casos = [
        ("Normal inicial", 4.5, 220.0, 28.0),
        ("THD supera 8%", 9.2, 220.0, 28.0),
        ("THD en banda histeresis (7.2%)", 7.2, 220.0, 28.0),
        ("THD baja a zona segura (6.0%)", 6.0, 220.0, 28.0),
        ("Subtension (<198 V)", 4.0, 192.0, 30.0),
        ("Voltaje en histeresis (201 V)", 4.0, 201.0, 30.0),
        ("Voltaje normalizado (210 V)", 4.0, 210.0, 30.0),
        ("Sobretemperatura (>60 C)", 4.0, 220.0, 62.5),
        ("Temp en histeresis (57 C)", 4.0, 220.0, 57.0),
        ("Temp normalizada (54 C)", 4.0, 220.0, 54.0),
    ]

    print("=== Pruebas Unitarias de libs/proteccion.py ===")
    for nombre, thd_v, v_v, t_v in casos:
        accion = ctrl.evaluar(thd_v, v_v, t_v)
        cmd = accion["comando"] if accion else "SIN CAMBIO"
        motivo = accion["motivo"] if accion else "-"
        print(
            f"{nombre:33s} | THD={thd_v:4.1f}% V={v_v:5.1f}V T={t_v:4.1f}C "
            f"=> {cmd:10s} ({motivo})"
        )