"""Utilidades comunes de conectividad MQTT (paho-mqtt API v2).

Centraliza el contrato de tópicos de la estación IIoT, la creación de clientes
con CallbackAPIVersion.VERSION2, el registro de Last Will and Testament (LWT),
la publicación/decodificación segura de JSON y los argumentos CLI compartidos.
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from typing import Any, Callable

import paho.mqtt.client as mqtt

# --- Configuración por defecto (ajustable vía CLI en todos los nodos) ---
BROKER_DEFECTO: str = "broker.hivemq.com"
PUERTO_MQTT_DEFECTO: int = 1883
BASE_TOPICO_DEFECTO: str = "ucn/ice/estacion01_reinaldo"

# --- Subtópicos oficiales del contrato del sistema ---
SUB_ONDA: str = "energia/onda"          # QoS 0, no retenido
SUB_ESPECTRO: str = "energia/espectro"  # QoS 1, no retenido
SUB_TEMP: str = "ambiente/temp"         # QoS 1, no retenido
SUB_CAUDAL: str = "ambiente/caudal"     # QoS 1, no retenido
SUB_CONTROL: str = "control/rele"       # QoS 1, no retenido
SUB_UMBRALES: str = "config/umbrales"   # QoS 1, retenido

# Umbrales iniciales de protección (coinciden con la propuesta)
UMBRALES_DEFECTO: dict[str, float] = {
    "thd_max": 8.0,
    "thd_reset": 6.5,
    "v_nom": 220.0,
    "v_tol_pct": 10.0,
    "v_tol_reset_pct": 7.0,
    "temp_max": 60.0,
    "temp_reset": 55.0,
}


def topico(subtopico: str, base: str = BASE_TOPICO_DEFECTO) -> str:
    """Construye un tópico completo uniendo la base con el subtópico."""
    base_limpia = base.strip("/")
    sub_limpio = subtopico.strip("/")
    return f"{base_limpia}/{sub_limpio}"


def topico_estado(nombre_nodo: str, base: str = BASE_TOPICO_DEFECTO) -> str:
    """Retorna el tópico de estado (online/offline) de un nodo específico."""
    return topico(f"estado/{nombre_nodo}", base=base)


def agregar_argumentos_mqtt(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Agrega los argumentos estándar de conexión MQTT a un ArgumentParser."""
    parser.add_argument(
        "--broker",
        default=BROKER_DEFECTO,
        help=f"Dirección del broker MQTT (por defecto: {BROKER_DEFECTO}).",
    )
    parser.add_argument(
        "--puerto-mqtt",
        type=int,
        default=PUERTO_MQTT_DEFECTO,
        help=f"Puerto TCP del broker MQTT (por defecto: {PUERTO_MQTT_DEFECTO}).",
    )
    parser.add_argument(
        "--base",
        default=BASE_TOPICO_DEFECTO,
        help=f"Prefijo base de tópicos (por defecto: {BASE_TOPICO_DEFECTO}).",
    )
    return parser


def argumentos_comunes(descripcion: str = "Nodo IIoT MQTT") -> argparse.Namespace:
    """Crea un parser con los argumentos MQTT estándar y retorna los valores."""
    parser = argparse.ArgumentParser(description=descripcion)
    agregar_argumentos_mqtt(parser)
    return parser.parse_args()


def publicar_json(
    cliente: mqtt.Client,
    topic: str,
    datos: dict[str, Any],
    qos: int = 1,
    retain: bool = False,
) -> mqtt.MQTTMessageInfo:
    """Serializa un diccionario a JSON UTF-8 y lo publica en el tópico indicado."""
    payload = json.dumps(datos, ensure_ascii=False)
    return cliente.publish(topic, payload=payload, qos=qos, retain=retain)


def decodificar_json(payload: bytes) -> dict[str, Any] | None:
    """Decodifica un payload MQTT en bytes a dict; retorna None si es inválido."""
    try:
        texto = payload.decode("utf-8", errors="strict")
        obj = json.loads(texto)
        return obj if isinstance(obj, dict) else None
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None


def crear_cliente(
    nombre_nodo: str,
    base: str = BASE_TOPICO_DEFECTO,
    suscripciones: list[tuple[str, int]] | None = None,
    on_message: Callable[[mqtt.Client, Any, mqtt.MQTTMessage], None] | None = None,
    userdata: Any = None,
) -> mqtt.Client:
    """Crea y configura un cliente paho-mqtt v2 con Last Will y suscripciones.

    - Registra Last Will ('offline', qos=1, retain=True) en estado/<nombre_nodo>.
    - Dentro de on_connect verifica reason_code.is_failure, publica 'online'
      retenido y realiza todas las suscripciones declaradas (así se restauran
      automáticamente tras cualquier reconexión).
    """
    client_id = f"hcpi_{nombre_nodo}_{uuid.uuid4().hex[:6]}"
    cliente = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=client_id,
        userdata=userdata,
    )

    topic_lwt = topico_estado(nombre_nodo, base=base)
    cliente.will_set(topic_lwt, payload="offline", qos=1, retain=True)

    subs = list(suscripciones) if suscripciones else []

    def _on_connect(
        client: mqtt.Client,
        _userdata: Any,
        _flags: mqtt.ConnectFlags,
        reason_code: mqtt.ReasonCode,
        _properties: mqtt.Properties | None,
    ) -> None:
        if reason_code.is_failure:
            print(f"[MQTT:{nombre_nodo}] Error de conexión: {reason_code}")
            return
        print(f"[MQTT:{nombre_nodo}] Conectado ({client_id}) -> {topic_lwt}=online")
        client.publish(topic_lwt, payload="online", qos=1, retain=True)
        for t_sub, q_sub in subs:
            client.subscribe(t_sub, qos=q_sub)
            print(f"[MQTT:{nombre_nodo}] Suscrito a '{t_sub}' (QoS {q_sub})")

    def _on_disconnect(
        _client: mqtt.Client,
        _userdata: Any,
        _disconnect_flags: mqtt.DisconnectFlags,
        reason_code: mqtt.ReasonCode,
        _properties: mqtt.Properties | None,
    ) -> None:
        if reason_code.is_failure:
            print(f"[MQTT:{nombre_nodo}] Desconexión inesperada: {reason_code}")

    cliente.on_connect = _on_connect
    cliente.on_disconnect = _on_disconnect
    if on_message is not None:
        cliente.on_message = on_message

    return cliente


def desconectar_limpio(
    cliente: mqtt.Client,
    nombre_nodo: str,
    base: str = BASE_TOPICO_DEFECTO,
) -> None:
    """Publica 'offline' retenido y detiene el hilo de red limpiamente."""
    try:
        topic_lwt = topico_estado(nombre_nodo, base=base)
        info = cliente.publish(topic_lwt, payload="offline", qos=1, retain=True)
        info.wait_for_publish(timeout=1.5)
    except Exception:
        pass
    finally:
        cliente.loop_stop()
        cliente.disconnect()


if __name__ == "__main__":
    args = argumentos_comunes("Prueba unitaria de libs/mqtt_comun.py")
    recibidos: list[dict[str, Any]] = []
    topic_prueba = topico("test/ping", base=args.base)

    def _al_recibir(
        _client: mqtt.Client, _userdata: Any, msg: mqtt.MQTTMessage
    ) -> None:
        datos = decodificar_json(msg.payload)
        print(f"[TEST] Recibido en '{msg.topic}': {datos}")
        if datos is not None:
            recibidos.append(datos)

    cli = crear_cliente(
        nombre_nodo="prueba_mqtt",
        base=args.base,
        suscripciones=[(topic_prueba, 1)],
        on_message=_al_recibir,
    )
    cli.connect(args.broker, args.puerto_mqtt, keepalive=60)
    cli.loop_start()

    try:
        time.sleep(1.5)  # Esperar handshake y suscripción
        publicar_json(
            cli,
            topic_prueba,
            {"estado": "ok", "ts": round(time.time(), 2)},
            qos=1,
        )
        time.sleep(1.5)
    finally:
        desconectar_limpio(cli, "prueba_mqtt", base=args.base)

    print(f"=== Resultado prueba MQTT: {len(recibidos)} mensaje(s) JSON verificado(s) ===")