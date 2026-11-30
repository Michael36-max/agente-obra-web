import json
import math
import time
from typing import Any, Dict, List, Optional
from urllib.request import Request, urlopen

MATERIALES_URL = (
    "https://raw.githubusercontent.com/Michael36-max/agente-obra-ia/main/data/materiales_obra.json"
)
GUIAS_URL = (
    "https://raw.githubusercontent.com/Michael36-max/agente-obra-ia/main/data/data/guias_obra.json"
)

_CACHE: Dict[str, Dict[str, Any]] = {}
CACHE_TTL_SECONDS = 300


def _cargar_json_con_cache(url: str, cache_key: str) -> Dict[str, Any]:
    ahora = time.time()
    entrada = _CACHE.get(cache_key)
    if entrada and (ahora - entrada["timestamp"]) < CACHE_TTL_SECONDS:
        return entrada["data"]

    req = Request(url, headers={"User-Agent": "AgenteObraIA/1.0"})
    with urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    _CACHE[cache_key] = {"timestamp": ahora, "data": data}
    return data


def calcular_concreto_mortero(
    largo_m: float,
    ancho_m: float,
    espesor_cm: float,
    tipo_mezcla: str = "3000_psi",
    desperdicio_pct: float = 7.0,
) -> Dict[str, Any]:
    """Calcula volumen y materiales estimados para concreto o mortero en obra."""
    if largo_m <= 0 or ancho_m <= 0 or espesor_cm <= 0:
        return {"error": "Largo, ancho y espesor deben ser mayores que cero."}

    volumen_neto_m3 = largo_m * ancho_m * (espesor_cm / 100.0)
    factor_desperdicio = 1.0 + (max(desperdicio_pct, 0.0) / 100.0)
    volumen_total_m3 = volumen_neto_m3 * factor_desperdicio

    mezcla_key = tipo_mezcla.strip().lower().replace(" ", "_")

    # Dosificaciones orientativas por m3 de mezcla:
    # cemento_bultos_50kg, arena_m3, grava_m3, agua_litros
    dosificaciones = {
        "3000_psi": (7.5, 0.52, 0.78, 180.0),
        "1:2:3": (7.5, 0.52, 0.78, 180.0),
        "1:2:4": (6.5, 0.56, 0.84, 185.0),
        "mortero": (8.0, 1.05, 0.0, 210.0),
    }

    if mezcla_key not in dosificaciones:
        mezcla_key = "3000_psi"

    c_bultos, a_m3, g_m3, agua_l = dosificaciones[mezcla_key]

    bultos_cemento = math.ceil(volumen_total_m3 * c_bultos)
    arena_m3 = round(volumen_total_m3 * a_m3, 2)
    grava_m3 = round(volumen_total_m3 * g_m3, 2)
    agua_litros = round(volumen_total_m3 * agua_l, 1)

    return {
        "dimensiones": {
            "largo_m": largo_m,
            "ancho_m": ancho_m,
            "espesor_cm": espesor_cm,
            "desperdicio_pct": desperdicio_pct,
        },
        "tipo_mezcla_aplicada": mezcla_key,
        "volumen_neto_m3": round(volumen_neto_m3, 3),
        "volumen_con_desperdicio_m3": round(volumen_total_m3, 3),
        "materiales_estimados": {
            "cemento_bultos_50kg": bultos_cemento,
            "arena_m3": arena_m3,
            "grava_triturado_m3": grava_m3,
            "agua_litros_aprox": agua_litros,
        },
        "supuestos": [
            "Bultos de cemento de 50 kg.",
            "Dosificaciones orientativas de obra; ajustar según diseño de mezcla y humedad de agregados.",
        ],
    }


def calcular_mamposteria_acabados(
    largo_m: float,
    alto_m: float,
    actividad: str = "bloque_4",
    area_vanos_m2: float = 0.0,
    desperdicio_pct: float = 8.0,
) -> Dict[str, Any]:
    """Calcula cantidades para muros, pañete, enchape o pintura descontando vanos."""
    if largo_m <= 0 or alto_m <= 0:
        return {"error": "Largo y alto deben ser mayores que cero."}

    area_bruta_m2 = largo_m * alto_m
    area_neta_m2 = max(area_bruta_m2 - max(area_vanos_m2, 0.0), 0.0)
    factor_desperdicio = 1.0 + (max(desperdicio_pct, 0.0) / 100.0)
    area_total_m2 = area_neta_m2 * factor_desperdicio

    act = actividad.strip().lower()
    resultado: Dict[str, Any] = {
        "area_bruta_m2": round(area_bruta_m2, 2),
        "area_vanos_descontada_m2": round(max(area_vanos_m2, 0.0), 2),
        "area_neta_m2": round(area_neta_m2, 2),
        "area_con_desperdicio_m2": round(area_total_m2, 2),
        "desperdicio_pct": desperdicio_pct,
        "actividad": act,
    }

    if act in ("bloque_4", "muro_bloque_4", "bloque"):
        resultado["unidades_bloque_4"] = math.ceil(area_total_m2 * 12.5)
        resultado["mortero_bultos_40kg_aprox"] = math.ceil(area_total_m2 * 0.22)
    elif act in ("ladrillo", "tolete", "muro_ladrillo"):
        resultado["unidades_ladrillo"] = math.ceil(area_total_m2 * 36.0)
        resultado["mortero_bultos_40kg_aprox"] = math.ceil(area_total_m2 * 0.28)
    elif act in ("panete", "pañete", "revoque"):
        resultado["mortero_bultos_40kg_aprox"] = math.ceil(area_total_m2 * 0.35)
    elif act in ("enchape", "ceramica", "porcelanato"):
        resultado["pegante_bultos_25kg_aprox"] = math.ceil(area_total_m2 / 4.5)
    elif act in ("pintura", "vinilo"):
        resultado["galones_pintura_2_manos_aprox"] = math.ceil(area_total_m2 / 22.0)
    else:
        resultado["nota"] = "Actividad no reconocida; usa bloque_4, ladrillo, panete, enchape o pintura."

    return resultado


def consultar_materiales_github(
    busqueda: Optional[str] = None,
    items_cotizar: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Consulta el catálogo de materiales en GitHub y opcionalmente estima un subtotal."""
    catalogo = _cargar_json_con_cache(MATERIALES_URL, "materiales")
    materiales: List[Dict[str, Any]] = catalogo.get("materiales", [])
    moneda = catalogo.get("moneda", "COP")

    coincidencias = materiales
    if busqueda:
        q = busqueda.strip().lower()
        coincidencias = [
            m
            for m in materiales
            if q in m.get("nombre", "").lower()
            or q in m.get("categoria", "").lower()
            or q in m.get("id", "").lower()
        ]

    presupuesto = None
    if items_cotizar:
        detalle = []
        total = 0.0
        for item in items_cotizar:
            mat_id = str(item.get("id", "")).upper()
            nombre_q = str(item.get("nombre", "")).lower()
            cantidad = float(item.get("cantidad", 0.0))

            encontrado = next(
                (
                    m
                    for m in materiales
                    if (mat_id and m.get("id", "").upper() == mat_id)
                    or (nombre_q and nombre_q in m.get("nombre", "").lower())
                ),
                None,
            )
            if encontrado and cantidad > 0:
                subtotal = encontrado["precio_unitario"] * cantidad
                total += subtotal
                detalle.append(
                    {
                        "id": encontrado["id"],
                        "nombre": encontrado["nombre"],
                        "cantidad": cantidad,
                        "unidad": encontrado["unidad"],
                        "precio_unitario": encontrado["precio_unitario"],
                        "subtotal": round(subtotal, 2),
                    }
                )
        presupuesto = {
            "moneda": moneda,
            "items": detalle,
            "total_estimado": round(total, 2),
        }

    return {
        "moneda": moneda,
        "ultima_actualizacion": catalogo.get("ultima_actualizacion"),
        "nota": catalogo.get("nota"),
        "materiales": coincidencias,
        "presupuesto_estimado": presupuesto,
    }


def consultar_seguridad_buenas_practicas(tema: Optional[str] = None) -> Dict[str, Any]:
    """Consulta guías de seguridad industrial, curado y buenas prácticas en obra."""
    data = _cargar_json_con_cache(GUIAS_URL, "guias")
    guias: List[Dict[str, Any]] = data.get("guias", [])

    if tema:
        q = tema.strip().lower()
        filtradas = [
            g
            for g in guias
            if q in g.get("tema", "").lower()
            or q in g.get("id", "").lower()
            or any(q in r.lower() for r in g.get("recomendaciones", []))
        ]
        if filtradas:
            guias = filtradas

    return {
        "advertencia_general": data.get("advertencia_general"),
        "guias": guias,
    }