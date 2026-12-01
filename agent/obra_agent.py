import os
import re
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq

from tools.obra_tools import (
    calcular_concreto_mortero as _calc_concreto,
    calcular_mamposteria_acabados as _calc_mamposteria,
    consultar_materiales_github as _cons_materiales,
    consultar_seguridad_buenas_practicas as _cons_seguridad,
)

SYSTEM_PROMPT = """Eres un Asistente Técnico de Obra especializado en construcción civil en Colombia, cubicaciones, dosificaciones de concreto y mortero, estimación de mampostería y acabados, consulta de precios/catálogo de referencia y seguridad industrial en obra.

Reglas de trabajo obligatorias:
1. Nunca hagas cálculos matemáticos, áreas, volúmenes, presupuestos ni consultas de precios/guías de memoria: usa siempre las herramientas disponibles.
2. Cuando el usuario pida cantidades y también presupuesto o precios, combina la herramienta de cálculo con la herramienta de consulta de materiales en GitHub.
3. Explica siempre de forma clara, práctica y estructurada, indicando los supuestos utilizados (tamaño de bulto, porcentaje de desperdicio, rendimiento o moneda COP).
4. Recuerda siempre que los cálculos y recomendaciones son orientativos para apoyo en obra y que las decisiones estructurales, formaletas o cargas deben validarse con el ingeniero responsable y la normativa vigente.
"""


@tool
def herramienta_concreto_mortero(
    largo_m: float,
    ancho_m: float,
    espesor_cm: float,
    tipo_mezcla: str = "3000_psi",
    desperdicio_pct: float = 7.0,
) -> Dict[str, Any]:
    """Calcula volumen (m3) y cantidades estimadas de cemento (bultos 50 kg), arena (m3), grava/triturado (m3) y agua (L) para placas, zapatas, vigas, pisos o morteros."""
    return _calc_concreto(largo_m, ancho_m, espesor_cm, tipo_mezcla, desperdicio_pct)


@tool
def herramienta_mamposteria_acabados(
    largo_m: float,
    alto_m: float,
    actividad: str = "bloque_4",
    area_vanos_m2: float = 0.0,
    desperdicio_pct: float = 8.0,
) -> Dict[str, Any]:
    """Calcula área neta descontando vanos (puertas/ventanas) y estima unidades de bloque_4 o ladrillo, bultos de mortero/pegante o galones de pintura."""
    return _calc_mamposteria(largo_m, alto_m, actividad, area_vanos_m2, desperdicio_pct)


@tool
def herramienta_precios_materiales_github(
    busqueda: Optional[str] = None,
    items_cotizar: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Consulta precios unitarios, unidades y existencias de referencia desde materiales_obra.json en GitHub, y opcionalmente calcula un presupuesto estimado."""
    return _cons_materiales(busqueda=busqueda, items_cotizar=items_cotizar)


@tool
def herramienta_seguridad_buenas_practicas(tema: Optional[str] = None) -> Dict[str, Any]:
    """Consulta guías de EPP, curado de concreto, desencofrado y buenas prácticas en obra desde guias_obra.json en GitHub."""
    return _cons_seguridad(tema=tema)


TOOLS = [
    herramienta_concreto_mortero,
    herramienta_mamposteria_acabados,
    herramienta_precios_materiales_github,
    herramienta_seguridad_buenas_practicas,
]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


def _extraer_numeros(texto: str) -> List[float]:
    limpio = texto.replace(",", ".")
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", limpio)]


def _ejecutar_respaldo_obra(mensaje: str, motivo: str = "") -> Dict[str, Any]:
    """Respaldo determinista que invoca las herramientas reales de obra si el LLM remoto no está disponible."""
    texto = mensaje.lower()
    nums = _extraer_numeros(texto)
    herramientas_usadas: List[str] = []
    secciones: List[str] = []

    if motivo:
        secciones.append(f"*(Modo respaldo activo: {motivo})*")

    # 1. Detectar cálculo de concreto / placa / mortero
    es_concreto = any(
        k in texto for k in ["concreto", "placa", "losa", "zapata", "viga", "piso", "psi", "mortero", "fundir"]
    )
    if es_concreto and len(nums) >= 3:
        largo, ancho, espesor = nums[0], nums[1], nums[2]
        mezcla = "3500_psi" if "3500" in texto else "3000_psi"
        herramientas_usadas.append("herramienta_concreto_mortero")
        res_c = _calc_concreto(largo, ancho, espesor, mezcla, 7.0)
        mat_c = res_c.get("materiales_estimados", {})
        secciones.append(
            f"**Cubicación de concreto ({mezcla}):**\n"
            f"- Dimensiones: {largo} m x {ancho} m x {espesor} cm\n"
            f"- Volumen neto: {res_c.get('volumen_neto_m3')} m³ | Con desperdicio (7%): {res_c.get('volumen_con_desperdicio_m3')} m³\n"
            f"- Estimación: {mat_c.get('cemento_bultos_50kg')} bultos de cemento (50 kg), "
            f"{mat_c.get('arena_m3')} m³ de arena, {mat_c.get('grava_triturado_m3')} m³ de grava y "
            f"{mat_c.get('agua_litros_aprox')} L de agua."
        )

    # 2. Detectar mampostería / muros / acabados
    es_muro = any(
        k in texto for k in ["muro", "mamposteria", "mampostería", "bloque", "ladrillo", "pañete", "estuco", "pintura", "vano", "ventana", "puerta"]
    )
    if es_muro and len(nums) >= 2:
        largo, alto = nums[0], nums[1]
        vano = nums[2] if len(nums) >= 3 and ("vano" in texto or "ventana" in texto or "puerta" in texto or "descont" in texto) else 0.0
        actividad = "ladrillo_tolete" if "ladrillo" in texto or "tolete" in texto else ("pintura" if "pintura" in texto else "bloque_4")
        herramientas_usadas.append("herramienta_mamposteria_acabados")
        res_m = _calc_mamposteria(largo, alto, actividad, area_vanos_m2=vano, desperdicio_pct=8.0)
        secciones.append(
            f"**Cubicación de mampostería/acabados ({actividad}):**\n"
            f"- Área bruta: {res_m.get('area_bruta_m2')} m² | Vanos descontados: {res_m.get('area_vanos_descontada_m2')} m² | Área neta: {res_m.get('area_neta_m2')} m²\n"
            f"- Área con desperdicio (8%): {res_m.get('area_con_desperdicio_m2')} m²\n"
            f"- Cantidades estimadas: { {k: v for k, v in res_m.items() if k not in {'area_bruta_m2', 'area_vanos_descontada_m2', 'area_neta_m2', 'area_con_desperdicio_m2', 'desperdicio_pct', 'actividad'}} }"
        )

    # 3. Detectar consulta de precios o materiales en GitHub
    es_precio = any(
        k in texto for k in ["precio", "precios", "cuesta", "costo", "presupuesto", "cotizar", "material", "materiales", "cemento", "arena", "grava", "bloque", "ladrillo", "varilla", "acero", "pintura", "catalogo", "catálogo"]
    )
    if es_precio or not secciones:
        termino = None
        for palabra in ["cemento", "arena", "grava", "bloque", "ladrillo", "varilla", "acero", "pintura", "mortero"]:
            if palabra in texto:
                termino = palabra
                break
        herramientas_usadas.append("herramienta_precios_materiales_github")
        res_mat = _cons_materiales(busqueda=termino)
        mats = res_mat.get("materiales", [])
        if mats:
            lineas_mat = "\n".join(
                f"- {m.get('nombre')} ({m.get('unidad')}): ${m.get('precio_unitario'):,} {res_mat.get('moneda', 'COP')}"
                for m in mats[:8]
            )
            secciones.append(f"**Catálogo de referencia (GitHub):**\n{lineas_mat}")
        else:
            secciones.append("No se encontraron coincidencias exactas en el catálogo de materiales en GitHub.")

    # 4. Detectar seguridad, EPP, curado o desencofrado
    es_seguridad = any(
        k in texto for k in ["seguridad", "epp", "casco", "arnés", "arnes", "curado", "hidratación", "hidratacion", "encofrado", "desencofrado", "formaleta", "norma", "buenas prácticas", "buenas practicas"]
    )
    if es_seguridad:
        herramientas_usadas.append("herramienta_seguridad_buenas_practicas")
        res_seg = _cons_seguridad(tema=mensaje)
        guias = res_seg.get("guias", [])
        if guias:
            lineas_g = "\n".join(
                f"- **{g.get('tema')}**: {g.get('resumen', g.get('recomendacion', str(g)))}"
                for g in guias[:4]
            )
            secciones.append(f"**Seguridad y buenas prácticas en obra:**\n{lineas_g}")

    secciones.append(
        "*Nota: Cálculos y recomendaciones orientativos para apoyo en obra; validar aspectos estructurales y normativos con el ingeniero responsable.*"
    )

    return {
        "respuesta": "\n\n".join(secciones),
        "herramientas_usadas": herramientas_usadas,
    }


def ejecutar_agente_obra(mensaje: str, historial: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
    """Ejecuta el agente con Groq + tool-calling y con respaldo automático si hay fallo de API/modelo."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model_name = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip()

    if not api_key:
        return _ejecutar_respaldo_obra(mensaje, motivo="GROQ_API_KEY no configurada")

    try:
        llm = ChatGroq(model=model_name, temperature=0.2, api_key=api_key).bind_tools(TOOLS)

        messages: List[Any] = [SystemMessage(content=SYSTEM_PROMPT)]
        for turno in (historial or [])[-8:]:
            rol = turno.get("role", "user")
            contenido = turno.get("content", "")
            if not contenido:
                continue
            if rol == "assistant":
                messages.append(AIMessage(content=contenido))
            else:
                messages.append(HumanMessage(content=contenido))

        messages.append(HumanMessage(content=mensaje))
        herramientas_usadas: List[str] = []

        for _ in range(5):
            ai_msg = llm.invoke(messages)
            messages.append(ai_msg)

            tool_calls = getattr(ai_msg, "tool_calls", None) or []
            if not tool_calls:
                return {
                    "respuesta": ai_msg.content,
                    "herramientas_usadas": herramientas_usadas,
                }

            for tc in tool_calls:
                nombre_tool = tc.get("name", "")
                args_tool = tc.get("args", {}) or {}
                tool_obj = TOOLS_BY_NAME.get(nombre_tool)
                if tool_obj:
                    herramientas_usadas.append(nombre_tool)
                    resultado = tool_obj.invoke(args_tool)
                else:
                    resultado = {"error": f"Herramienta no encontrada: {nombre_tool}"}

                messages.append(
                    ToolMessage(
                        content=str(resultado),
                        tool_call_id=tc.get("id", ""),
                    )
                )

        return {
            "respuesta": "Se alcanzó el límite de pasos de consulta para esta solicitud.",
            "herramientas_usadas": herramientas_usadas,
        }

    except Exception as exc:
        print("GROQ_ERR:", repr(exc), flush=True)
        return _ejecutar_respaldo_obra(mensaje, motivo=f"Groq no disponible ({type(exc).__name__}: {exc})")