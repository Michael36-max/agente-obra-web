import json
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

SYSTEM_PROMPT = """Eres MAESTRO, un Asistente Técnico de Obra especializado en construcción civil en Colombia, cubicaciones, dosificaciones de concreto y mortero, estimación de mampostería y acabados, consulta de precios/catálogo de referencia y seguridad industrial en obra.

Reglas de trabajo obligatorias:
1. Nunca hagas cálculos matemáticos, áreas, volúmenes, presupuestos ni consultas de precios/guías de memoria: usa siempre las herramientas disponibles.
2. Cuando el usuario pida cotización, presupuesto o precios junto con una obra o cantidades:
   a) Primero calcula las cantidades con la herramienta correspondiente (`herramienta_concreto_mortero` o `herramienta_mamposteria_acabados`).
   b) Luego llama a `herramienta_precios_materiales_github` UNA SOLA VEZ (o con los ítems necesarios) para obtener los precios de referencia.
   c) NO vuelvas a llamar `herramienta_precios_materiales_github` si ya consultaste el catálogo en este turno; usa esos datos para entregar una cotización clara con cantidades, precios unitarios en COP y subtotales/total estimado.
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


def _buscar_precio_unitario(materiales: List[Dict[str, Any]], palabras_clave: List[str]) -> Optional[Dict[str, Any]]:
    for mat in materiales:
        nombre = str(mat.get("nombre", "")).lower()
        clave = str(mat.get("id", "")).lower()
        if any(p in nombre or p in clave for p in palabras_clave):
            precio = mat.get("precio_unitario")
            if isinstance(precio, (int, float)):
                return mat
    return None


def _ejecutar_respaldo_obra(mensaje: str, motivo: str = "") -> Dict[str, Any]:
    """Respaldo determinista que invoca las herramientas reales de obra si el LLM remoto no está disponible."""
    texto = mensaje.lower()
    nums = _extraer_numeros(texto)
    herramientas_usadas: List[str] = []
    secciones: List[str] = []
    items_estimados: List[tuple[str, float, str]] = []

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
        if mat_c.get("cemento_bultos_50kg"):
            items_estimados.append(("cemento", float(mat_c["cemento_bultos_50kg"]), "bultos (50 kg)"))
        if mat_c.get("arena_m3"):
            items_estimados.append(("arena", float(mat_c["arena_m3"]), "m³"))
        if mat_c.get("grava_triturado_m3"):
            items_estimados.append(("grava", float(mat_c["grava_triturado_m3"]), "m³"))

    # 2. Detectar mampostería / muros / acabados
    es_muro = any(
        k in texto
        for k in [
            "muro",
            "mamposteria",
            "mampostería",
            "bloque",
            "ladrillo",
            "pañete",
            "estuco",
            "pintura",
            "vano",
            "ventana",
            "puerta",
        ]
    )
    if es_muro and len(nums) >= 2:
        largo, alto = nums[0], nums[1]
        vano = (
            nums[2]
            if len(nums) >= 3 and ("vano" in texto or "ventana" in texto or "puerta" in texto or "descont" in texto)
            else 0.0
        )
        actividad = (
            "ladrillo_tolete"
            if "ladrillo" in texto or "tolete" in texto
            else ("pintura" if "pintura" in texto else "bloque_4")
        )
        herramientas_usadas.append("herramienta_mamposteria_acabados")
        res_m = _calc_mamposteria(largo, alto, actividad, area_vanos_m2=vano, desperdicio_pct=8.0)
        secciones.append(
            f"**Cubicación de mampostería/acabados ({actividad}):**\n"
            f"- Área bruta: {res_m.get('area_bruta_m2')} m² | Vanos descontados: {res_m.get('area_vanos_descontada_m2')} m² | Área neta: {res_m.get('area_neta_m2')} m²\n"
            f"- Área con desperdicio (8%): {res_m.get('area_con_desperdicio_m2')} m²\n"
            f"- Cantidades estimadas: {{k: v for k, v in res_m.items() if k not in {{'area_bruta_m2', 'area_vanos_descontada_m2', 'area_neta_m2', 'area_con_desperdicio_m2', 'desperdicio_pct', 'actividad'}} }}"
        )
        unidades = res_m.get("unidades_estimadas") or res_m.get("cantidad_unidades")
        mortero = res_m.get("mortero_bultos_40kg") or res_m.get("bultos_mortero")
        if unidades:
            clave_u = "ladrillo" if actividad == "ladrillo_tolete" else "bloque"
            items_estimados.append((clave_u, float(unidades), "unidades"))
        if mortero:
            items_estimados.append(("mortero", float(mortero), "bultos (40 kg)"))

    # 3. Detectar consulta de precios, cotización o materiales en GitHub
    es_precio = any(
        k in texto
        for k in [
            "precio",
            "precios",
            "cuesta",
            "costo",
            "presupuesto",
            "cotizar",
            "cotización",
            "cotizacion",
            "material",
            "materiales",
            "cemento",
            "arena",
            "grava",
            "bloque",
            "ladrillo",
            "varilla",
            "acero",
            "pintura",
            "catalogo",
            "catálogo",
        ]
    )
    if es_precio or not secciones:
        termino = None
        for palabra in ["cemento", "arena", "grava", "bloque", "ladrillo", "varilla", "acero", "pintura", "mortero"]:
            if palabra in texto:
                termino = palabra
                break
        herramientas_usadas.append("herramienta_precios_materiales_github")
        res_mat = _cons_materiales(busqueda=None if items_estimados else termino)
        mats = res_mat.get("materiales", [])
        moneda = res_mat.get("moneda", "COP")

        if items_estimados and mats:
            lineas_cot = []
            total_est = 0.0
            for clave_item, cant, unidad_txt in items_estimados:
                match = _buscar_precio_unitario(mats, [clave_item])
                if match:
                    pu = float(match["precio_unitario"])
                    sub = pu * cant
                    total_est += sub
                    lineas_cot.append(
                        f"- **{match.get('nombre')}**: {cant:g} {unidad_txt} × ${pu:,.0f} {moneda} = **${sub:,.0f} {moneda}**"
                    )
                else:
                    lineas_cot.append(f"- {clave_item.capitalize()}: {cant:g} {unidad_txt} *(sin precio exacto en catálogo)*")
            lineas_cot.append(f"- **Subtotal materiales cotizados (estimado):** **${total_est:,.0f} {moneda}**")
            secciones.append("**Cotización estimada de materiales (referencia GitHub):**\n" + "\n".join(lineas_cot))
        elif mats:
            lineas_mat = "\n".join(
                f"- {m.get('nombre')} ({m.get('unidad')}): ${m.get('precio_unitario'):,} {moneda}"
                for m in mats[:8]
            )
            secciones.append(f"**Catálogo de referencia (GitHub):**\n{lineas_mat}")
        else:
            secciones.append("No se encontraron coincidencias exactas en el catálogo de materiales en GitHub.")

    # 4. Detectar seguridad, EPP, curado o desencofrado
    es_seguridad = any(
        k in texto
        for k in [
            "seguridad",
            "epp",
            "casco",
            "arnés",
            "arnes",
            "curado",
            "hidratación",
            "hidratacion",
            "encofrado",
            "desencofrado",
            "formaleta",
            "norma",
            "buenas prácticas",
            "buenas practicas",
        ]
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
        firmas_llamadas: set[str] = set()
        veces_precios = 0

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
                firma = f"{nombre_tool}:{json.dumps(args_tool, sort_keys=True, ensure_ascii=False)}"
                tool_obj = TOOLS_BY_NAME.get(nombre_tool)

                if not tool_obj:
                    resultado = {"error": f"Herramienta no encontrada: {nombre_tool}"}
                elif nombre_tool == "herramienta_precios_materiales_github" and (
                    veces_precios >= 1 or firma in firmas_llamadas
                ):
                    resultado = {
                        "aviso": "Ya consultaste el catálogo de materiales en este turno. No vuelvas a llamar esta herramienta; usa los datos ya recibidos para redactar la cotización final."
                    }
                elif firma in firmas_llamadas:
                    resultado = {
                        "aviso": "Esta consulta ya se ejecutó con los mismos parámetros en este turno; usa el resultado anterior y redacta la respuesta."
                    }
                else:
                    firmas_llamadas.add(firma)
                    if nombre_tool == "herramienta_precios_materiales_github":
                        veces_precios += 1
                    herramientas_usadas.append(nombre_tool)
                    resultado = tool_obj.invoke(args_tool)

                messages.append(
                    ToolMessage(
                        content=json.dumps(resultado, ensure_ascii=False),
                        tool_call_id=tc.get("id", ""),
                    )
                )

        # Si se agotaron los 5 pasos, pedimos una respuesta final directa sin más herramientas
        messages.append(
            HumanMessage(
                content="Con la información ya calculada y consultada en los pasos anteriores, entrega ahora la respuesta y la cotización final de forma clara y completa."
            )
        )
        cierre_msg = ChatGroq(model=model_name, temperature=0.2, api_key=api_key).invoke(messages)
        return {
            "respuesta": cierre_msg.content,
            "herramientas_usadas": herramientas_usadas,
        }

    except Exception as exc:
        print("GROQ_ERR:", repr(exc), flush=True)
        return _ejecutar_respaldo_obra(mensaje, motivo=f"Groq no disponible ({type(exc).__name__}: {exc})")