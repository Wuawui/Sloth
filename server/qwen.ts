import type { CuentaClaude, Model } from '../shared/types.ts'
import { esDeTextoQwen, MODELOS_QWEN_TEXTO, QWEN_CATALOGO, QWEN_USO } from '../shared/qwen.ts'
import { llaveDe, llaveGuardada } from './acceso.ts'

/**
 * Qwen Token Plan (QwenCloud) como agente nativo de Sloth: el adaptador (`server/qwen-agente.ts`) habla directo con la
 * API compatible con OpenAI de QwenCloud (`/compatible-mode/v1`), sin Claude Code ni otro programa. Este módulo guarda lo
 * suyo: la cuenta (la llave del Token Plan, que empieza con `sk-sp-`; las de pago por uso no sirven), el catálogo de
 * modelos de texto y sus esfuerzos.
 *
 * El catálogo de un hilo son los modelos de texto del plan: los cuatro de `MODELOS_QWEN_TEXTO` y los de texto que
 * devuelva `GET /compatible-mode/v1/models` con esa llave. Los de imagen, video y audio del plan no llevan un hilo de
 * agente: van por sus propias direcciones (`/api/v1/services/...`) y aquí no se ofrecen como modelo de chat. Los ids
 * llevan prefijo (`qwen:qwen4-max`) para no mezclarse con los de Claude.
 */

export const SIN_LLAVE = 'Pega tu llave de Qwen Token Plan en Opciones.'

/** `qwen:qwen4-max` → `qwen4-max`. */
export const modeloQwen = (model: string) => model.replace(/^qwen:/, '')

/**
 * Los esfuerzos que acepta QwenCloud en `reasoning_effort` (su API responde que solo admite low, high y max; medium y
 * xhigh dan 400). En el selector se ven así, en inglés, y `max` es el más alto.
 */
export const ESFUERZOS_QWEN = ['low', 'high', 'max'] as const
export type EsfuerzoQwen = (typeof ESFUERZOS_QWEN)[number]
/** El de siempre: alto, como el `reasoning_effort` por omisión de QwenCloud. */
export const ESFUERZO_QWEN: EsfuerzoQwen = 'high'

/** Lo que se guardó en un hilo de antes (`medium`, `xhigh`) se lleva al nivel válido más cercano. */
export const esfuerzoQwen = (e?: string): EsfuerzoQwen | undefined => {
  if (!e) return undefined
  if ((ESFUERZOS_QWEN as readonly string[]).includes(e)) return e as EsfuerzoQwen
  if (e === 'medium') return 'high'
  if (e === 'xhigh') return 'max'
  return undefined
}

/** Los modelos de texto conocidos: su nombre bonito y su ventana de contexto. */
const CONOCIDOS: Record<string, { nombre: string; ventana: number }> = {
  auto: { nombre: 'Auto', ventana: 1_000_000 },
  'deepseek-v4.1-flash-1214': { nombre: 'DeepSeek V4.1 Flash 1214', ventana: 1_000_000 },
  'glm-5.4': { nombre: 'GLM-5.4', ventana: 1_048_576 },
  'qwen3.8-max': { nombre: 'Qwen3.8 Max', ventana: 1_000_000 },
  'qwen4-max': { nombre: 'Qwen4 Max', ventana: 1_000_000 },
  'deepseek-v4.1-flash': { nombre: 'DeepSeek V4.1 Flash', ventana: 1_000_000 },
  'deepseek-v4.1-flash-1017': { nombre: 'DeepSeek V4.1 Flash 1017', ventana: 1_000_000 },
  'deepseek-v4-pro': { nombre: 'DeepSeek V4 Pro', ventana: 1_000_000 },
  'deepseek-v4-pro-0813': { nombre: 'DeepSeek V4 Pro 0813', ventana: 1_000_000 },
  'deepseek-v4-flash-0731': { nombre: 'DeepSeek V4 Flash 0731', ventana: 1_000_000 },
  'glm-5.3': { nombre: 'GLM-5.3', ventana: 202_752 },
  'glm-5.2': { nombre: 'GLM-5.2', ventana: 202_752 },
  'glm-5.1': { nombre: 'GLM-5.1', ventana: 202_752 },
  'kimi-k2.6': { nombre: 'Kimi K2.6', ventana: 262_144 },
  'kimi-k2.7-code': { nombre: 'Kimi K2.7 Code', ventana: 262_144 },
  'kimi-k3.1-pro': { nombre: 'Kimi K3.1 Pro', ventana: 1_048_576 },
  'qwen3.8-flash': { nombre: 'Qwen3.8 Flash', ventana: 1_000_000 },
  'qwen3.7-max': { nombre: 'Qwen3.7 Max', ventana: 1_000_000 },
  'qwen3.7-plus': { nombre: 'Qwen3.7 Plus', ventana: 1_000_000 },
  'qwen3.6-flash': { nombre: 'Qwen3.6 Flash', ventana: 1_000_000 }
}

/** La ventana de contexto de un modelo de texto de Qwen (para el círculo del hilo y para compactar a tiempo). */
export const ventanaQwen = (model: string) => CONOCIDOS[modeloQwen(model)]?.ventana ?? 1_000_000

/** El catálogo como modelos de Sloth: los de texto, con los cuatro del plan primero y sin repetir. */
export function modelosDeQwen(ids: string[] = []): Model[] {
  const vistos = new Set<string>()
  const salida: Model[] = []
  for (const crudo of [...MODELOS_QWEN_TEXTO, ...ids]) {
    const id = String(crudo ?? '').replace(/^qwen:/, '').trim()
    if (!id || vistos.has(id) || !esDeTextoQwen(id)) continue
    vistos.add(id)
    salida.push({ id: `qwen:${id}`, label: `Qwen · ${CONOCIDOS[id]?.nombre ?? id}`, efforts: [...ESFUERZOS_QWEN], defaultEffort: ESFUERZO_QWEN })
  }
  return salida
}

interface ListaQwen {
  data?: { id?: string }[]
  models?: (string | { id?: string })[]
}

/**
 * Los modelos de texto que la llave del plan puede usar, como los da `GET /compatible-mode/v1/models`. Si la API no
 * contesta o no da la lista, quedan los cuatro modelos de texto del plan: el menú nunca se queda vacío con su llave.
 */
export async function modelosQwen(): Promise<Model[]> {
  const llave = llaveGuardada('qwen')
  if (!llave) return []
  try {
    const res = await fetch(QWEN_CATALOGO, { headers: { authorization: `Bearer ${llave}` }, signal: AbortSignal.timeout(15_000) })
    if (!res.ok) return modelosDeQwen()
    const cuerpo = (await res.json()) as ListaQwen
    const ids = [...(cuerpo.data ?? []).map((m) => m?.id ?? ''), ...(cuerpo.models ?? []).map((m) => (typeof m === 'string' ? m : m?.id ?? ''))]
    return modelosDeQwen(ids)
  } catch {
    return modelosDeQwen()
  }
}

/** La cuenta es la llave: conectada si hay una. El uso y los créditos se ven en la página del Token Plan. */
export async function cuentaQwen(): Promise<CuentaClaude> {
  const llave = llaveGuardada('qwen')
  if (!llave) return { conectada: false }
  return { conectada: true, quien: `Llave de API …${llave.slice(-4)}`, llave: llaveDe('qwen'), uso: QWEN_USO }
}
