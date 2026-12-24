import { QWEN_CHAT } from '../shared/qwen.ts'

/**
 * El cliente de QwenCloud (Token Plan) que habla directo con su API compatible con OpenAI, sin Claude Code ni otro
 * programa: `POST /compatible-mode/v1/chat/completions` con `stream: true`, herramientas y `reasoning_effort`.
 *
 * Los mensajes y las herramientas van en el formato de OpenAI (`role`, `content`, `tool_calls`, `tool_call_id`). El texto
 * y el razonamiento llegan por trozos (`onTexto`, `onRazonamiento`); las llamadas a herramientas se juntan por índice
 * porque sus argumentos también llegan en pedazos. Los errores de la API son `ErrorQwen` con el estado HTTP y el mensaje
 * de QwenCloud, ya en el formato `API Error: <estado> <mensaje>` que entiende Sloth.
 */

export interface HerramientaQwen {
  type: 'function'
  function: { name: string; description: string; parameters: Record<string, unknown> }
}

export interface LlamadaQwen {
  id: string
  type: 'function'
  function: { name: string; arguments: string }
}

export interface MensajeQwen {
  role: 'system' | 'user' | 'assistant' | 'tool'
  /** Texto, o partes (`text`, `image_url`) en los mensajes del usuario. */
  content: string | ({ type: 'text'; text: string } | { type: 'image_url'; image_url: { url: string } })[]
  tool_calls?: LlamadaQwen[]
  tool_call_id?: string
}

export interface UsoQwen {
  /** Tokens de entrada sin la parte leída de caché. */
  input: number
  output: number
  cacheRead: number
  /** Totales de la última llamada, como los da la API. */
  prompt: number
  completion: number
}

export interface RespuestaQwen {
  id: string
  texto: string
  razonamiento: string
  herramientas: LlamadaQwen[]
  motivo: string
  uso?: UsoQwen
  modelo?: string
}

export class ErrorQwen extends Error {
  constructor(
    message: string,
    public estado?: number,
    public codigo?: string,
    public cuerpo?: string
  ) {
    super(message)
    this.name = 'ErrorQwen'
  }
}

export interface OpcionesQwen {
  llave: string
  modelo: string
  esfuerzo?: string
  mensajes: MensajeQwen[]
  herramientas?: HerramientaQwen[]
  signal?: AbortSignal
  onTexto?(delta: string): void
  onRazonamiento?(delta: string): void
  /** Para las pruebas: un fetch de mentira. */
  fetch?: typeof fetch
}

/** El mensaje de un error de QwenCloud, venga como `{error:{message,code}}` o como `{code,message,request_id}`. */
export function mensajeDeError(cuerpo: unknown, estado: number): string {
  const j = cuerpo as { error?: { message?: string; code?: string; type?: string }; message?: string; code?: string; request_id?: string } | undefined
  const mensaje = j?.error?.message ?? j?.message ?? ''
  const codigo = j?.error?.code ?? j?.code ?? j?.error?.type ?? ''
  if (!mensaje) return `API Error: ${estado}`
  return `API Error: ${estado}${codigo && !mensaje.includes(codigo) ? ` ${codigo}:` : ''} ${mensaje}`
}

function leerCuerpo(texto: string): unknown {
  try {
    return JSON.parse(texto)
  } catch {
    return undefined
  }
}

function usoDe(u: any): UsoQwen | undefined {
  if (!u || typeof u !== 'object') return undefined
  const prompt = Number(u.prompt_tokens ?? u.input_tokens ?? 0) || 0
  const completion = Number(u.completion_tokens ?? u.output_tokens ?? 0) || 0
  const cacheRead = Number(u.prompt_tokens_details?.cached_tokens ?? u.input_tokens_details?.cached_tokens ?? u.cache_read_input_tokens ?? 0) || 0
  return { input: Math.max(0, prompt - cacheRead), output: completion, cacheRead, prompt, completion }
}

/**
 * Una llamada al modelo con su respuesta completa. El texto y el razonamiento salen por sus avisos mientras llegan; las
 * herramientas se devuelven al final, ya con sus argumentos juntos.
 */
export async function hablarQwen(o: OpcionesQwen): Promise<RespuestaQwen> {
  const cuerpo: Record<string, unknown> = { model: o.modelo, messages: o.mensajes, stream: true }
  if (o.esfuerzo) cuerpo.reasoning_effort = o.esfuerzo
  if (o.herramientas?.length) {
    cuerpo.tools = o.herramientas
    cuerpo.tool_choice = 'auto'
  }
  const hacer = o.fetch ?? fetch
  let res: Response
  try {
    res = await hacer(QWEN_CHAT, {
      method: 'POST',
      headers: { authorization: `Bearer ${o.llave}`, 'content-type': 'application/json', accept: 'text/event-stream' },
      body: JSON.stringify(cuerpo),
      signal: o.signal
    })
  } catch (error) {
    if (o.signal?.aborted) throw error
    throw new ErrorQwen(`No se pudo conectar con QwenCloud: ${error instanceof Error ? error.message : String(error)}`)
  }
  if (!res.ok) {
    const texto = await res.text().catch(() => '')
    throw new ErrorQwen(mensajeDeError(leerCuerpo(texto) ?? texto, res.status), res.status, undefined, texto.slice(0, 2000))
  }
  if (!res.body) throw new ErrorQwen('QwenCloud contestó sin respuesta.')

  const lector = res.body.getReader()
  const decodificador = new TextDecoder()
  let resto = ''
  let id = ''
  let modelo = ''
  let texto = ''
  let razonamiento = ''
  let motivo = ''
  let uso: UsoQwen | undefined
  const llamadas = new Map<number, { id: string; nombre: string; argumentos: string }>()

  const linea = (cruda: string) => {
    const l = cruda.replace(/\r$/, '')
    if (!l.startsWith('data:')) return
    const datos = l.slice(5).trim()
    if (!datos || datos === '[DONE]') return
    let j: any
    try {
      j = JSON.parse(datos)
    } catch {
      return
    }
    if (j.error || (j.code && j.message && !j.choices)) {
      const mensaje = mensajeDeError(j, 400)
      throw new ErrorQwen(mensaje, 400, j.error?.code ?? j.code, datos.slice(0, 2000))
    }
    if (j.id && !id) id = String(j.id)
    if (j.model && !modelo) modelo = String(j.model)
    if (j.usage) uso = usoDe(j.usage) ?? uso
    for (const opcion of j.choices ?? []) {
      if (opcion?.finish_reason) motivo = String(opcion.finish_reason)
      const delta = opcion?.delta
      if (!delta) continue
      const t = typeof delta.content === 'string' ? delta.content : ''
      if (t) {
        texto += t
        o.onTexto?.(t)
      }
      const r = typeof delta.reasoning_content === 'string' ? delta.reasoning_content : typeof delta.reasoning === 'string' ? delta.reasoning : ''
      if (r) {
        razonamiento += r
        o.onRazonamiento?.(r)
      }
      if (Array.isArray(delta.tool_calls)) {
        for (const tc of delta.tool_calls) {
          const indice = Number(tc?.index ?? 0) || 0
          let actual = llamadas.get(indice)
          if (!actual) {
            actual = { id: '', nombre: '', argumentos: '' }
            llamadas.set(indice, actual)
          }
          if (tc.id) actual.id = String(tc.id)
          const fn = tc.function
          if (typeof fn?.name === 'string' && fn.name) actual.nombre += fn.name
          if (typeof fn?.arguments === 'string') actual.argumentos += fn.arguments
        }
      }
    }
  }

  try {
    while (true) {
      const { value, done } = await lector.read()
      if (done) break
      resto += decodificador.decode(value, { stream: true })
      let corte: number
      while ((corte = resto.indexOf('\n')) >= 0) {
        const l = resto.slice(0, corte)
        resto = resto.slice(corte + 1)
        linea(l)
      }
    }
    resto += decodificador.decode()
    if (resto.trim()) for (const l of resto.split('\n')) linea(l)
  } finally {
    try {
      lector.releaseLock()
    } catch {}
  }

  const herramientas: LlamadaQwen[] = [...llamadas.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([indice, x]) => ({
      id: x.id || `call_${id || Date.now().toString(36)}_${indice}`,
      type: 'function' as const,
      function: { name: x.nombre, arguments: x.argumentos || '{}' }
    }))
    .filter((h) => !!h.function.name)

  return { id, texto, razonamiento, herramientas, motivo, uso, modelo }
}
