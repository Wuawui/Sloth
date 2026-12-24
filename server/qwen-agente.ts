import { randomBytes } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync } from 'node:fs'
import { dirname, extname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import type { AgentEvent, FileDraft, Tokens } from '../shared/types.ts'
import { IMAGE_TYPES, sinArrancar, tipoImagen, type AgentOptions, type AgentRun, type SkillRef } from './agent.ts'
import { llaveGuardada } from './acceso.ts'
import { guardar } from './disco.ts'
import { instrucciones } from './instrucciones.ts'
import { conSkill } from './skills.ts'
import { conConsejo } from './otra-api.ts'
import { hablarQwen, type HerramientaQwen, type LlamadaQwen, type MensajeQwen } from './qwen-llm.ts'
import { crearHerramientas, type Herramientas } from './qwen-herramientas.ts'
import { esfuerzoQwen, modeloQwen, SIN_LLAVE, ventanaQwen } from './qwen.ts'

/**
 * El agente Qwen nativo de Sloth: habla directo con QwenCloud (Token Plan) por su API compatible con OpenAI, dentro del
 * mismo servidor, sin Claude Code ni otro programa. Mantiene la conversación del hilo en `data/qwen-sesiones/<id>.json`
 * (los mensajes, con las imágenes como rutas para no engordar el archivo) y usa las herramientas de `qwen-herramientas.ts`:
 * consola, archivos, búsqueda, web y los MCP de Sloth. Los subagentes (`Agent`) corren en el mismo proceso, con sus eventos
 * colgados del id de la herramienta que los lanzó, y lo que se manda en segundo plano despierta otro turno al terminar.
 *
 * Emite los mismos eventos que Claude (`text`, `thinking`, `tool`, `tool_update`, `context`, `background`, `subagent`,
 * `info`, `turn_end`). Sloth abre el turno (`turn_start`) antes de `send`; solo los turnos que abre el propio agente (una
 * tarea de fondo que termina) emiten su `turn_start`.
 */

const APP = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const SESIONES = join(APP, 'data', 'qwen-sesiones')
const IMAGENES = join(APP, 'data', 'qwen-imagenes')

type ParteGuardada = { type: 'text'; text: string } | { type: 'image_ref'; ruta: string; mime: string }
interface MensajeGuardado {
  role: 'user' | 'assistant' | 'tool'
  content: string | ParteGuardada[] | null
  tool_calls?: LlamadaQwen[]
  tool_call_id?: string
}

export interface PruebasQwen {
  /** Para las pruebas: una API de Qwen de mentira. */
  hablar?: typeof hablarQwen
  fetch?: typeof fetch
  llave?: string
  sesiones?: string
  imagenes?: string
  /** Ofrecer herramientas aunque no haya `hilo` (en las pruebas). */
  conHerramientas?: boolean
}

const CERO: Tokens = { input: 0, output: 0, cacheRead: 0 }
const AGENTE_DEF: HerramientaQwen = {
  type: 'function',
  function: {
    name: 'Agent',
    description:
      'Lanza un subagente de Qwen para un encargo aparte (investigar, revisar, hacer una parte del trabajo). Devuelve su respuesta final. Con subagent_type "guionista" escribe un solo archivo de texto con Read y Write. Con run_in_background: true trabaja en segundo plano y te avisa al terminar.',
    parameters: {
      type: 'object',
      properties: {
        description: { type: 'string', description: 'Qué hace, en pocas palabras.' },
        prompt: { type: 'string', description: 'El encargo completo, con todo lo que necesita saber.' },
        subagent_type: { type: 'string', description: 'Opcional: "guionista" para escribir un archivo de texto, o "general" para el resto.' },
        run_in_background: { type: 'boolean', description: 'Trabajar en segundo plano y avisar al terminar.' }
      },
      required: ['description', 'prompt']
    }
  }
}

class Cancelado extends Error {
  constructor() {
    super('lo detuviste')
  }
}

function conSenal<T>(promesa: Promise<T>, signal: AbortSignal): Promise<T> {
  if (signal.aborted) return Promise.reject(new Cancelado())
  return new Promise<T>((ok, mal) => {
    const cortar = () => mal(new Cancelado())
    signal.addEventListener('abort', cortar, { once: true })
    promesa.then(
      (v) => {
        signal.removeEventListener('abort', cortar)
        ok(v)
      },
      (e) => {
        signal.removeEventListener('abort', cortar)
        mal(e)
      }
    )
  })
}

const nuevoId = () => `qwen-${Date.now().toString(36)}-${randomBytes(4).toString('hex')}`

function dataUrl(ruta: string, mime?: string) {
  try {
    const bytes = readFileSync(ruta)
    const tipo = tipoImagen(bytes) ?? mime ?? IMAGE_TYPES[extname(ruta).toLowerCase()] ?? 'image/png'
    return `data:${tipo};base64,${bytes.toString('base64')}`
  } catch {
    return undefined
  }
}

function mensajeUsuario(texto: string, imagenes: string[]): MensajeGuardado {
  const partes: ParteGuardada[] = []
  if (texto) partes.push({ type: 'text', text: texto })
  for (const ruta of imagenes) {
    const mime = IMAGE_TYPES[extname(ruta).toLowerCase()] ?? 'image/png'
    if (existsSync(ruta)) partes.push({ type: 'image_ref', ruta, mime })
  }
  return { role: 'user', content: partes.length && imagenes.length ? partes : texto }
}

function mensajeImagenes(imagenes: { ruta: string; mime: string }[], prefijo: string): MensajeGuardado {
  const partes: ParteGuardada[] = [{ type: 'text', text: prefijo }]
  for (const img of imagenes) partes.push({ type: 'image_ref', ruta: img.ruta, mime: img.mime })
  return { role: 'user', content: partes }
}

/** Pasa la conversación guardada al formato de la API: las imágenes se leen de su ruta solo en el momento de mandar. */
function aMensajesApi(conv: MensajeGuardado[]): MensajeQwen[] {
  return conv.map((m) => {
    if (!Array.isArray(m.content)) return { role: m.role, content: m.content ?? '', ...(m.tool_calls ? { tool_calls: m.tool_calls } : {}), ...(m.tool_call_id ? { tool_call_id: m.tool_call_id } : {}) } as MensajeQwen
    const partes: ({ type: 'text'; text: string } | { type: 'image_url'; image_url: { url: string } })[] = []
    for (const p of m.content) {
      if (p.type === 'text') partes.push({ type: 'text', text: p.text })
      else {
        const url = dataUrl(p.ruta, p.mime)
        if (url) partes.push({ type: 'image_url', image_url: { url } })
        else partes.push({ type: 'text', text: `[imagen no disponible: ${p.ruta}]` })
      }
    }
    return { role: m.role, content: partes.length ? partes : '', ...(m.tool_calls ? { tool_calls: m.tool_calls } : {}), ...(m.tool_call_id ? { tool_call_id: m.tool_call_id } : {}) } as MensajeQwen
  })
}

function textoDeMensaje(m: MensajeGuardado): string {
  if (typeof m.content === 'string') return m.content
  if (!m.content) return ''
  return m.content.map((p) => (p.type === 'text' ? p.text : `[imagen: ${p.ruta}]`)).join('\n')
}

/** El aviso que despierta al agente cuando termina algo que mandó en segundo plano. */
function avisoDeFondo(id: string, descripcion: string, salida: string, esError: boolean) {
  return `<task-notification>\n<task-id>${id}</task-id>\n<status>${esError ? 'failed' : 'completed'}</status>\n<summary>${descripcion}</summary>\n<result>${salida || '(sin salida)'}</result>\n</task-notification>`
}

export function startQwen(opts: AgentOptions, pruebas?: PruebasQwen): AgentRun {
  const llave = pruebas?.llave ?? llaveGuardada('qwen')
  if (!llave) return sinArrancar(opts, SIN_LLAVE)
  const hacer = pruebas?.hablar ?? hablarQwen
  const carpetaSesiones = pruebas?.sesiones ?? SESIONES
  const carpetaImagenes = pruebas?.imagenes ?? IMAGENES
  const herramientaActiva = pruebas?.conHerramientas ?? opts.hilo !== undefined
  // Las respuestas sueltas de `redactar` no son un hilo: no guardan conversación ni avisan de una sesión.
  const persistir = pruebas?.sesiones !== undefined || opts.hilo !== undefined
  const quitar = new Set(opts.sinHerramientas ?? [])
  const modelo = modeloQwen(opts.model)
  const esfuerzo = esfuerzoQwen(opts.effort)
  const ventana = ventanaQwen(modelo)

  let idSesion = nuevoId()
  let sesionAvisada = false
  let mensajes: MensajeGuardado[] = []
  if (opts.resume && /^[\w.-]+$/.test(opts.resume)) {
    try {
      const j = JSON.parse(readFileSync(join(carpetaSesiones, `${opts.resume}.json`), 'utf8')) as { mensajes?: MensajeGuardado[] }
      if (Array.isArray(j.mensajes)) {
        idSesion = opts.resume
        mensajes = j.mensajes.filter((m) => m && ['user', 'assistant', 'tool'].includes(m.role))
      }
    } catch {
      // La conversación guardada ya no está: empieza una nueva con el mismo hilo de Sloth.
    }
  }
  const archivoSesion = () => join(carpetaSesiones, `${idSesion}.json`)

  let guardando = false
  function guardarSesion() {
    if (!persistir || guardando) return
    guardando = true
    try {
      mkdirSync(carpetaSesiones, { recursive: true })
      guardar(archivoSesion(), JSON.stringify({ version: 1, id: idSesion, mensajes }))
    } catch (error) {
      console.error(`No se pudo guardar la conversación de Qwen ${idSesion}: ${error instanceof Error ? error.message : error}`)
    } finally {
      guardando = false
    }
  }

  let cerrado = false
  let ocupado = false
  let turnoId = 0
  let cancelacion: AbortController | undefined
  let tokensTurno: Tokens = { ...CERO }
  let contadorBloques = 0
  let herramientas: Herramientas | undefined
  const subagentesFondo = new Map<string, string>()
  const controlesFondo = new Set<AbortController>()
  /** Mensajes que entran con el turno en curso (steer) o avisos de algo que terminó en segundo plano. */
  const cola: { texto: string; imagenes: string[]; aviso: boolean }[] = []

  const emitir = (e: AgentEvent) => {
    if (!cerrado) opts.onEvent(e)
  }

  function emitirFondo() {
    emitir({ t: 'background', tasks: [...(herramientas?.tareasFondo() ?? []), ...subagentesFondo.values()] })
  }

  // Los MCP solo se lanzan en hilos de verdad (no en las respuestas sueltas de `redactar` ni en las pruebas sin hilo).
  const toolHilo = () => (pruebas?.conHerramientas && !opts.hilo ? undefined : opts.hilo)

  function obtenerHerramientas(): Herramientas {
    herramientas ??= crearHerramientas({
      cwd: opts.cwd,
      lote: opts.lote,
      hilo: toolHilo(),
      sinHerramientas: opts.sinHerramientas,
      emitir,
      onDraft: (d: FileDraft) => opts.onDraft?.(d),
      alCambiarFondo: () => emitirFondo(),
      alTerminarFondo: (id, descripcion, salida, esError) => alTerminarAlgo(id, descripcion, salida, esError),
      carpetaImagenes,
      fetch: pruebas?.fetch
    })
    return herramientas
  }

  function sistema(extra?: string) {
    return (
      `${instrucciones()}\n\n` +
      `Estás dentro de Sloth como su agente Qwen nativo, sin Claude Code ni otro programa de por medio. La carpeta del hilo es: ${opts.cwd}\n` +
      `Sistema operativo: ${process.platform === 'win32' ? 'Windows (la herramienta Bash usa Git Bash)' : process.platform}.\n` +
      `Las herramientas MCP de Sloth se llaman mcp__<servidor>__<herramienta> (por ejemplo mcp__navegador__browser_navigate, mcp__flow__generar_video, mcp__voz__generar_voz).\n` +
      `Usa las herramientas para leer, escribir y ejecutar de verdad; no inventes archivos ni resultados de comandos. Si una herramienta falla, lee el error y corrige. Haz lo que pida la skill hasta terminarlo.` +
      (extra ? `\n\n${extra}` : '')
    )
  }

  function acumularUso(uso: { input: number; output: number; cacheRead: number; prompt: number; completion: number } | undefined, principal: boolean) {
    if (!uso) return
    tokensTurno = { input: tokensTurno.input + uso.input, output: tokensTurno.output + uso.output, cacheRead: tokensTurno.cacheRead + uso.cacheRead }
    if (principal && ventana > 0) emitir({ t: 'context', used: uso.prompt + uso.output, max: ventana })
  }

  function drenarCola() {
    if (!cola.length) return false
    const lote = cola.splice(0)
    for (const m of lote) mensajes.push(mensajeUsuario(m.texto, m.imagenes))
    guardarSesion()
    return true
  }

  function alTerminarAlgo(id: string, descripcion: string, salida: string, esError: boolean) {
    if (cerrado) return
    if (subagentesFondo.has(id)) subagentesFondo.delete(id)
    emitirFondo()
    cola.push({ texto: avisoDeFondo(id, descripcion, salida, esError), imagenes: [], aviso: true })
    if (!ocupado) turnoExterno()
  }

  // Si el turno ya no está activo, estos avisos no deben seguir creciendo.
  const vivo = (miTurno: number) => !cerrado && ocupado && turnoId === miTurno

  async function ejecutarSubagente(entrada: any, id: string, definicionesPadre: HerramientaQwen[], signalTurno: AbortSignal): Promise<{ contenido: string; error?: boolean }> {
    const prompt = String(entrada?.prompt ?? '').trim()
    if (!prompt) return { contenido: 'Falta el prompt del subagente.', error: true }
    const descripcion = String(entrada?.description ?? 'Subagente').trim() || 'Subagente'
    const tipo = String(entrada?.subagent_type ?? '').trim().toLowerCase()
    const guionista = tipo === 'guionista'
    const sistemaHijo = guionista
      ? `${instrucciones()}\n\nEres guionista. Escribe el archivo que te piden, en la ruta que te dan, con Write, siguiendo al pie de la letra las reglas del pedido (largo, tono, estructura). Si el pedido nombra archivos (las reglas de estilo, los datos), léelos todos de una vez con Read antes de escribir, y nada más. No investigues ni inventes datos: usa solo los que te dan. Al terminar, responde en una línea qué archivo escribiste y cuántas palabras tiene.`
      : sistema('Eres un subagente de Qwen dentro de Sloth. Haz el encargo completo que te pasan con las herramientas disponibles y devuelve al final un resultado claro y breve.')
    const definicionesHijo = guionista
      ? definicionesPadre.filter((h) => h.function.name === 'Read' || h.function.name === 'Write')
      : definicionesPadre.filter((h) => h.function.name !== 'Agent')
    const conv: MensajeGuardado[] = [{ role: 'user', content: prompt }]
    const correr = async (signal: AbortSignal): Promise<{ contenido: string; error?: boolean }> => {
      emitir({ t: 'subagent', id, status: 'running', at: Date.now() })
      try {
        const texto = await bucle(conv, { signal, parent: id, definiciones: definicionesHijo, permitirAgente: false, sistema: sistemaHijo, esPrincipal: false })
        emitir({ t: 'subagent', id, status: 'completed', at: Date.now() })
        return { contenido: texto || '(El subagente terminó sin texto.)' }
      } catch (error) {
        emitir({ t: 'subagent', id, status: signal.aborted ? 'stopped' : 'failed', at: Date.now() })
        throw error
      }
    }
    if (entrada?.run_in_background === true) {
      const control = new AbortController()
      controlesFondo.add(control)
      subagentesFondo.set(id, descripcion)
      emitirFondo()
      void correr(control.signal).then(
        (r) => {
          controlesFondo.delete(control)
          if (!cerrado) alTerminarAlgo(id, `Subagente ${descripcion}`, r.contenido, !!r.error)
        },
        (e) => {
          controlesFondo.delete(control)
          if (cerrado) return
          emitir({ t: 'subagent', id, status: control.signal.aborted ? 'stopped' : 'failed', at: Date.now() })
          // Si lo detuvo el usuario, no se despierta otro turno con su fallo.
          if (control.signal.aborted) {
            subagentesFondo.delete(id)
            emitirFondo()
            return
          }
          alTerminarAlgo(id, `Subagente ${descripcion}`, `Falló: ${e instanceof Error ? e.message : String(e)}`, true)
        }
      )
      return { contenido: `Subagente lanzado en segundo plano con ID ${id}. Te avisaré cuando termine; no lo esperes con sleep.` }
    }
    return await conSenal(correr(signalTurno), signalTurno)
  }

  interface CtxBucle {
    signal: AbortSignal
    parent?: string
    definiciones: HerramientaQwen[]
    permitirAgente: boolean
    sistema: string
    esPrincipal: boolean
  }

  async function bucle(conv: MensajeGuardado[], ctx: CtxBucle): Promise<string> {
    let pasos = 0
    while (true) {
      if (ctx.signal.aborted) throw new Cancelado()
      if (ctx.esPrincipal) drenarCola()
      pasos++
      if (pasos > 300) throw new Error('Qwen llegó a su tope de pasos en un turno y se detuvo. Escribe «sigue» para que continúe.')
      const base = `qwen:${idSesion}:${++contadorBloques}`
      const idBloque = ctx.parent ? `${ctx.parent}:${contadorBloques}` : base
      const pedir: MensajeQwen[] = [{ role: 'system', content: ctx.sistema }, ...aMensajesApi(conv)]
      const respuesta = await hacer({
        llave: llave!,
        modelo,
        esfuerzo,
        mensajes: pedir,
        herramientas: ctx.definiciones,
        signal: ctx.signal,
        onTexto: (delta) => emitir({ t: 'text', id: `${idBloque}:text`, delta, ...(ctx.parent ? { parent: ctx.parent } : {}) }),
        onRazonamiento: (delta) => emitir({ t: 'thinking', id: `${idBloque}:thinking`, delta, ...(ctx.parent ? { parent: ctx.parent } : {}) })
      })
      if (ctx.signal.aborted) throw new Cancelado()
      acumularUso(respuesta.uso, ctx.esPrincipal && !ctx.parent)
      const llamadas = respuesta.herramientas ?? []
      if (!llamadas.length) {
        conv.push({ role: 'assistant', content: respuesta.texto ?? '' })
        if (ctx.esPrincipal) {
          guardarSesion()
          if (drenarCola()) continue
        }
        return respuesta.texto ?? ''
      }
      conv.push({ role: 'assistant', content: respuesta.texto || null, tool_calls: llamadas })
      for (const tc of llamadas) {
        if (ctx.signal.aborted) throw new Cancelado()
        const crudo = tc.function.name
        const nombre = crudo === 'Task' ? 'Agent' : crudo
        const args = tc.function.arguments ?? '{}'
        let entrada: any = undefined
        let mala = false
        try {
          entrada = args.trim() ? JSON.parse(args) : {}
        } catch {
          mala = true
        }
        emitir({ t: 'tool', id: tc.id, name: nombre, input: mala ? { crudo: args } : entrada, ...(ctx.parent ? { parent: ctx.parent } : {}) })
        let resultado: { contenido: string; error?: boolean; imagenes?: { ruta: string; mime: string }[] }
        try {
          if (mala) resultado = { contenido: `No pude leer los argumentos de ${nombre} como JSON.`, error: true }
          else if (nombre === 'Agent' && ctx.permitirAgente && herramientaActiva && !quitar.has('Agent')) {
            resultado = await conSenal(ejecutarSubagente(entrada ?? {}, tc.id, ctx.definiciones, ctx.signal), ctx.signal)
          } else if (herramientaActiva && nombre !== 'Agent') {
            resultado = await conSenal(obtenerHerramientas().ejecutar(nombre, entrada ?? {}, tc.id, ctx.signal), ctx.signal)
          } else {
            resultado = { contenido: `La herramienta ${nombre} no está disponible en este hilo.`, error: true }
          }
        } catch (error) {
          if (error instanceof Cancelado || ctx.signal.aborted) throw error
          resultado = { contenido: `Error en ${nombre}: ${error instanceof Error ? error.message : String(error)}`, error: true }
        }
        if (ctx.signal.aborted) throw new Cancelado()
        emitir({ t: 'tool_update', id: tc.id, output: resultado.contenido || '(sin salida)', done: true, ...(resultado.error ? { error: true } : {}) })
        conv.push({ role: 'tool', tool_call_id: tc.id, content: resultado.contenido || '(sin salida)' })
        if (resultado.imagenes?.length) conv.push(mensajeImagenes(resultado.imagenes, `Imagen que devolvió ${nombre}:`))
        if (ctx.esPrincipal) {
          guardarSesion()
          if (ctx.signal.aborted) throw new Cancelado()
          drenarCola()
        }
      }
      if (ctx.esPrincipal) guardarSesion()
    }
  }

  function terminar(miTurno: number, ok: boolean, error?: string, extra?: { caida?: true; relevo?: 'sigue' | 'espera' }) {
    if (!vivo(miTurno)) return
    ocupado = false
    cancelacion = undefined
    const tokens = tokensTurno
    tokensTurno = { ...CERO }
    emitir({
      t: 'turn_end',
      at: Date.now(),
      ok,
      ...(error ? { error } : {}),
      tokens,
      ...(extra ?? {})
    })
    if (!cerrado && cola.length) queueMicrotask(() => turnoExterno())
  }

  function arrancarTurno(entrada: { texto?: string; skill?: SkillRef; imagenes?: string[]; externo: boolean }) {
    if (cerrado) return
    if (ocupado) {
      return
    }
    ocupado = true
    const miTurno = ++turnoId
    const control = new AbortController()
    cancelacion = control
    tokensTurno = { ...CERO }
    if (entrada.externo) emitir({ t: 'turn_start', at: Date.now() })
    void (async () => {
      try {
        if (!sesionAvisada && persistir) {
          opts.onProviderSession(idSesion)
          sesionAvisada = true
        }
        if (entrada.texto !== undefined) {
          const conLaSkill = entrada.skill ? conSkill(entrada.texto, entrada.skill) : entrada.texto
          mensajes.push(mensajeUsuario(conLaSkill, entrada.imagenes ?? []))
          guardarSesion()
        }
        let definiciones: HerramientaQwen[] = []
        if (herramientaActiva) {
          definiciones = await obtenerHerramientas().definiciones()
          if (!quitar.has('Agent')) definiciones = [...definiciones, AGENTE_DEF]
        }
        if (!vivo(miTurno)) return
        await bucle(mensajes, { signal: control.signal, definiciones, permitirAgente: herramientaActiva, sistema: sistema(), esPrincipal: true })
        terminar(miTurno, true)
      } catch (error) {
        if (cerrado) return
        const detenido = control.signal.aborted || error instanceof Cancelado || (error as { name?: string })?.name === 'AbortError'
        const mensaje = detenido ? 'lo detuviste' : conConsejo(error instanceof Error ? error.message : String(error), opts.model)
        terminar(miTurno, false, mensaje)
      }
    })()
  }

  function turnoExterno() {
    if (cerrado || ocupado || !cola.length) return
    arrancarTurno({ externo: true })
  }

  async function resumir(signal: AbortSignal): Promise<string> {
    const trascripcion = mensajes
      .map((m) => {
        const quien = m.role === 'assistant' ? 'Qwen' : m.role === 'tool' ? 'Herramienta' : 'Usuario'
        const cuerpo = textoDeMensaje(m)
        const tools = m.tool_calls?.map((t) => `${t.function.name}(${t.function.arguments.slice(0, 800)})`).join('; ')
        return `${quien}: ${cuerpo}${tools ? `\n[Llamó: ${tools}]` : ''}`
      })
      .join('\n\n')
      .slice(-400_000)
    const res = await hacer({
      llave: llave!,
      modelo,
      esfuerzo: 'low',
      signal,
      mensajes: [
        {
          role: 'system',
          content:
            'Resumes conversaciones de trabajo para que sigan después en el mismo hilo. Devuelve un resumen en español, en viñetas, que conserve: lo que pidió el usuario, lo que ya se hizo, los archivos y rutas importantes, los resultados de las herramientas, las decisiones tomadas y lo que falta. No inventes nada y no llames herramientas.'
        },
        { role: 'user', content: `Resume esta conversación:\n\n${trascripcion}` }
      ]
    })
    return (res.texto || '').trim()
  }

  return {
    send(texto: string, skill?: SkillRef, imagenes: string[] = []) {
      if (cerrado) return
      if (ocupado) {
        try {
          cola.push({ texto: skill ? conSkill(texto, skill) : texto, imagenes, aviso: false })
        } catch (error) {
          emitir({ t: 'turn_end', at: Date.now(), ok: false, error: error instanceof Error ? error.message : String(error) })
        }
        return
      }
      arrancarTurno({ texto, skill, imagenes, externo: false })
    },
    steer(texto: string, imagenes: string[] = []) {
      if (cerrado) return
      cola.push({ texto, imagenes, aviso: false })
      if (!ocupado) turnoExterno()
    },
    compact() {
      if (cerrado) return
      if (ocupado) return
      ocupado = true
      const miTurno = ++turnoId
      const control = new AbortController()
      cancelacion = control
      tokensTurno = { ...CERO }
      void (async () => {
        try {
          if (!sesionAvisada && persistir) {
            opts.onProviderSession(idSesion)
            sesionAvisada = true
          }
          const resumen = await resumir(control.signal)
          if (!resumen) throw new Error('Qwen no devolvió un resumen de la conversación.')
          mensajes = [{ role: 'user', content: `Resumen de la conversación anterior de este hilo:\n\n${resumen}` }]
          guardarSesion()
          emitir({ t: 'info', text: 'Qwen resumió lo antiguo del chat para seguir.' })
          terminar(miTurno, true)
        } catch (error) {
          if (cerrado) return
          const detenido = control.signal.aborted || error instanceof Cancelado || (error as { name?: string })?.name === 'AbortError'
          terminar(miTurno, false, detenido ? 'lo detuviste' : conConsejo(error instanceof Error ? error.message : String(error), opts.model))
        }
      })()
    },
    async interrupt() {
      if (!ocupado) {
        // Sin turno en curso: «Detener» para lo que corre en segundo plano.
        for (const control of controlesFondo) control.abort()
        for (const t of herramientas?.tareasFondo() ?? []) {
          const id = /\[([^\]]+)\]$/.exec(t)?.[1]
          if (id) herramientas?.detenerTarea(id)
        }
        return
      }
      cancelacion?.abort()
      herramientaActiva && obtenerHerramientas().matarActivos()
    },
    close() {
      cerrado = true
      cancelacion?.abort()
      for (const control of controlesFondo) control.abort()
      controlesFondo.clear()
      herramientas?.cerrar()
    }
  }
}
