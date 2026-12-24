import assert from 'node:assert/strict'
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import type { AgentEvent } from '../shared/types.ts'
import type { OpcionesQwen, RespuestaQwen } from './qwen-llm.ts'
import { startQwen } from './qwen-agente.ts'

function carpeta(t: { after(fn: () => void): void }) {
  const dir = mkdtempSync(join(tmpdir(), 'sloth-qwen-'))
  t.after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 3 }))
  return dir
}

const respuesta = (texto: string, herramientas: RespuestaQwen['herramientas'] = [], uso?: RespuestaQwen['uso']): RespuestaQwen => ({
  id: `r-${Math.random().toString(36).slice(2)}`,
  texto,
  razonamiento: '',
  herramientas,
  motivo: herramientas.length ? 'tool_calls' : 'stop',
  uso
})

const herramienta = (id: string, name: string, args: Record<string, unknown>) => ({
  id,
  type: 'function' as const,
  function: { name, arguments: JSON.stringify(args) }
})

function banco(respuestas: RespuestaQwen[]) {
  const llamadas: OpcionesQwen[] = []
  const hablar: typeof import('./qwen-llm.ts').hablarQwen = async (o) => {
    llamadas.push(o)
    const r = respuestas.shift()
    if (!r) throw new Error('La prueba pidió más respuestas de las que había.')
    if (r.texto) o.onTexto?.(r.texto)
    if (r.razonamiento) o.onRazonamiento?.(r.razonamiento)
    return r
  }
  return { llamadas, hablar }
}

function correr(opts: { cwd: string; model?: string; effort?: string; resume?: string }, deps: Parameters<typeof startQwen>[1], respuestas: RespuestaQwen[] = []) {
  const eventos: AgentEvent[] = []
  const sesiones: string[] = []
  const drafts: { path: string; text: string }[] = []
  const { llamadas, hablar } = banco(respuestas)
  const run = startQwen(
    {
      cwd: opts.cwd,
      model: opts.model ?? 'qwen:qwen4-max',
      effort: opts.effort,
      resume: opts.resume,
      onEvent: (e) => eventos.push(e),
      onProviderSession: (id) => sesiones.push(id),
      onDraft: (d) => drafts.push(d)
    },
    { hablar, llave: 'sk-sp-prueba', conHerramientas: true, ...deps }
  )
  return { run, eventos, sesiones, drafts, llamadas }
}

const esperar = (fn: () => boolean, ms = 5000) =>
  new Promise<void>((ok, mal) => {
    const desde = Date.now()
    const mirar = () => {
      if (fn()) return ok()
      if (Date.now() - desde > ms) return mal(new Error('No terminó a tiempo.'))
      setTimeout(mirar, 10)
    }
    mirar()
  })

const fin = (eventos: AgentEvent[]) => eventos.findLast((e) => e.t === 'turn_end') as Extract<AgentEvent, { t: 'turn_end' }> | undefined

test('Qwen nativo: manda el sistema, el modelo y el esfuerzo directo a su API y guarda la conversación', async (t) => {
  const dir = carpeta(t)
  const deps = { sesiones: join(dir, 'sesiones'), imagenes: join(dir, 'imagenes') }
  const { run, eventos, sesiones, llamadas } = correr({ cwd: dir, effort: 'max' }, deps, [respuesta('Hola desde Qwen', [], { input: 10, output: 5, cacheRead: 0, prompt: 10, completion: 5 })])
  run.send('Hola')
  await esperar(() => !!fin(eventos))
  assert.equal(llamadas.length, 1)
  const pedido = llamadas[0]
  assert.equal(pedido.modelo, 'qwen4-max')
  assert.equal(pedido.esfuerzo, 'max')
  assert.equal(pedido.mensajes[0].role, 'system')
  assert.match(String(pedido.mensajes[0].content), /Estás dentro de Sloth como su agente Qwen nativo/)
  const usuario = pedido.mensajes[1]
  assert.equal(usuario.role, 'user')
  assert.equal(usuario.content, 'Hola')
  assert.ok(pedido.herramientas?.some((h) => h.function.name === 'Write'))
  assert.ok(pedido.herramientas?.some((h) => h.function.name === 'Agent'))
  // Eventos: texto, contexto y fin correcto con tokens.
  assert.ok(eventos.some((e) => e.t === 'text' && e.delta === 'Hola desde Qwen'))
  assert.ok(eventos.some((e) => e.t === 'context' && e.used === 15 && e.max === 1_000_000))
  const cierre = fin(eventos)
  assert.equal(cierre?.ok, true)
  assert.deepEqual(cierre?.tokens, { input: 10, output: 5, cacheRead: 0 })
  assert.equal(sesiones.length, 1)
  const archivo = join(deps.sesiones, `${sesiones[0]}.json`)
  assert.ok(existsSync(archivo))
  const guardada = JSON.parse(readFileSync(archivo, 'utf8')) as { mensajes: { role: string; content: string }[] }
  assert.deepEqual(guardada.mensajes.map((m) => m.role), ['user', 'assistant'])
  assert.equal(guardada.mensajes[1].content, 'Hola desde Qwen')
})

test('Qwen nativo: ejecuta Write dentro del bucle y sigue hasta la respuesta final', async (t) => {
  const dir = carpeta(t)
  const deps = { sesiones: join(dir, 'sesiones'), imagenes: join(dir, 'imagenes') }
  const { run, eventos, drafts, llamadas } = correr({ cwd: dir }, deps, [
    respuesta('Voy a escribirlo.', [herramienta('call_1', 'Write', { file_path: 'nota.txt', content: 'hola mundo' })]),
    respuesta('Listo, escrito.')
  ])
  run.send('Escribe nota.txt')
  await esperar(() => !!fin(eventos))
  assert.equal(readFileSync(join(dir, 'nota.txt'), 'utf8'), 'hola mundo')
  assert.ok(eventos.some((e) => e.t === 'tool' && e.id === 'call_1' && e.name === 'Write'))
  assert.ok(eventos.some((e) => e.t === 'tool_update' && e.id === 'call_1' && e.done && !e.error && /Archivo escrito/.test(e.output ?? '')))
  assert.ok(drafts.some((d) => d.path === join(dir, 'nota.txt') && d.text === 'hola mundo'))
  assert.equal(llamadas.length, 2)
  // En la segunda llamada el modelo ya ve su llamada y el resultado de la herramienta.
  const segunda = llamadas[1].mensajes
  const asistente = segunda.find((m) => m.role === 'assistant' && m.tool_calls?.length)
  assert.equal(asistente?.tool_calls?.[0].id, 'call_1')
  const resultado = segunda.find((m) => m.role === 'tool')
  assert.equal(resultado?.tool_call_id, 'call_1')
  assert.match(String(resultado?.content), /Archivo escrito/)
  assert.equal(fin(eventos)?.ok, true)
  assert.ok(eventos.some((e) => e.t === 'text' && e.delta === 'Listo, escrito.'))
})

test('Qwen nativo: si una herramienta falla, el error vuelve al modelo y el turno sigue', async (t) => {
  const dir = carpeta(t)
  const deps = { sesiones: join(dir, 'sesiones'), imagenes: join(dir, 'imagenes') }
  const { run, eventos, llamadas } = correr({ cwd: dir }, deps, [
    respuesta('', [herramienta('call_1', 'Read', { file_path: 'no-existe.txt' })]),
    respuesta('No estaba; ya lo reviso.')
  ])
  run.send('Lee no-existe.txt')
  await esperar(() => !!fin(eventos))
  assert.ok(eventos.some((e) => e.t === 'tool_update' && e.id === 'call_1' && e.done && e.error))
  const resultado = llamadas[1].mensajes.find((m) => m.role === 'tool')
  assert.match(String(resultado?.content), /No existe el archivo/)
  assert.equal(fin(eventos)?.ok, true)
})

test('Qwen nativo: retoma la conversación guardada con opts.resume', async (t) => {
  const dir = carpeta(t)
  const deps = { sesiones: join(dir, 'sesiones'), imagenes: join(dir, 'imagenes') }
  const primero = correr({ cwd: dir }, deps, [respuesta('Primera respuesta')])
  primero.run.send('Primer mensaje')
  await esperar(() => !!fin(primero.eventos))
  primero.run.close()
  const id = primero.sesiones[0]

  const segundo = correr({ cwd: dir, resume: id }, deps, [respuesta('Segunda respuesta')])
  segundo.run.send('Segundo mensaje')
  await esperar(() => !!fin(segundo.eventos))
  const mensajes = segundo.llamadas[0].mensajes
  assert.deepEqual(
    mensajes.filter((m) => m.role !== 'system').map((m) => [m.role, typeof m.content === 'string' ? m.content : '[partes]']),
    [
      ['user', 'Primer mensaje'],
      ['assistant', 'Primera respuesta'],
      ['user', 'Segundo mensaje']
    ]
  )
  assert.equal(segundo.sesiones[0], id)
})

test('Qwen nativo: el esfuerzo inválido de un hilo viejo se corrige antes de llamar a la API', async (t) => {
  const dir = carpeta(t)
  const deps = { sesiones: join(dir, 'sesiones'), imagenes: join(dir, 'imagenes') }
  for (const [viejo, nuevo] of [
    ['medium', 'high'],
    ['xhigh', 'max']
  ] as const) {
    const { run, eventos, llamadas } = correr({ cwd: dir, effort: viejo }, deps, [respuesta('ok')])
    run.send('hola')
    await esperar(() => !!fin(eventos))
    assert.equal(llamadas[0].esfuerzo, nuevo)
  }
})

test('Qwen nativo: Detener corta el turno y lo cierra como «lo detuviste»', async (t) => {
  const dir = carpeta(t)
  const eventos: AgentEvent[] = []
  const run = startQwen(
    { cwd: dir, model: 'qwen:qwen4-max', onEvent: (e) => eventos.push(e), onProviderSession: () => {} },
    {
      llave: 'sk-sp-prueba',
      conHerramientas: false,
      sesiones: join(dir, 'sesiones'),
      imagenes: join(dir, 'imagenes'),
      hablar: (o) =>
        new Promise((_, mal) => {
          o.signal?.addEventListener('abort', () => mal(Object.assign(new Error('abortado'), { name: 'AbortError' })), { once: true })
        })
    }
  )
  run.send('algo largo')
  await esperar(() => run !== undefined)
  await new Promise((r) => setTimeout(r, 30))
  await run.interrupt()
  await esperar(() => !!fin(eventos))
  const cierre = fin(eventos)
  assert.equal(cierre?.ok, false)
  assert.equal(cierre?.error, 'lo detuviste')
})

test('Qwen nativo: el subagente Agent corre dentro del mismo proceso y cuelga sus eventos del id de la herramienta', async (t) => {
  const dir = carpeta(t)
  const deps = { sesiones: join(dir, 'sesiones'), imagenes: join(dir, 'imagenes') }
  const { run, eventos, llamadas } = correr({ cwd: dir }, deps, [
    respuesta('', [herramienta('call_ag', 'Agent', { description: 'Escribir', prompt: 'Escribe la nota', subagent_type: 'guionista' })]),
    respuesta('Nota escrita por el subagente'),
    respuesta('El subagente terminó.')
  ])
  run.send('Usa un subagente')
  await esperar(() => !!fin(eventos))
  assert.ok(eventos.some((e) => e.t === 'subagent' && e.id === 'call_ag' && e.status === 'running'))
  assert.ok(eventos.some((e) => e.t === 'subagent' && e.id === 'call_ag' && e.status === 'completed'))
  assert.ok(eventos.some((e) => e.t === 'text' && e.parent === 'call_ag' && e.delta === 'Nota escrita por el subagente'))
  assert.ok(eventos.some((e) => e.t === 'tool_update' && e.id === 'call_ag' && e.done && /Nota escrita por el subagente/.test(e.output ?? '')))
  assert.equal(llamadas.length, 3)
  // El subagente guionista solo lleva Read y Write.
  const nombresHijo = llamadas[1].herramientas?.map((h) => h.function.name) ?? []
  assert.deepEqual(nombresHijo.sort(), ['Read', 'Write'])
  assert.equal(fin(eventos)?.ok, true)
})

test('Qwen nativo: /compact resume la conversación con Qwen y la deja en un solo mensaje', async (t) => {
  const dir = carpeta(t)
  const deps = { sesiones: join(dir, 'sesiones'), imagenes: join(dir, 'imagenes') }
  const { run, eventos, sesiones } = correr({ cwd: dir }, deps, [respuesta('Primera'), respuesta('Resumen en viñetas')])
  run.send('Hola')
  await esperar(() => !!fin(eventos))
  const eventoAntes = eventos.length
  run.compact?.()
  await esperar(() => eventos.slice(eventoAntes).some((e) => e.t === 'turn_end'))
  const cierre = eventos.slice(eventoAntes).find((e) => e.t === 'turn_end')
  assert.equal(cierre?.ok, true)
  assert.ok(eventos.some((e) => e.t === 'info' && /Qwen resumió lo antiguo del chat/.test(e.text)))
  const guardada = JSON.parse(readFileSync(join(deps.sesiones, `${sesiones[0]}.json`), 'utf8')) as { mensajes: { role: string; content: string }[] }
  assert.equal(guardada.mensajes.length, 1)
  assert.match(guardada.mensajes[0].content, /Resumen de la conversación anterior/)
  assert.match(guardada.mensajes[0].content, /Resumen en viñetas/)
})
