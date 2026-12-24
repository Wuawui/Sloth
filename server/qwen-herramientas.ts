import { spawn, type ChildProcess } from 'node:child_process'
import { existsSync, globSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { basename, dirname, extname, isAbsolute, join, resolve } from 'node:path'
import type { AgentEvent, FileDraft } from '../shared/types.ts'
import type { McpStdioServerConfig } from '@anthropic-ai/claude-agent-sdk'
import { IMAGE_TYPES } from './agent.ts'
import { herramientasHilo } from './herramientas-hilo.ts'
import { matarArbol, RpcLineas } from './rpc-lineas.ts'
import type { HerramientaQwen } from './qwen-llm.ts'

/**
 * Las herramientas del agente Qwen nativo, las mismas que usan las skills de Sloth con Claude Code: Bash, Read, Write,
 * Edit, Glob, Grep, WebFetch, WebSearch y las de los MCP de Sloth (navegador, voz, flow, meta). Las de Sloth se hablan por
 * stdio con JSON-RPC por líneas (`RpcLineas`), con `mcp__<servidor>__<herramienta>`.
 *
 * Todo corre dentro del servidor de Sloth: no hay Claude Code ni otro programa de agente. Las herramientas de consola
 * corren en Git Bash en Windows (o en el shell del sistema), en la carpeta del hilo; lo que se pide en segundo plano
 * avisa al terminar para que Qwen siga.
 */

export interface ResultadoHerramienta {
  contenido: string
  error?: boolean
  /** Imágenes que la herramienta leyó o sacó (una captura, una foto): se le adjuntan al modelo en el siguiente mensaje. */
  imagenes?: { ruta: string; mime: string }[]
}

export interface OpcionesHerramientas {
  cwd: string
  lote?: boolean
  hilo?: string
  sinHerramientas?: string[]
  emitir(e: AgentEvent): void
  onDraft?(d: FileDraft): void
  /** Avisa que cambió la lista de tareas en segundo plano (sus descripciones). */
  alCambiarFondo(tareas: string[]): void
  /** Una tarea en segundo plano terminó. `salida` es lo último que escribió. */
  alTerminarFondo?(id: string, descripcion: string, salida: string, esError: boolean): void
  /** Dónde se guardan las imágenes que se le adjuntan al modelo (fuera del repo si se puede). */
  carpetaImagenes: string
  fetch?: typeof fetch
}

export interface Herramientas {
  /** Las definiciones para la API (las de los MCP se piden la primera vez). */
  definiciones(): Promise<HerramientaQwen[]>
  ejecutar(nombre: string, entrada: any, id: string, signal: AbortSignal): Promise<ResultadoHerramienta>
  /** Las descripciones de lo que sigue corriendo en segundo plano. */
  tareasFondo(): string[]
  detenerTarea(id: string): string
  /** Mata lo que corre en primer plano (al detener el turno). */
  matarActivos(): void
  cerrar(): void
}

const MAX_SALIDA = 30_000
const recortar = (texto: string, max = MAX_SALIDA) =>
  texto.length <= max ? texto : `[...salida recortada; se conserva el final...]\n${texto.slice(texto.length - max)}`

/** Busca Git Bash en Windows; `null` si no está (se usa PowerShell). */
function bashDelSistema(): string | null {
  if (process.platform !== 'win32') return existsSync('/bin/bash') ? '/bin/bash' : existsSync('/bin/sh') ? '/bin/sh' : null
  const candidatos = [
    process.env.SLOTH_BASH,
    join(process.env.ProgramFiles ?? 'C:\\Program Files', 'Git', 'bin', 'bash.exe'),
    join(process.env.ProgramFiles ?? 'C:\\Program Files', 'Git', 'usr', 'bin', 'bash.exe'),
    join(process.env['ProgramFiles(x86)'] ?? 'C:\\Program Files (x86)', 'Git', 'bin', 'bash.exe'),
    join(process.env.LOCALAPPDATA ?? '', 'Programs', 'Git', 'bin', 'bash.exe')
  ].filter((p): p is string => !!p)
  return candidatos.find((p) => existsSync(p)) ?? null
}

let bashCache: { ruta: string | null } | undefined
const bash = () => (bashCache ??= { ruta: bashDelSistema() }).ruta

/** `cmd` y argumentos para correr un comando de consola en la plataforma actual. */
export function shellDe(comando: string): { cmd: string; args: string[] } {
  const b = bash()
  if (process.platform === 'win32') {
    if (b) return { cmd: b, args: ['-lc', comando] }
    return { cmd: 'powershell.exe', args: ['-NoProfile', '-NonInteractive', '-Command', comando] }
  }
  return { cmd: b ?? '/bin/sh', args: ['-lc', comando] }
}

/** «C:\...», «~/...» o una ruta relativa a la carpeta del hilo. En Windows entiende también `/c/...` de Git Bash. */
export function resolverRuta(p: unknown, cwd: string): string {
  let s = String(p ?? '').trim()
  if (!s) return cwd
  if (s === '~') s = homedir()
  else if (s.startsWith('~/') || s.startsWith('~\\')) s = join(homedir(), s.slice(2))
  if (process.platform === 'win32') {
    const m = /^\/([a-zA-Z])\/(.*)$/.exec(s)
    if (m) s = `${m[1].toUpperCase()}:\\${m[2].replace(/\//g, '\\')}`
  }
  return isAbsolute(s) ? resolve(s) : resolve(cwd, s)
}

const decodificarEntidades = (s: string) =>
  s
    .replace(/&#x([0-9a-f]+);/gi, (_, h) => String.fromCodePoint(parseInt(h, 16)))
    .replace(/&#(\d+);/g, (_, n) => String.fromCodePoint(Number(n)))
    .replace(/&(amp|lt|gt|quot|apos|nbsp);/g, (_, e) => ({ amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ' })[e as 'amp'])

const sinEtiquetas = (s: string) => decodificarEntidades(s.replace(/<[^>]*>/g, ' ')).replace(/[ \t]+/g, ' ').trim()

export function htmlATexto(html: string): string {
  return decodificarEntidades(
    html
      .replace(/<(script|style|noscript|svg|template)[\s\S]*?<\/\1>/gi, ' ')
      .replace(/<!--[\s\S]*?-->/g, ' ')
      .replace(/<\/?(br|p|div|li|ul|ol|tr|table|section|article|header|footer|h[1-6]|title)[^>]*>/gi, '\n')
      .replace(/<[^>]+>/g, ' ')
  )
    .replace(/[ \t]+/g, ' ')
    .replace(/\n\s*\n\s*\n+/g, '\n\n')
    .trim()
}

/** La URL real de un resultado de Bing (viene como redirección `/ck/a?...&u=a1<base64>`). */
function urlDeBing(href: string): string {
  const limpia = decodificarEntidades(href)
  try {
    const u = new URL(limpia, 'https://www.bing.com')
    const codificado = u.searchParams.get('u')
    if (codificado?.startsWith('a1')) {
      const real = Buffer.from(codificado.slice(2), 'base64url').toString('utf8')
      if (/^https?:\/\//i.test(real)) return real
    }
  } catch {}
  return limpia
}

export interface ResultadoBusqueda {
  titulo: string
  url: string
  resumen: string
}

/** Busca en la web en Bing (HTML) y devuelve hasta diez resultados. */
export async function buscarEnWeb(consulta: string, fetchImpl: typeof fetch = fetch): Promise<ResultadoBusqueda[]> {
  const res = await fetchImpl(`https://www.bing.com/search?q=${encodeURIComponent(consulta)}&setlang=es`, {
    headers: {
      'user-agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36',
      'accept-language': 'es-MX,es;q=0.9,en;q=0.8'
    },
    signal: AbortSignal.timeout(25_000)
  })
  if (!res.ok) throw new Error(`Bing respondió ${res.status}.`)
  const html = await res.text()
  const bloques = html.split(/<li class="b_algo"/i).slice(1)
  const salida: ResultadoBusqueda[] = []
  for (const bloque of bloques) {
    if (salida.length >= 10) break
    const enlace = /<h2[^>]*>[\s\S]*?<a[^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/i.exec(bloque)
    if (!enlace) continue
    const url = urlDeBing(enlace[1])
    if (!/^https?:\/\//i.test(url)) continue
    const resumen = /<p[^>]*>([\s\S]*?)<\/p>/i.exec(bloque)?.[1] ?? ''
    salida.push({ titulo: sinEtiquetas(enlace[2]), url, resumen: sinEtiquetas(resumen) })
  }
  return salida
}

function archivosDeCarpeta(raiz: string, tope = 6000): string[] {
  const salida: string[] = []
  const pila = [raiz]
  const ignorar = new Set(['node_modules', '.git', '.cache'])
  while (pila.length && salida.length < tope) {
    const dir = pila.pop()!
    let entradas
    try {
      entradas = readdirSync(dir, { withFileTypes: true })
    } catch {
      continue
    }
    for (const e of entradas) {
      if (salida.length >= tope) break
      if (e.isDirectory()) {
        if (!ignorar.has(e.name)) pila.push(join(dir, e.name))
      } else if (e.isFile()) salida.push(join(dir, e.name))
    }
  }
  return salida
}

function globEn(base: string, patron: string): string[] {
  const abs = isAbsolute(patron)
  const encontrados = globSync(patron, abs ? {} : { cwd: base })
  return (encontrados as string[]).map((p) => (isAbsolute(p) ? resolve(p) : resolve(base, p))).filter((p) => {
    try {
      return statSync(p).isFile()
    } catch {
      return false
    }
  })
}

function esBinario(bytes: Buffer) {
  const n = Math.min(bytes.length, 4096)
  for (let i = 0; i < n; i++) if (bytes[i] === 0) return true
  return false
}

function esImagen(ruta: string) {
  const ext = extname(ruta).toLowerCase()
  return IMAGE_TYPES[ext] ? true : false
}

/** Un servidor MCP de Sloth (navegador, voz, flow, meta) lanzado por stdio. */
class ServidorMcp {
  rpc: RpcLineas
  herramientas: { name: string; description?: string; inputSchema?: any }[] = []
  nombre: string
  constructor(nombre: string, cfg: McpStdioServerConfig, cwd: string) {
    this.nombre = nombre
    const env = { ...process.env, ...Object.fromEntries(Object.entries(cfg.env ?? {}).filter(([, v]) => typeof v === 'string')) } as NodeJS.ProcessEnv
    this.rpc = new RpcLineas(`MCP ${nombre}`, cfg.command, cfg.args ?? [], { cwd, env }, {
      alAvisar: () => {},
      alPedir: (metodo) => {
        if (metodo === 'ping') return {}
        if (metodo === 'roots/list') return { roots: [] }
        throw new Error('Sloth no admite esa petición del MCP.')
      },
      alCerrar: () => {}
    })
  }
  async iniciar() {
    await this.rpc.request('initialize', { protocolVersion: '2024-11-05', capabilities: {}, clientInfo: { name: 'sloth', version: '1' } }, 30_000)
    this.rpc.notify('notifications/initialized')
    const r = await this.rpc.request<{ tools?: { name: string; description?: string; inputSchema?: any }[] }>('tools/list', {}, 30_000)
    this.herramientas = r?.tools ?? []
  }
  llamar(nombre: string, argumentos: any) {
    return this.rpc.request<any>('tools/call', { name: nombre, arguments: argumentos ?? {} }, 0)
  }
  cerrar() {
    this.rpc.close()
  }
}

export function crearHerramientas(opts: OpcionesHerramientas): Herramientas {
  const quitar = new Set(opts.sinHerramientas ?? [])
  const activos = new Set<ChildProcess>()
  const tareas = new Map<string, { id: string; descripcion: string; proc: ChildProcess; salida: string; inicio: number }>()
  let contadorTareas = 0
  let mcpListo: Promise<ServidorMcp[]> | undefined
  const mcp: ServidorMcp[] = []
  const mcpPorNombre = new Map<string, { servidor: ServidorMcp; herramienta: string }>()
  let contadorImagenes = 0

  const permitida = (nombre: string) => !quitar.has(nombre)
  const tareasFondo = () => [...tareas.values()].map((t) => `${t.descripcion || t.id} [${t.id}]`)

  async function iniciarMcp(): Promise<ServidorMcp[]> {
    const servidores = opts.hilo ? herramientasHilo(opts.lote, opts.hilo) : {}
    const entradas = Object.entries(servidores).filter(([nombre]) => !quitar.has(`mcp__${nombre}`))
    const listos = await Promise.all(
      entradas.map(async ([nombre, cfg]) => {
        try {
          const s = new ServidorMcp(nombre, cfg as McpStdioServerConfig, opts.cwd)
          await s.iniciar()
          return s
        } catch (error) {
          opts.emitir({ t: 'info', text: `El MCP ${nombre} de Sloth no arrancó: ${error instanceof Error ? error.message : String(error)}` })
          return undefined
        }
      })
    )
    for (const s of listos) if (s) mcp.push(s)
    return mcp
  }

  function guardarImagen(data: string, mime: string, id: string): { ruta: string; mime: string } | undefined {
    try {
      mkdirSync(opts.carpetaImagenes, { recursive: true })
      const ext = mime.includes('jpeg') ? 'jpg' : mime.includes('webp') ? 'webp' : mime.includes('gif') ? 'gif' : 'png'
      const ruta = join(opts.carpetaImagenes, `${id.replace(/[^\w-]/g, '_')}-${++contadorImagenes}.${ext}`)
      writeFileSync(ruta, Buffer.from(data, 'base64'))
      return { ruta, mime }
    } catch {
      return undefined
    }
  }

  async function ejecutarBash(entrada: any, id: string, signal: AbortSignal): Promise<ResultadoHerramienta> {
    const comando = String(entrada?.command ?? '').trim()
    if (!comando) return { contenido: 'Falta el comando.', error: true }
    const descripcion = String(entrada?.description ?? '').trim() || comando.split('\n')[0].slice(0, 80)
    const fondo = entrada?.run_in_background === true
    const { cmd, args } = shellDe(comando)
    const proc = spawn(cmd, args, { cwd: opts.cwd, env: process.env, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] })
    let salida = ''
    let terminado = false
    const agregar = (trozo: string) => {
      salida = (salida + trozo).slice(-MAX_SALIDA * 2)
      opts.emitir({ t: 'tool_update', id, delta: trozo })
    }
    proc.stdout?.setEncoding('utf8')
    proc.stderr?.setEncoding('utf8')
    proc.stdout?.on('data', (d: string) => agregar(d))
    proc.stderr?.on('data', (d: string) => agregar(d))

    if (fondo) {
      const tid = `bash_${++contadorTareas}`
      tareas.set(tid, { id: tid, descripcion, proc, salida: '', inicio: Date.now() })
      // Lo que escriba se guarda para el aviso final; el tool_update de este id ya terminó.
      proc.stdout?.removeAllListeners('data')
      proc.stderr?.removeAllListeners('data')
      const guardar = (d: string) => {
        const t = tareas.get(tid)
        if (t) t.salida = (t.salida + d).slice(-MAX_SALIDA * 2)
      }
      proc.stdout?.on('data', guardar)
      proc.stderr?.on('data', guardar)
      opts.alCambiarFondo(tareasFondo())
      proc.on('close', (codigo) => {
        const t = tareas.get(tid)
        tareas.delete(tid)
        opts.alCambiarFondo(tareasFondo())
        opts.alTerminarFondo?.(tid, descripcion, recortar(t?.salida ?? ''), codigo !== 0)
      })
      return { contenido: `Comando en segundo plano con ID ${tid}. Te avisaré cuando termine; no lo esperes con sleep.` }
    }

    activos.add(proc)
    const matar = () => matarArbol(proc)
    signal.addEventListener('abort', matar, { once: true })
    const tope = Number.isFinite(Number(entrada?.timeout)) && Number(entrada.timeout) > 0 ? Math.min(Number(entrada.timeout), 600_000) : 120_000
    const reloj = setTimeout(() => {
      if (!terminado) {
        agregar(`\n[Tiempo agotado: ${Math.round(tope / 1000)} s]`)
        matar()
      }
    }, tope)
    return new Promise<ResultadoHerramienta>((listo) => {
      proc.on('error', (error) => {
        terminado = true
        clearTimeout(reloj)
        activos.delete(proc)
        signal.removeEventListener('abort', matar)
        listo({ contenido: `No se pudo ejecutar: ${error.message}`, error: true })
      })
      proc.on('close', (codigo) => {
        if (terminado) return
        terminado = true
        clearTimeout(reloj)
        activos.delete(proc)
        signal.removeEventListener('abort', matar)
        const texto = recortar(salida.trim())
        const fallo = codigo !== 0
        const contenido = texto || (fallo ? `(sin salida; código ${codigo})` : '(sin salida)')
        listo({ contenido: fallo && !texto ? contenido : `${contenido}${fallo ? `\n\n[Exit code: ${codigo}]` : ''}`, error: fallo })
      })
    })
  }

  async function ejecutarRead(entrada: any, id: string): Promise<ResultadoHerramienta> {
    const ruta = resolverRuta(entrada?.file_path ?? entrada?.path, opts.cwd)
    if (!existsSync(ruta)) return { contenido: `No existe el archivo: ${ruta}`, error: true }
    const st = statSync(ruta)
    if (st.isDirectory()) return { contenido: `${ruta} es una carpeta. Usa Glob o Bash para listarla.`, error: true }
    if (esImagen(ruta)) {
      const mime = IMAGE_TYPES[extname(ruta).toLowerCase()] ?? 'image/png'
      return { contenido: `Imagen leída: ${ruta} (${mime}, ${st.size} bytes). Se adjunta en el siguiente mensaje para que la veas.`, imagenes: [{ ruta, mime }] }
    }
    if (st.size > 5_000_000) return { contenido: `El archivo pesa ${Math.round(st.size / 1024)} KB; es demasiado grande para Read. Usa Grep o Bash.`, error: true }
    const bytes = readFileSync(ruta)
    if (esBinario(bytes)) return { contenido: `El archivo no es de texto (${ruta}).`, error: true }
    const lineas = bytes.toString('utf8').split(/\r?\n/)
    const desde = Math.max(1, Number(entrada?.offset) || 1)
    const limite = Math.max(1, Math.min(Number(entrada?.limit) || 2000, 4000))
    const parte = lineas.slice(desde - 1, desde - 1 + limite)
    const numeradas = parte.map((l, i) => `${String(desde + i).padStart(5)}→${l}`).join('\n')
    const nota = desde + parte.length - 1 < lineas.length ? `\n\n[Más líneas: ${lineas.length} en total; pide offset=${desde + parte.length} para seguir.]` : ''
    return { contenido: numeradas + nota }
  }

  async function ejecutarWrite(entrada: any, id: string): Promise<ResultadoHerramienta> {
    const ruta = resolverRuta(entrada?.file_path ?? entrada?.path, opts.cwd)
    const contenido = String(entrada?.content ?? '')
    try {
      mkdirSync(dirname(ruta), { recursive: true })
      opts.onDraft?.({ id, path: ruta, text: contenido, at: Date.now() })
      writeFileSync(ruta, contenido, 'utf8')
      return { contenido: `Archivo escrito: ${ruta} (${contenido.split('\n').length} líneas, ${Buffer.byteLength(contenido)} bytes)` }
    } catch (error) {
      return { contenido: `No se pudo escribir ${ruta}: ${error instanceof Error ? error.message : String(error)}`, error: true }
    }
  }

  async function ejecutarEdit(entrada: any, id: string): Promise<ResultadoHerramienta> {
    const ruta = resolverRuta(entrada?.file_path ?? entrada?.path, opts.cwd)
    if (!existsSync(ruta)) return { contenido: `No existe el archivo: ${ruta}`, error: true }
    const viejo = String(entrada?.old_string ?? '')
    const nuevo = String(entrada?.new_string ?? '')
    if (!viejo) return { contenido: 'Falta old_string.', error: true }
    const original = readFileSync(ruta, 'utf8')
    const variantes: [string, string][] = [[viejo, nuevo]]
    if (original.includes('\r\n') && !viejo.includes('\r')) variantes.push([viejo.replace(/\n/g, '\r\n'), nuevo.replace(/\n/g, '\r\n')])
    let usado: [string, string] | undefined
    let veces = 0
    for (const v of variantes) {
      const n = original.split(v[0]).length - 1
      if (n > 0) {
        usado = v
        veces = n
        break
      }
    }
    if (!usado) return { contenido: `No encontré old_string en ${ruta}. Lee el archivo con Read y copia el texto exacto.`, error: true }
    if (veces > 1 && entrada?.replace_all !== true) return { contenido: `old_string aparece ${veces} veces en ${ruta}. Da más contexto o usa replace_all: true.`, error: true }
    const reemplazos = entrada?.replace_all === true ? veces : 1
    const resultado = entrada?.replace_all === true ? original.split(usado[0]).join(usado[1]) : original.replace(usado[0], () => usado![1])
    try {
      writeFileSync(ruta, resultado, 'utf8')
      return { contenido: `Editado ${ruta} (${reemplazos} reemplazo(s)).` }
    } catch (error) {
      return { contenido: `No se pudo editar ${ruta}: ${error instanceof Error ? error.message : String(error)}`, error: true }
    }
  }

  async function ejecutarGlob(entrada: any, id: string): Promise<ResultadoHerramienta> {
    const patron = String(entrada?.pattern ?? '').trim()
    if (!patron) return { contenido: 'Falta pattern.', error: true }
    const base = entrada?.path ? resolverRuta(entrada.path, opts.cwd) : opts.cwd
    try {
      const encontrados = globEn(base, patron).slice(0, 1000)
      const texto = encontrados.length ? encontrados.join('\n') : 'No se encontraron archivos.'
      return { contenido: recortar(texto) }
    } catch (error) {
      return { contenido: `Error en Glob: ${error instanceof Error ? error.message : String(error)}`, error: true }
    }
  }

  async function ejecutarGrep(entrada: any, id: string): Promise<ResultadoHerramienta> {
    const patronCrudo = String(entrada?.pattern ?? '')
    if (!patronCrudo) return { contenido: 'Falta pattern.', error: true }
    const base = entrada?.path ? resolverRuta(entrada.path, opts.cwd) : opts.cwd
    if (!existsSync(base)) return { contenido: `No existe la ruta: ${base}`, error: true }
    let flags = ''
    let patron = patronCrudo
    if (patron.startsWith('(?i)')) {
      flags += 'i'
      patron = patron.slice(4)
    }
    if (entrada?.['-i']) flags += 'i'
    if (entrada?.multiline) flags += 'm'
    let re: RegExp
    try {
      re = new RegExp(patron, flags.replace(/(.)\1+/g, '$1'))
    } catch (error) {
      return { contenido: `Patrón inválido: ${error instanceof Error ? error.message : String(error)}`, error: true }
    }
    const glob = typeof entrada?.glob === 'string' && entrada.glob.trim() ? entrada.glob.trim() : undefined
    let archivos: string[]
    try {
      if (statSync(base).isFile()) archivos = [base]
      else if (glob) archivos = globEn(base, glob)
      else archivos = archivosDeCarpeta(base)
    } catch {
      archivos = []
    }
    const modo = ['content', 'files_with_matches', 'count'].includes(entrada?.output_mode) ? entrada.output_mode : 'files_with_matches'
    const conNumero = entrada?.['-n'] === true
    const limite = Math.max(1, Math.min(Number(entrada?.head_limit) || 250, 1000))
    const salida: string[] = []
    let total = 0
    for (const archivo of archivos) {
      if (total >= limite) break
      let st
      try {
        st = statSync(archivo)
      } catch {
        continue
      }
      if (!st.isFile() || st.size > 2_500_000) continue
      let bytes: Buffer
      try {
        bytes = readFileSync(archivo)
      } catch {
        continue
      }
      if (esBinario(bytes)) continue
      const texto = bytes.toString('utf8')
      const rel = archivo.startsWith(base) ? archivo.slice(base.length).replace(/^[\\/]/, '') : archivo
      if (entrada?.multiline) {
        const global = new RegExp(re.source, re.flags.includes('g') ? re.flags : `${re.flags}g`)
        const coincidencias = [...texto.matchAll(global)]
        if (!coincidencias.length) continue
        if (modo === 'files_with_matches') {
          salida.push(rel)
          total++
        } else if (modo === 'count') {
          salida.push(`${rel}:${coincidencias.length}`)
          total += coincidencias.length
        } else {
          for (const m of coincidencias) {
            if (total >= limite) break
            const linea = texto.slice(0, m.index).split('\n').length
            salida.push(`${rel}:${conNumero ? `${linea}:` : ''}${m[0].slice(0, 400)}`)
            total++
          }
        }
        continue
      }
      const lineas = texto.split(/\r?\n/)
      let cuenta = 0
      for (let i = 0; i < lineas.length; i++) {
        if (total >= limite) break
        const l = lineas[i]
        if (!re.test(l)) continue
        cuenta++
        if (modo === 'content') {
          salida.push(`${rel}:${conNumero ? `${i + 1}:` : ''}${l.slice(0, 500)}`)
          total++
        }
      }
      if (cuenta) {
        if (modo === 'files_with_matches') {
          salida.push(rel)
          total++
        } else if (modo === 'count') {
          salida.push(`${rel}:${cuenta}`)
          total += cuenta
        }
      }
    }
    const texto = salida.length ? salida.join('\n') : 'Sin coincidencias.'
    return { contenido: recortar(texto) }
  }

  async function ejecutarWebFetch(entrada: any, id: string): Promise<ResultadoHerramienta> {
    let url: URL
    try {
      url = new URL(String(entrada?.url ?? ''))
    } catch {
      return { contenido: 'URL inválida.', error: true }
    }
    if (!/^https?:$/.test(url.protocol)) return { contenido: 'Solo se pueden leer direcciones http o https.', error: true }
    const hacer = opts.fetch ?? fetch
    try {
      const res = await hacer(url.toString(), {
        headers: {
          'user-agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36',
          accept: 'text/html,application/xhtml+xml,application/json,text/plain;q=0.9,*/*;q=0.8',
          'accept-language': 'es-MX,es;q=0.9,en;q=0.8'
        },
        redirect: 'follow',
        signal: AbortSignal.timeout(30_000)
      })
      const tipo = res.headers.get('content-type') ?? ''
      const cuerpo = (await res.text()).slice(0, 300_000)
      if (!res.ok) return { contenido: `No se pudo leer ${url.toString()}: HTTP ${res.status}.`, error: true }
      const texto = /html/i.test(tipo) || /^\s*<!doctype html/i.test(cuerpo) ? htmlATexto(cuerpo) : cuerpo
      const salida = recortar(`URL: ${res.url || url.toString()}\n\n${texto || '(sin contenido de texto)'}`)
      return { contenido: salida }
    } catch (error) {
      return { contenido: `No se pudo leer ${url.toString()}: ${error instanceof Error ? error.message : String(error)}`, error: true }
    }
  }

  async function ejecutarWebSearch(entrada: any, id: string): Promise<ResultadoHerramienta> {
    const consulta = String(entrada?.query ?? '').trim()
    if (!consulta) return { contenido: 'Falta query.', error: true }
    try {
      let resultados = await buscarEnWeb(consulta, opts.fetch ?? fetch)
      const permitidos: string[] = Array.isArray(entrada?.allowed_domains) ? entrada.allowed_domains : []
      const bloqueados: string[] = Array.isArray(entrada?.blocked_domains) ? entrada.blocked_domains : []
      const dominio = (u: string) => {
        try {
          return new URL(u).hostname.replace(/^www\./, '').toLowerCase()
        } catch {
          return ''
        }
      }
      if (permitidos.length) resultados = resultados.filter((r) => permitidos.some((d) => dominio(r.url).endsWith(String(d).toLowerCase())))
      if (bloqueados.length) resultados = resultados.filter((r) => !bloqueados.some((d) => dominio(r.url).endsWith(String(d).toLowerCase())))
      const texto = resultados.length
        ? resultados.map((r, i) => `${i + 1}. ${r.titulo}\n${r.url}\n${r.resumen}`).join('\n\n')
        : 'Sin resultados.'
      return { contenido: texto }
    } catch (error) {
      return { contenido: `No se pudo buscar: ${error instanceof Error ? error.message : String(error)}`, error: true }
    }
  }

  async function iniciarDefiniciones(): Promise<HerramientaQwen[]> {
    const lista: HerramientaQwen[] = []
    const agregar = (name: string, description: string, parameters: Record<string, unknown>) => {
      if (permitida(name)) lista.push({ type: 'function', function: { name, description, parameters } })
    }
    agregar(
      'Bash',
      'Ejecuta un comando de shell en la carpeta del hilo (Git Bash en Windows, bash en Mac/Linux). Úsalo para scripts, python, node, ffmpeg, npm y comandos de consola. No uses sleep largos ni esperes en bucles: si algo tarda, mándalo con run_in_background y te avisaré al terminar.',
      {
        type: 'object',
        properties: {
          command: { type: 'string', description: 'El comando a ejecutar.' },
          description: { type: 'string', description: 'Qué hace, en pocas palabras.' },
          timeout: { type: 'number', description: 'Milisegundos máximos (por defecto 120000, máximo 600000).' },
          run_in_background: { type: 'boolean', description: 'Ejecutarlo en segundo plano y avisar al terminar.' }
        },
        required: ['command']
      }
    )
    agregar('Read', 'Lee un archivo de texto (con número de línea) o una imagen. Para imágenes, la imagen se adjunta para que la veas. offset y limit son líneas (offset empieza en 1).', {
      type: 'object',
      properties: {
        file_path: { type: 'string', description: 'Ruta del archivo (absoluta o relativa a la carpeta del hilo).' },
        offset: { type: 'number', description: 'Desde qué línea leer (1 por defecto).' },
        limit: { type: 'number', description: 'Cuántas líneas leer (2000 por defecto).' }
      },
      required: ['file_path']
    })
    agregar('Write', 'Escribe un archivo entero (crea las carpetas que falten). Es la forma de crear guiones, JSON, scripts y HTML.', {
      type: 'object',
      properties: {
        file_path: { type: 'string', description: 'Ruta del archivo.' },
        content: { type: 'string', description: 'Contenido completo del archivo.' }
      },
      required: ['file_path', 'content']
    })
    agregar('Edit', 'Reemplaza un texto exacto dentro de un archivo. old_string debe aparecer una sola vez, salvo replace_all: true.', {
      type: 'object',
      properties: {
        file_path: { type: 'string', description: 'Ruta del archivo.' },
        old_string: { type: 'string', description: 'Texto exacto que se reemplaza.' },
        new_string: { type: 'string', description: 'Texto nuevo.' },
        replace_all: { type: 'boolean', description: 'Reemplazar todas las apariciones.' }
      },
      required: ['file_path', 'old_string', 'new_string']
    })
    agregar('Glob', 'Busca archivos por patrón (por ejemplo `**/*.md` o `src/*.ts`) y devuelve sus rutas.', {
      type: 'object',
      properties: {
        pattern: { type: 'string', description: 'Patrón glob.' },
        path: { type: 'string', description: 'Carpeta donde buscar (por defecto la del hilo).' }
      },
      required: ['pattern']
    })
    agregar('Grep', 'Busca una expresión regular en archivos y devuelve las coincidencias.', {
      type: 'object',
      properties: {
        pattern: { type: 'string', description: 'Expresión regular.' },
        path: { type: 'string', description: 'Archivo o carpeta (por defecto la del hilo).' },
        glob: { type: 'string', description: 'Filtro de archivos, por ejemplo `*.py`.' },
        output_mode: { type: 'string', enum: ['content', 'files_with_matches', 'count'], description: 'Qué devolver.' },
        '-n': { type: 'boolean', description: 'Con output_mode content, mostrar el número de línea.' },
        '-i': { type: 'boolean', description: 'Sin distinguir mayúsculas.' },
        multiline: { type: 'boolean', description: 'Permitir coincidencias de varias líneas.' },
        head_limit: { type: 'number', description: 'Máximo de resultados.' }
      },
      required: ['pattern']
    })
    agregar('WebFetch', 'Lee una páginas web o URL http/https y devuelve su texto (HTML convertido a texto).', {
      type: 'object',
      properties: {
        url: { type: 'string', description: 'Dirección http o https.' },
        prompt: { type: 'string', description: 'Qué quieres saber de la página (opcional).' }
      },
      required: ['url']
    })
    agregar('WebSearch', 'Busca en la web (Bing) y devuelve títulos, direcciones y resúmenes.', {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Qué buscar.' },
        allowed_domains: { type: 'array', items: { type: 'string' }, description: 'Solo estos dominios.' },
        blocked_domains: { type: 'array', items: { type: 'string' }, description: 'Sin estos dominios.' }
      },
      required: ['query']
    })
    agregar('TaskStop', 'Detiene una tarea en segundo plano por su id.', {
      type: 'object',
      properties: { task_id: { type: 'string', description: 'Id de la tarea (por ejemplo bash_1).' } },
      required: ['task_id']
    })

    if (!mcpListo) mcpListo = iniciarMcp()
    const servidores = await mcpListo
    for (const s of servidores) {
      for (const t of s.herramientas) {
        const nombre = `mcp__${s.nombre}__${t.name}`
        if (quitar.has(nombre)) continue
        const schema = t.inputSchema && typeof t.inputSchema === 'object' ? { ...t.inputSchema } : {}
        if (!schema.type) schema.type = 'object'
        if (!schema.properties) schema.properties = {}
        mcpPorNombre.set(nombre, { servidor: s, herramienta: t.name })
        lista.push({ type: 'function', function: { name: nombre, description: t.description ?? `Herramienta ${t.name} del MCP ${s.nombre} de Sloth.`, parameters: schema } })
      }
    }
    return lista
  }

  return {
    definiciones: iniciarDefiniciones,
    async ejecutar(nombre, entrada, id, signal) {
      try {
        if (nombre === 'Bash') return await ejecutarBash(entrada ?? {}, id, signal)
        if (nombre === 'Read') return await ejecutarRead(entrada ?? {}, id)
        if (nombre === 'Write') return await ejecutarWrite(entrada ?? {}, id)
        if (nombre === 'Edit') return await ejecutarEdit(entrada ?? {}, id)
        if (nombre === 'Glob') return await ejecutarGlob(entrada ?? {}, id)
        if (nombre === 'Grep') return await ejecutarGrep(entrada ?? {}, id)
        if (nombre === 'WebFetch') return await ejecutarWebFetch(entrada ?? {}, id)
        if (nombre === 'WebSearch') return await ejecutarWebSearch(entrada ?? {}, id)
        if (nombre === 'TaskStop') return { contenido: this.detenerTarea(String(entrada?.task_id ?? '')) }
        const encontrada = mcpPorNombre.get(nombre)
        if (encontrada) {
          const r = await encontrada.servidor.llamar(encontrada.herramienta, entrada ?? {})
          const textos: string[] = []
          const imagenes: { ruta: string; mime: string }[] = []
          for (const c of r?.content ?? []) {
            if (c?.type === 'text' && typeof c.text === 'string') textos.push(c.text)
            else if (c?.type === 'image' && typeof c.data === 'string') {
              const mime = String(c.mimeType ?? 'image/png')
              const guardada = guardarImagen(c.data, mime, id)
              if (guardada) imagenes.push(guardada)
            } else if (c?.type === 'resource' && typeof c.resource?.text === 'string') textos.push(c.resource.text)
          }
          const contenido = recortar(textos.join('\n') || (r ? JSON.stringify(r) : ''))
          const error = r?.isError === true
          return { contenido, error, ...(imagenes.length ? { imagenes } : {}) }
        }
        return { contenido: `La herramienta ${nombre} no existe en Sloth.`, error: true }
      } catch (error) {
        const mensaje = error instanceof Error ? error.message : String(error)
        return { contenido: `Error en ${nombre}: ${mensaje}`, error: true }
      }
    },
    tareasFondo,
    detenerTarea(id) {
      const t = tareas.get(id)
      if (!t) {
        const hecha = [...tareas.values()].find((x) => x.descripcion === id)
        if (!hecha) return `No hay ninguna tarea en segundo plano con id ${id}.`
        matarArbol(hecha.proc)
        return `Tarea ${id} detenida.`
      }
      matarArbol(t.proc)
      return `Tarea ${id} detenida.`
    },
    matarActivos() {
      for (const proc of activos) matarArbol(proc)
      activos.clear()
    },
    cerrar() {
      for (const proc of activos) matarArbol(proc)
      activos.clear()
      for (const t of tareas.values()) matarArbol(t.proc)
      tareas.clear()
      for (const s of mcp) {
        try {
          s.cerrar()
        } catch {}
      }
    }
  }
}

/** El nombre corto de una ruta para los avisos. */
export const nombreDeArchivo = (r: string) => basename(r)
