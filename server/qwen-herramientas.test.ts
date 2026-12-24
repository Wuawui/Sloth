import assert from 'node:assert/strict'
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import type { AgentEvent } from '../shared/types.ts'
import { buscarEnWeb, crearHerramientas, htmlATexto, resolverRuta } from './qwen-herramientas.ts'

function entorno(t: { after(fn: () => void): void }) {
  const dir = mkdtempSync(join(tmpdir(), 'sloth-qwen-tools-'))
  t.after(() => rmSync(dir, { recursive: true, force: true, maxRetries: 3 }))
  const eventos: AgentEvent[] = []
  const herramientas = crearHerramientas({
    cwd: dir,
    emitir: (e) => eventos.push(e),
    onDraft: () => {},
    alCambiarFondo: () => {},
    carpetaImagenes: join(dir, 'imagenes')
  })
  t.after(() => herramientas.cerrar())
  const signal = new AbortController().signal
  return { dir, eventos, herramientas, signal }
}

test('Qwen herramientas: Write, Read, Edit, Grep y Glob trabajan en la carpeta del hilo', async (t) => {
  const { dir, herramientas, signal } = entorno(t)
  const nombres = (await herramientas.definiciones()).map((h) => h.function.name)
  for (const n of ['Bash', 'Read', 'Write', 'Edit', 'Glob', 'Grep', 'WebFetch', 'WebSearch', 'TaskStop']) assert.ok(nombres.includes(n), n)
  assert.ok(!nombres.includes('Agent'), 'Agent lo agrega el agente, no la caja de herramientas')

  const r1 = await herramientas.ejecutar('Write', { file_path: 'sub/a.txt', content: 'hola mundo\nsegunda linea\n' }, 'w1', signal)
  assert.ok(!r1.error)
  assert.equal(readFileSync(join(dir, 'sub', 'a.txt'), 'utf8'), 'hola mundo\nsegunda linea\n')

  const leido = await herramientas.ejecutar('Read', { file_path: 'sub/a.txt' }, 'r1', signal)
  assert.match(leido.contenido, /1→hola mundo/)
  assert.match(leido.contenido, /2→segunda linea/)

  const editado = await herramientas.ejecutar('Edit', { file_path: 'sub/a.txt', old_string: 'mundo', new_string: 'Qwen' }, 'e1', signal)
  assert.ok(!editado.error)
  assert.equal(readFileSync(join(dir, 'sub', 'a.txt'), 'utf8'), 'hola Qwen\nsegunda linea\n')

  const repetido = await herramientas.ejecutar('Edit', { file_path: 'sub/a.txt', old_string: 'linea', new_string: 'x' }, 'e2', signal)
  assert.equal(repetido.error, undefined)
  const noExiste = await herramientas.ejecutar('Edit', { file_path: 'sub/a.txt', old_string: 'no está', new_string: 'x' }, 'e3', signal)
  assert.equal(noExiste.error, true)

  const grep = await herramientas.ejecutar('Grep', { pattern: 'Qwen', output_mode: 'content', '-n': true }, 'g1', signal)
  assert.match(grep.contenido, /sub[\\/]a\.txt:1:hola Qwen/)
  const archivos = await herramientas.ejecutar('Grep', { pattern: 'Qwen', output_mode: 'files_with_matches' }, 'g2', signal)
  assert.match(archivos.contenido, /sub[\\/]a\.txt/)

  const glob = await herramientas.ejecutar('Glob', { pattern: '**/*.txt' }, 'gl1', signal)
  assert.match(glob.contenido, /a\.txt/)

  const falta = await herramientas.ejecutar('Read', { file_path: 'no-existe.txt' }, 'r2', signal)
  assert.equal(falta.error, true)
  assert.match(falta.contenido, /No existe el archivo/)
})

test('Qwen herramientas: Bash ejecuta comandos y devuelve su salida', async (t) => {
  const { dir, eventos, herramientas, signal } = entorno(t)
  const r = await herramientas.ejecutar('Bash', { command: 'echo hola-qwen-nativo' }, 'b1', signal)
  assert.ok(!r.error, r.contenido)
  assert.match(r.contenido, /hola-qwen-nativo/)
  // Lo que escribe en la carpeta del hilo queda ahí.
  await herramientas.ejecutar('Bash', { command: 'node -e "require(\'fs\').writeFileSync(\'hecho.txt\',\'ok\')"' }, 'b2', signal)
  assert.equal(readFileSync(join(dir, 'hecho.txt'), 'utf8'), 'ok')
  assert.ok(eventos.some((e) => e.t === 'tool_update' && e.id === 'b1' && e.delta?.includes('hola-qwen-nativo')))
})

test('Qwen herramientas: WebSearch lee los resultados de Bing y htmlATexto limpia el HTML', async () => {
  const html = `
    <li class="b_algo"><h2><a href="https://www.bing.com/ck/a?!&amp;&amp;p=x&amp;u=a1${Buffer.from('https://ejemplo.test/a', 'utf8').toString('base64url')}">Título <b>uno</b></a></h2><p>Resumen &amp; uno</p></li>
    <li class="b_algo"><h2><a href="https://directo.test/b">Directo</a></h2><div class="b_caption"><p>Resumen dos</p></div></li>
  `
  const resultados = await buscarEnWeb('algo', (async () => new Response(html, { status: 200, headers: { 'content-type': 'text/html' } })) as unknown as typeof fetch)
  assert.equal(resultados.length, 2)
  assert.equal(resultados[0].url, 'https://ejemplo.test/a')
  assert.equal(resultados[0].titulo, 'Título uno')
  assert.equal(resultados[0].resumen, 'Resumen & uno')
  assert.equal(resultados[1].url, 'https://directo.test/b')
  assert.equal(htmlATexto('<html><head><script>x()</script></head><body><h1>Hola</h1><p>Mundo &amp; más</p></body></html>'), 'Hola\n\nMundo & más')
})

test('Qwen herramientas: resolverRuta entiende rutas relativas, ~ y /c/ de Git Bash en Windows', () => {
  const cwd = join(tmpdir(), 'qwen-cwd')
  assert.equal(resolverRuta('sub/a.txt', cwd), join(cwd, 'sub', 'a.txt'))
  assert.ok(resolverRuta('~/a.txt', cwd).endsWith(join('a.txt')))
  if (process.platform === 'win32') assert.match(resolverRuta('/c/Users/x/a.txt', cwd), /^C:\\Users\\x\\a\.txt$/)
  assert.ok(existsSync(tmpdir()))
})
