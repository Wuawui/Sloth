import assert from 'node:assert/strict'
import test from 'node:test'
import { esDeTextoQwen, MODELOS_QWEN_GENERACION } from '../shared/qwen.ts'
import { esfuerzoQwen, modeloQwen, modelosDeQwen, ventanaQwen } from './qwen.ts'

test('Qwen: el prefijo se quita y los de texto del plan salen siempre, sin repetir y en su orden', () => {
  assert.equal(modeloQwen('qwen:qwen4-max'), 'qwen4-max')
  assert.equal(modeloQwen('qwen:deepseek-v4.1-flash-1214'), 'deepseek-v4.1-flash-1214')

  const modelos = modelosDeQwen()
  assert.deepEqual(modelos.map((m) => m.id), ['qwen:deepseek-v4.1-flash-1214', 'qwen:glm-5.4', 'qwen:qwen3.8-max', 'qwen:qwen4-max'])
  assert.equal(modelos[0].label, 'Qwen · DeepSeek V4.1 Flash 1214')
  assert.deepEqual(modelos[0].efforts, ['low', 'high', 'max'])
  assert.equal(modelos[0].defaultEffort, 'high')
  assert.ok(modelos.every((m) => m.defaultEffort === 'high' && m.efforts.length === 3))

  // QwenCloud solo acepta low, high y max en reasoning_effort; un hilo viejo con medium o xhigh se lleva al válido más cercano.
  assert.equal(esfuerzoQwen('low'), 'low')
  assert.equal(esfuerzoQwen('high'), 'high')
  assert.equal(esfuerzoQwen('max'), 'max')
  assert.equal(esfuerzoQwen('medium'), 'high')
  assert.equal(esfuerzoQwen('xhigh'), 'max')
  assert.equal(esfuerzoQwen('cualquiera'), undefined)
  assert.equal(esfuerzoQwen(undefined), undefined)
  assert.equal(ventanaQwen('qwen:qwen4-max'), 1_000_000)

  // Lo que devuelva la API se suma al final, sin repetir los del plan ni colar los de imagen, video y audio.
  const conApi = modelosDeQwen(['qwen4-max', 'qwen3.8-flash', ...MODELOS_QWEN_GENERACION, 'nuevo-modelo'])
  assert.deepEqual(
    conApi.map((m) => m.id),
    ['qwen:deepseek-v4.1-flash-1214', 'qwen:glm-5.4', 'qwen:qwen3.8-max', 'qwen:qwen4-max', 'qwen:qwen3.8-flash', 'qwen:nuevo-modelo']
  )
  assert.equal(conApi.find((m) => m.id === 'qwen:qwen3.8-flash')?.label, 'Qwen · Qwen3.8 Flash')
  assert.equal(conApi.at(-1)?.label, 'Qwen · nuevo-modelo')
})

test('Qwen: los modelos de generación y el clasificador no se ofrecen como modelos de un hilo', () => {
  for (const m of MODELOS_QWEN_GENERACION) assert.equal(esDeTextoQwen(m), false, m)
  assert.equal(esDeTextoQwen('decision-model'), false)
  for (const m of ['deepseek-v4.1-flash-1214', 'glm-5.4', 'qwen3.8-max', 'qwen4-max']) assert.equal(esDeTextoQwen(m), true, m)
})
