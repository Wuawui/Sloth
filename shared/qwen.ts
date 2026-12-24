/**
 * Lo que comparte la integración nativa de Qwen Token Plan (QwenCloud): sus direcciones, dónde se ve el uso y los modelos
 * del plan. El servidor la usa en `server/qwen.ts`, `qwen-llm.ts` y `qwen-agente.ts`; la interfaz, en Opciones, para
 * decir qué modelos trae el plan.
 */
export const QWEN_API = 'https://token-plan.maas.qwencloudapi.com'
/** La API compatible con la de OpenAI: el catálogo y las conversaciones con herramientas. */
export const QWEN_CATALOGO = `${QWEN_API}/compatible-mode/v1/models`
export const QWEN_CHAT = `${QWEN_API}/compatible-mode/v1/chat/completions`
export const QWEN_USO = 'https://home.qwencloud.com/analytics/token-plan'
export const QWEN_LLAVES = 'https://home.qwencloud.com/api-keys'

/** Los modelos de texto del Token Plan, en su orden: salen aunque la API no conteste la lista. */
export const MODELOS_QWEN_TEXTO = ['deepseek-v4.1-flash-1214', 'glm-5.4', 'qwen3.8-max', 'qwen4-max'] as const
/** Los de imagen, video y audio del plan: van por su propia API y no llevan un hilo de agente. */
export const MODELOS_QWEN_GENERACION = ['wan3.0-video', 'happyhorse-1.1-r2v', 'happyhorse-1.1-t2v', 'happyhorse-1.1-i2v', 'happywan', 'qwen-image-3.0-pro', 'qwen-audio-3.0-tts-plus', 'qwen-audio-3.0-asr-flash'] as const

/** Si un id del catálogo de Qwen puede llevar un hilo de agente (texto) o es de imagen, video, audio o clasificador. */
export const esDeTextoQwen = (id: string) =>
  !(MODELOS_QWEN_GENERACION as readonly string[]).includes(id) &&
  !/(image|video|tts|asr|audio|speech|realtime|embedding|rerank|decision-model|happyhorse|happywan|^wan\d)/i.test(id)
