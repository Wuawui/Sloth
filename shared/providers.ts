/**
 * Los agentes con que trabaja Sloth. Claude va sin prefijo; los demás llevan el suyo en el id del modelo
 * (`codex:gpt-5.6`, `grok:grok-build`) para no mezclar catálogos ni sesiones de proveedores.
 */
export const PROVEEDORES = ['claude', 'codex', 'opencode', 'deepseek', 'qwen', 'openrouter', 'freellmapi', 'ollama', 'grok', 'antigravity', 'gemini', 'cursor', 'muse', 'pi', 'omp', 'sloth'] as const
export type Proveedor = (typeof PROVEEDORES)[number]

export const proveedorDe = (model: string): Proveedor => {
  const p = model.split(':', 1)[0] as Proveedor
  return model.includes(':') && PROVEEDORES.includes(p) ? p : 'claude'
}

/**
 * Cómo se le dice a cada proveedor donde se habla de quien te ayuda, de tu plan o de tu cuenta: Codex corre con la cuenta
 * de ChatGPT. En el selector de modelos sigue siendo «Codex».
 */
export const NOMBRE_AGENTE: Record<Proveedor, string> = {
  claude: 'Claude',
  codex: 'ChatGPT',
  opencode: 'OpenCode',
  deepseek: 'DeepSeek',
  qwen: 'Qwen',
  openrouter: 'OpenRouter',
  freellmapi: 'FreeLLMAPI',
  ollama: 'Ollama',
  grok: 'Grok',
  antigravity: 'Antigravity',
  gemini: 'Gemini',
  cursor: 'Cursor',
  muse: 'Muse Code',
  pi: 'Pi',
  omp: 'omp',
  sloth: 'Sloth Agents'
}

/**
 * Los que no traen programa: trabajan en el Claude Code de Sloth, con otra API (`server/otra-api.ts`). La del plan
 * (`sloth`) la trae `privado/` (`server/extras.ts`).
 */
const EN_CLAUDE = ['deepseek', 'qwen', 'openrouter', 'freellmapi', 'ollama', 'sloth'] as const
export type Programa = Exclude<Proveedor, (typeof EN_CLAUDE)[number]>

/**
 * Los que corren dentro de Sloth, sin programa externo ni Claude Code: Qwen habla directo con QwenCloud desde el servidor
 * (`server/qwen-agente.ts`). `programaDe` sigue diciendo 'claude' para ellos solo para que nada intente bajar un programa.
 */
export const NATIVOS = ['qwen'] as const
export const esNativo = (p: Proveedor) => (NATIVOS as readonly Proveedor[]).includes(p)

/** El programa que corre a cada agente: DeepSeek, OpenRouter, FreeLLMAPI, Ollama y Sloth Agents usan el mismo Claude Code. */
export const programaDe = (p: Proveedor): Programa => ((EN_CLAUDE as readonly Proveedor[]).includes(p) ? 'claude' : (p as Programa))

/** Ollama no tiene llave: se guarda la que su guía manda poner en `ANTHROPIC_AUTH_TOKEN`, que no mira. */
export const LLAVE_OLLAMA = 'ollama'
