/**
 * "Auto" chat model: the API picks a model for each question from the models this key may call.
 * First rule set (2026-12-08), deliberately simple and visible to the person (the answer says
 * which model replied):
 *   - light: Ask mode, no files, a short question early in the conversation → the cheapest model
 *   - heavy: a data profile or file, a long conversation, or drafting an importer, SQL or a
 *            module → the most capable model
 *   - otherwise → the lab's default model
 * `models` is sorted most expensive first (sortClaudeModelsByCost).
 */
export const AUTO_MODEL = 'auto';

const HEAVY_WORDS = /\b(importer|sql|query|queries|module|contribution|notebook|draft|write (?:a|an|the) (?:report|page|script)|analy[sz]e|compare|model(?:ing)?)\b/i;
const LIGHT_MAX_CHARS = 280;
const HEAVY_TOTAL_CHARS = 24_000;
const HEAVY_TURNS = 12;

function family(id) {
  const s = String(id || '').toLowerCase();
  return ['haiku', 'sonnet', 'opus', 'fable'].find((f) => s.includes(f)) || '';
}

export function pickAutoModel({ models, defaultModel, agent = true, messages = [], files = 0, profiles = 0 }) {
  const list = Array.isArray(models) ? models.filter((m) => m?.id) : [];
  const fallback = defaultModel || list[0]?.id || '';
  if (!list.length) return { model: fallback, reason: 'default' };
  const lastUser = [...messages].reverse().find((m) => m.role === 'user')?.content || '';
  const total = messages.reduce((n, m) => n + String(m.content || '').length, 0);

  // Most capable: the first non-Haiku model (the list is most expensive first).
  const capable = list.find((m) => family(m.id) !== 'haiku')?.id || list[0].id;
  // Cheapest: the newest Haiku if there is one, else the last model.
  const cheap = list.find((m) => family(m.id) === 'haiku')?.id || list[list.length - 1].id;
  const standard = list.some((m) => m.id === defaultModel) ? defaultModel : (list.find((m) => family(m.id) === 'sonnet')?.id || capable);

  if (files > 0 || profiles > 0) return { model: capable, reason: 'files' };
  if (total > HEAVY_TOTAL_CHARS || messages.length > HEAVY_TURNS) return { model: capable, reason: 'long_conversation' };
  if (HEAVY_WORDS.test(lastUser)) return { model: capable, reason: 'drafting_or_analysis' };
  if (!agent && lastUser.length <= LIGHT_MAX_CHARS && messages.length <= 4) return { model: cheap, reason: 'short_question' };
  return { model: standard, reason: 'default' };
}
