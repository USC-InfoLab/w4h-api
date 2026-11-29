/** Readable chat errors. Provider text (raw status, JSON) goes only to Super admins. */
export function publicChatError(err, { keyScope, isSuper = false } = {}) {
  const raw = String(err?.message || err || '');
  const status = err?.status;
  const who = keyScope === 'team' ? 'your Admin' : 'a Super admin';
  let error = 'The assistant could not complete that request. Please try again in a moment.';
  if (/usage limits|specified API usage|credit balance/i.test(raw)) {
    error = `The AI account has reached its spending limit. Ask ${who} to check it.`;
  } else if (status === 429 || status === 529 || /rate.?limit|overloaded/i.test(raw)) {
    error = 'The assistant is busy right now. Please wait a moment and try again.';
  } else if (status === 401 || status === 403 || /invalid.*api.?key|authentication/i.test(raw)) {
    error = `The assistant is not available. Ask ${who} to check the AI key.`;
  }
  return { error, ...(isSuper ? { error_detail: raw } : {}) };
}
