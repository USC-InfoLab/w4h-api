/**
 * Progress while nothing is visible yet: the model thinking, or writing a large tool input
 * (a spec.yaml or a test file can take a minute before the tool runs). Emits
 * { type: 'status', text } events; the chat shows a file being written as a step in progress.
 * Used by the API agent loop and the Claude Code dev path.
 */
export function toolInputProgress(onEvent = () => {}, { throttleMs = 700 } = {}) {
  let building = null;
  let lastAt = 0;
  return {
    thinking() {
      onEvent({ type: 'status', text: 'Thinking' });
    },
    start(name) {
      building = { name: String(name || '').replace(/^mcp__w4h__/, ''), chars: 0, raw: '', path: '' };
      lastAt = 0;
      onEvent({ type: 'status', text: `Preparing ${building.name}` });
    },
    delta(partial) {
      if (!building) return;
      const chunk = partial || '';
      building.chars += chunk.length;
      if (!building.path) {
        building.raw += chunk;
        building.path = /"path"\s*:\s*"([^"]{1,120})"/.exec(building.raw)?.[1] || '';
        if (building.path || building.raw.length > 4000) building.raw = '';
      }
      const now = Date.now();
      if (now - lastAt < throttleMs) return;
      lastAt = now;
      const what = building.path ? `Writing ${building.path}` : `Preparing ${building.name}`;
      onEvent({ type: 'status', text: `${what} · ${(building.chars / 1024).toFixed(1)} KB` });
    },
    stop() {
      building = null;
    },
  };
}
