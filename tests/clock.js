// Advance clip timers and the ringside playback clock together. Let fetch promises settle between callbacks.
let now = 0;
const timers = new Set();
Object.defineProperty(performance, "now", {value: () => now});
globalThis.setTimeout = (callback, ms) => {
  const timer = {at: now + ms, callback};
  timers.add(timer);
  return timer;
};
globalThis.clearTimeout = timer => timers.delete(timer);
const flush = () => new Promise(resolve => setImmediate(resolve));
async function sleep(ms) {
  await flush();
  const end = now + ms;
  for (;;) {
    const next = [...timers].sort((a, b) => a.at - b.at)[0];
    if (!next || next.at > end) break;
    timers.delete(next);
    now = next.at;
    next.callback();
    await flush();
  }
  now = end;
}
