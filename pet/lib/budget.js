// How many Claude calls the pet may make: no more than `dailyCap` per
// calendar day, and none closer than `minGapMs` to the last one. A call the
// budget refuses is simply not made; the pet stays quiet instead.

export function createBudget({ dailyCap, minGapMs, now = () => Date.now() }) {
  let day = null;
  let used = 0;
  let last = -Infinity;

  function today() {
    const d = new Date(now());
    return `${d.getFullYear()}-${d.getMonth()}-${d.getDate()}`;
  }

  return {
    // May a call be made now? `urgent` (the user clicked the elephant) skips
    // the gap but not the daily cap.
    allow({ urgent = false } = {}) {
      const t = today();
      if (t !== day) { day = t; used = 0; }
      if (used >= dailyCap) return false;
      if (!urgent && now() - last < minGapMs) return false;
      used += 1;
      last = now();
      return true;
    },
    used: () => used,
  };
}
