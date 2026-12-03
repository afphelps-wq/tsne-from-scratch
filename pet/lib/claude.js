// The one place the pet calls Claude. Every answer has the shape of
// ANSWER_SCHEMA (lib/prompts.js), or null when no call was made or it failed.

import Anthropic from '@anthropic-ai/sdk';
import { ANSWER_SCHEMA, SYSTEM } from './prompts.js';
import { VOICE, pick } from './voice.js';

export function createClaude({ apiKey, model, effort, budget, log = console }) {
  const client = new Anthropic({ apiKey });

  // ask(input, { urgent }) -> { worth_saying, say, mood, leave, dataset } | null
  // input is the user text, or a whole messages array (chat).
  async function ask(input, { urgent = false } = {}) {
    if (!budget.allow({ urgent })) return null;
    try {
      const response = await client.beta.messages.create({
        model,
        max_tokens: 2000,
        betas: ['server-side-fallback-2026-07-01'],
        fallbacks: 'default',             // a declined request is re-run on Anthropic's recommended fallback model
        output_config: { effort, format: { type: 'json_schema', schema: ANSWER_SCHEMA } },
        system: [{ type: 'text', text: SYSTEM, cache_control: { type: 'ephemeral' } }],
        messages: typeof input === 'string' ? [{ role: 'user', content: input }] : input,
      });
      if (response.stop_reason === 'refusal') return null;
      const text = response.content.filter((b) => b.type === 'text').map((b) => b.text).join('');
      return JSON.parse(text);
    } catch (error) {
      if (error instanceof Anthropic.AuthenticationError) {
        return { worth_saying: true, say: pick(VOICE.badKey), mood: 'concerned', leave: false, dataset: null };
      }
      if (error instanceof Anthropic.RateLimitError) {
        log.warn('Claude rate limit; staying quiet this time.');
      } else if (error instanceof Anthropic.APIError) {
        log.warn(`Claude API error ${error.status}: ${error.message}`);
      } else {
        log.warn(`Claude call failed: ${error.message}`);
      }
      return null;
    }
  }

  return { ask };
}
