import type { AgentBackend } from '../backend.js';
import { GeminiSession, type GeminiSessionOptions } from './session.js';

export function createGeminiSession(options: GeminiSessionOptions): AgentBackend {
  return new GeminiSession(options);
}
