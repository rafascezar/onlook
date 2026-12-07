import { spawn, type ChildProcess } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { createInterface } from 'node:readline';
import type {
  AgentConnection,
  EffortLevel,
  MidTurnPolicy,
  PermissionMode,
  PromptAttachment,
  PromptOrigin,
  QuestionAnswers,
  SessionErrorCode,
  StudioEvent,
  WelcomeProject,
  ModelChoice,
} from '@studio/events';
import { briefing, type StarterBriefing } from '../../../instructions/context.js';
import { log } from '../../log/index.js';
import type { AgentBackend, BackendState, ModelPick } from '../backend.js';
import { EventLog, type SessionEndSummary, type TurnSummary } from '../event-log.js';
import { sessionBriefingContext } from '../briefing-context.js';
import type { StudioToolSinks } from '../studio-tools.js';
import { GeminiMcpBridge } from './mcp-bridge.js';
import { GEMINI_PRESENTATION } from './presentation.js';

const logger = log('agent-host');

export interface GeminiSessionOptions {
  readonly cwd: string;
  readonly onEvent: (event: StudioEvent) => void;
  readonly onState: (state: BackendState) => void;
  readonly onConnection: (state: AgentConnection) => void;
  readonly onTurnEnded?: (summary: TurnSummary) => void;
  readonly onTurnStarted?: (turnId: string, origin: PromptOrigin) => void;
  readonly onTurnStalled?: (turnId: string, silentMs: number) => void;
  readonly onEnded?: (end: SessionEndSummary) => void;
  readonly onError?: (code: SessionErrorCode, apiErrorStatus: number | null) => void;
  readonly model?: string;
  readonly restoredEvents?: readonly StudioEvent[];
  readonly workspace?: WelcomeProject;
  readonly starter?: StarterBriefing;
  readonly tools?: StudioToolSinks;
}

interface GeminiStreamEvent {
  type?: string;
  session_id?: string;
  model?: string;
  role?: string;
  content?: string;
  tool_name?: string;
  tool_id?: string;
  parameters?: unknown;
  status?: string;
  output?: unknown;
  error?: { message?: string };
  message?: string;
}

function approvalModeFor(mode: PermissionMode): 'default' | 'auto_edit' | 'yolo' | 'plan' {
  switch (mode) {
    case 'plan':
    case 'read-only':
      return 'plan';
    case 'acceptEdits':
    case 'workspace-write':
      return 'auto_edit';
    case 'auto':
    case 'danger-full-access':
    case 'default':
    default:
      return 'yolo';
  }
}

const GEMINI_MODELS: readonly ModelChoice[] = [
  { value: 'auto', displayName: 'Gemini Auto' },
  { value: 'gemini-2.5-pro', displayName: 'Gemini 2.5 Pro' },
  { value: 'gemini-2.5-flash', displayName: 'Gemini 2.5 Flash' },
  { value: 'gemini-2.5-flash-lite', displayName: 'Gemini 2.5 Flash Lite' },
];

export class GeminiSession implements AgentBackend {
  readonly id = randomUUID();
  readonly cwd: string;
  readonly harness = 'gemini' as const;

  private readonly opts: GeminiSessionOptions;
  private readonly log: EventLog;
  private readonly startedAt = Date.now();
  private readonly mcpBridge?: GeminiMcpBridge;
  private mcpReady?: Promise<string | undefined>;

  private model?: string;
  private permissionMode: PermissionMode = 'auto';
  private geminiSessionId?: string;
  private workspace?: WelcomeProject;
  private briefed = false;
  private streaming = false;
  private closed = false;
  private child: ChildProcess | null = null;
  private activeBlockOpen = false;
  private openTools = new Set<string>();

  constructor(options: GeminiSessionOptions) {
    this.opts = options;
    this.cwd = options.cwd;
    this.model = options.model;
    this.workspace = options.workspace;
    if (options.tools !== undefined) {
      this.mcpBridge = new GeminiMcpBridge(this.id, options.tools);
    }
    this.log = new EventLog({
      sessionId: this.id,
      cwd: options.cwd,
      emit: options.onEvent,
      onTurnStarted: options.onTurnStarted,
      onTurnStalled: options.onTurnStalled,
      presentation: GEMINI_PRESENTATION,
    });
  }

  get events(): readonly StudioEvent[] {
    return this.log.events;
  }
  get isRestoringTranscript(): boolean {
    return this.log.isRestoringTranscript;
  }
  get storedRows(): number {
    return this.log.storedRows;
  }
  get isStreaming(): boolean {
    return this.streaming;
  }
  get isTurnLive(): boolean {
    return this.streaming;
  }
  get midTurn(): MidTurnPolicy {
    return 'refuse';
  }
  get lastSeq(): number {
    return this.log.lastSeq;
  }

  eventsSince(sinceSeq?: number): StudioEvent[] {
    return this.log.since(sinceSeq);
  }

  welcome(workspace: WelcomeProject): void {
    this.workspace = workspace;
    this.log.push({ type: 'session.welcome', workspace });
  }

  open(): void {
    if (this.opts.restoredEvents !== undefined && this.opts.restoredEvents.length > 0) {
      this.log.restore(this.opts.restoredEvents);
    } else if (this.workspace !== undefined) {
      this.welcome(this.workspace);
    }
    this.log.push({
      type: 'session.started',
      cwd: this.cwd,
      model: this.model ?? 'auto',
      permissionMode: this.permissionMode,
      harnessId: 'gemini',
    });
    this.log.push({
      type: 'session.settings',
      models: [...GEMINI_MODELS],
      model: this.model ?? 'auto',
    });
    this.publishState();
    if (this.mcpBridge !== undefined) {
      this.mcpReady = this.mcpBridge.start().catch((err) => {
        logger.warn('gemini mcp bridge failed to start', { error: err instanceof Error ? err.message : String(err) });
        return undefined;
      });
    }
    void this.checkCliAvailability();
  }

  private async checkCliAvailability(): Promise<void> {
    try {
      const ok = await new Promise<boolean>((resolve) => {
        const proc = spawn('gemini', ['--version'], {
          cwd: this.cwd,
          shell: process.platform === 'win32',
          stdio: 'ignore',
        });
        proc.on('error', () => resolve(false));
        proc.on('exit', (code) => resolve(code === 0));
      });
      if (this.closed) return;
      this.opts.onConnection(ok ? { status: 'ok', harness: 'gemini' } : { status: 'cli_missing', harness: 'gemini' });
    } catch {
      if (!this.closed) this.opts.onConnection({ status: 'cli_missing', harness: 'gemini' });
    }
  }

  private publishState(turnEnding = false): void {
    this.opts.onState({
      isStreaming: this.streaming,
      midTurn: this.midTurn,
      isTurnLive: this.streaming,
      ...(turnEnding ? { turnEnding: true } : {}),
    });
  }

  prompt(
    text: string,
    _attachments?: PromptAttachment[],
    context?: string,
    origin: PromptOrigin = 'user',
    display?: { origin: PromptOrigin; hidden?: true },
  ): boolean {
    if (this.closed || this.streaming) return false;

    const parts: string[] = [];
    if (!this.briefed && this.workspace !== undefined) {
      this.briefed = true;
      const ctx = sessionBriefingContext('gemini', this.cwd);
      const intro = briefing(this.workspace, {
        ...ctx,
        ...(this.opts.starter === undefined ? {} : { starter: this.opts.starter }),
      });
      if (intro !== undefined) parts.push(intro);
    }
    if (context !== undefined && context.length > 0) parts.push(context);
    parts.push(text);
    const fullPrompt = parts.join('\n\n');

    const turnId = this.log.beginTurn(origin);
    this.log.push({
      type: 'message.user',
      turnId,
      text,
      origin: display?.origin ?? origin,
      ...(display?.hidden ? { hidden: true } : {}),
    });
    this.log.push({ type: 'turn.started', turnId });
    this.streaming = true;
    this.activeBlockOpen = false;
    this.openTools.clear();
    this.publishState();

    void this.runTurn(fullPrompt);
    return true;
  }

  private async runTurn(fullPrompt: string): Promise<void> {
    const mcpSettingsPath = await this.mcpReady;
    if (this.closed) return;

    const args = [
      '--output-format',
      'stream-json',
      '--approval-mode',
      approvalModeFor(this.permissionMode),
      ...(this.model && this.model !== 'auto' ? ['-m', this.model] : []),
      ...(this.geminiSessionId ? ['-r', this.geminiSessionId] : []),
      '--prompt= ',
    ];

    logger.info('spawning gemini cli', { cwd: this.cwd, resume: Boolean(this.geminiSessionId), model: this.model, mcp: Boolean(mcpSettingsPath) });

    const child = spawn('gemini', args, {
      cwd: this.cwd,
      shell: process.platform === 'win32',
      env: {
        ...process.env,
        ...(mcpSettingsPath === undefined ? {} : { GEMINI_CLI_SYSTEM_SETTINGS_PATH: mcpSettingsPath }),
      },
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    this.child = child;

    let stderrText = '';
    let turnFinished = false;
    let sawError = false;

    const finishTurn = (stopReason: 'end_turn' | 'interrupted' | 'provider_error', isError: boolean): void => {
      if (turnFinished) return;
      turnFinished = true;
      if (this.activeBlockOpen) {
        this.log.closeBlock('text');
        this.activeBlockOpen = false;
      }
      for (const toolId of this.openTools) {
        this.log.endTool(toolId, isError ? 'failed' : 'canceled', {});
      }
      this.openTools.clear();
      this.child = null;
      this.streaming = false;
      const summary = this.log.turnTally();
      if (summary !== undefined) {
        this.log.push({
          type: 'turn.ended',
          turnId: summary.turnId,
          stopReason,
          isError,
          filesChanged: summary.filesChanged,
        });
        this.opts.onTurnEnded?.(summary);
      }
      this.publishState(true);
    };

    const rl = createInterface({ input: child.stdout });
    rl.on('line', (line) => {
      const trimmed = line.trim();
      if (!trimmed.startsWith('{')) return;
      let event: GeminiStreamEvent;
      try {
        event = JSON.parse(trimmed) as GeminiStreamEvent;
      } catch {
        return;
      }
      this.handleStreamEvent(event, (errMsg) => {
        sawError = true;
        this.log.push({ type: 'session.error', message: errMsg, code: 'unknown' });
      });
    });

    child.stderr.on('data', (chunk: Buffer) => {
      stderrText += chunk.toString('utf8');
    });

    child.on('error', (err) => {
      logger.warn('gemini cli spawn error', { error: err.message });
      this.opts.onConnection({ status: 'cli_missing', harness: 'gemini', detail: err.message });
      this.log.push({ type: 'session.error', message: err.message, code: 'cli_missing' });
      this.opts.onError?.('cli_missing', null);
      finishTurn('provider_error', true);
    });

    child.on('exit', (code, signal) => {
      if (signal === 'SIGTERM' || signal === 'SIGINT') {
        finishTurn('interrupted', false);
        return;
      }
      if (code !== 0 && !turnFinished) {
        const msg = stderrText.trim() || `Gemini CLI exited with code ${String(code)}`;
        if (!sawError) {
          this.log.push({ type: 'session.error', message: msg, code: 'unknown' });
          this.opts.onError?.('unknown', null);
        }
        finishTurn('provider_error', true);
        return;
      }
      finishTurn('end_turn', sawError);
    });

    child.stdin.write(fullPrompt);
    child.stdin.end();
  }

  private handleStreamEvent(event: GeminiStreamEvent, onError: (message: string) => void): void {
    switch (event.type) {
      case 'init': {
        if (typeof event.session_id === 'string' && event.session_id.length > 0) {
          this.geminiSessionId = event.session_id;
        }
        if (typeof event.model === 'string' && event.model.length > 0) {
          this.model = event.model;
        }
        break;
      }
      case 'message': {
        if (event.role === 'assistant' && typeof event.content === 'string' && event.content.length > 0) {
          let blockId = this.log.currentBlock('text');
          if (blockId === undefined) {
            blockId = this.log.openBlock('text', 'text');
            this.activeBlockOpen = true;
            this.log.push({ type: 'text.start', blockId });
          }
          this.log.push({ type: 'text.delta', blockId, delta: event.content });
        }
        break;
      }
      case 'tool_use': {
        if (this.activeBlockOpen) {
          this.log.closeBlock('text');
          this.activeBlockOpen = false;
        }
        const toolId = event.tool_id ?? randomUUID();
        const toolName = event.tool_name ?? 'tool';
        this.openTools.add(toolId);
        this.log.ensureToolStart(toolId, toolName, event.parameters ?? {}, 'in_progress', { source: 'stream' });
        break;
      }
      case 'tool_result': {
        const toolId = event.tool_id;
        if (toolId === undefined) break;
        this.openTools.delete(toolId);
        const ok = event.status === 'success';
        const resultText = typeof event.output === 'string' ? event.output : event.output !== undefined ? JSON.stringify(event.output) : '';
        this.log.endTool(toolId, ok ? 'completed' : 'failed', {
          result: resultText,
          isError: !ok,
          ...(event.error?.message ? { errorMessage: event.error.message } : {}),
        });
        break;
      }
      case 'error': {
        const msg = event.message ?? event.error?.message ?? 'Gemini CLI error';
        onError(msg);
        break;
      }
      default:
        break;
    }
  }

  async setPermissionMode(mode: PermissionMode): Promise<boolean> {
    this.permissionMode = mode;
    this.log.push({ type: 'session.settings', permissionMode: mode });
    return true;
  }

  respond(_requestId: string, _optionId: string, _answers?: QuestionAnswers): boolean {
    return false;
  }

  answerQuestion(_text: string, _attachments?: PromptAttachment[], _context?: string): boolean {
    return false;
  }

  async dismissQuestion(): Promise<boolean> {
    return false;
  }

  async setModel(model: string): Promise<ModelPick> {
    this.model = model;
    this.log.push({ type: 'session.settings', model });
    return { accepted: true };
  }

  async setEffort(_effort: EffortLevel | null): Promise<void> {}

  async interrupt(): Promise<void> {
    if (this.child !== null) {
      this.child.kill('SIGTERM');
    }
  }

  async close(): Promise<void> {
    if (this.closed) return;
    this.closed = true;
    await this.interrupt();
    this.mcpBridge?.close();
    this.opts.onEnded?.({
      reason: 'completed',
      durationMs: Date.now() - this.startedAt,
      turnCount: this.log.turnCount,
    });
  }
}
