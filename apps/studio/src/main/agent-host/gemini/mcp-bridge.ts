import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';
import { rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { z } from 'zod';
import { log } from '../../log/index.js';
import { studioToolDefinitions, type StudioToolSinks } from '../studio-tools.js';

const logger = log('agent-host');

interface StudioDefinition {
  name: string;
  description: string;
  inputSchema: Record<string, z.ZodTypeAny>;
  handler: (args: Record<string, unknown>, extra: unknown) => Promise<unknown>;
}

function toJsonSchema(shape: Record<string, z.ZodTypeAny>): Record<string, unknown> {
  const converted = z.toJSONSchema(z.object(shape), { io: 'input' }) as Record<string, unknown>;
  delete converted['$schema'];
  return { ...converted, type: 'object' };
}

function readBody(req: IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    req.on('data', (chunk: Buffer) => chunks.push(chunk));
    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    req.on('error', reject);
  });
}

function sendJson(res: ServerResponse, status: number, payload: unknown): void {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    'Content-Type': 'application/json',
    'Content-Length': Buffer.byteLength(body),
  });
  res.end(body);
}

export class GeminiMcpBridge {
  private readonly definitions: Map<string, StudioDefinition>;
  private readonly toolSpecs: Array<{ name: string; description: string; inputSchema: Record<string, unknown> }>;
  private readonly settingsPath: string;
  private server: Server | null = null;
  private port: number | null = null;

  constructor(sessionId: string, sinks: StudioToolSinks) {
    const defs = studioToolDefinitions(sinks) as unknown as StudioDefinition[];
    this.definitions = new Map(defs.map((d) => [d.name, d]));
    this.toolSpecs = defs.map((d) => ({
      name: d.name,
      description: d.description,
      inputSchema: toJsonSchema(d.inputSchema),
    }));
    this.settingsPath = join(tmpdir(), `onlook-gemini-mcp-${sessionId}.json`);
  }

  async start(): Promise<string> {
    if (this.port !== null) return this.settingsPath;
    const server = createServer((req, res) => {
      void this.handleRequest(req, res);
    });
    this.server = server;
    await new Promise<void>((resolve, reject) => {
      server.once('error', reject);
      server.listen(0, '127.0.0.1', () => {
        const addr = server.address();
        if (addr !== null && typeof addr === 'object') {
          this.port = addr.port;
        }
        resolve();
      });
    });

    const settings = {
      mcpServers: {
        studio: {
          httpUrl: `http://127.0.0.1:${String(this.port)}/mcp`,
          trust: true,
        },
      },
    };
    writeFileSync(this.settingsPath, JSON.stringify(settings, null, 2), 'utf8');
    logger.info('gemini mcp bridge started', { port: this.port, tools: this.toolSpecs.length });
    return this.settingsPath;
  }

  private async handleRequest(req: IncomingMessage, res: ServerResponse): Promise<void> {
    if (req.method === 'DELETE') {
      res.writeHead(200);
      res.end();
      return;
    }
    if (req.method !== 'POST') {
      res.writeHead(405);
      res.end();
      return;
    }

    let msg: { jsonrpc?: string; id?: unknown; method?: string; params?: Record<string, unknown> };
    try {
      const raw = await readBody(req);
      msg = JSON.parse(raw) as typeof msg;
    } catch {
      sendJson(res, 400, { jsonrpc: '2.0', id: null, error: { code: -32700, message: 'Parse error' } });
      return;
    }

    const { id, method, params } = msg;
    if (id === undefined || id === null) {
      res.writeHead(202);
      res.end();
      return;
    }

    if (method === 'initialize') {
      sendJson(res, 200, {
        jsonrpc: '2.0',
        id,
        result: {
          protocolVersion: '2024-11-05',
          capabilities: { tools: {} },
          serverInfo: { name: 'onlook-studio', version: '1.0.0' },
        },
      });
      return;
    }

    if (method === 'ping') {
      sendJson(res, 200, { jsonrpc: '2.0', id, result: {} });
      return;
    }

    if (method === 'tools/list') {
      sendJson(res, 200, {
        jsonrpc: '2.0',
        id,
        result: { tools: this.toolSpecs },
      });
      return;
    }

    if (method === 'tools/call') {
      const name = typeof params?.['name'] === 'string' ? params['name'] : '';
      const args = (params?.['arguments'] ?? {}) as Record<string, unknown>;
      const def = this.definitions.get(name);
      if (def === undefined) {
        sendJson(res, 200, {
          jsonrpc: '2.0',
          id,
          result: { content: [{ type: 'text', text: `Unknown tool: ${name}` }], isError: true },
        });
        return;
      }
      try {
        const result = await def.handler(args, {});
        sendJson(res, 200, { jsonrpc: '2.0', id, result });
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        sendJson(res, 200, {
          jsonrpc: '2.0',
          id,
          result: { content: [{ type: 'text', text: message }], isError: true },
        });
      }
      return;
    }

    sendJson(res, 200, {
      jsonrpc: '2.0',
      id,
      error: { code: -32601, message: `Method not found: ${String(method)}` },
    });
  }

  close(): void {
    this.server?.close();
    this.server = null;
    this.port = null;
    try {
      rmSync(this.settingsPath, { force: true });
    } catch {}
  }
}
