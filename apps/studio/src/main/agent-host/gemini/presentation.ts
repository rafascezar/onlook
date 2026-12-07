import type { ToolKind } from '@studio/events';
import type { EventPresentation } from '../event-log.js';
import { CLAUDE_PRESENTATION } from '../reduce.js';

const GEMINI_TOOL_KINDS: Record<string, { name: string; kind: ToolKind; title: string }> = {
  read_file: { name: 'Read', kind: 'read', title: 'Read' },
  read_many_files: { name: 'Read', kind: 'read', title: 'Read files' },
  write_file: { name: 'Write', kind: 'edit', title: 'Write' },
  replace: { name: 'Edit', kind: 'edit', title: 'Edit' },
  run_shell_command: { name: 'Bash', kind: 'execute', title: 'Run command' },
  list_directory: { name: 'Glob', kind: 'search', title: 'List files' },
  glob: { name: 'Glob', kind: 'search', title: 'Find files' },
  grep_search: { name: 'Grep', kind: 'search', title: 'Search' },
  search_file_content: { name: 'Grep', kind: 'search', title: 'Search' },
  web_fetch: { name: 'WebFetch', kind: 'fetch', title: 'Fetch' },
  google_web_search: { name: 'WebSearch', kind: 'search', title: 'Search web' },
};

function targetOf(input: unknown): string | undefined {
  if (input === null || typeof input !== 'object') return undefined;
  const record = input as Record<string, unknown>;
  for (const key of ['file_path', 'path', 'dir_path', 'command', 'pattern', 'query', 'url']) {
    const value = record[key];
    if (typeof value === 'string' && value.length > 0) return value;
  }
  return undefined;
}

export const GEMINI_PRESENTATION: EventPresentation = {
  present(name, input, cwd) {
    const mapped = GEMINI_TOOL_KINDS[name];
    if (mapped !== undefined) {
      const target = targetOf(input);
      return {
        name: mapped.name,
        kind: mapped.kind,
        title: mapped.title,
        ...(target === undefined ? {} : { target }),
      };
    }
    return CLAUDE_PRESENTATION.present(name, input, cwd);
  },
  resultLanguage(kind, name) {
    return CLAUDE_PRESENTATION.resultLanguage(kind, name);
  },
  diffStats(name, input) {
    return CLAUDE_PRESENTATION.diffStats(name, input);
  },
};
