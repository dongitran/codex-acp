/** What a trace may hold of a value: secrets masked, long text cut, tool output only where it is asked for. */

import {redactHiddenValues} from "../LogRedaction";

const REDACTED = "[REDACTED]";

/** Secrets known by their shape. */
const PREFIXED_PATTERNS = [
    /nsec1[0-9a-z]{58}/gi,
    /sk-ant-[0-9a-zA-Z_.-]+/g,
    /\bsk-(?:proj-|svcacct-|admin-)?[0-9a-zA-Z_-]{20,}/g,
    /\bgl(?:pat|rt|dt|ptt|cbt|oas)-[0-9a-zA-Z_-]+/g,
    /\bgh[pousr]_[0-9a-zA-Z]{36}\b/g,
    /ya29\.[0-9a-zA-Z_-]+/g,
    /1\/\/[0-9a-zA-Z_-]+/g,
    /\beyJ[a-zA-Z0-9_-]{10,}\.eyJ[a-zA-Z0-9_-]{10,}\.[a-zA-Z0-9_-]+/g,
];

/** Secrets known by where they stand: an HTTP header, a URL's password, a token field of JSON (Codex's auth.json). */
const CONTEXT_PATTERNS: Array<[RegExp, string]> = [
    [/(PRIVATE-TOKEN:\s*)[^\s"'\\]+/gi, `$1${REDACTED}`],
    [/(Authorization:\s*(?:Bearer|Basic|token)\s+)[^\s"'\\]+/gi, `$1${REDACTED}`],
    [/(\bhttps?:\/\/[^\s:@/"'\\]+:)[^\s@/"'\\]+@/gi, `$1${REDACTED}@`],
    [/((?:\\?")(?:access_token|refresh_token|id_token|api_key|OPENAI_API_KEY|client_secret)\\?"\s*:\s*\\?")[^"\\]+/gi,
        `$1${REDACTED}`],
];

/** Environment variables whose values are secrets, whatever their name says. */
const SECRET_ENV_KEYS = new Set([
    "BUZZ_PRIVATE_KEY",
    "BUZZ_AUTH_TAG",
    "GITLAB_TOKEN",
    "MEETING_GATE_TOKEN",
    "PHOENIX_API_KEY",
    "CODEX_API_KEY",
    "OPENAI_API_KEY",
    "CODEX_AUTH_JSON_B64",
]);
/** Names of other environment variables that hold a secret: an agent gets its tokens and keys under such names. */
const SECRET_ENV_NAME = /(TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|PRIVATE_KEY|NSEC|CREDENTIAL|_KEY_B64|AUTH_TAG|AUTH_JSON)/i;
/** A shorter value is not taken from a variable named like a secret: "true", a port, a short id. */
const MIN_NAMED_SECRET_CHARS = 12;

let processSecrets: string[] | null = null;

/** Forgets the secrets read from the environment, so that the next redaction reads them again. For tests. */
export function resetProcessSecrets(): void {
    processSecrets = null;
}

function secretsOfEnvironment(): string[] {
    if (processSecrets !== null) return processSecrets;
    const secrets: string[] = [];
    for (const [key, value] of Object.entries(process.env)) {
        if (typeof value !== "string" || value.length < 8) continue;
        const named = SECRET_ENV_NAME.test(key) && value.length >= MIN_NAMED_SECRET_CHARS;
        if (!SECRET_ENV_KEYS.has(key) && !named) continue;
        secrets.push(value);
        // A key of several lines (a PEM file) can be printed a line at a time.
        for (const line of value.split(/\r?\n/)) {
            if (line.length >= 16 && line !== value) secrets.push(line);
        }
        secrets.push(Buffer.from(value).toString("base64"));
    }
    // The longest first, so that a secret that holds another is masked whole.
    processSecrets = [...new Set(secrets)].sort((a, b) => b.length - a.length);
    return processSecrets;
}

/**
 * The text of `input` with every secret masked: the environment's, those known by their shape or place, and the client's
 * MCP servers.
 */
export function redactSecrets(input: unknown): string {
    if (input === null || input === undefined) return "";
    let text = redactHiddenValues(typeof input === "string" ? input : safeJson(input));
    for (const secret of secretsOfEnvironment()) {
        if (text.includes(secret)) text = text.split(secret).join(REDACTED);
    }
    for (const pattern of PREFIXED_PATTERNS) {
        text = text.replace(pattern, REDACTED);
    }
    for (const [pattern, replacement] of CONTEXT_PATTERNS) {
        text = text.replace(pattern, replacement);
    }
    return text;
}

export function truncate(text: string, maxChars: number): string {
    if (text.length <= maxChars) return text;
    return `${text.slice(0, maxChars)}... [TRUNCATED]`;
}

/** JSON of a value, or its string form when it has none (a cycle, a BigInt). */
export function safeJson(value: unknown): string {
    if (typeof value === "string") return value;
    try {
        return JSON.stringify(value) ?? String(value);
    } catch {
        return String(value);
    }
}

/** A value as a trace holds it: cut, its secrets masked, cut again to `maxChars`. */
export function clean(value: unknown, maxChars: number): string {
    // The first cut bounds the work of the redaction on a huge value.
    return truncate(redactSecrets(truncate(safeJson(value), maxChars * 4)), maxChars);
}

/** The size of a value in UTF-8 bytes, as its JSON when it is not a string. */
export function byteSize(value: unknown): number {
    if (value === null || value === undefined) return 0;
    return Buffer.byteLength(typeof value === "string" ? value : safeJson(value), "utf8");
}

/** An MCP tool's own name: `mcp__<server>__<tool>` → `<tool>`; any other name as it is. */
export function bareToolName(toolName: string): string {
    if (!toolName.startsWith("mcp__")) return toolName;
    const rest = toolName.slice("mcp__".length);
    const at = rest.indexOf("__");
    return at === -1 ? rest : rest.slice(at + 2);
}

/**
 * Which tools' output a trace records, from OTEL_CAPTURE_TOOL_OUTPUT: `true` (every tool), `false` or unset (none), or
 * tool names with `*` wildcards, comma-separated, each matched against a tool's name (`exec`, `exec_command`,
 * `mcp__knowledge__knowledge_search`) and an MCP tool's own name (`knowledge_search`).
 */
export function toolOutputPolicy(value: string | undefined): (toolName: string) => boolean {
    const setting = (value ?? "").trim();
    if (setting === "true") return () => true;
    if (setting === "" || setting === "false") return () => false;
    const patterns = setting
        .split(",")
        .map(part => part.trim())
        .filter(part => part.length > 0)
        .map(part => new RegExp(`^${part.split("*").map(piece => piece.replace(/[.+?^${}()|[\]\\]/g, "\\$&")).join(".*")}$`));
    return (toolName: string) => {
        const names = [toolName, bareToolName(toolName)];
        return patterns.some(pattern => names.some(name => pattern.test(name)));
    };
}
