/**
 * Values that the log and the traces must not hold: the address and the header values of the MCP servers that clients
 * give the adapter. Codex gets them, and both its traffic and its errors quote them.
 * They stay hidden for the life of the process, so that a late line about a closed session is masked too.
 */
const hiddenValues = new Set<string>();

/** A shorter header value is not a credential, and masking it would garble the log. */
const MIN_HIDDEN_CHARS = 8;

export function hideFromLogs(url: string, headers: Array<{value: string}>): void {
    for (const value of [url, ...headers.map(header => header.value)]) {
        // The token of `Bearer <token>` can also appear alone.
        for (const secret of [value, value.replace(/^(?:Bearer|Basic|token)\s+/i, "")]) {
            if (secret.length < MIN_HIDDEN_CHARS) continue;
            hiddenValues.add(secret);
            // A logged message is JSON, which escapes quotes and backslashes.
            hiddenValues.add(JSON.stringify(secret).slice(1, -1));
        }
    }
}

export function redactHiddenValues(text: string): string {
    for (const value of hiddenValues) {
        text = text.replaceAll(value, "[REDACTED]");
    }
    return text;
}
