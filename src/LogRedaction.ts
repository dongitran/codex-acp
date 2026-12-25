/**
 * Values that the log and the traces must not hold: the address and the header values of the MCP servers that clients
 * give the adapter. Codex gets them, and both its traffic and its errors quote them.
 * They stay hidden for the life of the process, so that a late line about a closed session is masked too.
 */
let hiddenValues: string[] = [];

/** A shorter value is not a credential, and masking it would garble the log. */
const MIN_HIDDEN_CHARS = 8;

export function hideFromLogs(url: string, headers: Array<{value: string}>): void {
    const values = new Set(hiddenValues);
    for (const value of [...addressForms(url), ...headers.map(header => header.value)]) {
        // The token of `Bearer <token>` can also appear alone.
        for (const secret of [value, value.replace(/^(?:Bearer|Basic|token)\s+/i, "")]) {
            if (secret.length < MIN_HIDDEN_CHARS) continue;
            values.add(secret);
            // A logged message is JSON, which escapes quotes and backslashes.
            values.add(JSON.stringify(secret).slice(1, -1));
        }
    }
    // The longest first, so that a value that holds another is masked whole.
    hiddenValues = [...values].sort((a, b) => b.length - a.length);
}

export function redactHiddenValues(text: string): string {
    for (const value of hiddenValues) {
        text = text.replaceAll(value, "[REDACTED]");
    }
    return text;
}

/**
 * The address as the client wrote it, as Codex quotes it (normalized, without user and password), and its query alone:
 * after a redirect Codex quotes the new address, which can keep the query.
 */
function addressForms(url: string): string[] {
    if (!URL.canParse(url)) return [url];
    const parsed = new URL(url);
    parsed.username = "";
    parsed.password = "";
    return [url, parsed.href, parsed.search];
}
