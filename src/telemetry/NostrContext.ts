/**
 * The Buzz ids of a prompt: buzz-acp renders each Nostr event it hands an agent as a block of `Event ID:`, `Channel:`,
 * `From:` and `Parsed:` lines. A trace groups the turns of one Buzz thread into one session by them.
 */
export interface NostrMetadata {
    threadRootId?: string;
    eventId?: string;
    channelId?: string;
    channelName?: string;
    replyToId?: string;
    senderName?: string;
    senderPubkey?: string;
}

const UUID = "[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}";

/** The ids of a turn's prompt. Reads the last event block, so that a batch of messages is named by its newest one. */
export function parseNostrContext(rawText: string): NostrMetadata {
    const result: NostrMetadata = {};
    if (!rawText) return result;

    const lastEventAt = rawText.lastIndexOf("Event ID:");
    let text = rawText;
    if (lastEventAt !== -1) {
        const channelAt = rawText.lastIndexOf("Channel:", lastEventAt);
        if (channelAt !== -1) {
            text = rawText.substring(channelAt);
        } else {
            const blockAt = rawText.lastIndexOf("\n\n", lastEventAt);
            text = blockAt !== -1 ? rawText.substring(blockAt) : rawText;
        }
    }

    const root = text.match(/Thread root:\s*([a-f0-9]{64})/i) ?? text.match(/\broot=([a-f0-9]{64})\b/i);
    if (root?.[1]) result.threadRootId = root[1].toLowerCase();

    const event = text.match(/Event ID:\s*([a-f0-9]{64})/i);
    if (event?.[1]) {
        result.eventId = event[1].toLowerCase();
        // A message with no root of its own starts its thread.
        result.threadRootId ??= result.eventId;
    }

    const channel = text.match(new RegExp(`#(${UUID})`, "i")) ?? text.match(new RegExp(`Channel:\\s*(${UUID})`, "i"));
    if (channel?.[1]) result.channelId = channel[1].toLowerCase();

    const channelName = text.match(/Channel:\s*([a-zA-Z0-9_-]+)\s*(?:\(|$)/im)?.[1];
    if (channelName && !new RegExp(`^${UUID}$`, "i").test(channelName)) result.channelName = channelName;

    const parent = text.match(/\bparent=([a-f0-9]{64})\b/i);
    if (parent?.[1]) result.replyToId = parent[1].toLowerCase();

    const from = text.match(/From:\s*(.+?)\s*\((?:[^)]*?hex:\s*([a-f0-9]{64}))[^)]*\)/i);
    if (from?.[1] && from[2]) {
        result.senderName = from[1].trim();
        result.senderPubkey = from[2].toLowerCase();
    }
    return result;
}

/** What stands in `From:` when the sender has no display name: `npub1… (hex: …)`. */
const BARE_IDENTITY = /^(?:npub1[0-9a-z]+|[0-9a-f]{64})$/i;
/** Most of a steered message that is read for its ids: buzz-acp's block is far smaller. */
const STEERED_PARSE_CHARS = 262144;

/**
 * The ids of a message steered into a running turn: one event block. Its header is read from its first `Event ID:` line
 * to `Content:`, and `Parsed:` is the block's last such line, so that a message quoting `Event ID: …` in its text
 * cannot name another event. A steered message usually has no display name in `From:`: a name is kept only when it has
 * one.
 */
export function parseSteeredMessage(rawText: string): NostrMetadata {
    const result: NostrMetadata = {};
    const text = rawText.slice(0, STEERED_PARSE_CHARS);
    const start = text.search(/^Event ID:/m);
    if (start === -1) return result;
    const block = text.slice(start);
    const contentAt = block.search(/^Content:/m);
    const header = contentAt === -1 ? block : block.slice(0, contentAt);

    const eventId = /^Event ID:[ \t]*([a-f0-9]{64})[ \t]*$/im.exec(header)?.[1];
    if (eventId) result.eventId = eventId.toLowerCase();

    const channelId = new RegExp(`^Channel:[ \\t]*(?:[^\\n]*\\(#)?(${UUID})\\)?[ \\t]*$`, "im").exec(header)?.[1];
    if (channelId) result.channelId = channelId.toLowerCase();

    const from = /^From:[ \t]*(.+?)[ \t]*\((?:[^)\n]*?hex:[ \t]*([a-f0-9]{64}))[^)\n]*\)[ \t]*$/im.exec(header);
    if (from?.[1] && from[2]) {
        result.senderPubkey = from[2].toLowerCase();
        const name = from[1].trim();
        if (name && !BARE_IDENTITY.test(name)) result.senderName = name;
    }

    const parsed = [...block.matchAll(/^Parsed:[ \t]*(.*)$/gm)].pop()?.[1] ?? "";
    const parent = /\bparent=([a-f0-9]{64})\b/i.exec(parsed)?.[1];
    if (parent) result.replyToId = parent.toLowerCase();
    const root = /\broot=([a-f0-9]{64})\b/i.exec(parsed)?.[1];
    if (root) result.threadRootId = root.toLowerCase();
    else if (result.eventId) result.threadRootId = result.eventId;
    return result;
}

/**
 * A turn's prompt as its trace shows it: from the first `[Buzz event …]` header, without the context block buzz-acp puts
 * before the events (scope, channel, hints). A prompt with no event block is shown whole.
 */
export function promptFromFirstEvent(prompt: string): string {
    const at = prompt.search(/^\[Buzz event/m);
    return at === -1 ? prompt : prompt.slice(at);
}
