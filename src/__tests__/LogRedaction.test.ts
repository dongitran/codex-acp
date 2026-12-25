import {describe, expect, it} from "vitest";
import {hideFromLogs, redactHiddenValues} from "../LogRedaction";

// Each test has its own secrets: what one test hides stays hidden in the next.
describe("redaction of a client's MCP server", () => {
    it.each([
        ["without a path", "http://127.0.0.1:4711?apiKey=no-path-key",
            "http://127.0.0.1:4711/?apiKey=no-path-key", "[REDACTED]"],
        ["with an upper-case host", "http://LOCALHOST:4711/mcp?apiKey=host-key",
            "http://localhost:4711/mcp?apiKey=host-key", "[REDACTED]"],
        ["with a user and password", "http://user:password@127.0.0.1:4711/mcp?apiKey=user-key",
            "http://127.0.0.1:4711/mcp?apiKey=user-key", "[REDACTED]"],
        ["after a redirect", "http://127.0.0.1:4711/mcp?apiKey=redirect-key",
            "http://127.0.0.1:4711/mcp/?apiKey=redirect-key", "http://127.0.0.1:4711/mcp/[REDACTED]"],
    ])("hides an address %s as Codex quotes it", (_case, sent, quoted, logged) => {
        hideFromLogs(sent, []);

        expect(redactHiddenValues(`error sending request for url (${quoted})`))
            .toBe(`error sending request for url (${logged})`);
    });

    it("hides the whole of an address that begins with another server's", () => {
        hideFromLogs("http://127.0.0.1:4712/mcp", []);
        hideFromLogs("http://127.0.0.1:4712/mcp/token-in-the-path", []);

        expect(redactHiddenValues("url (http://127.0.0.1:4712/mcp/token-in-the-path)")).toBe("url ([REDACTED])");
    });
});
