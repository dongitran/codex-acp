import {afterEach, beforeEach, describe, expect, it, vi} from "vitest";
import {SpanStatusCode} from "@opentelemetry/api";
import {InMemorySpanExporter, SimpleSpanProcessor, type ReadableSpan} from "@opentelemetry/sdk-trace-node";
import {CodexAcpClient} from "../CodexAcpClient";
import {CodexAppServerClient} from "../CodexAppServerClient";
import {initTelemetry, type CodexTelemetry} from "../telemetry/CodexTelemetry";
import {parseNostrContext, parseSteeredMessage} from "../telemetry/NostrContext";
import {redactSecrets, resetProcessSecrets, toolOutputPolicy} from "../telemetry/TraceRedaction";
import {createTestModel} from "./acp-test-utils";
import {createMockConnections, type MockConnections} from "./CodexACPAgent/test-utils";

const THREAD = "019a0000-0000-7000-8000-000000000001";
const TURN = "019a0000-0000-7000-8000-0000000000a1";
const OWNER = "0a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f9";
const CHANNEL = "0b5c1d2e-3f40-4a5b-8c6d-7e8f90a1b2c3";
const ROOT_ID = "0000000000000000000000000000000000000000000000000000000000000a01";
const EVENT_ID = "0000000000000000000000000000000000000000000000000000000000000a02";
const STEERED_ID = "0000000000000000000000000000000000000000000000000000000000000a03";
const GITLAB_TOKEN = "glpat-AbCdEfGhIjKlMnOpQrStUv";
const GATE_TOKEN = "gate-token-0123456789abcdef";

/** A turn's prompt as buzz-acp hands it over: its context block, then the event that mentions the agent. */
const CONTEXT_BLOCK = `[Context]\nChannel: eval-canary (#${CHANNEL})\nReply in this thread.`;
const EVENT_BLOCK = `[Buzz event: @mention]
Event ID: ${EVENT_ID}
Channel: eval-canary (#${CHANNEL})
Kind: 9
From: The Owner (npub: npub1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq, hex: ${OWNER})
Time: 2026-12-03T04:20:00+00:00
Content: @Codex Canary list the repository and look up mass upload
Parsed: root=${ROOT_ID}, parent=${ROOT_ID}`;
const PROMPT = `${CONTEXT_BLOCK}\n\n${EVENT_BLOCK}`;
const STEERED = `[Buzz event: @mention]
Event ID: ${STEERED_ID}
Channel: ${CHANNEL}
Kind: 9
From: npub1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq (npub: npub1qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq, hex: ${OWNER})
Content: @Codex Canary also say hello
Parsed: root=${ROOT_ID}, parent=${EVENT_ID}`;

const USAGE = (input: number, cached: number, output: number, reasoning: number) => ({
    totalTokens: input + output, inputTokens: input, cachedInputTokens: cached, cacheWriteInputTokens: 0,
    outputTokens: output, reasoningOutputTokens: reasoning,
});

function message(role: string, text: string, kind: string, extra: Record<string, unknown> = {}) {
    return {
        type: "message", role, content: [{type: role === "assistant" ? "output_text" : "input_text", text}],
        internal_chat_message_metadata_passthrough: JSON.stringify({turn_id: TURN, content_item_kinds: [kind]}),
        ...extra,
    };
}

interface Harness {
    client: CodexAppServerClient;
    mocks: MockConnections;
    exporter: InMemorySpanExporter;
    telemetry: CodexTelemetry;
    notify(method: string, params: Record<string, unknown>): void;
    raw(item: Record<string, unknown>): void;
    item(phase: "started" | "completed", item: Record<string, unknown>): void;
    startThread(): Promise<void>;
    startTurn(prompt?: string): Promise<void>;
    completeTurn(status?: string, error?: unknown): void;
    /** The app-server's connection closes, as when its process exits. */
    loseConnection(): void;
}

function harness(env: Record<string, string> = {}): Harness {
    const mocks = createMockConnections();
    const closeHandlers: Array<() => void> = [];
    mocks.mockCodexConnection.onClose = (handler: () => void) => {
        closeHandlers.push(handler);
        return {dispose: () => {}};
    };
    const client = new CodexAppServerClient(mocks.mockCodexConnection);
    const exporter = new InMemorySpanExporter();
    const telemetry = initTelemetry({
        env: {
            OTEL_SERVICE_NAME: "codex-canary",
            PHOENIX_PROJECT_NAME: "agent-infra",
            OTEL_CAPTURE_LLM_MESSAGES: "true",
            OTEL_CAPTURE_TOOL_OUTPUT: "exec,exec_command,knowledge_*",
            ...env,
        },
        spanProcessors: [new SimpleSpanProcessor(exporter)],
    })!;
    telemetry.observe(client);
    const notify = (method: string, params: Record<string, unknown>) => {
        mocks.getUnhandledNotificationHandler()!({method, params});
    };
    return {
        client, mocks, exporter, telemetry, notify,
        raw: item => notify("rawResponseItem/completed", {threadId: THREAD, turnId: TURN, item}),
        item: (phase, item) => notify(`item/${phase}`, {threadId: THREAD, turnId: TURN, item}),
        async startThread() {
            mocks.mockCodexConnection.sendRequest.mockResolvedValueOnce({
                thread: {id: THREAD}, model: "gpt-6.2-sol", reasoningEffort: "high",
            });
            await client.threadStart({cwd: "/work", experimentalRawEvents: true});
        },
        async startTurn(prompt = PROMPT) {
            mocks.mockCodexConnection.sendRequest.mockResolvedValueOnce({turn: {id: TURN}});
            await client.turnStart({
                threadId: THREAD,
                input: [CONTEXT_BLOCK, prompt === PROMPT ? EVENT_BLOCK : prompt]
                    .map(text => ({type: "text" as const, text, text_elements: []})),
                model: "gpt-6.2-sol",
                effort: "high",
                summary: "auto",
            });
            notify("turn/started", {threadId: THREAD, turn: {id: TURN, status: "inProgress", error: null}});
        },
        completeTurn(status = "completed", error = null) {
            notify("turn/completed", {threadId: THREAD, turn: {id: TURN, status, error}});
        },
        loseConnection() {
            for (const handler of closeHandlers) handler();
        },
    };
}

/** The opening of a turn with raw events: the tools, the instructions, the environment and the prompt. */
function openingItems(h: Harness, prompt = PROMPT) {
    h.raw({
        type: "additional_tools", role: "developer", tools: [{
            type: "namespace", name: "functions", tools: [
                {type: "custom", name: "exec", description: "Run JavaScript that calls the nested tools."},
                {type: "function", name: "wait", description: "Wait for a running cell.", parameters: {type: "object"}},
            ],
        }],
    });
    h.raw(message("developer", "You are Codex, a coding agent.", "model.base_instructions"));
    h.raw(message("developer", "You are Codex Canary, the Codex eval canary.", "generic.developer_instructions"));
    h.raw(message("user", "<environment_context><cwd>/work</cwd></environment_context>", "environments.environment_context"));
    h.raw(message("user", prompt, "user.text"));
    h.item("started", {type: "userMessage", id: "user-1", clientId: null, content: [{type: "text", text: prompt}]});
    h.item("completed", {type: "userMessage", id: "user-1", clientId: null, content: [{type: "text", text: prompt}]});
}

/** A turn as Codex 0.172 runs it in code mode: two `exec` calls (a command, then an MCP tool), then the answer. */
function codeModeTurn(h: Harness) {
    openingItems(h);
    h.raw({type: "reasoning", summary: [{type: "summary_text", text: "List the files, then search the library."}],
        encrypted_content: "gAAAA-encrypted"});
    h.raw(message("assistant", "I'll look at the repository first.", "unknown", {phase: "commentary"}));
    h.item("completed", {type: "agentMessage", id: "msg-1", text: "I'll look at the repository first.", phase: "commentary"});
    h.raw({type: "custom_tool_call", call_id: "call-1", name: "exec", input: "text(await tools.exec_command({cmd: 'ls'}));"});
    h.notify("rawResponse/completed", {threadId: THREAD, turnId: TURN, responseId: "resp-1", usage: USAGE(16000, 13000, 120, 40)});
    h.item("started", {type: "commandExecution", id: "exec-a", command: "ls", cwd: "/work", status: "inProgress"});
    h.item("completed", {type: "commandExecution", id: "exec-a", command: "ls", cwd: "/work", status: "completed",
        aggregatedOutput: `README.md\nGITLAB_TOKEN=${GITLAB_TOKEN}\n`, exitCode: 0, durationMs: 12});
    h.raw({type: "custom_tool_call_output", call_id: "call-1",
        output: [{type: "input_text", text: `Script completed\nOutput:\nREADME.md\nGITLAB_TOKEN=${GITLAB_TOKEN}\n`}]});
    h.notify("thread/tokenUsage/updated", {threadId: THREAD, turnId: TURN,
        tokenUsage: {last: USAGE(16000, 13000, 120, 40), total: USAGE(16000, 13000, 120, 40)}});
    h.raw({type: "custom_tool_call", call_id: "call-2", name: "exec",
        input: "text(await tools.mcp__knowledge__knowledge_search({query: 'mass upload'}));"});
    h.item("started", {type: "mcpToolCall", id: "exec-b", server: "knowledge", tool: "knowledge_search",
        arguments: {query: "mass upload"}, status: "inProgress"});
    h.item("completed", {type: "mcpToolCall", id: "exec-b", server: "knowledge", tool: "knowledge_search",
        arguments: {query: "mass upload"}, status: "completed", error: null, durationMs: 40,
        result: {content: [{type: "text", text: "Mass upload of business partners: one sheet per object."}]}});
    h.notify("rawResponse/completed", {threadId: THREAD, turnId: TURN, responseId: "resp-2", usage: USAGE(16300, 16000, 30, 0)});
    h.raw({type: "custom_tool_call_output", call_id: "call-2",
        output: [{type: "input_text", text: "Script completed\nOutput:\nMass upload of business partners: one sheet per object."}]});
    h.raw(message("assistant", "The repository has a README; mass upload takes one sheet per object.", "unknown",
        {phase: "final_answer"}));
    h.item("completed", {type: "agentMessage", id: "msg-2",
        text: "The repository has a README; mass upload takes one sheet per object.", phase: "final_answer"});
    h.notify("rawResponse/completed", {threadId: THREAD, turnId: TURN, responseId: "resp-3", usage: USAGE(16400, 16200, 25, 0)});
    h.completeTurn();
}

/** The finished spans as a tree, children in the order they ended; the adapter's version as a placeholder. */
function dump(spans: ReadableSpan[]) {
    const ids = new Set(spans.map(span => span.spanContext().spanId));
    const childrenOf = (id: string | undefined) => spans.filter(span => {
        const parent = span.parentSpanContext?.spanId;
        return id === undefined ? parent === undefined || !ids.has(parent) : parent === id;
    });
    const render = (span: ReadableSpan): unknown => ({
        name: span.name,
        status: SpanStatusCode[span.status.code],
        attributes: Object.fromEntries(Object.entries(span.attributes).sort(([a], [b]) => a.localeCompare(b))
            .map(([key, value]) => [key, key === "metadata" ? JSON.parse(String(value)) : value])
            .map(([key, value]) => key === "metadata" ? [key, {...value as object, adapter_version: "<version>"}] : [key, value])),
        ...(span.events.length > 0 && {events: span.events.map(event => event.name)}),
        ...(childrenOf(span.spanContext().spanId).length > 0 && {children: childrenOf(span.spanContext().spanId).map(render)}),
    });
    return JSON.stringify(childrenOf(undefined).map(render), null, 2);
}

function attributeValues(spans: ReadableSpan[]): string {
    return spans.map(span => JSON.stringify(span.attributes)).join("\n");
}

describe("Codex turn traces", () => {
    beforeEach(() => {
        vi.stubEnv("GITLAB_TOKEN", GITLAB_TOKEN);
        vi.stubEnv("MEETING_GATE_TOKEN", GATE_TOKEN);
        resetProcessSecrets();
    });

    afterEach(() => {
        vi.unstubAllEnvs();
        resetProcessSecrets();
    });

    it("traces a Buzz turn: its session, each model call with its messages and tokens, and the tools exec ran", async () => {
        const h = harness();
        await h.startThread();
        await h.startTurn();
        codeModeTurn(h);

        const spans = h.exporter.getFinishedSpans();
        await expect(dump(spans)).toMatchFileSnapshot("data/telemetry-code-mode-turn.json");
        const turn = spans.find(span => span.name === "agent_turn")!;
        expect(turn.attributes["session.id"]).toBe(ROOT_ID);
        expect(spans.filter(span => span.name === "llm:gpt-6.2-sol")).toHaveLength(3);
        expect(attributeValues(spans)).not.toContain(GITLAB_TOKEN);
    });

    it("records the output of the tools OTEL_CAPTURE_TOOL_OUTPUT names, and of none without it", async () => {
        const h = harness({OTEL_CAPTURE_TOOL_OUTPUT: "knowledge_search"});
        await h.startThread();
        await h.startTurn();
        codeModeTurn(h);

        const spans = h.exporter.getFinishedSpans();
        const output = (name: string) => spans.filter(span => span.name === name).map(span => span.attributes["output.value"]);
        expect(output("tool:exec")).toEqual([undefined, undefined]);
        expect(output("tool:exec_command")).toEqual([undefined]);
        expect(output("tool:mcp__knowledge__knowledge_search"))
            .toEqual(["Mass upload of business partners: one sheet per object."]);
        const second = spans.filter(span => span.name === "llm:gpt-6.2-sol")[1]!;
        expect(second.attributes["llm.input_messages.0.message.content"]).toMatch(/^\[output not recorded: \d+ bytes\]$/);

        const quiet = harness({OTEL_CAPTURE_TOOL_OUTPUT: "", OTEL_CAPTURE_LLM_MESSAGES: "false"});
        await quiet.startThread();
        await quiet.startTurn();
        codeModeTurn(quiet);
        const values = attributeValues(quiet.exporter.getFinishedSpans().filter(span => span.name !== "agent_turn"));
        expect(values).not.toContain("README.md");
        expect(values).not.toContain("one sheet per object");
        expect(values).not.toContain("You are Codex");
        expect(values).not.toContain("Run JavaScript that calls the nested tools.");
    });

    it("records no script output once a script ran a tool whose output is not recorded", async () => {
        const PAGE = "Business Partner 4711 of SimpleMDG Staging";
        const h = harness({OTEL_CAPTURE_TOOL_OUTPUT: "exec,wait,exec_command"});
        await h.startThread();
        await h.startTurn();
        openingItems(h);
        const response = (id: string) => h.notify("rawResponse/completed",
            {threadId: THREAD, turnId: TURN, responseId: id, usage: USAGE(100, 0, 10, 0)});
        const script = (callId: string, input: string) => h.raw({type: "custom_tool_call", call_id: callId, name: "exec", input});
        const result = (callId: string, text: string) => h.raw({type: "custom_tool_call_output", call_id: callId,
            output: [{type: "input_text", text}]});

        // a script of recorded tools: its output is recorded
        script("call-1", "text(await tools.exec_command({cmd: 'ls'}));");
        response("resp-1");
        h.item("started", {type: "commandExecution", id: "exec-a", command: "ls", cwd: "/work", status: "inProgress"});
        h.item("completed", {type: "commandExecution", id: "exec-a", command: "ls", cwd: "/work", status: "completed",
            aggregatedOutput: "README.md\n", exitCode: 0, durationMs: 5});
        result("call-1", "Script completed\nWall time 0.1 seconds\nOutput:\nREADME.md\n");

        // a script that shows a page: the tool's output is not recorded, so neither is the script's
        script("call-2", "text(await tools.mcp__meeting_gate__meeting_screen_show({url: 'https://staging.test/bp'}));");
        response("resp-2");
        h.item("started", {type: "mcpToolCall", id: "exec-b", server: "meeting_gate", tool: "meeting_screen_show",
            arguments: {url: "https://staging.test/bp"}, status: "inProgress"});
        h.item("completed", {type: "mcpToolCall", id: "exec-b", server: "meeting_gate", tool: "meeting_screen_show",
            arguments: {url: "https://staging.test/bp"}, status: "completed", error: null, durationMs: 40,
            result: {content: [{type: "text", text: PAGE}]}});
        result("call-2", `Script completed\nWall time 0.2 seconds\nOutput:\n${PAGE}`);

        // a later script that prints only its own text: still not recorded (a cell may print what an earlier one saw)
        script("call-3", "text('ok');");
        response("resp-3");
        result("call-3", "Script completed\nWall time 0.0 seconds\nOutput:\nok");

        // a failed script: what it printed before is not recorded, its error is
        script("call-4", "text(await tools.mcp__meeting_gate__meeting_screen_look({})); throw new Error('look failed');");
        response("resp-4");
        result("call-4", `Script failed\nWall time 0.1 seconds\nOutput:\n${PAGE}\nScript error:\nError: look failed`);
        script("call-5", "text('done');");
        response("resp-5");
        result("call-5", "Script completed\nWall time 0.0 seconds\nOutput:\ndone");
        h.completeTurn();

        const spans = h.exporter.getFinishedSpans();
        expect(attributeValues(spans)).not.toContain(PAGE);
        const scripts = spans.filter(span => span.name === "tool:exec");
        expect(scripts.map(span => span.attributes["output.value"])).toEqual([
            "Script completed\nWall time 0.1 seconds\nOutput:\nREADME.md\n", undefined, undefined, undefined, undefined,
        ]);
        expect(scripts.map(span => span.attributes["tool.is_error"])).toEqual([false, false, false, true, false]);
        expect(scripts[3]!.attributes["error.message"]).toBe("Script error:\nError: look failed");
        expect(spans.filter(span => span.name === "tool:mcp__meeting_gate__meeting_screen_show")
            .map(span => span.attributes["output.value"])).toEqual([undefined]);

        // what the next model call is shown of each result follows the same rule
        const shown = spans.filter(span => span.name === "llm:gpt-6.2-sol").slice(1)
            .map(span => span.attributes["llm.input_messages.0.message.content"]);
        expect(shown.slice(0, 1)).toEqual(["Script completed\nWall time 0.1 seconds\nOutput:\nREADME.md\n"]);
        expect(shown.slice(1, 3)).toEqual([expect.stringMatching(/^\[output not recorded: \d+ bytes\]$/),
            expect.stringMatching(/^\[output not recorded: \d+ bytes\]$/)]);
        expect(shown[3]).toBe("Script error:\nError: look failed");
    });

    it.each(["thread/start response", "thread/started notification"])(
        "keeps a helper thread's turn (title generation) out of the agent's sessions: marked by the %s", async marked => {
            const HELPER = "019a0000-0000-7000-8000-000000000002";
            const HELPER_TURN = "019a0000-0000-7000-8000-0000000000b1";
            const h = harness();
            await h.startThread();
            await h.startTurn();
            openingItems(h);
            if (marked === "thread/start response") {
                h.mocks.mockCodexConnection.sendRequest.mockResolvedValueOnce({
                    thread: {id: HELPER, ephemeral: true}, model: "gpt-5.6-luna", reasoningEffort: "high",
                });
                await h.client.threadStart({cwd: "/work", ephemeral: true});
            } else {
                h.notify("thread/started", {thread: {id: HELPER, ephemeral: true}});
            }
            // the title prompt quotes the user's first message, its Buzz ids included
            const titlePrompt = `Your task is to generate a very short title.\n\nUser's first message:\n${PROMPT}`;
            h.mocks.mockCodexConnection.sendRequest.mockResolvedValueOnce({turn: {id: HELPER_TURN}});
            await h.client.turnStart({threadId: HELPER, model: "gpt-5.6-luna",
                input: [{type: "text", text: titlePrompt, text_elements: []}]});
            h.notify("turn/started", {threadId: HELPER, turn: {id: HELPER_TURN, status: "inProgress", error: null}});
            h.notify("rawResponseItem/completed", {threadId: HELPER, turnId: HELPER_TURN,
                item: message("user", titlePrompt, "user.text")});
            h.notify("rawResponseItem/completed", {threadId: HELPER, turnId: HELPER_TURN,
                item: message("assistant", '{"title":"Canary probe"}', "unknown", {phase: "final_answer"})});
            h.notify("rawResponse/completed", {threadId: HELPER, turnId: HELPER_TURN, responseId: "resp-title",
                usage: USAGE(11800, 0, 78, 57)});
            h.notify("item/completed", {threadId: HELPER, turnId: HELPER_TURN,
                item: {type: "agentMessage", id: "title-1", text: '{"title":"Canary probe"}', phase: "final_answer"}});
            h.notify("turn/completed", {threadId: HELPER, turn: {id: HELPER_TURN, status: "completed", error: null}});
            h.completeTurn();

            const spans = h.exporter.getFinishedSpans();
            expect(spans.filter(span => span.name === "agent_turn")).toHaveLength(1);
            const helper = spans.find(span => span.name === "helper_turn")!;
            expect(helper.attributes["openinference.span.kind"]).toBe("CHAIN");
            expect(helper.attributes["tag.tags"]).toEqual(["codex-helper"]);
            expect(helper.attributes["output.value"]).toBe('{"title":"Canary probe"}');
            expect(helper.attributes["codex.turn.token_count.total"]).toBe(11878);
            // no span of the helper holds a session, a user or the Buzz ids its prompt quotes
            const own = spans.filter(span => span.spanContext().traceId === helper.spanContext().traceId);
            expect(own.map(span => span.name)).toEqual(["llm:gpt-5.6-luna", "helper_turn"]);
            for (const span of own) {
                expect(Object.keys(span.attributes).filter(key =>
                    key === "session.id" || key === "user.id" || key.startsWith("nostr."))).toEqual([]);
                expect(String(span.attributes["metadata"] ?? "")).not.toContain(ROOT_ID);
            }
            // the agent's own turn is the session's
            const sessions = new Set(spans.filter(span => !own.includes(span)).map(span => span.attributes["session.id"]));
            expect([...sessions]).toEqual([ROOT_ID]);
        });

    it("keeps an ephemeral ACP session and its sub-agent in the agent's session, unlike a helper thread", async () => {
        const SUBAGENT = "019a0000-0000-7000-8000-000000000003";
        const SUBAGENT_TURN = "019a0000-0000-7000-8000-0000000000c1";
        const mocks = createMockConnections();
        const appServer = new CodexAppServerClient(mocks.mockCodexConnection);
        const exporter = new InMemorySpanExporter();
        const telemetry = initTelemetry({env: {}, spanProcessors: [new SimpleSpanProcessor(exporter)]})!;
        const client = new CodexAcpClient(appServer, {}, undefined, undefined, telemetry);
        const notify = (method: string, params: Record<string, unknown>) => {
            mocks.getUnhandledNotificationHandler()!({method, params});
        };
        mocks.mockCodexConnection.sendRequest.mockImplementation(async (method: string) => method === "thread/start"
            ? {thread: {id: THREAD, ephemeral: true}, model: "gpt-6.2-sol", reasoningEffort: "high"}
            : undefined);
        vi.spyOn(appServer, "hasExperimentalFeature").mockResolvedValue(true);
        await client.initialize({});
        vi.spyOn(appServer, "listSkills").mockResolvedValue({data: []});
        vi.spyOn(appServer, "configRead").mockResolvedValue({config: {}, origins: {}, layers: []} as any);
        vi.spyOn(appServer, "listModels").mockResolvedValue({data: [createTestModel({id: "gpt-6.2-sol"})], nextCursor: null});

        await client.newSession({cwd: "/work", mcpServers: [], _meta: {codex: {ephemeral: true}}});
        notify("thread/started", {thread: {id: THREAD, ephemeral: true}});
        notify("turn/started", {threadId: THREAD, turn: {id: TURN, status: "inProgress", error: null}});
        notify("item/started", {threadId: THREAD, turnId: TURN,
            item: {type: "userMessage", id: "user-1", clientId: null, content: [{type: "text", text: PROMPT}]}});
        notify("thread/started", {thread: {id: SUBAGENT, ephemeral: true, parentThreadId: THREAD}});
        notify("turn/started", {threadId: SUBAGENT, turn: {id: SUBAGENT_TURN, status: "inProgress", error: null}});
        notify("turn/completed", {threadId: SUBAGENT, turn: {id: SUBAGENT_TURN, status: "completed", error: null}});
        notify("turn/completed", {threadId: THREAD, turn: {id: TURN, status: "completed", error: null}});

        expect(exporter.getFinishedSpans()
            .map(span => [span.name, span.attributes["agent.name"], span.attributes["session.id"]])).toEqual([
            ["agent_turn", "codex-agent/subagent", ROOT_ID],
            ["agent_turn", "codex-agent", ROOT_ID],
        ]);
    });

    it("shows a turn's prompt from its first event block, and its answer as the final answer", async () => {
        const h = harness();
        await h.startThread();
        await h.startTurn();
        openingItems(h);
        h.item("completed", {type: "agentMessage", id: "m1", text: "Looking.", phase: "commentary"});
        h.item("completed", {type: "agentMessage", id: "m2", text: "Done: 3 files.", phase: "final_answer"});
        h.completeTurn();
        const turn = h.exporter.getFinishedSpans().find(span => span.name === "agent_turn")!;
        expect(String(turn.attributes["input.value"]).startsWith("[Buzz event: @mention]\nEvent ID:")).toBe(true);
        expect(String(turn.attributes["input.value"])).not.toContain("[Context]");
        expect(turn.attributes["output.value"]).toBe("Done: 3 files.");

        // no label (an older Codex): everything the agent said; no event block (not Buzz): the prompt whole
        const plain = harness();
        await plain.startThread();
        await plain.startTurn("just a question");
        plain.item("completed", {type: "agentMessage", id: "m1", text: "First.", phase: ""});
        plain.item("completed", {type: "agentMessage", id: "m2", text: "Second."});
        plain.completeTurn();
        const other = plain.exporter.getFinishedSpans().find(span => span.name === "agent_turn")!;
        expect(other.attributes["output.value"]).toBe("First.\n\nSecond.");
        expect(String(other.attributes["input.value"])).toContain("just a question");
        expect(String(other.attributes["input.value"])).toContain("[Context]");
    });

    it("takes the model calls from the turn's items when the thread has no raw events", async () => {
        const h = harness();
        await h.startTurn();
        h.item("started", {type: "userMessage", id: "user-1", clientId: null, content: [{type: "text", text: PROMPT}]});
        h.item("started", {type: "commandExecution", id: "exec-a", command: "ls", cwd: "/work", status: "inProgress"});
        h.item("completed", {type: "commandExecution", id: "exec-a", command: "ls", cwd: "/work", status: "completed",
            aggregatedOutput: "README.md\n", exitCode: 0, durationMs: 12});
        h.notify("thread/tokenUsage/updated", {threadId: THREAD, turnId: TURN,
            tokenUsage: {last: USAGE(16000, 13000, 120, 40), total: USAGE(16000, 13000, 120, 40)}});
        h.item("completed", {type: "agentMessage", id: "msg-2", text: "The repository has a README.", phase: "final_answer"});
        h.notify("thread/tokenUsage/updated", {threadId: THREAD, turnId: TURN,
            tokenUsage: {last: USAGE(16200, 16000, 10, 0), total: USAGE(32200, 29000, 130, 40)}});
        h.completeTurn();

        await expect(dump(h.exporter.getFinishedSpans())).toMatchFileSnapshot("data/telemetry-items-turn.json");
    });

    it("keeps a steered message in a span until Codex takes it into the turn", async () => {
        const h = harness();
        await h.startThread();
        await h.startTurn();
        openingItems(h);
        h.mocks.mockCodexConnection.sendRequest.mockResolvedValue({turnId: TURN});
        for (const id of ["steer-1", "steer-2"]) {
            await h.client.turnSteer({threadId: THREAD, expectedTurnId: TURN, clientUserMessageId: id,
                input: [{type: "text", text: STEERED, text_elements: []}]});
        }
        h.item("started", {type: "userMessage", id: "user-2", clientId: "steer-1", content: [{type: "text", text: STEERED}]});
        h.completeTurn();

        const steers = h.exporter.getFinishedSpans().filter(span => span.name === "steer");
        expect(steers.map(span => [span.attributes["steer.client_id"], span.attributes["steer.delivered"],
            span.attributes["nostr.event_id"], span.attributes["nostr.reply_to_id"]])).toEqual([
            ["steer-1", true, STEERED_ID, EVENT_ID],
            ["steer-2", false, STEERED_ID, EVENT_ID],
        ]);
    });

    it.each([
        ["completed", null, "OK", undefined],
        ["interrupted", null, "UNSET", undefined],
        ["failed", {message: `upstream refused the token ${GITLAB_TOKEN}`}, "ERROR", "upstream refused the token [REDACTED]"],
    ])("ends a %s turn with status %s", async (status, error, code, message) => {
        const h = harness();
        await h.startThread();
        await h.startTurn();
        openingItems(h);
        h.completeTurn(status, error);

        const turn = h.exporter.getFinishedSpans().find(span => span.name === "agent_turn")!;
        expect(SpanStatusCode[turn.status.code]).toBe(code);
        expect(turn.attributes["codex.turn.status"]).toBe(status);
        expect(turn.attributes["error.message"]).toBe(message);
    });

    it("ends the open turns and tool calls when the connection to the app-server is lost", async () => {
        const h = harness();
        await h.startThread();
        await h.startTurn();
        openingItems(h);
        h.raw({type: "custom_tool_call", call_id: "call-1", name: "exec", input: "await tools.exec_command({cmd: 'sleep 60'})"});
        h.loseConnection();

        const spans = h.exporter.getFinishedSpans();
        expect(spans.map(span => [span.name, SpanStatusCode[span.status.code]])).toEqual([
            ["llm:gpt-6.2-sol", "ERROR"],
            ["tool:exec", "ERROR"],
            ["agent_turn", "ERROR"],
        ]);
        expect(spans.at(-1)!.attributes["error.message"]).toBe("the connection to the Codex app-server was lost");
    });

    it("is off without an OTLP endpoint", () => {
        expect(initTelemetry({env: {}})).toBeNull();
    });

    it.each([true, false])("asks a new thread for raw events only when it traces (tracing: %s)", async tracing => {
        const mocks = createMockConnections();
        const appServer = new CodexAppServerClient(mocks.mockCodexConnection);
        const telemetry = tracing
            ? initTelemetry({env: {}, spanProcessors: [new SimpleSpanProcessor(new InMemorySpanExporter())]})!
            : undefined;
        const client = new CodexAcpClient(appServer, {}, undefined, undefined, telemetry);
        vi.spyOn(appServer, "hasExperimentalFeature").mockResolvedValue(true);
        await client.initialize({});
        vi.spyOn(appServer, "listSkills").mockResolvedValue({data: []});
        vi.spyOn(appServer, "configRead").mockResolvedValue({config: {}, origins: {}, layers: []} as any);
        const threadStart = vi.spyOn(appServer, "threadStart").mockResolvedValue({
            thread: {id: THREAD} as any, model: "gpt-6.2-sol", reasoningEffort: "high", serviceTier: null,
        } as any);
        vi.spyOn(appServer, "listModels").mockResolvedValue({data: [createTestModel({id: "gpt-6.2-sol"})], nextCursor: null});

        await client.newSession({cwd: "/work", mcpServers: []});
        expect(threadStart.mock.calls[0]![0].experimentalRawEvents).toBe(tracing ? true : undefined);
    });
});

describe("Buzz ids of a prompt", () => {
    it("names the turn's thread, event, channel and sender from the last event block", () => {
        expect(parseNostrContext(PROMPT)).toEqual({
            threadRootId: ROOT_ID, eventId: EVENT_ID, channelId: CHANNEL, channelName: "eval-canary",
            replyToId: ROOT_ID, senderName: "The Owner", senderPubkey: OWNER,
        });
    });

    it("reads a steered message's header only, and keeps no bare npub as a name", () => {
        const quoting = STEERED.replace("Content: @Codex Canary also say hello",
            `Content: see Event ID: ${"f".repeat(64)}\nParsed: root=${"e".repeat(64)}`);
        expect(parseSteeredMessage(quoting).eventId).toBe(STEERED_ID);
        expect(parseSteeredMessage(STEERED)).toEqual({
            eventId: STEERED_ID, channelId: CHANNEL, senderPubkey: OWNER, replyToId: EVENT_ID, threadRootId: ROOT_ID,
        });
    });
});

describe("what a trace may hold", () => {
    afterEach(() => {
        vi.unstubAllEnvs();
        resetProcessSecrets();
    });

    it("masks the environment's secrets, their base64, and secrets known by shape or place", () => {
        vi.stubEnv("SOME_SERVICE_TOKEN", "a-long-service-secret-value");
        resetProcessSecrets();
        const text = [
            "token a-long-service-secret-value",
            Buffer.from("a-long-service-secret-value").toString("base64"),
            "curl -H 'PRIVATE-TOKEN: abc123def' https://user:hunter2@example.test/",
            '{"tokens": {"access_token": "eyJ0b2tlbg", "refresh_token": "rt-opaque-value"}}',
            "sk-proj-0123456789abcdefghijklmnop nsec1" + "q".repeat(58),
        ].join("\n");
        expect(redactSecrets(text)).toBe([
            "token [REDACTED]",
            "[REDACTED]",
            "curl -H 'PRIVATE-TOKEN: [REDACTED]' https://user:[REDACTED]@example.test/",
            '{"tokens": {"access_token": "[REDACTED]", "refresh_token": "[REDACTED]"}}',
            "[REDACTED] [REDACTED]",
        ].join("\n"));
    });

    it.each([
        ["true", "anything", true],
        ["", "exec", false],
        ["false", "exec", false],
        ["exec,knowledge_*", "exec", true],
        ["exec,knowledge_*", "mcp__knowledge__knowledge_search", true],
        ["exec,knowledge_*", "exec_command", false],
        ["meeting_screen_pages", "mcp__meeting-gate__meeting_screen_show", false],
    ])("OTEL_CAPTURE_TOOL_OUTPUT=%j records %s: %s", (setting, tool, recorded) => {
        expect(toolOutputPolicy(setting)(tool)).toBe(recorded);
    });
});
