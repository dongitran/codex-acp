import {ROOT_CONTEXT, SpanStatusCode, trace, type Attributes, type Context, type Span, type Tracer} from "@opentelemetry/api";
import {logger} from "../Logger";
import {parseNostrContext, parseSteeredMessage, promptFromFirstEvent, type NostrMetadata} from "./NostrContext";
import {byteSize, clean, redactSecrets, safeJson, truncate} from "./TraceRedaction";

/** Most model calls one turn records; a runaway loop cannot flood the trace. */
export const MAX_LLM_SPANS_PER_TURN = 400;
/** Most tool spans one turn records. */
export const MAX_TOOL_SPANS_PER_TURN = 1000;
/** Most messages steered into one turn that get a span of their own. */
export const MAX_STEER_SPANS_PER_TURN = 200;
/** Most messages a model call shows as its input: what was fed to it since the call before, the newest kept. */
export const MAX_INPUT_MESSAGES = 48;
/** The cut of one message in a model call's input or output, and of a tool's input and output. */
const MESSAGE_CHARS = 8192;
/** The cut of a tool result in the next model call's input; the tool's own span holds up to MESSAGE_CHARS. */
const TOOL_RESULT_IN_INPUT_CHARS = 4096;
/** The cut of the readable renderings of a model call (`input.value`, `output.value`) and of a turn's prompt. */
const RENDERED_CHARS = 8192;
/** Most tool definitions a model call lists, and the cut of each. */
const MAX_TOOL_SCHEMAS = 64;
const TOOL_SCHEMA_CHARS = 4096;
/** Codex's code mode: the model's `exec` runs a script that calls the other tools, `wait` resumes a script that yielded. */
const CODE_MODE_TOOLS = new Set(["exec", "wait"]);

/** What every turn of the process is traced with. */
export interface TraceSettings {
    tracer: Tracer;
    serviceName: string;
    projectName: string;
    adapterVersion: string;
    /** Whether model calls record their messages (OTEL_CAPTURE_LLM_MESSAGES=true). */
    captureMessages: boolean;
    /** Whether a tool's output is recorded (OTEL_CAPTURE_TOOL_OUTPUT). */
    capturesOutput: (toolName: string) => boolean;
}

export interface TurnTraceStart {
    threadId: string;
    turnId: string;
    model: string | null;
    effort: string | null;
    summary: string | null;
    /** The turn's prompt as `turn/start` sent it, when this adapter started the turn. */
    prompt: string | null;
    startedAt: number;
    /** A turn of an ephemeral helper thread (the adapter's title generation): it belongs to no session. */
    helper: boolean;
    /** A sub-agent's turn: the span of the parent's turn (or of its tool call) and the parent's session. */
    parent: {context: Context, sessionId: string, threadId: string} | null;
}

type Json = Record<string, unknown>;

/** A message shown in a model call's input. */
interface ChatMessage {
    role: "system" | "user" | "assistant" | "tool";
    content: string;
    name?: string;
    toolCallId?: string;
}

interface ToolCall {
    id: string;
    name: string;
    args: unknown;
}

/** A model call whose output is being received: what was fed to it, and what it answered so far. */
interface OpenCall {
    startedAt: number;
    inputs: ChatMessage[];
    tools: unknown[] | null;
    text: string[];
    reasoning: string[];
    toolCalls: ToolCall[];
}

interface OpenTool {
    span: Span;
    name: string;
}

export type TurnEndStatus = "completed" | "interrupted" | "failed" | "lost";

/**
 * The trace of one Codex turn: an `agent_turn` span, an `llm:<model>` span for each response of the model and a
 * `tool:<name>` span for each tool call, the way Phoenix shows an agent.
 *
 * It reads the app-server's notifications. With raw events (`thread/start` with `experimentalRawEvents`), each
 * `rawResponseItem/completed` is an item recorded into the thread's history: what the model was fed (instructions,
 * the user's messages, tool outputs) or what it answered (text, reasoning, tool calls), and each `rawResponse/completed`
 * ends a model call with its exact usage. Without them (a resumed or forked thread), the model calls are taken from
 * the turn's items, one per `thread/tokenUsage/updated`.
 *
 * Every method is safe to call in any order and never throws: tracing must never change a turn.
 */
export class CodexTurnTrace {
    readonly threadId: string;
    readonly turnId: string;
    private readonly settings: TraceSettings;
    private readonly root: Span;
    private readonly rootContext: Context;
    private sessionId: string;
    private readonly isSubagent: boolean;
    private readonly helper: boolean;
    private model: string;
    private readonly effort: string | null;
    private readonly summary: string | null;
    private promptSet = false;
    private ended = false;

    private rawSeen = false;
    private pendingInputs: ChatMessage[] = [];
    private pendingTools: unknown[] | null = null;
    private lastInputAt: number;
    private openCall: OpenCall | null = null;
    private llmCalls = 0;
    private readonly tokens = {prompt: 0, completion: 0, total: 0, cacheRead: 0, reasoning: 0};

    /** Tool calls the model made, keyed by call id, open until their output is recorded. */
    private readonly modelTools = new Map<string, OpenTool>();
    /** Tool calls Codex ran (thread items), keyed by item id. */
    private readonly itemTools = new Map<string, OpenTool>();
    /** Items that are the same call as a model's tool call (no code mode): no span of their own. */
    private readonly mergedItems = new Set<string>();
    private readonly toolNames = new Map<string, string>();
    /** A script of code mode ran a tool whose output is not recorded: the scripts' own output is not recorded either. */
    private withheldNested = false;
    private toolSpans = 0;
    /** The threads each sub-agent tool call (spawn, message, wait …) is about, keyed by its item id. */
    private readonly subagentCalls = new Map<string, string[]>();

    private readonly steers = new Map<string, Span>();
    private steersSeen = 0;
    /** What the agent said in the turn, with Codex's label of each: `commentary` while it works, `final_answer`. */
    private readonly agentMessages: Array<{text: string, phase: string}> = [];

    constructor(settings: TraceSettings, start: TurnTraceStart) {
        this.settings = settings;
        this.threadId = start.threadId;
        this.turnId = start.turnId;
        this.model = start.model ?? "codex";
        this.effort = start.effort;
        this.summary = start.summary;
        this.isSubagent = start.parent !== null;
        this.helper = start.helper;
        this.sessionId = start.parent?.sessionId ?? start.threadId;
        this.lastInputAt = start.startedAt;
        // A helper turn is no turn of the agent: its own span name and kind keep it out of the agent's sessions and of
        // a filter on `agent_turn`, and it carries no session.
        this.root = settings.tracer.startSpan(this.helper ? "helper_turn" : "agent_turn", {
            startTime: new Date(start.startedAt),
            attributes: {
                "openinference.span.kind": this.helper ? "CHAIN" : "AGENT",
                ...this.sessionAttribute(),
                ...(!this.helper && {"user.id": "anonymous"}),
                ...(this.helper && {"tag.tags": ["codex-helper"], "codex.helper": true}),
                "agent.name": this.isSubagent ? `${settings.serviceName}/subagent` : settings.serviceName,
                "codex.thread_id": start.threadId,
                "codex.turn_id": start.turnId,
                ...(start.parent && {"codex.parent_thread_id": start.parent.threadId}),
            },
        }, start.parent?.context ?? ROOT_CONTEXT);
        this.rootContext = trace.setSpan(ROOT_CONTEXT, this.root);
        this.setMetadata({});
        if (start.prompt !== null) this.setPrompt(start.prompt);
    }

    /** The session the turn's spans belong to: its Buzz thread, else its Codex thread. */
    get session(): string {
        return this.sessionId;
    }

    /** Where a sub-agent's turn hangs: the tool call that started or messaged it, else this turn. */
    contextForSubagent(childThreadId: string): Context {
        for (const [id, tool] of this.itemTools) {
            if (this.subagentCalls.get(id)?.includes(childThreadId)) return trace.setSpan(this.rootContext, tool.span);
        }
        return this.rootContext;
    }

    /** The turn's prompt: its text, its Buzz ids and the session they name. Only the first prompt counts. */
    setPrompt(text: string): void {
        if (this.promptSet || this.ended) return;
        this.guard("set the prompt", () => {
            this.promptSet = true;
            if (this.helper) {
                // A title prompt quotes the user's message, its Buzz ids included: they name no session of its own.
                this.root.setAttributes({"input.value": clean(text, RENDERED_CHARS), "input.mime_type": "text/plain"});
                return;
            }
            const meta = parseNostrContext(text);
            if (!this.isSubagent && meta.threadRootId) this.sessionId = meta.threadRootId;
            this.root.setAttributes({
                ...this.sessionAttribute(),
                "user.id": meta.senderPubkey ?? "anonymous",
                "input.value": clean(promptFromFirstEvent(text), RENDERED_CHARS),
                "input.mime_type": "text/plain",
                "tag.tags": ["buzz", ...(meta.channelName ? [meta.channelName] : [])],
                ...nostrAttributes(meta),
            });
            this.setMetadata(meta);
        });
    }

    recordModel(model: string): void {
        if (this.ended || !model) return;
        this.model = model;
        this.root.addEvent("model_rerouted", {"llm.model_name": model});
    }

    /** One item recorded into the thread's history (`rawResponseItem/completed`). */
    recordRawItem(item: Json): void {
        if (this.ended) return;
        this.guard("record a response item", () => {
            this.rawSeen = true;
            const type = str(item["type"]);
            switch (type) {
                case "message": {
                    const role = str(item["role"]);
                    const text = contentText(item["content"]);
                    if (role === "assistant") {
                        this.output().text.push(text);
                    } else {
                        const kind = contentKind(item);
                        this.feed({
                            role: role === "user" ? "user" : "system",
                            content: clean(text, MESSAGE_CHARS),
                            ...(kind && {name: kind}),
                        });
                    }
                    break;
                }
                case "reasoning":
                    this.output().reasoning.push(reasoningText(item));
                    break;
                case "function_call":
                    this.modelToolCall(str(item["call_id"]), qualifiedName(item), item["arguments"]);
                    break;
                case "custom_tool_call":
                    this.modelToolCall(str(item["call_id"]), qualifiedName(item), item["input"]);
                    break;
                case "local_shell_call":
                    this.modelToolCall(str(item["call_id"]) || str(item["id"]), "local_shell", item["action"]);
                    break;
                case "tool_search_call":
                    this.modelToolCall(str(item["call_id"]) || str(item["id"]), "tool_search", item["arguments"]);
                    break;
                case "web_search_call":
                    // Searched by the model's provider: no output item follows, the thread's webSearch item is its span.
                    this.output().toolCalls.push({id: str(item["id"]), name: "web_search", args: item["action"] ?? {}});
                    break;
                case "image_generation_call":
                    this.output().toolCalls.push({
                        id: str(item["id"]), name: "image_generation", args: {revised_prompt: item["revised_prompt"] ?? null},
                    });
                    break;
                case "function_call_output":
                case "custom_tool_call_output":
                case "tool_search_output":
                    this.modelToolOutput(item);
                    break;
                case "additional_tools": {
                    const tools = Array.isArray(item["tools"]) ? item["tools"] : [];
                    this.pendingTools = tools;
                    const names = toolNames(tools).join(", ");
                    this.feed({role: "system", name: "tools", content: clean(`Tools: ${names}`, MESSAGE_CHARS)});
                    break;
                }
                case "agent_message":
                    this.feed({
                        role: "user",
                        name: str(item["author"]) || "agent",
                        content: clean(contentText(item["content"]), MESSAGE_CHARS),
                    });
                    break;
                case "compaction":
                case "context_compaction":
                case "compaction_trigger":
                    this.feed({role: "system", name: "compaction", content: "[context compacted]"});
                    break;
                default:
                    break;
            }
        });
    }

    /** The end of one model call (`rawResponse/completed`), with its exact usage. */
    recordRawResponse(params: Json): void {
        if (this.ended) return;
        this.guard("record a model response", () => {
            this.rawSeen = true;
            const call = this.openCall ?? this.output();
            this.openCall = null;
            this.emitCall(call, usageOf(params["usage"]), str(params["responseId"]) || null, null);
        });
    }

    /** A thread item that started: a tool Codex runs, or a message. */
    recordItemStarted(item: Json): void {
        if (this.ended) return;
        this.guard("record an item", () => {
            const id = str(item["id"]);
            switch (str(item["type"])) {
                case "userMessage": {
                    const text = userContentText(item["content"]);
                    const clientId = str(item["clientId"]);
                    if (clientId && this.steers.has(clientId)) this.endSteer(clientId, true);
                    if (!this.promptSet) this.setPrompt(text);
                    if (!this.rawSeen) this.feed({role: "user", content: clean(text, MESSAGE_CHARS)});
                    break;
                }
                case "commandExecution":
                    this.itemToolStarted(id, "exec_command", {command: item["command"], cwd: item["cwd"]});
                    break;
                case "mcpToolCall":
                    this.itemToolStarted(id, `mcp__${str(item["server"])}__${str(item["tool"])}`, item["arguments"] ?? {});
                    break;
                case "dynamicToolCall": {
                    const namespace = str(item["namespace"]);
                    const tool = str(item["tool"]);
                    this.itemToolStarted(id, namespace ? `${namespace}__${tool}` : tool, item["arguments"] ?? {});
                    break;
                }
                case "fileChange":
                    this.itemToolStarted(id, "apply_patch", {changes: fileChanges(item["changes"], false)});
                    break;
                case "webSearch":
                    this.itemToolStarted(id, "web_search", {query: item["query"] ?? null, action: item["action"] ?? null});
                    break;
                case "imageView":
                    this.itemToolStarted(id, "view_image", {path: item["path"]});
                    break;
                case "imageGeneration":
                    this.itemToolStarted(id, "image_generation", {revisedPrompt: item["revisedPrompt"] ?? null});
                    break;
                case "collabAgentToolCall": {
                    const receivers = Array.isArray(item["receiverThreadIds"])
                        ? item["receiverThreadIds"].filter((x): x is string => typeof x === "string") : [];
                    this.subagentCalls.set(id, receivers);
                    this.itemToolStarted(id, collabToolName(str(item["tool"])), {
                        prompt: item["prompt"] ?? null, receiverThreadIds: receivers, model: item["model"] ?? null,
                    });
                    break;
                }
                default:
                    break;
            }
        });
    }

    /** A thread item that completed: a tool's result, an answer of the agent. */
    recordItemCompleted(item: Json): void {
        if (this.ended) return;
        this.guard("record an item", () => {
            const id = str(item["id"]);
            switch (str(item["type"])) {
                case "agentMessage": {
                    const text = str(item["text"]);
                    if (text) this.agentMessages.push({text, phase: str(item["phase"])});
                    if (!this.rawSeen) this.output().text.push(text);
                    break;
                }
                case "reasoning":
                    if (!this.rawSeen) this.output().reasoning.push(reasoningText(item));
                    break;
                case "commandExecution": {
                    const status = str(item["status"]);
                    const exitCode = typeof item["exitCode"] === "number" ? item["exitCode"] : null;
                    this.itemToolCompleted(id, str(item["aggregatedOutput"]),
                        status === "failed" || status === "declined" || (exitCode !== null && exitCode !== 0), {
                            ...(exitCode !== null && {"codex.exit_code": exitCode}),
                            ...durationOf(item),
                        });
                    break;
                }
                case "mcpToolCall": {
                    const error = item["error"];
                    const result = item["result"] as Json | null | undefined;
                    const failed = (error !== null && error !== undefined) || result?.["isError"] === true;
                    this.itemToolCompleted(id, error ?? result?.["content"] ?? result ?? "", failed, durationOf(item));
                    break;
                }
                case "dynamicToolCall":
                    this.itemToolCompleted(id, item["contentItems"] ?? "", item["success"] === false, durationOf(item));
                    break;
                case "fileChange": {
                    const status = str(item["status"]);
                    this.itemToolCompleted(id, {status, changes: fileChanges(item["changes"], true)},
                        status === "failed" || status === "declined", {});
                    break;
                }
                case "webSearch":
                    this.itemToolCompleted(id, {query: item["query"] ?? null, action: item["action"] ?? null}, false, {});
                    break;
                case "imageView":
                    this.itemToolCompleted(id, "[image]", false, {});
                    break;
                case "imageGeneration":
                    this.itemToolCompleted(id, "[image]", str(item["status"]) === "failed", {});
                    break;
                case "collabAgentToolCall": {
                    const status = str(item["status"]);
                    this.itemToolCompleted(id, {status, agentsStates: item["agentsStates"] ?? null}, status === "failed", {});
                    this.subagentCalls.delete(id);
                    break;
                }
                case "contextCompaction":
                    this.root.addEvent("context_compacted");
                    break;
                default:
                    break;
            }
        });
    }

    /** The thread's token usage after a model call: without raw events, it ends that call. */
    recordTokenUsage(tokenUsage: Json): void {
        if (this.ended || this.rawSeen) return;
        // A report with nothing fed to the model since its last call (a resumed thread's first report) ends no call.
        if (this.openCall === null && this.pendingInputs.length === 0) return;
        this.guard("record token usage", () => {
            const last = usageOf((tokenUsage["last"] ?? null) as unknown);
            const call = this.openCall ?? this.output();
            this.openCall = null;
            this.emitCall(call, last, null, null);
        });
    }

    /** An error the app-server reported for this turn: kept as an event, the turn's end says whether it failed. */
    recordError(error: Json, willRetry: boolean): void {
        if (this.ended) return;
        this.guard("record an error", () => {
            this.root.addEvent("codex_error", {
                "error.message": clean(str(error["message"]) || safeJson(error), 1024),
                "codex.will_retry": willRetry,
            });
        });
    }

    /** A message steered into the running turn (`turn/steer`): a `steer` span until Codex takes it into the turn. */
    startSteer(clientId: string, text: string, at: number): void {
        if (this.ended || this.steers.has(clientId)) return;
        this.guard("start a steer span", () => {
            this.steersSeen++;
            if (this.steersSeen > MAX_STEER_SPANS_PER_TURN) {
                if (this.steersSeen === MAX_STEER_SPANS_PER_TURN + 1) {
                    this.root.addEvent("steer_spans_capped", {"steer.span_cap": MAX_STEER_SPANS_PER_TURN});
                }
                return;
            }
            const meta = parseSteeredMessage(text);
            const span = this.settings.tracer.startSpan("steer", {
                startTime: new Date(at),
                attributes: {
                    "openinference.span.kind": "CHAIN",
                    ...this.sessionAttribute(),
                    "input.value": clean(text, RENDERED_CHARS),
                    "input.mime_type": "text/plain",
                    "steer.client_id": clientId,
                    ...(meta.senderPubkey && {"nostr.sender_pubkey": meta.senderPubkey}),
                    ...nostrAttributes(meta),
                },
            }, this.rootContext);
            this.steers.set(clientId, span);
        });
    }

    /** Ends the turn's spans: the model call and tool calls still open, the steers never taken, then the turn. */
    end(status: TurnEndStatus, error: string | null): void {
        if (this.ended) return;
        try {
            if (this.openCall !== null) {
                const call = this.openCall;
                this.openCall = null;
                if (call.text.length > 0 || call.reasoning.length > 0 || call.toolCalls.length > 0) {
                    this.emitCall(call, null, null, status === "completed" ? null : `turn ${status}`);
                }
            }
            this.ended = true;
            for (const tool of [...this.itemTools.values(), ...this.modelTools.values()]) {
                tool.span.setAttributes({"tool.is_error": true, "error.message": "unfinished_at_turn_end"});
                tool.span.setStatus({code: SpanStatusCode.ERROR, message: "unfinished_at_turn_end"});
                tool.span.end();
            }
            this.itemTools.clear();
            this.modelTools.clear();
            for (const clientId of [...this.steers.keys()]) this.endSteer(clientId, false);

            // The turn's answer is what Codex labels the final answer; the notes it wrote while working are in the
            // model calls. A turn with no label (an older Codex) answers with everything the agent said.
            const finals = this.agentMessages.filter(message => message.phase === "final_answer");
            const output = (finals.length > 0 ? finals : this.agentMessages).map(message => message.text).join("\n\n");
            this.root.setAttributes({
                ...(output && {"output.value": clean(output, RENDERED_CHARS), "output.mime_type": "text/plain"}),
                "codex.turn.status": status,
                "codex.llm_calls": Math.min(this.llmCalls, MAX_LLM_SPANS_PER_TURN),
                "codex.turn.token_count.prompt": this.tokens.prompt,
                "codex.turn.token_count.completion": this.tokens.completion,
                "codex.turn.token_count.total": this.tokens.total,
                "codex.turn.token_count.cache_read": this.tokens.cacheRead,
                "codex.turn.token_count.reasoning": this.tokens.reasoning,
            });
            if (status === "completed") {
                this.root.setStatus({code: SpanStatusCode.OK});
            } else if (status === "interrupted") {
                // A turn the user stopped did not fail: no error status.
                this.root.setAttribute("codex.stop_reason", "interrupted");
            } else {
                const message = redactSecrets(error ?? `turn_${status}`);
                this.root.setAttribute("error.message", truncate(message, 1024));
                this.root.setStatus({code: SpanStatusCode.ERROR, message: truncate(message, 256)});
            }
            this.root.end();
        } catch (err) {
            logger.error("Could not end a turn's trace", err);
        }
    }

    /** The session a span belongs to: none for a helper turn. */
    private sessionAttribute(): Attributes {
        return this.helper ? {} : {"session.id": this.sessionId};
    }

    private setMetadata(meta: NostrMetadata): void {
        const metadata = Object.fromEntries(Object.entries({
            agent: this.settings.serviceName,
            project: this.settings.projectName,
            adapter_version: this.settings.adapterVersion,
            model: this.model,
            reasoning_effort: this.effort ?? undefined,
            acp_session_id: this.threadId,
            codex_turn_id: this.turnId,
            channel_id: meta.channelId,
            channel_name: meta.channelName,
            thread_root_id: meta.threadRootId,
            event_id: meta.eventId,
            reply_to_id: meta.replyToId,
            sender_name: meta.senderName,
        }).filter(([, value]) => value !== undefined && value !== ""));
        this.root.setAttribute("metadata", JSON.stringify(metadata));
    }

    /** A message fed to the model, its content already cleaned: it goes to the next model call's input. */
    private feed(message: ChatMessage): void {
        this.pendingInputs.push(message);
        if (this.pendingInputs.length > MAX_INPUT_MESSAGES) {
            this.pendingInputs.splice(0, this.pendingInputs.length - MAX_INPUT_MESSAGES);
        }
        this.lastInputAt = Date.now();
    }

    /** The model call whose output is arriving: the first output item opens it with what was fed to it. */
    private output(): OpenCall {
        if (this.openCall === null) {
            this.openCall = {
                startedAt: this.lastInputAt,
                inputs: this.pendingInputs,
                tools: this.pendingTools,
                text: [],
                reasoning: [],
                toolCalls: [],
            };
            this.pendingInputs = [];
            this.pendingTools = null;
        }
        return this.openCall;
    }

    private emitCall(call: OpenCall, usage: Usage | null, responseId: string | null, error: string | null): void {
        this.llmCalls++;
        this.lastInputAt = Date.now();
        if (usage) {
            this.tokens.prompt += usage.inputTokens;
            this.tokens.completion += usage.outputTokens;
            this.tokens.total += usage.totalTokens;
            this.tokens.cacheRead += usage.cachedInputTokens;
            this.tokens.reasoning += usage.reasoningOutputTokens;
        }
        if (this.llmCalls > MAX_LLM_SPANS_PER_TURN) {
            if (this.llmCalls === MAX_LLM_SPANS_PER_TURN + 1) {
                this.root.addEvent("llm_spans_capped", {"llm.span_cap": MAX_LLM_SPANS_PER_TURN});
            }
            return;
        }
        const capture = this.settings.captureMessages;
        const attributes: Attributes = {
            "openinference.span.kind": "LLM",
            ...this.sessionAttribute(),
            "llm.model_name": this.model,
            "llm.provider": "openai",
            "llm.system": "openai",
            "llm.invocation_parameters": JSON.stringify({
                model: this.model,
                ...(this.effort !== null && {reasoning_effort: this.effort}),
                ...(this.summary !== null && {reasoning_summary: this.summary}),
            }),
            "codex.llm_call.index": this.llmCalls,
            "codex.turn_id": this.turnId,
            "codex.input_messages.count": call.inputs.length,
            ...(responseId !== null && {"codex.response_id": responseId}),
        };
        call.inputs.forEach((message, i) => {
            const prefix = `llm.input_messages.${i}.message`;
            attributes[`${prefix}.role`] = message.role;
            if (capture) attributes[`${prefix}.content`] = message.content;
            if (message.name) attributes[`${prefix}.name`] = message.name;
            if (message.toolCallId) attributes[`${prefix}.tool_call_id`] = message.toolCallId;
        });
        if (capture && call.inputs.length > 0) {
            attributes["input.value"] = renderMessages(call.inputs);
            attributes["input.mime_type"] = "text/plain";
        }
        if (capture && call.tools !== null) {
            toolSchemas(call.tools).forEach((schema, i) => {
                attributes[`llm.tools.${i}.tool.json_schema`] = schema;
            });
        }
        const out = "llm.output_messages.0.message";
        attributes[`${out}.role`] = "assistant";
        const text = call.text.filter(part => part.length > 0).join("\n\n");
        const reasoning = call.reasoning.filter(part => part.length > 0).join("\n\n");
        if (capture && text) attributes[`${out}.content`] = clean(text, MESSAGE_CHARS);
        if (capture && reasoning) attributes["codex.reasoning"] = clean(reasoning, MESSAGE_CHARS);
        call.toolCalls.forEach((tool, i) => {
            const at = `${out}.tool_calls.${i}.tool_call`;
            attributes[`${at}.id`] = tool.id;
            attributes[`${at}.function.name`] = tool.name;
            if (capture) attributes[`${at}.function.arguments`] = clean(tool.args, MESSAGE_CHARS);
        });
        if (capture) {
            const rendered = [
                ...(reasoning ? [`[reasoning]\n${reasoning}`] : []),
                ...(text ? [text] : []),
                ...call.toolCalls.map(tool => `→ ${tool.name}(${safeJson(tool.args)})`),
            ].join("\n\n");
            if (rendered) {
                attributes["output.value"] = clean(rendered, RENDERED_CHARS);
                attributes["output.mime_type"] = "text/plain";
            }
        }
        if (usage) {
            attributes["llm.token_count.prompt"] = usage.inputTokens;
            attributes["llm.token_count.completion"] = usage.outputTokens;
            attributes["llm.token_count.total"] = usage.totalTokens;
            attributes["llm.token_count.prompt_details.cache_read"] = usage.cachedInputTokens;
            attributes["llm.token_count.prompt_details.cache_write"] = usage.cacheWriteInputTokens;
            attributes["llm.token_count.completion_details.reasoning"] = usage.reasoningOutputTokens;
        }
        const span = this.settings.tracer.startSpan(`llm:${this.model}`, {
            startTime: new Date(Math.min(call.startedAt, Date.now())),
            attributes,
        }, this.rootContext);
        if (error !== null) {
            span.setStatus({code: SpanStatusCode.ERROR, message: error});
        } else {
            span.setStatus({code: SpanStatusCode.OK});
        }
        span.end();
    }

    /** A tool call the model made: its span runs until its output is recorded into the thread. */
    private modelToolCall(callId: string, name: string, args: unknown): void {
        this.output().toolCalls.push({id: callId, name, args: args ?? {}});
        if (!callId || this.modelTools.has(callId)) return;
        this.toolNames.set(callId, name);
        const span = this.startToolSpan(name, callId, args, this.rootContext);
        if (span) this.modelTools.set(callId, {span, name});
    }

    /** A tool call's output, recorded into the thread: the next model call is fed it, and the tool's span ends. */
    private modelToolOutput(item: Json): void {
        const callId = str(item["call_id"]);
        const name = this.toolNames.get(callId) ?? (str(item["name"]) || "tool");
        const output = item["type"] === "tool_search_output" ? {tools: toolNames(arrayOf(item["tools"]))} : item["output"];
        const text = outputText(output);
        const codeMode = CODE_MODE_TOOLS.has(name);
        // A script's result opens with its status: `Script completed`, `running`, `terminated` or `failed`.
        const failed = codeMode && /^Script (failed|error)\b/.test(text);
        // `exec` and `wait` return what the script printed, the output of the tools it called among it: once a script
        // ran a tool whose output is not recorded, none of the turn's script results is.
        const recorded = this.settings.capturesOutput(name) && !(codeMode && this.withheldNested);
        // What went wrong stays, whatever the policy; what the script printed before it failed does not.
        const shown = recorded ? text : failed ? scriptError(text) : null;
        this.feed({
            role: "tool",
            toolCallId: callId,
            name,
            content: shown !== null
                ? clean(shown, TOOL_RESULT_IN_INPUT_CHARS)
                : `[output not recorded: ${byteSize(output)} bytes]`,
        });
        const open = this.modelTools.get(callId);
        if (!open) return;
        this.modelTools.delete(callId);
        this.finishToolSpan(open, shown ?? "", failed, byteSize(output), {}, recorded);
    }

    private itemToolStarted(itemId: string, name: string, params: unknown): void {
        if (!this.rawSeen) this.output().toolCalls.push({id: itemId, name, args: params});
        if (!itemId || this.itemTools.has(itemId)) return;
        if (this.modelTools.has(itemId)) {
            // The model's own tool call (no code mode): its span is the model's call.
            this.mergedItems.add(itemId);
            return;
        }
        this.toolNames.set(itemId, name);
        const parent = this.innermostModelTool();
        if (parent && CODE_MODE_TOOLS.has(parent.name) && !this.settings.capturesOutput(name)) this.withheldNested = true;
        const span = this.startToolSpan(name, itemId, params,
            parent ? trace.setSpan(this.rootContext, parent.span) : this.rootContext);
        if (span) this.itemTools.set(itemId, {span, name});
    }

    private itemToolCompleted(itemId: string, output: unknown, failed: boolean, extra: Attributes): void {
        const name = this.toolNames.get(itemId) ?? "tool";
        if (!this.rawSeen) {
            this.feed({
                role: "tool",
                toolCallId: itemId,
                name,
                content: this.settings.capturesOutput(name) || failed
                    ? clean(outputText(output), TOOL_RESULT_IN_INPUT_CHARS)
                    : `[output not recorded: ${byteSize(output)} bytes]`,
            });
        }
        if (this.mergedItems.delete(itemId)) {
            const open = this.modelTools.get(itemId);
            if (open) open.span.setAttributes(extra);
            return;
        }
        const open = this.itemTools.get(itemId);
        if (!open) return;
        this.itemTools.delete(itemId);
        this.finishToolSpan(open, outputText(output), failed, byteSize(output), extra);
    }

    /** The model's tool call that the tools Codex runs now belong to: the last one still open (code mode's `exec`). */
    private innermostModelTool(): OpenTool | null {
        let last: OpenTool | null = null;
        for (const tool of this.modelTools.values()) last = tool;
        return last;
    }

    private startToolSpan(name: string, callId: string, params: unknown, parent: Context): Span | null {
        this.toolSpans++;
        if (this.toolSpans > MAX_TOOL_SPANS_PER_TURN) {
            if (this.toolSpans === MAX_TOOL_SPANS_PER_TURN + 1) {
                this.root.addEvent("tool_spans_capped", {"tool.span_cap": MAX_TOOL_SPANS_PER_TURN});
            }
            return null;
        }
        const input = clean(params ?? {}, MESSAGE_CHARS);
        const isAgent = name === "spawn_agent";
        return this.settings.tracer.startSpan(isAgent ? `agent:${name}` : `tool:${name}`, {
            attributes: {
                "openinference.span.kind": isAgent ? "AGENT" : "TOOL",
                ...this.sessionAttribute(),
                "tool.name": name,
                "tool.call_id": callId,
                "tool.parameters": input,
                "input.value": input,
                "input.mime_type": typeof params === "string" ? "text/plain" : "application/json",
            },
        }, parent);
    }

    private finishToolSpan(
        tool: OpenTool, text: string, failed: boolean, bytes: number, extra: Attributes,
        record: boolean = this.settings.capturesOutput(tool.name),
    ): void {
        const span = tool.span;
        span.setAttributes({...extra, "tool.output_bytes": bytes, "tool.is_error": failed});
        if (record && text) {
            span.setAttributes({"output.value": clean(text, MESSAGE_CHARS), "output.mime_type": "text/plain"});
        }
        if (failed) {
            // What went wrong is short and says why: kept whatever the tool's output policy.
            if (text) span.setAttribute("error.message", clean(text, 1024));
            span.setStatus({code: SpanStatusCode.ERROR, message: "tool_execution_failed"});
        } else {
            span.setStatus({code: SpanStatusCode.OK});
        }
        span.end();
    }

    private endSteer(clientId: string, delivered: boolean): void {
        const span = this.steers.get(clientId);
        if (!span) return;
        this.steers.delete(clientId);
        span.setAttributes({"steer.delivered": delivered, "steer.end_reason": delivered ? "taken" : "turn_end"});
        if (delivered) span.setStatus({code: SpanStatusCode.OK});
        span.end();
    }

    private guard(what: string, action: () => void): void {
        try {
            action();
        } catch (err) {
            logger.error(`Could not ${what} in a turn's trace`, err);
        }
    }
}

interface Usage {
    totalTokens: number;
    inputTokens: number;
    cachedInputTokens: number;
    cacheWriteInputTokens: number;
    outputTokens: number;
    reasoningOutputTokens: number;
}

function usageOf(value: unknown): Usage | null {
    if (value === null || typeof value !== "object") return null;
    const usage = value as Json;
    const count = (key: string) => typeof usage[key] === "number" ? usage[key] as number : 0;
    return {
        totalTokens: count("totalTokens"),
        inputTokens: count("inputTokens"),
        cachedInputTokens: count("cachedInputTokens"),
        cacheWriteInputTokens: count("cacheWriteInputTokens"),
        outputTokens: count("outputTokens"),
        reasoningOutputTokens: count("reasoningOutputTokens"),
    };
}

function nostrAttributes(meta: NostrMetadata): Attributes {
    return {
        ...(meta.threadRootId && {"nostr.thread_root_id": meta.threadRootId}),
        ...(meta.eventId && {"nostr.event_id": meta.eventId}),
        ...(meta.channelId && {"nostr.channel_id": meta.channelId}),
        ...(meta.channelName && {"nostr.channel_name": meta.channelName}),
        ...(meta.replyToId && {"nostr.reply_to_id": meta.replyToId}),
        ...(meta.senderName && {"nostr.sender_name": meta.senderName}),
    };
}

function str(value: unknown): string {
    return typeof value === "string" ? value : "";
}

function arrayOf(value: unknown): unknown[] {
    return Array.isArray(value) ? value : [];
}

/** The text of a message's content items: their text in order, an image or another item by its type. */
function contentText(content: unknown): string {
    if (typeof content === "string") return content;
    return arrayOf(content).map(part => {
        if (part === null || typeof part !== "object") return "";
        const record = part as Json;
        if (typeof record["text"] === "string") return record["text"];
        const type = str(record["type"]);
        return type.includes("image") ? "[image]" : type ? `[${type}]` : "";
    }).filter(text => text.length > 0).join("\n\n");
}

/** The text of a turn's input (`UserInput` items): text, and the other items by their kind. */
export function userContentText(input: unknown): string {
    return arrayOf(input).map(part => {
        if (part === null || typeof part !== "object") return "";
        const record = part as Json;
        switch (str(record["type"])) {
            case "text":
                return str(record["text"]);
            case "image":
            case "localImage":
                return "[image]";
            case "audio":
            case "localAudio":
                return "[audio]";
            case "skill":
                return `[skill ${str(record["name"])}]`;
            case "mention":
                return `[mention ${str(record["name"])}]`;
            default:
                return "";
        }
    }).filter(text => text.length > 0).join("\n\n");
}

/** What a message is, as Codex labels its content (`model.base_instructions`, `user.text` …). */
function contentKind(item: Json): string | undefined {
    const passthrough = item["internal_chat_message_metadata_passthrough"];
    let metadata: unknown = passthrough;
    if (typeof passthrough === "string") {
        try {
            metadata = JSON.parse(passthrough);
        } catch {
            return undefined;
        }
    }
    const kinds = metadata && typeof metadata === "object" ? (metadata as Json)["content_item_kinds"] : undefined;
    const names = arrayOf(kinds).filter((kind): kind is string => typeof kind === "string" && kind !== "unknown");
    return names.length > 0 ? [...new Set(names)].join(",") : undefined;
}

function reasoningText(item: Json): string {
    const summary = arrayOf(item["summary"]).map(part => {
        if (typeof part === "string") return part;
        return part && typeof part === "object" ? str((part as Json)["text"]) : "";
    });
    const content = arrayOf(item["content"]).map(part =>
        part && typeof part === "object" ? str((part as Json)["text"]) : "");
    const text = [...summary, ...content].filter(part => part.length > 0).join("\n\n");
    if (text) return text;
    return item["encrypted_content"] ? "[encrypted reasoning]" : "";
}

/** A tool's name as the model calls it: with its namespace, unless that is the default `functions`. */
function qualifiedName(item: Json): string {
    const name = str(item["name"]) || "tool";
    const namespace = str(item["namespace"]);
    return namespace && namespace !== "functions" ? `${namespace}.${name}` : name;
}

/** What a failed script reports: its error, without the output it printed before. */
function scriptError(text: string): string {
    const at = text.search(/^Script error/m);
    return at === -1 ? "Script failed" : text.slice(at);
}

/** The text of a tool's output: a string, or its content items' text. */
function outputText(output: unknown): string {
    if (output === null || output === undefined) return "";
    if (typeof output === "string") return output;
    if (Array.isArray(output)) {
        return output.map(part => {
            if (part === null || typeof part !== "object") return safeJson(part);
            const record = part as Json;
            if (typeof record["text"] === "string") return record["text"];
            const type = str(record["type"]);
            return type.includes("image") ? "[image]" : type ? `[${type}]` : safeJson(part);
        }).join("\n");
    }
    if (typeof output === "object") {
        const record = output as Json;
        if (typeof record["text"] === "string") return record["text"];
        if (record["content"] !== undefined) return outputText(record["content"]);
    }
    return safeJson(output);
}

function durationOf(item: Json): Attributes {
    return typeof item["durationMs"] === "number" ? {"codex.duration_ms": item["durationMs"]} : {};
}

/** A file change's paths and kinds, and its diffs when they are the output. */
function fileChanges(changes: unknown, withDiff: boolean): unknown[] {
    return arrayOf(changes).map(change => {
        if (change === null || typeof change !== "object") return change;
        const record = change as Json;
        const kind = record["kind"] && typeof record["kind"] === "object" ? str((record["kind"] as Json)["type"]) : str(record["kind"]);
        return {path: record["path"], kind, ...(withDiff && {diff: record["diff"]})};
    });
}

/** Codex's sub-agent tools by the names the model calls them. */
function collabToolName(tool: string): string {
    switch (tool) {
        case "spawnAgent":
            return "spawn_agent";
        case "sendInput":
            return "send_input";
        case "resumeAgent":
            return "resume_agent";
        case "wait":
            return "wait_agent";
        case "closeAgent":
            return "close_agent";
        case "sendMessage":
            return "send_message";
        case "followupTask":
            return "followup_task";
        case "interruptAgent":
            return "interrupt_agent";
        case "listAgents":
            return "list_agents";
        default:
            return tool || "agent_tool";
    }
}

/** The names of the tools a model call was given, those of a namespace (code mode's `functions`) included. */
function toolNames(tools: unknown[]): string[] {
    return flattenTools(tools).map(tool => str((tool as Json)["name"]) || str((tool as Json)["type"]));
}

function flattenTools(tools: unknown[]): unknown[] {
    return tools.flatMap(tool => {
        if (tool === null || typeof tool !== "object") return [];
        const record = tool as Json;
        return record["type"] === "namespace" ? flattenTools(arrayOf(record["tools"])) : [tool];
    });
}

function toolSchemas(tools: unknown[]): string[] {
    return flattenTools(tools).slice(0, MAX_TOOL_SCHEMAS).map(tool => truncate(safeJson(tool), TOOL_SCHEMA_CHARS));
}

/** A readable rendering of a model call's input, for `input.value`: each message under its role. */
function renderMessages(messages: ChatMessage[]): string {
    return truncate(messages.map(message => {
        const head = message.role === "tool"
            ? `[tool result${message.name ? ` ${message.name}` : ""}]`
            : `[${message.role}${message.name ? `: ${message.name}` : ""}]`;
        return `${head}\n${message.content}`;
    }).join("\n\n"), RENDERED_CHARS);
}
