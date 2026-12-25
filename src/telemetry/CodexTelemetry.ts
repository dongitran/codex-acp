import {OTLPTraceExporter} from "@opentelemetry/exporter-trace-otlp-proto";
import {resourceFromAttributes} from "@opentelemetry/resources";
import {BatchSpanProcessor, NodeTracerProvider, type SpanProcessor} from "@opentelemetry/sdk-trace-node";
import {ATTR_SERVICE_NAME} from "@opentelemetry/semantic-conventions";
import packageJson from "../../package.json";
import type {CodexAppServerClient, CodexConnectionEvent} from "../CodexAppServerClient";
import {logger} from "../Logger";
import {CodexTurnTrace, userContentText, type TraceSettings, type TurnEndStatus} from "./CodexTurnTrace";
import {toolOutputPolicy} from "./TraceRedaction";

/** How long the export of a turn's spans may take before the adapter goes on without it. */
const EXPORT_TIMEOUT_MS = 1500;

/**
 * Traces of the Codex turns of this adapter for Arize Phoenix (OpenInference spans over OTLP): a turn, each model call
 * with its messages and tokens, each tool call. On only when OTEL_EXPORTER_OTLP_TRACES_ENDPOINT (or
 * OTEL_EXPORTER_OTLP_ENDPOINT) is set; see readme-dev.md.
 */
export interface CodexTelemetry {
    /** Whether new threads should ask the app-server for raw response events, which the model calls are read from. */
    readonly rawEvents: boolean;
    /** Traces the turns of one app-server connection. Returns what stops it. */
    observe(client: CodexAppServerClient): () => void;
    /**
     * An ephemeral thread is taken for a helper of the adapter (its title generation). This one is not: the client
     * opened it as an ACP session, so its turns and its sub-agents' turns are the agent's.
     */
    ephemeralSessionStarted(threadId: string): void;
    /** Exports the finished spans now, waiting at most a moment. */
    flush(): Promise<void>;
    shutdown(): Promise<void>;
}

export interface TelemetryInitOptions {
    /** The process environment to read the settings from. */
    env?: NodeJS.ProcessEnv;
    /** Takes the finished spans in place of the OTLP exporter. For tests, which read the spans back. */
    spanProcessors?: SpanProcessor[];
}

/** The telemetry of this process, or null when no OTLP endpoint is set or its SDK cannot start (tracing fails open). */
export function initTelemetry(options: TelemetryInitOptions = {}): CodexTelemetry | null {
    const env = options.env ?? process.env;
    const endpoint = env["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"] || env["OTEL_EXPORTER_OTLP_ENDPOINT"];
    if (!endpoint && options.spanProcessors === undefined) return null;
    try {
        const serviceName = env["OTEL_SERVICE_NAME"] || "codex-agent";
        const projectName = env["PHOENIX_PROJECT_NAME"] || "default";
        const headers: Record<string, string> = {"x-project-name": projectName};
        const apiKey = env["PHOENIX_API_KEY"];
        if (apiKey) headers["Authorization"] = `Bearer ${apiKey}`;
        const spanProcessors = options.spanProcessors ?? [
            new BatchSpanProcessor(new OTLPTraceExporter({
                url: tracesUrl(endpoint ?? "", env["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"] !== undefined),
                headers,
                timeoutMillis: EXPORT_TIMEOUT_MS,
            }), {
                maxQueueSize: 4096,
                maxExportBatchSize: 128,
                scheduledDelayMillis: 5000,
                exportTimeoutMillis: EXPORT_TIMEOUT_MS,
            }),
        ];
        const provider = new NodeTracerProvider({
            resource: resourceFromAttributes({
                [ATTR_SERVICE_NAME]: serviceName,
                "openinference.project.name": projectName,
            }),
            spanProcessors,
            spanLimits: {
                attributeValueLengthLimit: 16384,
                // A model call's messages are flattened into attributes, several to a message (OpenInference).
                attributeCountLimit: 1024,
            },
        });
        const settings: TraceSettings = {
            // From this provider, not the global one: a second provider in a process (a test's) must not take its spans.
            tracer: provider.getTracer("codex-agent-acp", packageJson.version),
            serviceName,
            projectName,
            adapterVersion: packageJson.version,
            captureMessages: env["OTEL_CAPTURE_LLM_MESSAGES"] === "true",
            capturesOutput: toolOutputPolicy(env["OTEL_CAPTURE_TOOL_OUTPUT"]),
        };
        logger.log("Telemetry enabled", {serviceName, projectName, captureMessages: settings.captureMessages});
        return new Telemetry(provider, settings);
    } catch (error) {
        logger.error("Telemetry could not start; running without traces", error);
        return null;
    }
}

/** OTEL_EXPORTER_OTLP_TRACES_ENDPOINT is the traces URL itself; OTEL_EXPORTER_OTLP_ENDPOINT is its base. */
function tracesUrl(endpoint: string, isTracesEndpoint: boolean): string {
    if (isTracesEndpoint) return endpoint;
    return `${endpoint.replace(/\/+$/, "")}/v1/traces`;
}

interface PendingStart {
    prompt: string;
    model: string | null;
    effort: string | null;
    summary: string | null;
    at: number;
}

/** What the traces know of one Codex thread. */
interface ThreadState {
    model: string | null;
    effort: string | null;
    /** The prompt of the `turn/start` sent last, for the turn it starts. */
    pendingStart: PendingStart | null;
    turns: Map<string, CodexTurnTrace>;
    /** The thread that spawned this one: its turns are traced under that thread's turn. */
    parentThreadId: string | null;
    /** An ephemeral thread: a helper of the adapter (its title generation), unless it is or serves an ACP session. */
    ephemeral: boolean;
}

class Telemetry implements CodexTelemetry {
    readonly rawEvents = true;
    private inFlightFlush: Promise<void> | null = null;
    private exportErrors = 0;
    /** The threads of each connection observed, so that shutting down ends their open turns first. */
    private readonly observed = new Set<Map<string, ThreadState>>();
    private readonly ephemeralSessions = new Set<string>();

    constructor(private readonly provider: NodeTracerProvider, private readonly settings: TraceSettings) {
    }

    observe(client: CodexAppServerClient): () => void {
        const threads = new Map<string, ThreadState>();
        this.observed.add(threads);
        const stopEvents = client.onClientTransportEvent(event => {
            try {
                this.route(threads, event);
            } catch (error) {
                logger.error("Telemetry could not read an app-server event", error);
            }
        });
        // A turn the app-server never completes (it crashed, or was restarted) ends with the connection.
        const stopLoss = client.connectionLoss.onLost(() => {
            this.endAll(threads, "lost", "the connection to the Codex app-server was lost");
        });
        return () => {
            stopEvents();
            stopLoss();
            this.observed.delete(threads);
            this.endAll(threads, "lost", "the adapter stopped tracing this app-server");
        };
    }

    ephemeralSessionStarted(threadId: string): void {
        this.ephemeralSessions.add(threadId);
    }

    flush(): Promise<void> {
        if (this.inFlightFlush) return this.inFlightFlush;
        let timer: ReturnType<typeof setTimeout> | undefined;
        const timeout = new Promise<void>(resolve => {
            timer = setTimeout(resolve, EXPORT_TIMEOUT_MS);
            timer.unref();
        });
        this.inFlightFlush = Promise.race([
            this.provider.forceFlush().catch(error => this.exportFailed(error)),
            timeout,
        ]).finally(() => {
            if (timer) clearTimeout(timer);
            this.inFlightFlush = null;
        });
        return this.inFlightFlush;
    }

    async shutdown(): Promise<void> {
        for (const threads of this.observed) this.endAll(threads, "lost", "the adapter is shutting down");
        this.observed.clear();
        let timer: ReturnType<typeof setTimeout> | undefined;
        try {
            await Promise.race([
                this.provider.shutdown(),
                new Promise<void>(resolve => {
                    timer = setTimeout(resolve, 2 * EXPORT_TIMEOUT_MS);
                    timer.unref();
                }),
            ]);
        } catch (error) {
            this.exportFailed(error);
        } finally {
            if (timer) clearTimeout(timer);
        }
    }

    private route(threads: Map<string, ThreadState>, event: CodexConnectionEvent): void {
        const record = event as unknown as {eventType: string, method?: unknown, params?: unknown};
        if (record.eventType === "response") {
            this.recordThreadResponse(threads, event as unknown as Record<string, unknown>);
            return;
        }
        if (typeof record.method !== "string") return;
        const params = (record.params ?? {}) as Record<string, unknown>;
        if (record.eventType === "request") {
            this.recordRequest(threads, record.method, params);
            return;
        }
        const threadId = typeof params["threadId"] === "string" ? params["threadId"] : null;
        const turnId = typeof params["turnId"] === "string" ? params["turnId"] : null;
        const turn = threadId !== null && turnId !== null ? threads.get(threadId)?.turns.get(turnId) : undefined;
        switch (record.method) {
            case "thread/started": {
                const thread = (params["thread"] ?? {}) as Record<string, unknown>;
                const id = typeof thread["id"] === "string" ? thread["id"] : null;
                const parent = typeof thread["parentThreadId"] === "string" ? thread["parentThreadId"] : null;
                if (id !== null && parent !== null) stateOf(threads, id).parentThreadId = parent;
                if (id !== null && thread["ephemeral"] === true) stateOf(threads, id).ephemeral = true;
                break;
            }
            case "turn/started": {
                const started = (params["turn"] ?? {}) as Record<string, unknown>;
                if (threadId !== null && typeof started["id"] === "string") this.startTurn(threads, threadId, started["id"]);
                break;
            }
            case "rawResponseItem/completed":
                turn?.recordRawItem((params["item"] ?? {}) as Record<string, unknown>);
                break;
            case "rawResponse/completed":
                turn?.recordRawResponse(params);
                break;
            case "item/started":
                turn?.recordItemStarted((params["item"] ?? {}) as Record<string, unknown>);
                break;
            case "item/completed":
                turn?.recordItemCompleted((params["item"] ?? {}) as Record<string, unknown>);
                break;
            case "thread/tokenUsage/updated":
                turn?.recordTokenUsage((params["tokenUsage"] ?? {}) as Record<string, unknown>);
                break;
            case "model/rerouted":
                if (typeof params["toModel"] === "string") turn?.recordModel(params["toModel"]);
                break;
            case "error":
                turn?.recordError((params["error"] ?? {}) as Record<string, unknown>, params["willRetry"] === true);
                break;
            case "turn/completed": {
                const completed = (params["turn"] ?? {}) as Record<string, unknown>;
                const id = typeof completed["id"] === "string" ? completed["id"] : null;
                const thread = threadId !== null ? threads.get(threadId) : undefined;
                const trace = id !== null ? thread?.turns.get(id) : undefined;
                if (thread && trace && id !== null) {
                    thread.turns.delete(id);
                    trace.end(endStatus(completed["status"]), errorMessage(completed["error"]));
                    void this.flush();
                }
                break;
            }
            case "thread/closed":
                if (threadId !== null) {
                    const thread = threads.get(threadId);
                    if (thread) this.endTurns(thread, "lost", "the thread was closed");
                    threads.delete(threadId);
                }
                break;
            default:
                break;
        }
    }

    private recordRequest(threads: Map<string, ThreadState>, method: string, params: Record<string, unknown>): void {
        const threadId = typeof params["threadId"] === "string" ? params["threadId"] : null;
        if (threadId === null) return;
        if (method === "turn/start") {
            const state = stateOf(threads, threadId);
            const model = typeof params["model"] === "string" ? params["model"] : state.model;
            const effort = typeof params["effort"] === "string" ? params["effort"] : state.effort;
            state.model = model;
            state.effort = effort;
            state.pendingStart = {
                prompt: userContentText(params["input"]),
                model,
                effort,
                summary: typeof params["summary"] === "string" ? params["summary"] : null,
                at: Date.now(),
            };
        } else if (method === "turn/steer") {
            const turnId = typeof params["expectedTurnId"] === "string" ? params["expectedTurnId"] : null;
            const turn = turnId !== null ? threads.get(threadId)?.turns.get(turnId) : undefined;
            const clientId = typeof params["clientUserMessageId"] === "string" ? params["clientUserMessageId"] : null;
            if (turn && clientId !== null) turn.startSteer(clientId, userContentText(params["input"]), Date.now());
        }
    }

    /** A thread's model, from the response of `thread/start`, `thread/resume` or `thread/fork`. */
    private recordThreadResponse(threads: Map<string, ThreadState>, result: Record<string, unknown>): void {
        const thread = result["thread"];
        if (thread === null || typeof thread !== "object" || typeof result["model"] !== "string") return;
        const id = (thread as Record<string, unknown>)["id"];
        if (typeof id !== "string") return;
        const state = stateOf(threads, id);
        state.model = result["model"];
        if (typeof result["reasoningEffort"] === "string") state.effort = result["reasoningEffort"];
        if ((thread as Record<string, unknown>)["ephemeral"] === true) state.ephemeral = true;
    }

    private startTurn(threads: Map<string, ThreadState>, threadId: string, turnId: string): void {
        const state = stateOf(threads, threadId);
        if (state.turns.has(turnId)) return;
        const start = state.pendingStart;
        state.pendingStart = null;
        const helper = state.ephemeral && !this.isOfEphemeralSession(threads, threadId);
        const parentTurn = state.parentThreadId !== null && !helper
            ? [...(threads.get(state.parentThreadId)?.turns.values() ?? [])].pop()
            : undefined;
        state.turns.set(turnId, new CodexTurnTrace(this.settings, {
            threadId,
            turnId,
            model: start?.model ?? state.model,
            effort: start?.effort ?? state.effort,
            summary: start?.summary ?? null,
            prompt: start?.prompt ?? null,
            startedAt: start?.at ?? Date.now(),
            helper,
            parent: parentTurn
                ? {context: parentTurn.contextForSubagent(threadId), sessionId: parentTurn.session, threadId: parentTurn.threadId}
                : null,
        }));
    }

    /** Whether the thread is an ephemeral ACP session, or a sub-agent thread under one. */
    private isOfEphemeralSession(threads: Map<string, ThreadState>, threadId: string): boolean {
        for (let id: string | null = threadId; id !== null; id = threads.get(id)?.parentThreadId ?? null) {
            if (this.ephemeralSessions.has(id)) return true;
        }
        return false;
    }

    private endAll(threads: Map<string, ThreadState>, status: TurnEndStatus, reason: string): void {
        for (const thread of threads.values()) this.endTurns(thread, status, reason);
        threads.clear();
        void this.flush();
    }

    private endTurns(thread: ThreadState, status: TurnEndStatus, reason: string): void {
        for (const turn of thread.turns.values()) turn.end(status, reason);
        thread.turns.clear();
    }

    private exportFailed(error: unknown): void {
        this.exportErrors++;
        if (this.exportErrors === 1 || this.exportErrors % 100 === 0) {
            logger.error(`Trace export failed (occurrence #${this.exportErrors})`, error);
        }
    }
}

function stateOf(threads: Map<string, ThreadState>, threadId: string): ThreadState {
    let state = threads.get(threadId);
    if (!state) {
        state = {model: null, effort: null, pendingStart: null, turns: new Map(), parentThreadId: null, ephemeral: false};
        threads.set(threadId, state);
    }
    return state;
}

function endStatus(status: unknown): TurnEndStatus {
    switch (status) {
        case "completed":
            return "completed";
        case "interrupted":
            return "interrupted";
        default:
            return "failed";
    }
}

function errorMessage(error: unknown): string | null {
    if (error === null || error === undefined) return null;
    if (typeof error === "string") return error;
    if (typeof error === "object" && typeof (error as Record<string, unknown>)["message"] === "string") {
        return (error as Record<string, unknown>)["message"] as string;
    }
    return JSON.stringify(error);
}
