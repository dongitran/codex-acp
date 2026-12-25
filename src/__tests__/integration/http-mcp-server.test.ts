// Real codex-acp + real `codex app-server`; the model, the client's MCP server and the trace collector are local fakes.
import {randomUUID} from "node:crypto";
import {once} from "node:events";
import {readFileSync} from "node:fs";
import {createServer} from "node:http";
import type {AddressInfo} from "node:net";
import path from "node:path";
import {expect, it, vi} from "vitest";
import {legacySetSessionModel} from "../../AcpExtensions";
import {AgentMode} from "../../AgentMode";
import {createSpawnedAgentFixture, type SpawnedAgentFixture} from "../CodexACPAgent/e2e/spawned-agent-fixture";
import {startHttpMcpServer} from "../mock-http-mcp-server";
import {
    answerPermissions,
    connectAndLogin,
    describeIntegration,
    expectNoUnscriptedModelRequests,
    INTEGRATION_MODEL_ID,
    modelRequestInput,
    sendPrompt,
    stopAll,
} from "./integration-fixture";
import {functionCallResponse, type MockResponsesServer, startMockResponsesServer, textResponse} from "./mock-responses-server";

/** Keeps every OTLP export as it came in; a protobuf string is plain UTF-8 in it. */
async function startTraceCollector() {
    const exports: Buffer[] = [];
    const server = createServer(async (req, res) => {
        const chunks: Buffer[] = [];
        for await (const chunk of req) chunks.push(chunk as Buffer);
        exports.push(Buffer.concat(chunks));
        res.writeHead(200, {"content-type": "application/x-protobuf"}).end();
    });
    server.listen(0, "127.0.0.1");
    await once(server, "listening");
    return {
        url: `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1/traces`,
        text: () => Buffer.concat(exports).toString("utf8"),
        close: () => {
            server.closeAllConnections();
            server.close();
        },
    };
}

describeIntegration("integration: the client's HTTP MCP server", () => {
    it("runs its tool, and keeps its address and header values out of the log and the traces", async () => {
        const token = randomUUID();
        const headers = {Authorization: `Bearer ${token}`, "X-Session-Key": randomUUID()};
        const mcp = await startHttpMcpServer({headers, tools: ["echo"]});
        // The address of `plain` begins this one, and Codex quotes this one with a lower-case scheme.
        const pathToken = randomUUID();
        const apiKey = randomUUID();
        const url = `${mcp.url}/${pathToken}?apiKey=${apiKey}`;
        const traces = await startTraceCollector();
        let mock: MockResponsesServer | undefined;
        let agent: SpawnedAgentFixture | undefined;
        try {
            mock = await startMockResponsesServer();
            agent = await createSpawnedAgentFixture(async () => {}, {
                INITIAL_AGENT_MODE: AgentMode.ReadOnly.id,
                CODEX_ACP_PROMPT_SUGGESTIONS: "false",
                OTEL_EXPORTER_OTLP_TRACES_ENDPOINT: traces.url,
                OTEL_CAPTURE_LLM_MESSAGES: "true",
                OTEL_CAPTURE_TOOL_OUTPUT: "true",
            });
            await connectAndLogin(agent, mock.baseUrl);
            const headerList = Object.entries(headers).map(([name, value]) => ({name, value}));
            const {sessionId} = await agent.createSession([
                {type: "http", name: "plain", url: mcp.url, headers: headerList},
                {type: "http", name: "tools", url: url.replace("http:", "HTTP:"), headers: headerList},
            ]);
            await legacySetSessionModel(agent.connection, {sessionId, modelId: INTEGRATION_MODEL_ID.toString()});
            answerPermissions(agent, "execute", "allow_once");

            mock.enqueue(functionCallResponse("call-1", "echo", {}, "mcp__tools"), textResponse("Done"));
            await expect(sendPrompt(agent, sessionId, "Call echo")).resolves.toMatchObject({stopReason: "end_turn"});
            expect(agent.readPermissionRequests(sessionId, "execute")).toHaveLength(1);
            expect(mcp.methods).toContain("tools/call");
            expect(JSON.stringify(modelRequestInput(mock, 1))).toContain("echo result");

            // With the server gone, Codex quotes its address in the error of the call.
            mcp.server.closeAllConnections();
            mcp.server.close();
            mock.enqueue(functionCallResponse("call-2", "echo", {}, "mcp__tools"), textResponse("Done"));
            await expect(sendPrompt(agent, sessionId, "Call echo again")).resolves.toMatchObject({stopReason: "end_turn"});
            expect(JSON.stringify(modelRequestInput(mock, 3))).toContain(url);
            expectNoUnscriptedModelRequests(mock);

            await vi.waitFor(() => expect(traces.text()).toContain("call-2"), {timeout: 10_000});
            const log = readFileSync(path.join(agent.codexHome, "..", "logs", "app-server.log"), "utf8");
            expect(log).toContain("mcp_servers");
            for (const secret of [mcp.url, pathToken, apiKey, token, headers["X-Session-Key"]]) {
                expect(log).not.toContain(secret);
                expect(traces.text()).not.toContain(secret);
            }
        } finally {
            await stopAll(agent, mock);
            traces.close();
            mcp.server.closeAllConnections();
            mcp.server.close();
        }
    });
});
