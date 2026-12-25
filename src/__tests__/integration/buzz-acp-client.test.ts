// Real codex-acp + real `codex app-server`; only the model is a local mock.
import * as acp from "@agentclientprotocol/sdk/unstable";
import {existsSync} from "node:fs";
import path from "node:path";
import {afterEach, expect, it, vi} from "vitest";
import {AgentMode} from "../../AgentMode";
import {createSpawnedAgentFixture, type SpawnedAgentFixture} from "../CodexACPAgent/e2e/spawned-agent-fixture";
import {
    agentText,
    describeIntegration,
    expectNoUnscriptedModelRequests,
    INTEGRATION_MODEL_ID,
    sendPrompt,
    stopAll,
} from "./integration-fixture";
import {execCommandResponse, type MockResponsesServer, startMockResponsesServer, textResponse} from "./mock-responses-server";

// https://github.com/block/buzz/blob/a314975c/crates/buzz-acp/src/acp.rs#L133-L142
const BUZZ_ACP_INITIALIZE: acp.InitializeRequest = {
    protocolVersion: 2,
    clientCapabilities: {auth: {terminal: true}, _meta: {goose: {customNotifications: true}, "terminal-auth": true}},
    clientInfo: {name: "buzz-acp", version: "0.1.0"},
};

describeIntegration("integration: buzz-acp client", () => {
    let mock: MockResponsesServer | undefined;
    let agent: SpawnedAgentFixture | undefined;

    afterEach(async () => {
        await stopAll(agent, mock);
    });

    it("initializes as ACP v1, opens a session and runs a turn", async () => {
        mock = await startMockResponsesServer();
        // buzz-acp never sends `authenticate`, so the adapter has to sign in by itself.
        agent = await createSpawnedAgentFixture(async () => {}, {
            DEFAULT_AUTH_REQUEST: JSON.stringify({methodId: "gateway", _meta: {gateway: {baseUrl: mock.baseUrl, headers: {}}}}),
            INITIAL_AGENT_MODE: AgentMode.ReadOnly.id,
        });

        const initialized = await agent.connection.request(acp.methods.agent.initialize, BUZZ_ACP_INITIALIZE);
        expect(initialized.protocolVersion).toBe(1);

        const {sessionId} = await agent.connection.request(acp.methods.agent.session.new, {
            cwd: agent.workspaceDir, mcpServers: [], _meta: {sessionTitle: "buzz #general"},
        });
        await agent.connection.request(acp.methods.agent.session.setConfigOption, {
            sessionId, configId: "model", value: INTEGRATION_MODEL_ID.model,
        });

        // buzz-acp approves every request with the option of kind `allow_once`.
        agent.setPermissionResponder(({options}) => ({
            outcome: {outcome: "selected", optionId: options.find(option => option.kind === "allow_once")!.optionId},
        }));
        const marker = path.join(agent.workspaceDir, "approved");
        mock.enqueue(
            execCommandResponse("call-1", {cmd: `touch '${marker}'`, sandbox_permissions: "require_escalated", justification: "test"}),
            textResponse("Done"),
        );

        await expect(sendPrompt(agent, sessionId, "Create the file")).resolves.toMatchObject({stopReason: "end_turn"});
        await vi.waitFor(() => expect(agentText(agent!, sessionId)).toBe("Done"));
        expect(agent.readPermissionRequests(sessionId, "execute")).toHaveLength(1);
        expect(existsSync(marker)).toBe(true);
        expectNoUnscriptedModelRequests(mock);
    });
});
