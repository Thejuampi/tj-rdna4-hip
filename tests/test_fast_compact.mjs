import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readdirSync, rmdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { after, test } from "node:test";

const scratch = fileURLToPath(new URL(".", import.meta.url));
const piHome = join(scratch, "..", "integrations", "pi");
const piPackage = process.env.PI_PACKAGE;
const hipSource = join(scratch, "..", "src");
const tokenizer = process.env.MUSE_TOKENIZER;
assert.ok(piPackage && tokenizer, "Set PI_PACKAGE and MUSE_TOKENIZER to absolute paths. See integrations/pi/README.md.");
process.env.JITI_FS_CACHE = "false";

globalThis.fetch = () => assert.fail("Unexpected fetch outside a test mock");
// Build only the CPU renderer/tokenizer in an OS temp directory.
const buildDir = mkdtempSync(join(tmpdir(), "pi-fast-compact-render-"));
const renderer = join(buildDir, "render_fast_compact.exe");
const build = spawnSync(process.env.CXX || "g++.exe", ["-std=c++20", "-O2", "-I", hipSource, join(scratch, "render_fast_compact.cpp"),
	join(hipSource, "chat_template.cpp"), join(hipSource, "tokenizer.cpp"), "-o", renderer], {
	cwd: buildDir, windowsHide: true, encoding: "utf8", env: { ...process.env, TMP: buildDir, TEMP: buildDir, TMPDIR: buildDir },
});
after(() => {
	if (readdirSync(buildDir).includes(basename(renderer))) rmSync(renderer);
	// Remove the dedicated build directory if the compiler cleaned up its intermediates.
	if (readdirSync(buildDir).length === 0) rmdirSync(buildDir);
});
assert.equal(build.status, 0, build.error?.message ?? build.stderr);

const fromPi = relative => import(pathToFileURL(join(piPackage, relative)).href);
const { loadExtensions } = await fromPi("dist/core/extensions/loader.js");
const { SessionManager } = await fromPi("dist/core/session-manager.js");
const { ExtensionRunner } = await fromPi("dist/core/extensions/runner.js");
const { convertToLlm } = await fromPi("dist/core/messages.js");
const { compact, prepareCompaction, DEFAULT_COMPACTION_SETTINGS } = await fromPi("dist/core/compaction/compaction.js");
const { computeFileLists, formatFileOperations } = await fromPi("dist/core/compaction/utils.js");
const { convertMessages } = await fromPi("node_modules/@earendil-works/pi-ai/dist/api/openai-completions.js");

const model = {
	id: "glimmer 1.5",
	provider: "tj-rdna4-hip",
	api: "openai-completions",
	baseUrl: "http://127.0.0.1:8095/v1",
	reasoning: true,
	input: ["text"],
	contextWindow: 294912,
	maxTokens: 32768,
};
const summary = [
	"## Goal\nFinish the checkpoint extension without touching the live session.",
	"## Constraints & Preferences\n- Use the C++ template as the reference.",
	"## Progress\n### Done\n- [x] Inspect `server.cpp`.\n### In Progress\n- [ ] Check cache and abort behavior.\n### Blocked\n- (none)",
	"## Key Decisions\n- Preserve the live request prefix, including `reasoning_effort`.",
	"## Next Steps\n1. Run mocked smoke tests.",
	"## Critical Context\n- Local provider uses SSE. The output preserves Unicode, e.g. café, Ñ and 📁.",
].join("\n\n");
const tools = ["read", "edit", "write", "codemode"].map(name => ({
	type: "function",
	function: { name, description: `Tool ${name}`, parameters: { type: "object", properties: { path: { type: "string" } } } },
}));
const text = (value) => [{ type: "text", text: value }];
const user = (value) => ({ role: "user", content: text(value), timestamp: Date.now() });
const assistant = (content, stopReason = "stop") => ({
	role: "assistant", content: typeof content === "string" ? text(content) : content,
	provider: model.provider, api: model.api, model: model.id, stopReason, timestamp: Date.now(),
});
const call = (id, name, path) => ({ type: "toolCall", id, name, arguments: { path } });
const tool = (id, name, value, extra) => ({
	role: "toolResult", toolCallId: id, toolName: name, content: typeof value === "string" ? text(value) : value,
	isError: false, timestamp: Date.now(), ...extra,
});
const bash = (output, extra = {}) => ({
	role: "bashExecution", command: "cmake --build build --config Release", output, exitCode: 1,
	cancelled: false, truncated: false, timestamp: Date.now(), ...extra,
});

function render(...bodies) {
	const run = spawnSync(renderer, [tokenizer], {
		cwd: scratch, input: JSON.stringify(bodies), encoding: "utf8", windowsHide: true, maxBuffer: 24 * 1024 * 1024,
	});
	assert.equal(run.status, 0, run.error?.message ?? run.stderr);
	return JSON.parse(run.stdout);
}

function prefixLength(a, b) {
	let i = 0;
	while (i < a.length && i < b.length && a[i] === b[i]) i++;
	return i;
}

function packet({ content, reason = null, usage, delta, prefill } = {}) {
	return {
		id: "chatcmpl-mock", model: model.id,
		choices: [{ index: 0, delta: delta ?? (content === undefined ? {} : { content }), finish_reason: reason }],
		...(usage ? { usage } : {}), ...(prefill ? { prefill_progress: prefill } : {}),
	};
}

function usage(input, cached, output = 239) {
	return { prompt_tokens: input, completion_tokens: output, prompt_tokens_details: { cached_tokens: cached } };
}

function sse(packets, { pipeOpen = false, onCancel = () => {}, lineEnd = "\n", fragments = [] } = {}) {
	const wt = [": inkling-prefill", "", ...packets.flatMap(chunk => [
		...(chunk === "[DONE]" ? ["data: [DONE]"] : [`data: ${JSON.stringify(chunk)}`]), "",
	]), ""].join(lineEnd);
	const buf = Buffer.from(wt);
	return new Response(new ReadableStream({
		start(controller) {
			let offset = 0;
			for (const step of fragments) {
				controller.enqueue(buf.slice(offset, offset + step));
				offset += step;
			}
			controller.enqueue(buf.slice(offset));
			if (!pipeOpen) controller.close();
		},
		cancel: onCancel,
	}), { headers: { "content-type": "text/event-stream; charset=utf-8" } });
}

function success({ input = 8500, cached = 7936, output = 239, text: content = summary } = {}) {
	return sse([
		packet({ delta: { role: "assistant" } }),
		packet({ prefill: { loaded: cached, total: input, cached } }),
		packet({ prefill: { loaded: input, total: input, cached } }),
		packet({ delta: { reasoning_content: "Mock reasoning stream." } }),
		packet({ content }),
		packet({ reason: "stop", usage: usage(input, cached, output) }),
		"[DONE]",
	]);
}

function mockRequests(t, ...responses) {
	const requests = [];
	t.mock.method(globalThis, "fetch", async (url, init) => {
		const response = responses[requests.length];
		const request = { url, init };
		requests.push(request);
		assert.match(String(url), /^http:\/\/(?:127\.0\.0\.1|localhost):8095\/v1\/chat\/completions$/);
		assert.equal(init.method, "POST");
		assert.equal(init.redirect, "error");
		assert.ok(init.signal instanceof AbortSignal);
		request.body = JSON.parse(init.body);
		assert.ok(response, `Unexpected ${requests.length}th request`);
		return response(request);
	});
	return requests;
}

const fixture = (lastRole = "user") => {
	const manager = SessionManager.inMemory(scratch);
	manager.appendMessage({ role: "system", content: "Session prompt", timestamp: Date.now() });
	manager.appendMessage(user("Earlier task. " + "Glimmer traces show assistant output boundaries, cache reuse, and the scope of old requests. ".repeat(280)));
	manager.appendMessage(assistant([ ...text("Investigating cache."), call("a", "read", "C:\\fixture\\src\\server.cpp") ], "toolUse"));
	manager.appendMessage(tool("a", "read", "Expected behavior found in render_template_core."));
	manager.appendMessage(assistant("Verified server prefill and decode."));
	const firstKept = manager.appendMessage(user("KEEP THIS TAIL. New verification just started."));
	if (lastRole === "assistant") manager.appendMessage(assistant("The test fixture can end with an assistant response."));
	if (lastRole === "tool") {
		manager.appendMessage(assistant([call("b", "read", "C:\\fixture\\src\\kept.cpp")], "toolUse"));
		manager.appendMessage(tool("b", "read", "Kept evidence from a tool."));
	}
	return { manager, firstKept };
};

function context(manager, overlays = {}) {
	return { model, sessionManager: manager, hasUI: false, ...overlays };
}

function before(manager, preparation, signal = new AbortController().signal, customInstructions) {
	return { type: "session_before_compact", preparation, branchEntries: manager.getBranch(), reason: "manual", willRetry: false, signal, customInstructions };
}

function prepFor(manager, firstKeptEntryId) {
	for (let keepRecentTokens = 1; keepRecentTokens < 5000; keepRecentTokens++) {
		const preparation = prepareCompaction(manager.getBranch(), { ...DEFAULT_COMPACTION_SETTINGS, keepRecentTokens });
		if (preparation?.firstKeptEntryId === firstKeptEntryId) return preparation;
	}
	assert.fail(`Could not make Pi prepare compaction at ${firstKeptEntryId}`);
}

function liveBody(manager, overrides = {}) {
	return {
		model: model.id, messages: convertMessages(model, { messages: convertToLlm(manager.buildSessionProjection().messages) }, {}),
		tools, tool_choice: "auto", reasoning_effort: "high", stream: true, max_completion_tokens: 8192,
		stream_options: { include_usage: true }, current_date: "2026-12-27", cutoff_date: "2026-02-28",
		...overrides,
	};
}

async function fast() {
	const loaded = await loadExtensions([join(piHome, "fast-compact.ts")], scratch);
	assert.deepEqual(loaded.errors, []);
	const handlers = loaded.extensions[0].handlers;
	return async (event, ctx) => {
		const registered = handlers.get(event.type);
		assert.equal(registered?.length, 1, `Expected handler for ${event.type}`);
		return registered[0](event, ctx);
	};
}

async function warm(emit, body, ctx, promptTokens = 8096, confirm = true) {
	assert.equal(await emit({ type: "before_provider_request", payload: body }, ctx), undefined);
	if (confirm) {
		const selection = ctx.model ?? model;
		await emit({
			type: "provider_stream_event", provider: selection.provider, model: selection.id, api: selection.api,
			data: packet({ reason: "stop", usage: usage(promptTokens, 0, 30) }),
		}, ctx);
	}
}

test("manual compaction prepares only finalized local history, never sends a completion", async t => {
	const { manager, firstKept } = fixture("user");
	// Pi's serializer sizes a structured transcript from the last assistant's usage.
	manager.appendMessage({...assistant("Retained reply"), usage:{input:8000,output:192,cacheRead:0,cacheWrite:0,totalTokens:8192}});
	manager.appendMessage({role:"system",content:"",sections:{project_context:"Old project instructions",skills:"Old skills"},timestamp:Date.now()});
	manager.appendCompaction(summary, firstKept, 8192);
	const compactionEntry = manager.getLeafEntry();
	const loaded = await loadExtensions([join(piHome, "fast-compact.ts")], scratch);
	assert.deepEqual(loaded.errors, []);
	loaded.runtime.getThinkingLevel = () => "high";
	const handlers = loaded.extensions[0].handlers;
	const done = Promise.withResolvers();
	const requests = [];
	t.mock.method(globalThis, "fetch", async (url, init) => {
		requests.push({url:String(url),body:JSON.parse(init.body),init});
		done.resolve();
		return new Response(null, {status:404});
	});
	const emit = handlers.get("session_compact")[0];
	const currentSystem = "Session prompt\n\nUpdated project instructions\n\nNew skills";
	const ctx = context(manager, {hasPendingMessages: () => false, getSystemPrompt: () => currentSystem});
	const event = {type:"session_compact", reason:"manual", willRetry:false, compactionEntry};
	const tick = () => new Promise(resolve => setImmediate(resolve));
	for (const attempt of [{reason:"threshold"}, {willRetry:true}, {compactionEntry:{id:"stale"}}]) {
		emit({...event,...attempt},ctx);
		await tick();
	}
	emit(event,{...ctx,hasPendingMessages:()=>true});
	await tick();
	emit(event,{...ctx,model:{...model,baseUrl:"https://example.invalid/v1"}});
	await tick();
	emit(event,ctx);
	handlers.get("session_shutdown")[0]();
	await tick();
	assert.equal(requests.length,0);
	assert.equal(emit(event,ctx),undefined);
	assert.equal(requests.length,0);
	const timeout=setTimeout(()=>done.reject(Error("missing local prefill request")),8000);
	try { await done.promise; } finally { clearTimeout(timeout); }
	assert.equal(requests.length,1);
	const [{url,body,init}]=requests;
	assert.equal(url,"http://127.0.0.1:8095/v1/chat/prefill");
	assert.equal(init.redirect,"error");
	assert.equal(body.stream,false);
	assert.equal(body.model,model.id);
	assert.equal(body.messages[0].content,currentSystem);
	assert.doesNotMatch(JSON.stringify(body.messages),/Old project instructions|Old skills/);
	assert.match(JSON.stringify(manager.buildSessionProjection().messages),/Old project instructions/);
	assert.match(JSON.stringify(body.messages),/KEEP THIS TAIL/);
	assert.match(JSON.stringify(body.messages),/Finish the checkpoint/);
	assert.doesNotMatch(JSON.stringify(body.messages),/Earlier task/);
	assert.equal(manager.getLeafId(),compactionEntry.id);
});

test("actual HIP renderer and tokenizer preserve the hot prefix for user, tool and assistant boundaries", async t => {
	for (const role of ["user", "tool", "assistant"]) {
		const { manager, firstKept } = fixture(role);
		const preparation = prepFor(manager, firstKept);
		const ctx = context(manager);
		const emit = await fast();
		const body = liveBody(manager);
		const [old] = render(body);
		const oldLength = old.tokens.length;
		const cached = Math.floor((oldLength - 1) / 256) * 256;
		await warm(emit, body, ctx, oldLength);
		// A later caller mutation cannot corrupt the saved JSON snapshot.
		const expected = structuredClone(body);
		body.messages[0].content = "Mutated after capture";
		const requests = mockRequests(t, request => {
			const replay = request.body;
			assert.deepEqual(replay.messages.slice(0, -1), expected.messages);
			assert.deepEqual(replay.tools, expected.tools);
			assert.equal(replay.reasoning_effort, "high");
			assert.equal(replay.current_date, expected.current_date);
			assert.equal(replay.cutoff_date, expected.cutoff_date);
			assert.equal(replay.max_completion_tokens, undefined);
			assert.equal(replay.max_tokens, model.maxTokens);
			assert.equal(replay.tool_choice, "none");
			const instruction = replay.messages.at(-1);
			assert.equal(instruction.role, "user");
			assert.match(instruction.content, /first 4 prior dialogue messages/);
			assert.match(instruction.content, /first retained user message begins "KEEP THIS TAIL\./);
			assert.match(instruction.content, /Focus on checkpoints/);
			assert.match(instruction.content, /Preserve all distinct information/);
			assert.match(instruction.content, /exact file paths, addresses, symbols, commands and arguments, error messages, exit codes/);
			assert.match(instruction.content, /Deduplicate only exact verbatim repetitions/);
			assert.doesNotMatch(instruction.content, /(?:800\s*[-–—]\s*1,?400\s+words|(?:one|1)(?: short)? bullet|omit stale|keep each section concise)/i);
			const [next, alteredEffort, alteredTools, fieldsOnly, alternativeEffort] = render(
				replay,
				{ ...replay, reasoning_effort: "low" },
				{ ...replay, tools: [] },
				{ ...expected, tool_choice: "none", muse_preserve_tool_prefix: true, max_tokens: model.maxTokens, stream: false, stream_options: {} },
				{ ...expected, reasoning_effort: undefined, reasoning: { effort: "high" } },
			);
			const historicalPrefix = old.text.slice(0, -"<|start|>assistant to".length);
			assert.match(historicalPrefix, /<\|eot\|>$/);
			assert.ok(next.text.startsWith(historicalPrefix + "<|start|>user<|message|>"));
			assert.equal(replay.muse_preserve_tool_prefix, true);
			assert.deepEqual(fieldsOnly, old, "explicit prefix preservation keeps the tool definitions with tool output disabled");
			assert.deepEqual(alternativeEffort, old, "nested effort renders the same system strength");
			const lcp = prefixLength(old.tokens, next.tokens);
			assert.ok(lcp >= cached && lcp < oldLength && oldLength - lcp <= 10, `LCP ${lcp}/${oldLength}, checkpoint ${cached}`);
			assert.ok(alteredEffort.text.includes("Reasoning strength: 8."));
			assert.ok(next.text.includes("Reasoning strength: 256."));
			assert.ok(prefixLength(old.tokens, alteredEffort.tokens) < lcp / 4);
			assert.ok(prefixLength(old.tokens, alteredTools.tokens) < lcp / 4);
			t.diagnostic(`${role}: exact shared history ${lcp}/${oldLength} tokens, restorable checkpoint ${cached}`);
			return success({ input: next.tokens.length, cached });
		});
		const event = before(manager, preparation, new AbortController().signal, "Focus on checkpoints");
		const result = await emit(event, ctx);
		assert.equal(requests.length, 1);
		assert.equal(requests[0].init.signal, event.signal);
		assert.equal(result.compaction.firstKeptEntryId, firstKept);
		assert.equal(result.compaction.tokensBefore, preparation.tokensBefore);
		assert.equal(result.compaction.details.fastCompact.mode, "kv-hot");
		assert.equal(result.compaction.details.fastCompact.cachedTokens, cached);
		assert.equal(result.compaction.details.fastCompact.outputTokens, 239);
		const lists = computeFileLists(preparation.fileOps);
		assert.deepEqual(result.compaction.details.readFiles, lists.readFiles);
		assert.equal(result.compaction.summary, summary + formatFileOperations(lists.readFiles, lists.modifiedFiles));
		t.mock.restoreAll();
	}
});

test("Ultra xhigh text keeps the exact Pi prefix and fast compact with image input advertised", async t => {
	const { manager, firstKept } = fixture("tool");
	const ultra = { ...model, id: "glimmer obliterated 1.5 ultra" };
	const capable = { ...ultra, input: ["text", "image"] };
	const ctx = context(manager, { model: capable });
	const messages = convertToLlm(manager.buildSessionProjection().messages);
	const payload = m => liveBody(manager, {
		model: m.id, messages: convertMessages(m, { messages }, {}), reasoning_effort: "xhigh",
	});
	const body = payload(capable);
	assert.deepEqual(body, payload(ultra));
	const [old] = render(body);
	const input = old.tokens.length;
	const cached = Math.floor((input - 1) / 256) * 256;
	const emit = await fast();
	await warm(emit, body, ctx, input);
	const requests = mockRequests(t, ({ body: replay }) => {
		assert.equal(replay.model, ultra.id);
		assert.equal(replay.reasoning_effort, "xhigh");
		const [next] = render(replay);
		assert.ok(prefixLength(old.tokens, next.tokens) >= cached);
		return success({ input: next.tokens.length, cached });
	});
	const result = await emit(before(manager, prepFor(manager, firstKept)), ctx);
	assert.equal(requests.length, 1);
	assert.equal(result?.compaction.details.fastCompact.cachedTokens, cached);
});

test("parses fragmented CRLF, comments, multiline SSE data, usage-only frames and UTF-8", async t => {
	const { manager, firstKept } = fixture();
	const ctx = context(manager);
	const emit = await fast();
	await warm(emit, liveBody(manager), ctx);
	const chunk = "\uFEFF: prefill comment\r\n\r\n" +
		"event: message\r\n" +
		"data: {\r\n" +
		"data: \"choices\":[{\"delta\":{\"reasoning_content\":\"ignore\"},\"finish_reason\":null}]}\r\n\r\n" +
		`data: ${JSON.stringify(packet({ content: summary }))}\r\n\r\n` +
		`data: ${JSON.stringify(packet({ reason: "stop" }))}\r\n\r\n` +
		"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":8410,\"muse_cached\":7936,\"completion_tokens\":201}}\r\n\r\n" +
		"data: [DONE]\r\n\r\n";
	const bytes = Buffer.from(chunk);
	const requests = mockRequests(t, () => new Response(new ReadableStream({
		start(controller) {
			for (const byte of bytes) controller.enqueue(Uint8Array.of(byte));
			controller.close();
		},
	}), { headers: { "content-type": "text/event-stream" } }));
	const { compaction } = await emit(before(manager, prepFor(manager, firstKept)), ctx);
	assert.equal(requests.length, 1);
	assert.ok(compaction.summary.startsWith(summary));
	assert.equal(compaction.details.fastCompact.inputTokens, 8410);
	assert.equal(compaction.details.fastCompact.outputTokens, 201);
});

test("a streamed tool call cancels the replay and returns undefined for native Pi", async t => {
	const { manager, firstKept } = fixture();
	const ctx = context(manager);
	const emit = await fast();
	await warm(emit, liveBody(manager), ctx);
	let cancelled = false;
	const requests = mockRequests(t, ({ body }) => {
		assert.equal(body.tool_choice, "none");
		return sse([
			packet({ prefill: { loaded: 8000, total: 8500, cached: 8000 } }),
			packet({ delta: { tool_calls: [{ index: 0, function: { name: "read" } }] } }),
		], { pipeOpen: true, onCancel: () => { cancelled = true; } });
	});
	assert.equal(await emit(before(manager, prepFor(manager, firstKept)), ctx), undefined);
	assert.equal(cancelled, true);
	assert.equal(requests.length, 1);
});

test("a resident KV miss cancels the replay and returns undefined for native Pi", async t => {
	const { manager, firstKept } = fixture();
	const ctx = context(manager);
	const emit = await fast();
	await warm(emit, liveBody(manager), ctx);
	let cancelled = false;
	const requests = mockRequests(t, ({ body }) => {
		assert.equal(body.reasoning_effort, "high");
		return sse([
			packet({ delta: { role: "assistant" } }),
			packet({ prefill: { loaded: 0, total: 8500, cached: 0 } }),
		], { pipeOpen: true, onCancel: () => { cancelled = true; } });
	});
	assert.equal(await emit(before(manager, prepFor(manager, firstKept)), ctx), undefined);
	assert.equal(cancelled, true);
	assert.equal(requests.length, 1);
});

test("does not publish an aborted stream or start another request", async t => {
	const { manager, firstKept } = fixture();
	const ctx = context(manager);
	const emit = await fast();
	await warm(emit, liveBody(manager), ctx);
	const abort = new AbortController();
	const pulling = Promise.withResolvers();
	let cancelled = false;
	const requests = mockRequests(t, ({ init }) => {
		assert.equal(init.signal, abort.signal);
		return new Response(new ReadableStream({
			pull() { pulling.resolve(); },
			cancel() { cancelled = true; },
		}, { highWaterMark: 0 }), { headers: { "content-type": "text/event-stream" } });
	});
	const compaction = emit(before(manager, prepFor(manager, firstKept), abort.signal), ctx);
	await pulling.promise;
	abort.abort();
	assert.equal(await compaction, undefined);
	assert.equal(cancelled, true);
	assert.equal(requests.length, 1);
	assert.equal(await emit(before(manager, prepFor(manager, firstKept), abort.signal), ctx), undefined);
	assert.equal(requests.length, 1);
});

test("passes the manual abort to fetch while awaiting HTTP headers", async t => {
	const { manager, firstKept } = fixture();
	const ctx = context(manager);
	const emit = await fast();
	await warm(emit, liveBody(manager), ctx);
	const abort = new AbortController();
	const sent = Promise.withResolvers();
	const requests = mockRequests(t, ({ init }) => new Promise((_, reject) => {
		init.signal.addEventListener("abort", () => reject(init.signal.reason), { once: true });
		sent.resolve();
	}));
	const compaction = emit(before(manager, prepFor(manager, firstKept), abort.signal), ctx);
	await sent.promise;
	abort.abort();
	assert.equal(await compaction, undefined);
	assert.equal(requests.length, 1);
});

test("replays full tool, shell, and prior checkpoint content with Pi file-list parity across a split turn", async t => {
	const manager = SessionManager.inMemory(scratch);
	const priorRead = "C:\\fixture\\src\\prior-read.cpp";
	const priorEdit = "C:\\fixture\\src\\prior-edited.cpp";
	const promote = "C:\\fixture\\src\\read-then-modified.cpp";
	const alsoRead = "C:\\fixture\\src\\nested-read.cpp";
	const written = "C:\\fixture\\src\\created.cpp";
	const anchor = manager.appendMessage(user("Verify compiler regressions, exit codes, and exact checkpoint paths."));
	const previous = `${summary}\n${Array.from({ length: 150 }, (_, i) =>
		`- Historical finding ${i}: render_checkpoint_${i} preserved the compiler status in C:\\fixture\\out\\profile-${i}.txt.`,
	).join("\n")}`;
	assert.ok(previous.length > 8000);
	manager.appendCompaction(previous, anchor, 219000, { readFiles: [promote, priorRead], modifiedFiles: [priorEdit] });
	manager.appendMessage(bash("Excluded shell output", { excludeFromContext: true }));
	const makeLog = kind => Array.from({ length: 120 }, (_, i) =>
		`[${kind} ${i}/120] C:\\fixture\\src\\${kind}.cpp:${76 + i}: finished timing probe ${i * 31} ms; symbol render_checkpoint_${i}()`,
	).join("\n");
	const shellOutput = makeLog("shell");
	const toolOutput = makeLog("tool");
	manager.appendMessage(bash(shellOutput));
	manager.appendMessage(assistant([call("read", "read", priorRead), call("write", "write", written)], "toolUse"));
	manager.appendMessage(tool("read", "read", "Read the prior report."));
	manager.appendMessage(tool("write", "write", "Saved the new report."));
	manager.appendMessage(user("CURRENT SPLIT TURN. Verify nested file operations."));
	manager.appendMessage(assistant([call("nested", "codemode", "C:\\fixture\\src\\script.ts")], "toolUse"));
	manager.appendMessage(tool("nested", "codemode", toolOutput, { nestedCalls: { calls: [
		{ name: "read", arguments: { path: alsoRead } }, { name: "edit", arguments: { path: promote } },
		{ name: "read", arguments: { path: written } },
	] } }));
	const firstKept = manager.appendMessage(assistant("KEPT assistant response after the split turn. ".repeat(26)));
	const preparation = prepFor(manager, firstKept);
	assert.equal(preparation.isSplitTurn, true);
	assert.ok(preparation.turnPrefixMessages.some(m => m.role === "toolResult"));
	const event = before(manager, preparation);
	const ctx = context(manager);
	const emit = await fast();
	const originalPreparation = structuredClone(preparation);
	const longSummary = `\n${previous}\n${shellOutput}\n${toolOutput}\n\n`;
	const live = liveBody(manager);
	const [history, renderedSummary] = render(live, { messages: [{ role: "user", content: longSummary }] });
	const output = renderedSummary.tokens.length;
	assert.ok(output > 3072 && output < model.maxTokens, `Mock reply length ${output}`);
	const cached = Math.floor((history.tokens.length - 8) / 256) * 256;
	const requests = mockRequests(t, ({ body }) => success({
		input: render(body)[0].tokens.length, cached, output, text: longSummary,
	}));
	assert.equal(await emit(event, ctx), undefined);
	assert.equal(requests.length, 0);
	assert.deepEqual(preparation, originalPreparation);

	await warm(emit, live, ctx, history.tokens.length);
	const { compaction } = await emit(event, ctx);
	assert.equal(requests.length, 1);
	const replay = requests[0].body;
	assert.deepEqual(replay.messages.slice(0, -1), live.messages);
	assert.equal(replay.max_tokens, model.maxTokens);
	const instruction = replay.messages.at(-1).content;
	assert.match(instruction, /Preserve all information from it, including older and superseded details/);
	assert.match(instruction, /original request and all progress from the discarded prefix/);
	assert.doesNotMatch(instruction, /oversized|folding.*one line/i);
	const replayText = replay.messages.flatMap(message => Array.isArray(message.content)
		? message.content.map(part => part.text) : [message.content]).join("\n");
	assert.ok(replayText.includes(`<summary>\n${previous}\n</summary>`));
	assert.ok(replayText.includes(`\n\`\`\`\n${shellOutput}\n\`\`\`\n\nCommand exited with code 1`));
	assert.ok(replay.messages.some(message => message.role === "tool" && message.content === toolOutput));
	assert.doesNotMatch(replayText, /Excluded shell output/);
	assert.deepEqual(preparation, originalPreparation);

	const native = await compact(preparation, model, undefined, undefined, undefined, event.signal, undefined, async () => ({
		result: async () => ({ ...assistant(summary), usage: {
			input: 8500, output: 239, cacheRead: 0, cacheWrite: 0, totalTokens: 8739,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		} }),
	}));
	assert.deepEqual(native.details, { readFiles: [alsoRead, priorRead], modifiedFiles: [written, priorEdit, promote] });
	const { readFiles, modifiedFiles, fastCompact } = compaction.details;
	assert.deepEqual({ readFiles, modifiedFiles }, native.details);
	const tags = formatFileOperations(readFiles, modifiedFiles);
	assert.ok(native.summary.endsWith(tags));
	assert.equal(fastCompact.outputTokens, output);
	assert.equal(compaction.summary, longSummary + tags);
});

test("carries forward file operations from an earlier fast checkpoint", async t => {
	const manager = SessionManager.inMemory(scratch);
	const path = "C:\\fixture\\read-now-edited.ts";
	const read = "C:\\fixture\\still-read-only.ts";
	const modified = "C:\\fixture\\previously-written.ts";
	const anchor = manager.appendMessage(user("Keep all three file operations."));
	manager.appendCompaction(summary, anchor, 10000, {
		readFiles: [path, read], modifiedFiles: [modified], fastCompact: { mode: "pruned-cold" },
	}, true);
	manager.appendMessage(assistant([call("a", "edit", path)], "toolUse"));
	manager.appendMessage(tool("a", "edit", "Updated."));
	const kept = manager.appendMessage(user("Tail"));
	const preparation = prepFor(manager, kept);
	assert.deepEqual(computeFileLists(preparation.fileOps), { readFiles: [], modifiedFiles: [path] });
	const ctx = context(manager);
	const emit = await fast();
	await warm(emit, liveBody(manager), ctx);
	const requests = mockRequests(t, () => success());
	const { compaction } = await emit(before(manager, preparation), ctx);
	assert.equal(requests.length, 1);
	assert.deepEqual(compaction.details.readFiles, [read]);
	assert.deepEqual(compaction.details.modifiedFiles, [modified, path]);
	assert.equal(compaction.summary, summary + formatFileOperations([read], [modified, path]));
});

test("returns undefined before fetching when the full model output budget cannot fit", async t => {
	const { manager, firstKept } = fixture();
	const promptTokens = 8192;
	const ctx = context(manager, { model: { ...model, contextWindow: model.maxTokens + promptTokens + 256 + 64 } });
	const emit = await fast();
	await warm(emit, liveBody(manager), ctx, promptTokens);
	const requests = mockRequests(t);
	assert.equal(await emit(before(manager, prepFor(manager, firstKept)), ctx), undefined);
	assert.equal(requests.length, 0);
});

test("cancels the replay if actual prefill leaves too little output headroom", async t => {
	const { manager, firstKept } = fixture();
	const inputLimit = 12500;
	const ctx = context(manager, { model: { ...model, contextWindow: model.maxTokens + inputLimit + 256 } });
	const emit = await fast();
	await warm(emit, liveBody(manager), ctx);
	let cancelled = false;
	const requests = mockRequests(t, () => sse([
		packet({ prefill: { loaded: 7936, total: inputLimit + 1, cached: 7936 } }),
	], { pipeOpen: true, onCancel: () => { cancelled = true; } }));
	assert.equal(await emit(before(manager, prepFor(manager, firstKept)), ctx), undefined);
	assert.equal(cancelled, true);
	assert.equal(requests.length, 1);
});

test("returns undefined when the captured prefix differs from the branch being compacted", async t => {
	for (const scenario of ["missing message", "changed user text", "changed tool output", "changed tool-call ID", "edited branch"]) {
		const { manager, firstKept } = fixture();
		const ctx = context(manager);
		const emit = await fast();
		const body = liveBody(manager);
		if (scenario === "missing message") body.messages.splice(2, 1);
		if (scenario === "changed user text") body.messages[1].content = "Different old request";
		if (scenario === "changed tool output") body.messages.find(message => message.role === "tool").content += " Changed.";
		if (scenario === "changed tool-call ID") body.messages[2].tool_calls[0].id = "different-id";
		await warm(emit, body, ctx);
		if (scenario === "edited branch") manager.appendContextEdit(firstKept, { content: "Edited kept tail" });
		const requests = mockRequests(t);
		assert.equal(await emit(before(manager, prepFor(manager, firstKept)), ctx), undefined, scenario);
		assert.equal(requests.length, 0, scenario);
		t.mock.restoreAll();
	}
});

test("expires, scopes and invalidates captured requests across Pi lifecycle events", async t => {
	for (const reason of ["unconfirmed", "stale", "different session", "session_start", "session_shutdown", "session_compact", "session_tree", "model_select"]) {
		const { manager, firstKept } = fixture();
		const ctx = context(manager);
		const emit = await fast();
		if (reason === "stale") t.mock.method(Date, "now", () => 1);
		await warm(emit, liveBody(manager), ctx, 8096, reason !== "unconfirmed");
		if (reason === "stale") t.mock.restoreAll();
		if (reason.startsWith("session_") || reason === "model_select") await emit({ type: reason }, ctx);
		const requests = mockRequests(t);
		const current = reason === "different session"
			? {
				...ctx, sessionManager: { getSessionId: () => "switched-session", getLeafId: () => manager.getLeafId() },
			}
			: ctx;
		assert.equal(await emit(before(manager, prepFor(manager, firstKept)), current), undefined, reason);
		assert.equal(requests.length, 0, reason);
		t.mock.restoreAll();
	}
});

test("returns undefined for non-local, deceptive or incompatible providers", async t => {
	const { manager, firstKept } = fixture();
	const event = before(manager, prepFor(manager, firstKept));
	const emit = await fast();
	const fetchMock = t.mock.method(globalThis, "fetch", () => assert.fail("Non-local request was sent"));
	for (const selection of [
		{ ...model, baseUrl: "https://example.com/v1" },
		{ ...model, baseUrl: "http://localhost.example.com:8095/v1" },
		{ ...model, baseUrl: "http://localhost:8095@remote.invalid/v1" },
		{ ...model, baseUrl: "http://localhost:8095/v1", api: "openai-responses" },
		{ ...model, baseUrl: "http://localhost:8096/v1", provider: "unrelated" },
		undefined,
	]) {
		const ctx = context(manager, { model: selection });
		await warm(emit, liveBody(manager), ctx);
		assert.equal(await emit(event, ctx), undefined);
	}
	assert.equal(fetchMock.mock.callCount(), 0);
});

test("accepts localhost base URL for the local OpenAI-compatible endpoint", async t => {
	const { manager, firstKept } = fixture();
	const emit = await fast();
	const ctx = context(manager, { model: { ...model, provider: "local-alias", baseUrl: "http://localhost:8095/", maxTokens: 49152 } });
	await warm(emit, liveBody(manager), ctx);
	const requests = mockRequests(t, ({ url, body }) => {
		assert.equal(url, "http://localhost:8095/v1/chat/completions");
		assert.equal(body.max_tokens, ctx.model.maxTokens);
		return success();
	});
	assert.ok(await emit(before(manager, prepFor(manager, firstKept)), ctx));
	assert.equal(requests.length, 1);
});

test("finish_reason length returns undefined even when the partial text contains every heading", async t => {
	const { manager, firstKept } = fixture();
	const ctx = context(manager);
	const emit = await fast();
	await warm(emit, liveBody(manager), ctx);
	const requests = mockRequests(t, () => sse([
		packet({ content: summary }), packet({ reason: "length", usage: usage(8500, 7936, 9000) }), "[DONE]",
	]));
	assert.equal(await emit(before(manager, prepFor(manager, firstKept)), ctx), undefined);
	assert.equal(requests.length, 1);
});

test("returns undefined on transport errors, invalid streams and incomplete checkpoints", async t => {
	const { manager, firstKept } = fixture();
	const ctx = context(manager);
	const emit = await fast();
	const event = before(manager, prepFor(manager, firstKept));
	const last = packet({ reason: "stop", usage: usage(8500, 7936) });
	const content = packet({ content: summary });
	for (const [scenario, response] of [
		["HTTP error", () => new Response("unavailable", { status: 503 })],
		["transport error", () => { throw new TypeError("Mock connection closed"); }],
		["provider error", () => sse([{ error: { message: "Mock provider error" } }])],
		["invalid format", () => success({ text: "## Goal\nMissing checkpoint sections." })],
		["missing usage", () => sse([content, packet({ reason: "stop" }), "[DONE]"])],
		["missing stop", () => sse([packet({ content: summary, usage: usage(8500, 7936) }), "[DONE]"])],
		["missing DONE", () => sse([content, last])],
		["tool call finish", () => sse([content, packet({ reason: "tool_calls", usage: usage(8500, 7936) }), "[DONE]"])],
		["cache miss only reported in final usage", () => sse([
			content, packet({ reason: "stop", usage: usage(8500, 0) }), "[DONE]",
		])],
		["provider repetition abort", () => success({ text: `${summary}\n\n[Se interrumpió la generación por repetición.]` })],
		["exhausted output budget with stop finish", () => success({ output: model.maxTokens })],
		["malformed UTF-8 in the checkpoint", () => {
			const [head, tail] = JSON.stringify(content).split("é");
			return new Response(Buffer.concat([
				Buffer.from(`data: ${head}`), Buffer.of(0xC3), Buffer.from(`${tail}\n\ndata: ${JSON.stringify(last)}\n\ndata: [DONE]\n\n`),
			]), { headers: { "content-type": "text/event-stream" } });
		}],
	]) {
		await warm(emit, liveBody(manager), ctx);
		const requests = mockRequests(t, response);
		assert.equal(await emit(event, ctx), undefined, scenario);
		assert.equal(requests.length, 1, scenario);
		t.mock.restoreAll();
	}
});

test("Pi dispatches progress and completion for the packaged extension", async t => {
	const { manager, firstKept } = fixture();
	const preparation = prepFor(manager, firstKept);
	const loaded = await loadExtensions([join(piHome, "fast-compact.ts")], scratch);
	assert.deepEqual(loaded.errors, []);
	const runner = new ExtensionRunner(loaded.extensions, loaded.runtime, scratch, manager, {});
	runner.getModel = () => model;
	const ui = [];
	runner.uiContext = { setStatus: (key, value) => ui.push({ key, value }) };
	runner.mode = "tui";
	const faults = [];
	runner.onError(error => faults.push(error));
	await runner.emitBeforeProviderRequest(liveBody(manager));
	await runner.emit({
		type: "provider_stream_event", provider: model.provider, model: model.id, api: model.api,
		data: packet({ reason: "stop", usage: usage(8096, 0, 30) }),
	});
	const requests = mockRequests(t, () => success());
	const event = before(manager, preparation);
	const result = await runner.emit(event);
	assert.equal(requests.length, 1);
	assert.equal(result.compaction.details.fastCompact.mode, "kv-hot");
	assert.ok(ui.some(change => change.key === "fast-compact" && change.value?.includes("Checkpoint decode")));
	assert.equal(ui.findLast(change => change.key === "fast-compact").value, undefined);
	await runner.emit({ type: "session_compact", compactionEntry: result.compaction, fromExtension: true, reason: "manual", willRetry: false });
	await runner.emit({ type: "session_shutdown", reason: "quit" });
	assert.deepEqual(faults, []);
	t.mock.restoreAll();
});
