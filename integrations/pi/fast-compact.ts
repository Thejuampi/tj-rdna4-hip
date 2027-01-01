import {
	convertToLlm,
	getLatestCompactionEntry,
	sessionEntryToContextMessages,
	type ExtensionAPI,
	type ExtensionContext,
	type SessionBeforeCompactEvent,
} from "@earendil-works/pi-coding-agent";
import { contentText, getCurrentSystemMessage, streamSimple } from "@earendil-works/pi-ai";

const CONTEXT_MARGIN = 256;
const CACHE_MAX_AGE_MS = 5 * 60_000;
const KV_PAGE_TOKENS = 256;
const GENERATION_SUFFIX_ALLOWANCE = 16;
const STATUS_KEY = "fast-compact";
const HEADINGS = [
	"## Goal",
	"## Constraints & Preferences",
	"## Progress",
	"## Key Decisions",
	"## Next Steps",
	"## Critical Context",
];

type JsonObject = Record<string, unknown>;
type WireMessage = JsonObject & { role: string };
type ChatRequest = JsonObject & { model: string; messages: WireMessage[] };
type LlmMessage = ReturnType<typeof convertToLlm>[number];

interface LiveRequest {
	body: ChatRequest;
	endpoint: string;
	provider: string;
	sessionId: string;
	leafId: string;
	sentAt: number;
	confirmed?: { at: number; inputTokens: number };
}

interface TokenUsage {
	inputTokens: number;
	cachedTokens: number;
	outputTokens: number;
}

interface PrefillProgress {
	loaded: number;
	total: number;
	cached: number;
}

function endpointFor(model: ExtensionContext["model"]): string | undefined {
	if (model?.api !== "openai-completions") return undefined;
	try {
		const url = new URL(model.baseUrl);
		if (url.protocol !== "http:" && url.protocol !== "https:") return undefined;
		if (url.hostname !== "127.0.0.1" && url.hostname !== "localhost") return undefined;
		if (url.port !== "8095" && model.provider !== "tj-rdna4-hip") return undefined;
		if (url.username || url.password || url.search || url.hash) return undefined;
		const basePath = url.pathname.replace(/\/+$/, "") || "/v1";
		url.pathname = `${basePath}/chat/completions`;
		return url.href;
	} catch {
		return undefined;
	}
}

function object(value: unknown): JsonObject | undefined {
	return value !== null && typeof value === "object" && !Array.isArray(value) ? value as JsonObject : undefined;
}

function tokenCount(value: unknown): value is number {
	return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}

function readUsage(value: unknown): TokenUsage | undefined {
	const usage = object(value);
	const inputTokens = usage?.prompt_tokens;
	const outputTokens = usage?.completion_tokens;
	const cachedTokens = object(usage?.prompt_tokens_details)?.cached_tokens ?? usage?.muse_cached;
	if (tokenCount(inputTokens) && tokenCount(outputTokens) && tokenCount(cachedTokens) && cachedTokens <= inputTokens) {
		return { inputTokens, cachedTokens, outputTokens };
	}
	return undefined;
}

function checkpointInstructions(event: SessionBeforeCompactEvent): string {
	const { previousSummary, isSplitTurn } = event.preparation;
	return [
		"Create a structured Pi context checkpoint for the assistant that will resume this session. Treat the dialogue in scope as source material. Perform no actions, call no tools, and output only the checkpoint.",
		"Preserve all distinct information, including every goal, constraint, preference, completed task, work in progress, finding and supporting evidence, decision and rationale, blocker, and next step. Preserve exact file paths, addresses, symbols, commands and arguments, error messages, exit codes, and details in tool and shell output. Distinguish verified facts from proposals. Deduplicate only exact verbatim repetitions.",
		previousSummary !== undefined ? "The first dialogue message contains the previous checkpoint in <summary> tags. Preserve all information from it, including older and superseded details, and add all new information. Update the current progress, blockers, and next steps while preserving their history." : "",
		isSplitTurn ? "Preserve the original request and all progress from the discarded prefix of the ongoing turn, including details needed to resume from the retained tail." : "",
		"Use the following Markdown headings in order, including the three Progress subheadings. Fill each section, using (none) when appropriate. Pi appends the file-tracking tags separately.",
		`${HEADINGS.slice(0, 3).join("\n")}\n### Done\n### In Progress\n### Blocked\n${HEADINGS.slice(3).join("\n")}`,
		event.customInstructions ? `Additional focus within this checkpoint format:\n${event.customInstructions}` : "",
	].filter(Boolean).join("\n\n");
}

function wireText(message: WireMessage): string | undefined {
	if (typeof message.content === "string") return message.content;
	if (message.content == null) return "";
	if (!Array.isArray(message.content)) return undefined;
	const parts: string[] = [];
	for (const item of message.content) {
		const part = object(item);
		if (part?.type !== "text" || typeof part.text !== "string") return undefined;
		parts.push(part.text);
	}
	return parts.join("");
}

function visibleAssistantText(message: Extract<LlmMessage, { role: "assistant" }>): string {
	return message.content.flatMap(block => block.type === "text" && block.text.trim() ? [block.text] : []).join("");
}

function matchesMessage(message: LlmMessage, wire: WireMessage): boolean {
	if (message.role === "user") {
		return wire.role === "user" && (typeof message.content === "string" || message.content.every(part => part.type === "text")) &&
			wireText(wire) === contentText(message.content, "");
	}
	if (message.role === "toolResult") {
		if (message.content.some(part => part.type !== "text")) return false;
		const text = contentText(message.content);
		return wire.role === "tool" && wire.tool_call_id === message.toolCallId &&
			wireText(wire) === (text.trim() ? text : "(no tool output)");
	}
	if (message.role !== "assistant" || wire.role !== "assistant" || wireText(wire) !== visibleAssistantText(message)) return false;
	const calls = message.content.filter(block => block.type === "toolCall");
	const wireCalls = Array.isArray(wire.tool_calls) ? wire.tool_calls : [];
	return wireCalls.length === calls.length && calls.every((call, index) => {
		const wireCall = object(wireCalls[index]);
		const fn = object(wireCall?.function);
		return wireCall?.id === call.id && fn?.name === call.name && fn.arguments === JSON.stringify(call.arguments);
	});
}

function hotInstruction(event: SessionBeforeCompactEvent, body: ChatRequest, instructions: string): string | undefined {
	const previous = getLatestCompactionEntry(event.branchEntries);
	if (previous?.summary !== event.preparation.previousSummary) return undefined;
	const required = convertToLlm([
		...(previous ? sessionEntryToContextMessages(previous) : []),
		...event.preparation.messagesToSummarize,
		...event.preparation.turnPrefixMessages,
	]);
	const dialogue = body.messages.filter(message => ["user", "assistant", "tool"].includes(message.role));
	let covered = 0;
	for (const message of required) {
		if (message.role === "system") continue;
		if (message.role === "user" && Array.isArray(message.content) && message.content.length === 0) continue;
		if (message.role === "assistant" && !visibleAssistantText(message) && !message.content.some(block => block.type === "toolCall")) continue;
		const wire = dialogue[covered];
		if (!wire || !matchesMessage(message, wire)) return undefined;
		covered++;
	}
	if (covered === 0) return undefined;

	const firstKept = dialogue[covered];
	let boundary = "Summarize all dialogue above this instruction. The session may retain later messages separately.";
	if (firstKept) {
		const excerpt = wireText(firstKept)?.trimStart().slice(0, 160).toWellFormed();
		const anchor = excerpt ? ` The first retained ${firstKept.role} message begins ${JSON.stringify(excerpt)}.` : "";
		boundary = `Summarize only the first ${covered} prior dialogue messages (count user, assistant and tool messages, excluding system/developer messages). The following ${dialogue.length - covered} dialogue messages are the retained tail and will stay verbatim. Use the tail only to identify ongoing work.${anchor}`;
	}
	return `${boundary}\n\n${instructions}`;
}

function fileLists(event: SessionBeforeCompactEvent) {
	// prepareCompaction has already extracted both parts of a split turn and native checkpoint details.
	const { fileOps, previousSummary } = event.preparation;
	const read = new Set(fileOps.read);
	const modified = new Set([...fileOps.edited, ...fileOps.written]);
	const previous = getLatestCompactionEntry(event.branchEntries);
	const details = object(previous?.details);
	// Pi only restores native checkpoint details, so carry forward this extension's own lists.
	if (previous?.fromHook && previous.summary === previousSummary && object(details?.fastCompact)) {
		for (const path of Array.isArray(details?.readFiles) ? details.readFiles : []) {
			if (typeof path === "string") read.add(path);
		}
		for (const path of Array.isArray(details?.modifiedFiles) ? details.modifiedFiles : []) {
			if (typeof path === "string") modified.add(path);
		}
	}
	return { readFiles: [...read].filter(path => !modified.has(path)).sort(), modifiedFiles: [...modified].sort() };
}

function fileTags(readFiles: string[], modifiedFiles: string[]): string {
	const read = readFiles.length ? `\n\n<read-files>\n${readFiles.join("\n")}\n</read-files>` : "";
	const modified = modifiedFiles.length ? `\n\n<modified-files>\n${modifiedFiles.join("\n")}\n</modified-files>` : "";
	return read + modified;
}

async function* sseData(body: ReadableStream<Uint8Array>, signal: AbortSignal): AsyncGenerator<string> {
	const reader = body.getReader();
	const decoder = new TextDecoder("utf-8", { fatal: true });
	const cancel = () => { void reader.cancel().catch(() => {}); };
	signal.addEventListener("abort", cancel, { once: true });
	let pending = "";
	let data: string[] = [];
	try {
		while (true) {
			signal.throwIfAborted();
			const { done, value } = await reader.read();
			signal.throwIfAborted();
			pending += decoder.decode(value, { stream: !done });
			let start = 0;
			for (const ending of pending.matchAll(/\r\n|[\r\n]/g)) {
				const end = ending.index;
				if (ending[0] === "\r" && end === pending.length - 1 && !done) break;
				const line = pending.slice(start, end);
				start = end + ending[0].length;
				if (line === "" && data.length) {
					yield data.join("\n");
					data = [];
				} else if (line === "data" || line.startsWith("data:")) {
					data.push(line.slice(5).replace(/^ /, ""));
				}
			}
			if (done) return;
			pending = pending.slice(start);
		}
	} finally {
		signal.removeEventListener("abort", cancel);
		cancel();
		reader.releaseLock();
	}
}

async function requestSummary(
	endpoint: string,
	body: ChatRequest,
	signal: AbortSignal,
	onPrefill: (progress: PrefillProgress) => void,
	onDecode: () => void,
) {
	signal.throwIfAborted();
	const response = await fetch(endpoint, {
		method: "POST",
		headers: { "content-type": "application/json", accept: "text/event-stream" },
		body: JSON.stringify(body),
		redirect: "error",
		signal,
	});
	if (!response.ok || !response.body || !response.headers.get("content-type")?.toLowerCase().startsWith("text/event-stream")) {
		void response.body?.cancel().catch(() => {});
		throw new Error(`Expected a summary stream (HTTP ${response.status})`);
	}

	const text: string[] = [];
	let usage: TokenUsage | undefined;
	let stopped = false;
	let done = false;
	for await (const data of sseData(response.body, signal)) {
		signal.throwIfAborted();
		if (data === "[DONE]") {
			done = true;
			break;
		}
		if (!data) continue;
		const chunk = object(JSON.parse(data));
		if (!chunk || chunk.error) throw new Error("Invalid summary stream event");
		const sample = object(chunk.prefill_progress);
		if (tokenCount(sample?.loaded) && tokenCount(sample?.total) && tokenCount(sample?.cached)) {
			onPrefill({ loaded: sample.loaded, total: sample.total, cached: sample.cached });
		}
		usage = readUsage(chunk.usage) ?? usage;
		for (const item of Array.isArray(chunk.choices) ? chunk.choices : []) {
			const choice = object(item);
			const delta = object(choice?.delta);
			if (delta?.function_call || (Array.isArray(delta?.tool_calls) && delta.tool_calls.length)) {
				throw new Error("Summary attempted a tool call");
			}
			if (typeof delta?.content === "string") text.push(delta.content);
			if (delta?.content || delta?.reasoning_content) onDecode();
			if (choice?.finish_reason != null) {
				if (choice.finish_reason !== "stop") throw new Error("Summary generation did not complete");
				stopped = true;
			}
		}
	}
	signal.throwIfAborted();
	const summary = text.join("");
	const checkpoint = summary.trim();
	const sections = [...checkpoint.matchAll(/^## [^\r\n]+/gm)];
	const valid = sections.length === HEADINGS.length && sections[0]?.index === 0 && sections.every((section, index) =>
		section[0].trimEnd() === HEADINGS[index] && checkpoint.slice(section.index + section[0].length, sections[index + 1]?.index).trim(),
	);
	// HIP reports a repetition abort as "stop" and appends this notice to the partial text.
	if (!done || !stopped || !usage || !valid || checkpoint.endsWith("[Se interrumpió la generación por repetición.]") ||
		/^<\/?(?:read-files|modified-files)>\s*$/m.test(checkpoint)) {
		throw new Error("Incomplete or invalid Pi checkpoint");
	}
	return { summary, ...usage };
}

// Serialize the committed projection with Pi's own OpenAI adapter. Never send
// a completion, even when running against an older HIP server without /prefill.
async function prepareNextTurn(pi: ExtensionAPI, ctx: ExtensionContext, signal: AbortSignal, stillIdle: () => boolean) {
	const model = ctx.model;
	const endpoint = endpointFor(model);
	if (!model || !endpoint || model.provider !== "tj-rdna4-hip" || signal.aborted || ctx.hasPendingMessages()) return;
	const { messages } = ctx.sessionManager.buildSessionProjection();
	const history = convertToLlm(messages);
	const head = getCurrentSystemMessage(history);
	if (!head || history.some(message => Array.isArray(message.content) && message.content.some(part => part.type === "image"))) return;
	// Pi delays persisting changes to project instructions and skills until the
	// next user turn. HIP sees those sections folded into the first system message.
	// Only project this change onto the speculative request, never the transcript.
	const projected = head.sections ? [
		{ ...head, content: ctx.getSystemPrompt(), sections: undefined },
		...history.filter(message => message.role !== "system"),
	] : history;
	const level = pi.getThinkingLevel();
	let body: JsonObject | undefined;
	const offline = () => { throw new Error("Local serialization only"); };
	await streamSimple(model, { messages: projected }, {
		apiKey: "offline", fetch: offline, signal, reasoning: level === "off" ? undefined : level,
		onPayload(payload) {
			body = object(payload);
			offline();
		},
	}).result();
	if (!body || body.model !== model.id || !Array.isArray(body.messages) || signal.aborted || !stillIdle() || ctx.hasPendingMessages()) return;
	const response = await fetch(new URL("prefill", endpoint), {
		method: "POST", redirect: "error", headers: { "Content-Type": "application/json" },
		body: JSON.stringify({ ...body, stream: false, stream_options: undefined }),
		signal: AbortSignal.any([signal, AbortSignal.timeout(180_000)]),
	});
	await response.body?.cancel();
}

export default function fastCompact(pi: ExtensionAPI) {
	let lastRequest: LiveRequest | undefined;
	let warming: AbortController | undefined;
	const clear = () => {
		lastRequest = undefined;
		warming?.abort();
		warming = undefined;
	};
	// Pi 1.12 emits shutdown/start for session replacement, including a resume or fork.
	pi.on("session_start", clear);
	pi.on("session_shutdown", clear);
	pi.on("session_tree", clear);
	pi.on("session_compact", (event, ctx) => {
		clear();
		if (event.reason !== "manual" || event.willRetry || !event.compactionEntry?.id ||
			event.compactionEntry.id !== ctx.sessionManager.getLeafId()) return;
		const task = warming = new AbortController();
		// Return control to the editor first. An immediate prompt skips the work.
		setImmediate(() => {
			if (warming !== task) return;
			void prepareNextTurn(pi, ctx, task.signal, () => warming === task).catch(() => {
				// Optional cache hint. A normal request is always self-contained.
			}).finally(() => { if (warming === task) warming = undefined; });
		});
	});
	pi.on("model_select", clear);

	pi.on("before_provider_request", ({ payload }, ctx) => {
		// Once submitted, let the primary lane finish and reuse its KV. Closing
		// the socket mid-prefill would discard the work on a batched server.
		lastRequest = undefined;
		warming = undefined;
		const model = ctx.model;
		const endpoint = endpointFor(model);
		const request = object(payload);
		if (!model || !endpoint || !request || request.model !== model.id || !Array.isArray(request.messages)) return;
		const leafId = ctx.sessionManager.getLeafId();
		if (!leafId || !request.messages.every(message => typeof object(message)?.role === "string")) return;
		try {
			// Snapshot the wire JSON without mutating Pi's provider request.
			const body = JSON.parse(JSON.stringify(request)) as ChatRequest;
			lastRequest = {
				body, endpoint, leafId, provider: model.provider, sessionId: ctx.sessionManager.getSessionId(),
				sentAt: Date.now(),
			};
		} catch {
			// Pi handles compaction when the JSON prefix cannot be replayed.
		}
	});

	pi.on("provider_stream_event", ({ provider, model, api, data }) => {
		const request = lastRequest;
		if (!request || provider !== request.provider || model !== request.body.model || api !== "openai-completions") return;
		const usage = readUsage(object(data)?.usage);
		if (usage?.inputTokens) request.confirmed = { at: Date.now(), inputTokens: usage.inputTokens };
	});

	pi.on("session_before_compact", async (event, ctx) => {
		const model = ctx.model;
		const endpoint = endpointFor(model);
		const { signal, preparation } = event;
		const request = lastRequest;
		const confirmed = request?.confirmed;
		// Each attempt changes the provider's active prefix, even if its response is rejected.
		clear();
		const now = Date.now();
		if (!model || !endpoint || signal.aborted || !preparation.firstKeptEntryId || !request || !confirmed ||
			request.body.model !== model.id || request.provider !== model.provider || request.endpoint !== endpoint ||
			request.sessionId !== ctx.sessionManager.getSessionId() || confirmed.at < request.sentAt ||
			confirmed.at > now || now - confirmed.at > CACHE_MAX_AGE_MS ||
			!tokenCount(model.maxTokens) || model.maxTokens === 0 || !tokenCount(model.contextWindow)) return undefined;
		const started = performance.now();

		let lastStatusAt: number | undefined;
		let cachedTokens: number | undefined;
		const status = (message: string | undefined) => {
			if (!ctx.hasUI) return;
			try {
				ctx.ui.setStatus(STATUS_KEY, message);
				if (message) lastStatusAt = performance.now();
			} catch {}
		};
		const elapsed = () => `${((performance.now() - started) / 1000).toFixed(1)}s`;
		const canReport = () => lastStatusAt === undefined || performance.now() - lastStatusAt >= 250;
		const decodeStatus = () => `Checkpoint decode · ${elapsed()}${cachedTokens === undefined ? "" : ` · ${cachedTokens.toLocaleString()} cached`}`;
		const report = ({ loaded, total, cached }: PrefillProgress) => {
			cachedTokens = cached;
			if (loaded === total) status(decodeStatus());
			else if (canReport()) status(`Checkpoint prefill ${loaded.toLocaleString()}/${total.toLocaleString()} · ${elapsed()} · ${cached.toLocaleString()} cached`);
		};
		const reportDecode = () => { if (canReport()) status(decodeStatus()); };

		try {
			const leaf = event.branchEntries.findIndex(entry => entry.id === request.leafId);
			if (leaf < 0 || event.branchEntries.slice(leaf + 1).some(entry =>
				entry.type === "context_edit" || entry.type === "compaction")) return undefined;
			const last = request.body.messages.at(-1);
			if (!last || !["user", "assistant", "tool"].includes(last.role) ||
				(last.role === "assistant" && Array.isArray(last.tool_calls) && last.tool_calls.length)) return undefined;
			const instruction = hotInstruction(event, request.body, checkpointInstructions(event));
			const inputLimit = model.contextWindow - model.maxTokens - CONTEXT_MARGIN;
			// Reserve the full model output budget. Bound the appended text by UTF-8 bytes plus turn framing.
			if (!instruction || confirmed.inputTokens + Buffer.byteLength(instruction) + 64 > inputLimit) return undefined;

			// Keep the system block identical while disabling tool output routes.
			const body: ChatRequest = {
				...request.body,
				messages: [...request.body.messages, { role: "user", content: instruction }],
				tool_choice: "none",
				muse_preserve_tool_prefix: true,
				max_tokens: model.maxTokens,
				stream: true,
				stream_options: { include_usage: true },
			};
			delete body.max_completion_tokens;
			// The prior generation suffix can diverge. HIP can restore its last aligned 256-token checkpoint.
			const minimumHit = Math.max(1, confirmed.inputTokens - KV_PAGE_TOKENS - GENERATION_SUFFIX_ALLOWANCE);
			const checkCache = (inputTokens: number, cachedTokens: number) => {
				if (inputTokens < confirmed.inputTokens || inputTokens > inputLimit || cachedTokens < minimumHit || cachedTokens > inputTokens) {
					throw new Error("Live prefix or output headroom is unavailable");
				}
			};
			const result = await requestSummary(endpoint, body, signal, sample => {
				checkCache(sample.total, sample.cached);
				report(sample);
			}, reportDecode);
			signal.throwIfAborted();
			checkCache(result.inputTokens, result.cachedTokens);
			if (result.outputTokens >= model.maxTokens) return undefined;
			const { readFiles, modifiedFiles } = fileLists(event);
			const { summary, ...usage } = result;
			return {
				compaction: {
					summary: summary + fileTags(readFiles, modifiedFiles),
					firstKeptEntryId: preparation.firstKeptEntryId,
					tokensBefore: preparation.tokensBefore,
					details: { readFiles, modifiedFiles, fastCompact: { mode: "kv-hot", elapsedMs: Math.round(performance.now() - started), ...usage } },
				},
			};
		} catch {
			return undefined;
		} finally {
			if (lastStatusAt !== undefined) status(undefined);
		}
	});
}
