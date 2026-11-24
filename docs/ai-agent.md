# AI Agent

GridCraft's built-in AI Agent drives the live workbook from the **AI Agent** pane (Automate › AI
Agent). It has three backends, and each is configured in its own tab:

| Tab | Backend | How it connects |
|---|---|---|
| API | OpenRouter, AgentRouter, OpenAI, Anthropic, Gemini, DeepSeek, Groq, or a custom OpenAI-compatible endpoint | Enter an API key, pick a model (dropdown or optional custom id), then Connect. |
| Terminal | `agy`, `claude`, `codex`, or a custom CLI | Instant `<5 ms` PATH check on Connect (`↻` refreshes available CLI models without blocking Connect). `agy` runs as a persistent warm `--input-format stream-json --output-format stream-json` process pre-warmed on Connect, executing `<gridcraft_tool>` blocks live as they stream in and reusing prompt cache on follow-up turns. |
| Local | A local Ollama server (`http://127.0.0.1:11434` by default) | Talks over an in-process pure-Rust HTTP/1.1 client (no subprocess or temp files) with auto-detected local models and SLM fast mode. |

Switching tabs never disconnects a running backend. The pane uses a **minimalist collapsible
layout**: once connected, setup collapses into a single compact status bar (`Backend · model`, plus
**Setup** and **Clear** actions) so the conversation and pinned bottom input box take almost the
entire height. The pane width stays compact by default (336 px, bounded to at most 38% of the window)
and never expands when model names are long.

## Role and ground rules

Every backend gets compact **ground rules** plus a **bilingual intent classifier** (English and
Indonesian) that identifies whether the request is a new report/table, layout repair, sort, filter,
chart, workbook question, sheet clear, or out-of-topic prompt:

- **Work order** (create, edit, format, sort, filter, delete, chart, pivot, export…) → perform it with
  tools on the live workbook and report what it did in a few short lines.
- **Question about the workbook** ("how many rows?", "best seller?", "total?") → answer directly from
  the live sheet digest or compute with tools (`read_range` / `evaluate_formula`).
- **Question about GridCraft or spreadsheets** ("how do I freeze panes?") → a 1–3 line answer plus an
  offer to do it; no tutorials.
- **Out-of-topic question** (news, general knowledge, coding help, chit-chat) → declined in one line
  ("I only work on this workbook.") and nothing is run.
- **Empty workbook + a request to make a report/list/data** → builds the report in a single
  `create_report` call with title, header row, realistic rows, `=` formulas, totals row, number
  formats, widths, and borders.

## Fast SLM & tool-calling architecture

To keep Small Language Models (such as Qwen 1.5B–14B, Llama 3.2, Phi, Gemma), Terminal CLIs, and
Cloud APIs fast and accurate:

- **Compact SLM mode**: local Ollama models and small models automatically receive a compact 11-tool
  schema (~3x smaller prefill than the full 24-tool schema), a compact sheet digest, and only the
  command catalog entries relevant to the user's prompt.
- **Range-optional, header-driven tools**: `format_range`, `create_table`, `insert_chart`,
  `sort_range`, `filter_range`, and `layout_sheet` automatically bind to the active table or
  selection when `range` is omitted, and `sort_range` / `filter_range` accept column header names
  (e.g. `"Total"`, `"Price"`) instead of forcing models to guess coordinates.
- **Resilient SLM parser**: strips `<think>...</think>` blocks (Qwen3 / DeepSeek-R1), accepts both
  `<gridcraft_tool>` and Qwen `<tool_call>` tags or fenced JSON, repairs trailing commas, normalizes
  key aliases (`parameters`/`params`/`args`), and routes direct GridCraft command IDs (e.g.
  `view.freezePanes`) to `execute_command`.
- **Single-frame batched execution & single-step Undo**: `create_report`, `layout_sheet`,
  `format_range`, and `execute_commands` flush their engine commands in one UI frame wrapped in a
  single session Undo group (`Ctrl+Z` reverts the entire AI action at once).
- **Zero-subprocess local HTTP**: `http://` endpoints (Ollama, LM Studio, llama.cpp, vLLM) run over
  an in-process `TcpStream` HTTP/1.1 client with 80 ms cancel polling; `https://` requests stream
  JSON via stdin (`curl --data-binary @-`) with no temporary files written to disk.

## Per-file sessions

Every workbook document has its **own AI chat session**: conversation history and input draft are
keyed by document, so creating or opening another file starts fresh, and switching back restores that
file's conversation. The live workbook context (sheets, cells, formulas, selection) is rebuilt from
the active document on every turn.

Switching files while a turn is running stops that turn and parks its history with the file it
started on; closing a document forgets its session. Backend configuration stays global.

## Voice input

A microphone icon sits next to **Send** at the bottom of the pane. Click to record one utterance and
click again to stop; **right-click** the microphone button to pick a recording device or refresh the
device list. The local speech model transcribes into the input box without auto-sending, so you can
review or edit before pressing Enter.

Transcription uses the local, lightweight **multilingual Whisper** model (`tiny`, run through
`faster-whisper` on the CPU): it works offline, detects the spoken language automatically (English,
Indonesian and many others) and audio never leaves the machine. The first use downloads the model
(~75 MB) once; set `GRIDCRAFT_WHISPER_MODEL` (e.g. `base` or `small`) for a larger model.

Requirements on the desktop: Python on `PATH` with `faster-whisper` installed
(`pip install faster-whisper`). Voice input is desktop-only (not in the web build).

## Creating data from an empty sheet

The engine and the agent both support starting from scratch. A validated recipe the prompt teaches:

1. `write_range` at `A1` with a title row, a header row and 10+ products, e.g. `[["Sales Report"],
   ["Product","Category","Qty","Price","Total"], ["Gaming Laptop","Electronics",12,18500000,"=C3*D3"], …,
   ["TOTAL","","","","=SUM(E3:E12)"]]`.
2. `home.bold`/`home.fillColor`/`home.fontColor` on the title and header, `home.numberFormat`
   (`#,##0.00`) on the money columns, `home.borders` on the block, `home.autofitColumnWidth` for
   readable columns, `insert.table` for a table style.
3. `insert.chart` (`{"range":"B3:E12","type":"column","title":"Sales by Product","at":"G2"}`) when a
   chart is wanted, then `file.saveAs` / `file.exportPdf`.

The same sequence is reproducible without the AI: `gridcraft-cli run --script` with `range.setValues`,
`home.*`, `insert.table` and `insert.chart` builds the identical report.

## Report layout tools (final layout pass)

Hand-placing cells one by one is where models produce cramped columns, `###` and clipped labels, so
the agent has two layout-first tools. Both run as the **final pass**, after every value and formula is
written, and both are **neutral**: no fills, font colours, table styles or theme are forced.

- **`create_report`** builds the structure in one call and then lays it out: merged left-aligned title
  (bold 15pt) and subtitle (italic 11pt) with no border, exactly one blank 10pt spacer row before the
  header row; a bold header row with top thin + bottom medium borders; section headings bold left at
  indent 0; line items regular left at indent 1; section subtotals bold with top + bottom thin
  borders; the bottom-most total bold with top thin + bottom **double** border; one blank 10pt
  spacer row between a closed section and the next section heading; number formats on the numeric
  columns; sizes/widths from the formatted display length plus padding; frozen header; print fit to
  one page wide.
- **`layout_sheet`** applies the same final pass to an existing range **without changing any value or
  formula**: it merges/styles the title block, inserts the missing 10pt spacer rows below a subtitle
  and between sections (`home.insertRows`, which shifts formula references correctly), sets row
  heights, alignment/indent, number formats, functional borders, frozen header and print setup.

Widths use the formatted display length, not the raw value: grouped thousands, signs/parentheses and
`%` are counted, and `+6` characters of padding are added so values never touch the next column.
Floors are 36–42 characters for label/description columns, 16–20 for numbers, 12–14 for
quantities/percentages. Whole money/quantities are formatted with `#,##0_);(#,##0);"-"` (never `.00`),
percentages with `+0.0%;-0.0%;0.0%`, and both are right aligned with the header so the header and its
column form one straight vertical line. Rows are vertically centred throughout; short headers are
never wrapped (the column is widened instead). There are no vertical borders and no per-cell grid
box: the only borders are the header rule, the subtotal rules and the grand-total double rule.

A prompt like "buatkan laporan penjualan 10 produk" should call `create_report` with the headers and
rows (or generate the data first) instead of writing cells individually; an income statement with
section headings is just rows where only the first cell has text. If a sheet already looks cramped,
`layout_sheet` fixes widths, heights, alignment and borders in place.


## Choosing a model (LLM API tab)

The **Model** dropdown starts with the provider's built-in candidates and is replaced by the exact
list the key can use after the first `GET {base_url}/models` call (the **Refresh** button reloads it
at any time; Connect also fills it). The **Custom model** field accepts any id the provider does not
list (a preview model, a self-hosted name, an alias). The chosen id is sent as `model` on every chat
request, and `Connect` verifies that model first, then falls back to the account's other models and
the built-in candidates.

DeepSeek, for example, lists `deepseek-chat` and `deepseek-reasoner`; the dropdown shows whatever
the key actually returns, and typing `deepseek-reasoner` works even before a list is loaded.

```json
{"command": "ui.aiAgent", "params": {"provider": "DeepSeek", "model": "deepseek-chat"}}
```
Agents can preselect the provider and model over the control channel (the API key is never a
command parameter and never reaches the journal).

## Full feature access (always on)

Every GridCraft feature is a command (see [`architecture.md`](architecture.md) and
[`control-protocol.md`](control-protocol.md)), so the agent is not restricted to a fixed set of
actions. Full access is on by default and does not need a switch; the agent can:

- discover the whole surface — `list_commands` searches all engine and UI commands by id, label,
  ribbon path and params; `describe_command` returns one command's full documentation;
  `list_functions` searches the 514 worksheet functions;
- run any command — `execute_command` (single) and `execute_commands` (batch, with per-command
  results). Short names work: `bold` → `home.bold`, `sortDescending` → `data.sortDescending`,
  `Format Cells` → `home.formatCells`. Unknown ids come back with the nearest candidates instead of
  a bare "unknown command";
- reach UI-only actions — `ui_control` covers ribbon/view state, interface language, read-only
  workbook queries and opening dialogs for inspection. Pointer/keyboard injection, printing,
  quitting the app and a dialog's OK button stay out of reach on purpose: commands express those
  intents with explicit parameters, where the agent has to say what it wants;
- build multi-step work — `select`, `sort_range`, `undo`/`redo`, and the chart/table helpers mirror
  the MCP server's tools ([`mcp.md`](mcp.md)); anything else is one `execute_command` away.

The live command catalog is embedded in the prompt so a model knows a feature exists without
spending a tool round trip. Terminal CLI agents get the same catalog and recipes inline, because
they cannot call back into GridCraft mid-turn; if every tool in an attempt fails they get one more
attempt with the errors in the prompt. New commands that land in later GridCraft versions are
discovered at runtime, so they are usable by the agent without changing the pane.

## What the agent can rely on

- The live grid/table context (sheets, tables, column roles, cell values) is captured when a turn
  starts; the agent is told to re-read after structural edits.
- Commands act on the active sheet and selection, so the prompt requires explicit `range`/`sheet`
  parameters.
- Commands that open a dialog when a required parameter is missing have no effect in the agent's
  headless control path; the prompt requires complete parameters and the agent can call the
  command's primitive form instead (for example `home.formatCells {range, style}` rather than
  opening Format Cells).
- Because full access is on, the agent runs exactly the command it asked for: the legacy auto-wipe
  and chart-substitution heuristics are off. A malformed `ai.deep_clear` range is reported as an
  error instead of clearing the whole sheet.

## Timeouts

Chat generations have **no request timeout**: the HTTP call to the provider (or local Ollama) and the
Terminal CLI turn wait as long as the model needs. Cancel/Stop still aborts them immediately, and
genuine LLM errors (HTTP status, auth/quota/model errors, network loss, invalid JSON) are still
reported. Only the short health probes keep a timeout: loading a model list and verifying a model
connection give up after a few seconds so a dead endpoint does not block the pane.
## Privacy

The pane only talks to the backend the user configures. There is no telemetry; local Ollama keeps
the prompt on the machine. The API key lives in the session's memory (`AiAgentState`), not in
`ui.json`/`prefs.json`.
