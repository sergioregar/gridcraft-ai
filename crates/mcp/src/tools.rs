//! MCP tool definitions (names, descriptions, JSON Schemas) and their implementations on top of a
//! [`Backend`].

use serde_json::{Map, Value, json};

use crate::backend::Backend;
use crate::headless::NO_UI;

/// The result of `tools/call`: MCP content blocks plus the `isError` flag.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolResult {
    pub content: Vec<Value>,
    pub is_error: bool,
}

impl ToolResult {
    pub fn text(t: impl Into<String>) -> Self {
        Self { content: vec![json!({"type": "text", "text": t.into()})], is_error: false }
    }
    pub fn json(v: &Value) -> Self {
        Self::text(serde_json::to_string_pretty(v).unwrap_or_default())
    }
    pub fn error(t: impl Into<String>) -> Self {
        Self { content: vec![json!({"type": "text", "text": t.into()})], is_error: true }
    }
    pub fn to_value(&self) -> Value {
        json!({"content": self.content, "isError": self.is_error})
    }
}

// ---------- schemas ----------

fn string(desc: &str) -> Value {
    json!({"type": "string", "description": desc})
}
fn boolean(desc: &str) -> Value {
    json!({"type": "boolean", "description": desc})
}
fn int(desc: &str) -> Value {
    json!({"type": "integer", "minimum": 0, "description": desc})
}
fn num(desc: &str) -> Value {
    json!({"type": "number", "description": desc})
}
fn any_val(desc: &str) -> Value {
    json!({"description": desc})
}
fn enumeration(desc: &str, values: &[&str]) -> Value {
    json!({"type": "string", "enum": values, "description": desc})
}
fn domain_tool(name: &str, title: &str, desc: &str, mut props: Value, read_only: bool) -> Value {
    let actions = gridcraft_engine::domain_tool_actions(name);
    if let Some(o) = props.as_object_mut() {
        o.insert("action".into(), json!({"type": "string", "enum": actions, "description": "Action to perform"}));
        o.insert("params".into(), params_schema());
    }
    let mut schema = obj(props, &["action"]);
    schema["additionalProperties"] = json!(true);
    tool(name, title, desc, schema, read_only)
}
fn params_schema() -> Value {
    json!({"type": "object", "description": "Command parameters (see the `params` field of list_commands); omit or {} for defaults"})
}
fn color(desc: &str) -> Value {
    json!({"type": "string", "description": desc})
}
fn obj(props: Value, required: &[&str]) -> Value {
    let mut o = json!({"type": "object", "properties": props, "additionalProperties": false});
    if !required.is_empty() {
        o["required"] = json!(required);
    }
    o
}
fn tool(name: &str, title: &str, desc: &str, schema: Value, read_only: bool) -> Value {
    json!({
        "name": name,
        "title": title,
        "description": desc,
        "inputSchema": schema,
        "annotations": {"title": title, "readOnlyHint": read_only, "destructiveHint": false, "openWorldHint": false},
    })
}

const RANGE: &str = "A1-style range, e.g. \"A1:D10\", \"B:B\", \"Sheet2!A1:C3\"";
const CHART_TYPES: &[&str] = &[
    "column",
    "bar",
    "line",
    "pie",
    "doughnut",
    "area",
    "scatter",
    "bubble",
    "radar",
    "combo",
    "histogram",
    "pareto",
    "waterfall",
    "funnel",
    "treemap",
    "sunburst",
    "boxWhisker",
    "stock",
];
const BORDER_PRESETS: &[&str] = &[
    "bottom",
    "top",
    "left",
    "right",
    "none",
    "all",
    "outside",
    "thickOutside",
    "thickBottom",
    "doubleBottom",
    "topBottom",
    "topThickBottom",
    "topDoubleBottom",
    "insideHorizontal",
    "insideVertical",
    "inside",
    "diagonalDown",
    "diagonalUp",
];

/// Tools that don't act on one workbook, so they take no `window`/`doc` target.
const UNTARGETED: &[&str] = &[
    "list_commands",
    "describe_command",
    "list_functions",
    "list_windows",
    "new_workbook",
    "open_workbook",
    "screenshot",
    "ui_control",
    craft_control::agents::FOLDERS_TOOL,
];

/// All tools, in `tools/list` order. Tools that act on a workbook take an optional `window` or
/// `doc` id (from list_windows) and default to the active window.
pub fn tool_definitions() -> Vec<Value> {
    let mut tools = base_tool_definitions();
    for t in &mut tools {
        if UNTARGETED.iter().any(|n| t["name"] == *n) {
            continue;
        }
        if let Some(props) = t["inputSchema"]["properties"].as_object_mut() {
            props.insert("window".into(), int("Window id from list_windows (default: the active window)"));
            props.insert("doc".into(), int("Workbook id from list_windows: its most recent window (default: the active window)"));
        }
    }
    tools
}

fn base_tool_definitions() -> Vec<Value> {
    let empty = || obj(json!({}), &[]);
    vec![
        // ----- generic -----
        tool(
            "execute_command",
            "Execute command",
            "Run ANY GridCraft command by id (or common alias like \"sheet.add\", \"freeze\", \"pivot.create\") with JSON params — \
             every ribbon/menu action is a command. Find ids and parameter docs with list_commands or describe_command. \
             Examples: {\"command\":\"cell.set\",\"params\":{\"cell\":\"B2\",\"input\":\"=SUM(A1:A9)\"}}; \
             {\"command\":\"home.bold\",\"params\":{\"range\":\"A1:C1\"}}; {\"command\":\"home.insertSheet\",\"params\":{\"name\":\"Summary\"}}; \
             {\"command\":\"data.removeDuplicates\",\"params\":{\"range\":\"A1:C20\"}}. Most commands act on the current selection \
             when `range` is omitted. Programmatic calls never open dialogs: missing required params give an error.",
            obj(
                json!({"command": string("Command id or alias, e.g. \"cell.set\", \"home.insertSheet\", \"sheet.add\", \"insert.chart\""), "params": params_schema()}),
                &["command"],
            ),
            false,
        ),
        tool(
            "execute_commands",
            "Execute commands batch",
            "Run a sequence of GridCraft commands in one MCP call (up to 200 entries). Accepts canonical command ids and aliases \
             like \"sheet.add\" or \"freeze\". Returns `{ran, failed, results}`.",
            obj(
                json!({
                    "commands": {
                        "type": "array",
                        "description": "Ordered list of {command, params?} steps to execute",
                        "items": {
                            "type": "object",
                            "properties": {
                                "command": string("Command id or alias"),
                                "params": params_schema(),
                            },
                            "required": ["command"],
                        },
                    },
                    "stopOnError": boolean("Stop at the first failing command (default false)"),
                }),
                &["commands"],
            ),
            false,
        ),
        tool(
            "describe_command",
            "Describe command",
            "Return full documentation (exact id, label, ribbon path, shortcut, params schema, enabled state) for one GridCraft \
             command id or alias (e.g. \"home.insertSheet\", \"sheet.add\", \"data.solver\", \"insert.pivotTable\").",
            obj(json!({"command": string("Command id or alias to inspect")}), &["command"]),
            true,
        ),
        tool(
            "list_windows",
            "List windows",
            "List the open windows: window id, workbook (`doc`) id, title (\"Book1\", or \"Book1:2\" for a workbook's second \
             window), unsaved changes, active and hidden. Pass a `window` or `doc` id to other tools to act there.",
            empty(),
            true,
        ),
        tool(
            "list_commands",
            "List commands",
            "List GridCraft commands: id, label, ribbon path, shortcut, a parameter description (`params`) and whether it can run \
             right now. Use it to discover what execute_command can do (e.g. search \"sort\", \"border\", \"chart\", \"sheet\").",
            obj(json!({"search": string("Case-insensitive substring matched against id, label and ribbon path")}), &[]),
            true,
        ),
        // ----- workbook -----
        tool(
            "inspect_workbook",
            "Inspect workbook",
            "Summary of the active workbook: title, path, dirty flag, sheets (name, used range, cell count, tables, charts, merges, \
             filters, freeze panes), defined names, current selection and active cell, calculation mode and undo/redo history.",
            empty(),
            true,
        ),
        tool(
            "read_range",
            "Read range",
            "Read cell values from a range as rows (2-D array). Numbers/booleans/strings are returned as JSON values, empty cells as \
             null, errors as {\"error\":\"#DIV/0!\"}. Without `range`, reads the sheet's used range. formulas:true returns formula \
             text (\"=SUM(B2:B4)\") for formula cells; formatted:true returns the displayed text (\"$1,234.00\", \"12%\").",
            obj(
                json!({
                    "range": string(RANGE),
                    "sheet": string("Sheet name (default: the active sheet)"),
                    "formulas": boolean("Return formulas instead of computed values for formula cells"),
                    "formatted": boolean("Return display text with number formats applied"),
                }),
                &[],
            ),
            true,
        ),
        tool(
            "write_range",
            "Write range",
            "Write a 2-D array of values starting at the top-left cell of `range` (rows of cells). Numbers, booleans, null (clears) \
             and strings are accepted; strings starting with = are formulas (\"=SUM(B2:B4)\"), other strings are parsed like typed \
             input (\"12%\", \"1/2/2024\", \"$5\") unless `parse` is false, which stores them as the text they are. The result's \
             `converted` lists the strings that were read as something else. One undo step. Example: {\"range\":\"A1\",\"values\":[[\"Item\",\"Cost\"],[\"Rent\",1200]]}.",
            obj(
                json!({
                    "range": string("Top-left cell or range, e.g. \"A1\" or \"Sheet2!B3\""),
                    "sheet": string("Optional target worksheet name (default: active sheet)"),
                    "values": {"type": "array", "description": "Rows of cell values", "items": {"type": "array", "items": {"type": ["string", "number", "boolean", "null"]}}},
                    "parse": boolean("Read strings not starting with = like typed input, so \"05.04.2026\" becomes a date (default true); false stores them as the text they are, and \"\" clears the cell"),
                }),
                &["range", "values"],
            ),
            false,
        ),
        tool(
            "set_cell",
            "Set cell",
            "Enter one cell exactly as if typed: a number, text, or a formula starting with = (\"=AVERAGE(B2:B9)\"). \
             Dependent cells recalculate. Returns the command result; use get_cell to read the computed value.",
            obj(
                json!({
                    "cell": string("Cell, e.g. \"B7\" or \"Sheet2!C3\""),
                    "sheet": string("Optional target worksheet name (default: active sheet)"),
                    "input": {"type": ["string", "number", "boolean"], "description": "Typed input: number, text or =formula"},
                }),
                &["cell", "input"],
            ),
            false,
        ),
        tool(
            "get_cell",
            "Get cell",
            "Details of one cell: computed value and type, formula, display text, raw input, spill range, style, merge, comment and hyperlink.",
            obj(json!({"cell": string("Cell, e.g. \"B7\" or \"Sheet2!C3\""), "sheet": string("Optional target worksheet name (default: active sheet)")}), &["cell"]),
            true,
        ),
        tool(
            "evaluate_formula",
            "Evaluate formula",
            "Evaluate a formula against the active sheet WITHOUT changing any cell, e.g. \"=SUM(B2:B10)/COUNT(B2:B10)\" or \
             \"=VLOOKUP(\\\"x\\\",A:B,2,FALSE)\". `cell` sets the formula's position for relative references and ROW()/COLUMN(). \
             Use English function names and `,` between arguments; a formula that couldn't be entered in a cell is an error saying why.",
            obj(
                json!({
                    "formula": string("Formula text, with or without the leading ="),
                    "cell": string("Evaluate as if in this cell (default: active cell)"),
                    "sheet": string("Optional worksheet context for evaluation"),
                }),
                &["formula"],
            ),
            true,
        ),
        tool(
            "select",
            "Select",
            "Set the selection (what commands without a `range` param act on). Multiple areas with commas: \"A1:B2,D4\". \
             A \"Sheet2!A1\" prefix or `sheet` switches sheets.",
            obj(
                json!({
                    "range": string(RANGE),
                    "sheet": string("Optional worksheet name to switch to"),
                    "active": string("Active cell inside the selection (default: top-left of the last area)"),
                }),
                &["range"],
            ),
            false,
        ),
        tool(
            "format_range",
            "Format range",
            "Apply several formats to a range in one call: bold, italic, underline, font name/size, font color, fill color, number \
             format, horizontal alignment, wrap, borders. Colors are \"#RRGGBB\" (fontColor also \"auto\", fillColor also \"none\"). \
             numberFormat is a name (General, Number, Currency, Accounting, Comma, Percentage, Short Date, Long Date, Time, Fraction, \
             Scientific, Text) or a format code (\"#,##0.00\", \"0%\", \"yyyy-mm-dd\"). Each property runs one command; the result \
             lists them.",
            obj(
                json!({
                    "range": string(RANGE),
                    "sheet": string("Optional target worksheet name (default: active sheet)"),
                    "bold": boolean("Bold on/off"),
                    "italic": boolean("Italic on/off"),
                    "underline": boolean("Single underline on/off"),
                    "strikethrough": boolean("Strikethrough on/off"),
                    "fontName": string("Font family, e.g. \"Calibri\""),
                    "fontSize": {"type": "number", "minimum": 1, "maximum": 409, "description": "Font size in points"},
                    "fontColor": color("Text color \"#RRGGBB\" or \"auto\""),
                    "fillColor": color("Background color \"#RRGGBB\" or \"none\""),
                    "numberFormat": string("Number format name or code"),
                    "horizontalAlign": enumeration("Horizontal alignment", &["left", "center", "right", "justify"]),
                    "verticalAlign": enumeration("Vertical alignment", &["top", "middle", "bottom"]),
                    "wrapText": boolean("Wrap text on/off"),
                    "shrinkToFit": boolean("Shrink text to fit cell width on/off"),
                    "indent": int("Horizontal indent level (0..15)"),
                    "orientation": any_val("Text rotation angle (-90..90) or \"vertical\""),
                    "cellStyle": string("Built-in or custom cell style name, e.g. \"Good\", \"Heading 1\", \"Total\""),
                    "lockCell": boolean("Lock/unlock cells when sheet protection is active"),
                    "borders": {
                        "description": "A border preset name, or {preset, style?, color?}",
                        "oneOf": [
                            enumeration("Border preset", BORDER_PRESETS),
                            obj(json!({
                                "preset": enumeration("Border preset", BORDER_PRESETS),
                                "style": string("thin|medium|thick|dashed|dotted|double|hair…"),
                                "color": color("Border color \"#RRGGBB\""),
                            }), &["preset"]),
                        ],
                    },
                }),
                &["range"],
            ),
            false,
        ),
        tool(
            "insert_chart",
            "Insert chart",
            "Insert a chart from a data range (first row/column used as series names and categories, like Excel). Returns the chart id.",
            obj(
                json!({
                    "range": string("Source data range including headers, e.g. \"A1:C6\""),
                    "sheet": string("Optional target worksheet name (default: active sheet)"),
                    "type": enumeration("Chart type", CHART_TYPES),
                    "subtype": enumeration("Variant (optional)", &["clustered", "stacked", "stacked100", "markers", "stacked100Markers"]),
                    "title": string("Chart title"),
                    "at": string("Top-left anchor cell (default: right of the data)"),
                }),
                &["range", "type"],
            ),
            false,
        ),
        tool(
            "create_table",
            "Create table",
            "Format a range as an Excel table (or restyle an existing table covering that range). The first row is the header by default.",
            obj(
                json!({
                    "range": string("Range including the header row, e.g. \"A1:D20\""),
                    "sheet": string("Optional target worksheet name (default: active sheet)"),
                    "style": string("Table style, e.g. \"TableStyleMedium2\" (default), \"TableStyleLight9\""),
                    "header": boolean("First row holds headers (default true)"),
                    "name": string("Table name (default Table1, Table2…)"),
                }),
                &["range"],
            ),
            false,
        ),
        tool(
            "sort_range",
            "Sort range",
            "Sort a range by one or more columns. keys: [{\"column\":\"B\",\"order\":\"desc\"}, …] or just [\"B\"]. Without `range` the \
             current region around the selection is sorted; header detection follows Excel unless `header` is given.",
            obj(
                json!({
                    "range": string(RANGE),
                    "sheet": string("Optional target worksheet name (default: active sheet)"),
                    "keys": {
                        "type": "array",
                        "minItems": 1,
                        "description": "Sort levels, most significant first",
                        "items": {"oneOf": [
                            string("Column letter, e.g. \"B\" (ascending)"),
                            obj(json!({"column": string("Column letter, e.g. \"B\""), "order": enumeration("Sort order", &["asc", "desc"])}), &["column"]),
                        ]},
                    },
                    "header": boolean("The first row is a header (kept in place)"),
                }),
                &["keys"],
            ),
            false,
        ),
        tool(
            "filter",
            "Filter",
            "Filter rows by a column (turns on AutoFilter on the current region, or `range`, when needed). Give `values` (keep rows whose \
             cell text is one of them), `custom` ({op:\">\", value:\"10\", op2?, value2?, and?}), `top` ({count, bottom?, percent?}), or \
             clear:true to remove this column's filter.",
            obj(
                json!({
                    "column": string("Column letter, e.g. \"C\""),
                    "range": string("Data range to filter (default: the current region of the selection)"),
                    "sheet": string("Optional target worksheet name (default: active sheet)"),
                    "values": {"type": "array", "items": {"type": ["string", "number", "boolean"]}, "description": "Values to keep"},
                    "custom": {"type": "object", "description": "Custom criteria: {op: \"=\"|\"<>\"|\">\"|\">=\"|\"<\"|\"<=\"|\"beginsWith\"|\"contains\"…, value, op2?, value2?, and?: bool}"},
                    "top": {"type": "object", "description": "Top/bottom N: {count, bottom?: bool, percent?: bool}"},
                    "blanks": boolean("Also keep blank cells"),
                    "clear": boolean("Clear this column's filter"),
                }),
                &["column"],
            ),
            false,
        ),
        // ----- files -----
        tool(
            "open_workbook",
            "Open workbook",
            "Open a workbook file (.xlsx, .xlsm, .xls, .xlsb, .ods, .csv, .tsv, .txt, .json) and make it active. Excel 97-2003 .xls imports values, formulas and number formats; XLSB and ODS import worksheet data and cached formula values only; check the returned warnings.",
            obj(json!({"path": string("File path")}), &["path"]),
            false,
        ),
        tool(
            "save_workbook",
            "Save workbook",
            "Save the active workbook. The format follows the extension (.xlsx default; .csv/.tsv save the active sheet; .json; .html). \
             Without `path` saves to the workbook's current file. Check `warnings` in the result: it lists what the format could not keep.",
            obj(json!({"path": string("Destination path")}), &[]),
            false,
        ),
        tool(
            "new_workbook",
            "New workbook",
            "Create a new workbook and make it active: blank, or a built-in sample (\"budget\", \"sales\", \"grades\").",
            obj(json!({"sample": enumeration("Sample workbook", &["budget", "sales", "grades"])}), &[]),
            false,
        ),
        tool(
            "undo",
            "Undo",
            "Undo the last change(s) to the active workbook.",
            obj(json!({"steps": int("Number of steps (default 1)")}), &[]),
            false,
        ),
        tool("redo", "Redo", "Redo the last undone change(s).", obj(json!({"steps": int("Number of steps (default 1)")}), &[]), false),
        tool(
            "screenshot",
            "Screenshot",
            "Save a PNG screenshot of the GridCraft window to `path` (inside the agent folders: see agent_folders). Needs the open              window: AI agents on in ArtCraft Launcher › Settings › AI agents.",
            obj(json!({"path": string("Output PNG path")}), &["path"]),
            true,
        ),
        tool(
            "list_functions",
            "List functions",
            "List worksheet functions: name, category, signature and description. Filter with `search` (name or description) or `category`.",
            obj(
                json!({"search": string("Substring of the name or description"), "category": string("Category, e.g. \"Math & Trig\", \"Lookup & Reference\"")}),
                &[],
            ),
            true,
        ),
        // ----- full feature-domain tools (every GridCraft capability directly callable) -----
        domain_tool(
            "manage_sheets",
            "Manage sheets",
            "Add, delete, rename, activate, navigate, move, copy/duplicate, hide, unhide, or recolor worksheet tabs.",
            json!({
                "sheet": any_val("Sheet name or 0-based index (default: active sheet)"),
                "name": string("New sheet name (for add/rename)"),
                "before": int("0-based insertion position (for add)"),
                "to": int("0-based target index (for move/copy)"),
                "copy": boolean("Duplicate instead of moving (for move/copy)"),
                "color": color("Tab color \"#RRGGBB\" or \"none\" (for tab_color)"),
            }),
            false,
        ),
        domain_tool(
            "manage_rows_columns",
            "Manage rows, columns & merges",
            "Insert/delete/hide/unhide/resize/autofit rows or columns, insert/delete cells with shift, move columns, and merge/unmerge cells.",
            json!({
                "rows": string("Row range, e.g. \"2:5\""),
                "cols": string("Column range, e.g. \"B:D\""),
                "range": string(RANGE),
                "sheet": string("Optional target sheet name"),
                "count": int("Number of rows/columns to insert"),
                "shift": string("Cell shift direction: right|down|left|up|row|column"),
                "before": int("0-based target column index (for move_columns)"),
                "height": num("Row height in pixels"),
                "points": num("Row height in points"),
                "width": num("Column width in pixels"),
                "chars": num("Column width in characters"),
            }),
            false,
        ),
        domain_tool(
            "edit_range",
            "Edit range, clipboard & fill",
            "Clear (all/contents/formats/comments/hyperlinks), copy, cut, paste, paste special, insert copied cells, fill down/up/left/right/series/autofill/flash fill, move ranges, format painter, and selection stats.",
            json!({
                "range": string(RANGE),
                "at": string("Target top-left cell, e.g. \"C3\""),
                "to": string("Destination top-left cell (for move_range)"),
                "source": string("AutoFill source range, e.g. \"A1:A2\""),
                "target": string("AutoFill target range, e.g. \"A1:A10\""),
                "input": any_val("Value or formula to fill into every cell (for range_fill)"),
                "what": string("Paste special mode: all|formulas|values|formats|comments|validation|columnWidths|..."),
                "operation": string("Paste special math operation: none|add|subtract|multiply|divide"),
                "transpose": boolean("Transpose rows and columns on paste_special"),
                "mode": string("AutoFill mode: series|copy|formats|values|days|weekdays|months|years"),
                "type": string("Fill series type: linear|growth|date|autofill"),
                "direction": string("Fill series direction: columns|rows"),
                "step": num("Fill series step value"),
                "stop": num("Fill series stop value"),
                "overwrite": boolean("Allow overwriting non-empty destination cells"),
            }),
            false,
        ),
        domain_tool(
            "find_replace",
            "Find, replace & go to",
            "Search cells (find), replace text/formulas (replace), jump to a cell/range/defined name (go_to), or select special cell classes like blanks/formulas/errors/constants (go_to_special).",
            json!({
                "what": string("Text to find"),
                "with": string("Replacement text"),
                "matchCase": boolean("Case-sensitive match"),
                "wholeCell": boolean("Match entire cell contents"),
                "all": boolean("Find/replace all matches"),
                "within": string("Search scope: sheet|workbook|selection"),
                "lookIn": string("Look in: formulas|values"),
                "reference": string("Target reference or defined name (for go_to)"),
                "kind": string("Go To Special kind: blanks|constants|formulas|comments|lastCell|currentRegion|visible|conditionalFormats|dataValidation|errors|numbers|text"),
            }),
            false,
        ),
        domain_tool(
            "manage_table",
            "Manage Excel tables",
            "Style, rename, resize, toggle header/total/banded/first/last columns, set totals aggregate functions, remove duplicates, insert slicers, summarize with PivotTable, or convert a table back to a range.",
            json!({
                "table": any_val("Table name or 1-based index (default: table at selection)"),
                "sheet": string("Optional target worksheet name (default: active sheet)"),
                "range": string(RANGE),
                "name": string("New table name"),
                "style": string("Table style id, e.g. \"TableStyleMedium2\""),
                "on": boolean("Toggle option on/off"),
                "column": string("Column header name"),
                "columns": {"type": "array", "items": {"type": "string"}, "description": "Columns for remove_duplicates"},
                "function": string("Totals function: sum|average|count|countNums|max|min|stdDev|var|none"),
                "destination": string("PivotTable destination (for summarize_pivot)"),
                "header": boolean("First row holds headers"),
                "at": string("Anchor cell for table slicer"),
            }),
            false,
        ),
        domain_tool(
            "manage_chart",
            "Manage charts",
            "Configure chart properties, change type/colors/layout, add elements (title/legend/dataLabels/dataTable/trendline), edit series/categories, switch row/column, move, delete, or get chart recommendations.",
            json!({
                "chart": any_val("Chart id (default: selected/last chart)"),
                "type": string("Chart type (column|bar|line|pie|doughnut|area|scatter|...)"),
                "subtype": string("Subtype (clustered|stacked|stacked100|markers)"),
                "title": string("Chart title"),
                "range": string(RANGE),
                "categories": string("Category axis range"),
                "element": string("Chart element: title|legend|dataLabels|dataTable|gridlines|axisTitles|smooth|trendline"),
                "on": boolean("Enable/disable element"),
                "position": string("Element position: bottom|top|left|right"),
                "legend": string("Legend position: none|bottom|top|left|right"),
                "dataLabels": boolean("Show data labels"),
                "palette": string("Color palette: colorful|monochrome|accent1..accent6"),
                "color": color("Hex color \"#RRGGBB\""),
                "layout": int("Quick layout preset 1..6"),
                "sheet": string("Target or destination sheet name"),
                "at": string("Top-left anchor cell"),
                "width": num("Chart width in points"),
                "height": num("Chart height in points"),
            }),
            false,
        ),
        domain_tool(
            "manage_pivot",
            "Manage PivotTables & PivotCharts",
            "Create, list, inspect fields, add/remove/move fields, set value aggregation/showAs/format, filter, sort, group dates, expand/collapse, change layout/style/subtotals/grand totals, add calculated fields, refresh, drill down (show_details), create PivotCharts, or delete PivotTables.",
            json!({
                "pivot": any_val("PivotTable name, id, or cell reference"),
                "source": string("Source data range or table name"),
                "destination": string("\"new\" (default) or target cell like \"Sheet1!H3\""),
                "name": string("PivotTable or calculated field name"),
                "rows": {"type": "array", "description": "Row fields"},
                "columns": {"type": "array", "description": "Column fields"},
                "values": {"type": "array", "description": "Value fields"},
                "filters": {"type": "array", "description": "Report filter fields"},
                "field": string("Field name or caption"),
                "area": string("Field area: rows|columns|values|filters"),
                "from": string("Source area for move_field"),
                "to": string("Target area for move_field"),
                "func": string("Aggregate function: sum|count|average|max|min|product|countNumbers|distinctCount|stdDev|stdDevP|var|varP"),
                "formula": string("Calculated field formula, e.g. \"=Sales*0.1\""),
                "order": string("Sort order: asc|desc|none"),
                "by": string("Date grouping: years|quarters|months|days|none"),
                "mode": string("Subtotals/grand totals mode"),
                "layout": string("Report layout: compact|outline|tabular"),
                "style": string("PivotTable style id"),
                "selected": any_val("Array of item labels to keep, or null for all"),
                "type": string("PivotChart type"),
                "title": string("PivotChart title"),
                "at": string("PivotChart anchor cell"),
                "cell": string("Cell inside PivotTable (for show_details)"),
                "replace": boolean("Allow replacing destination cells"),
            }),
            false,
        ),
        domain_tool(
            "manage_slicer",
            "Manage slicers",
            "Insert a table/pivot slicer, toggle slicer values, clear/select all slicer filters, or delete a slicer.",
            json!({
                "slicer": any_val("Slicer id"),
                "table": string("Table name (for insert)"),
                "column": string("Column header name to slice"),
                "columns": int("Number of button columns"),
                "value": string("Slicer item value to toggle"),
                "multi": boolean("Multi-select toggle"),
                "at": string("Top-left anchor cell"),
                "width": num("Slicer width in points"),
                "height": num("Slicer height in points"),
            }),
            false,
        ),
        domain_tool(
            "conditional_format",
            "Conditional formatting",
            "Add conditional formatting rules (cellIs, expression, containsText, top10, aboveAverage, duplicate, unique, blanks, errors, colorScale, dataBar, iconSet), clear rules, or reorder/delete rules.",
            json!({
                "range": string(RANGE),
                "sheet": boolean("Clear all rules on the active sheet (for clear)"),
                "rule": {"type": "object", "description": "Rule definition {type, operator?, value?, value2?, formula?, text?, rank?, colors?, color?, set?, style?, preset?}"},
                "delete": int("0-based rule index to delete (for manage)"),
                "moveUp": int("0-based rule index to move up (for manage)"),
                "moveDown": int("0-based rule index to move down (for manage)"),
            }),
            false,
        ),
        tool(
            "insert_sparkline",
            "Insert sparkline",
            "Insert an in-cell sparkline chart (line, column, or winLoss) summarizing `range` inside `location`.",
            obj(
                json!({
                    "range": string("Data range for the sparkline, e.g. \"B2:M2\""),
                    "location": string("Destination cell(s), e.g. \"N2\""),
                    "type": enumeration("Sparkline type", &["line", "column", "winLoss"]),
                    "markers": boolean("Show point markers (line sparklines)"),
                    "params": params_schema(),
                }),
                &["range", "location"],
            ),
            false,
        ),
        domain_tool(
            "data_tools",
            "Data tools, validation & outline",
            "Remove duplicates, text to columns, flash fill, data validation (set/check/list/circle invalid), auto filter / filter_by / advanced filter / clear / reapply filter, row/column outline grouping, subtotals, consolidate, import CSV/JSON/table, and refresh all.",
            json!({
                "range": string(RANGE),
                "sheet": string("Optional sheet name"),
                "cell": string("Cell reference"),
                "rows": string("Row range for outline group/ungroup"),
                "cols": string("Column range for outline group/ungroup"),
                "columns": {"type": "array", "items": {"type": "string"}, "description": "Column letters (e.g. [\"A\",\"C\"])"},
                "header": boolean("First row holds headers"),
                "type": string("Validation type: any|whole|decimal|list|date|time|textLength|custom"),
                "operator": string("Validation operator: between|notBetween|equal|notEqual|greater|less|greaterOrEqual|lessOrEqual"),
                "formula1": any_val("Validation formula1/list"),
                "formula2": any_val("Validation formula2 (for between)"),
                "input": any_val("Candidate value to validate"),
                "delimiters": {"type": "array", "items": {"type": "string"}, "description": "Delimiters for text_to_columns"},
                "destination": string("Destination cell for text_to_columns/consolidate"),
                "criteria": string("Criteria range for advanced_filter"),
                "copyTo": string("Copy destination for advanced_filter"),
                "unique": boolean("Unique records only (for advanced_filter)"),
                "sources": {"type": "array", "items": {"type": "string"}, "description": "Source ranges for consolidate"},
                "function": string("Aggregate function: sum|count|average|max|min|product"),
                "groupBy": string("Group-by column letter (for subtotal)"),
                "path": string("File path (for from_text_csv/get_data)"),
                "text": string("Inline CSV/TSV/JSON text (for from_text_csv/get_data)"),
                "clear": boolean("Clear validation rule"),
                "summaryBelow": boolean("Outline summary rows below detail (outline_settings)"),
                "summaryRight": boolean("Outline summary columns right of detail (outline_settings)"),
                "by": string("Outline axis: rows|cols"),
                "level": int("Outline level (1..7)"),
            }),
            false,
        ),
        domain_tool(
            "manage_formulas",
            "Formulas, defined names & auditing",
            "Define/delete/list/create named ranges, AutoSum, recalculate workbook/sheet, set calculation options, convert text to numbers, toggle Show Formulas, trace/select precedents/dependents/errors, error checking, step evaluation, and Watch Window.",
            json!({
                "name": string("Defined name"),
                "refersTo": string("Formula/range reference, e.g. \"=Sheet1!$A$1:$A$10\""),
                "scope": string("\"Workbook\" or sheet name"),
                "comment": string("Optional comment for defined name"),
                "range": string(RANGE),
                "cell": string("Target cell"),
                "formula": string("Formula to evaluate step-by-step"),
                "function": string("AutoSum function: SUM|AVERAGE|COUNT|MAX|MIN"),
                "mode": string("Calculation mode: automatic|automaticExceptTables|manual"),
                "on": boolean("Toggle on/off"),
                "all": boolean("All levels (for select_precedents/dependents)"),
                "add": string("Cell reference to add to Watch Window"),
                "remove": string("Cell reference to remove from Watch Window"),
                "top": boolean("Create names from top row"),
                "left": boolean("Create names from left column"),
            }),
            false,
        ),
        domain_tool(
            "analyze_data",
            "Quick Analysis, What-if, Forecast, Solver & Analysis ToolPak",
            "Run Quick Analysis totals & batch sparklines (add_total, add_sparklines), Goal Seek, 1D/2D Data Tables, Scenario Manager (add/show/delete/list/summary), ETS Forecast Sheets, Optimization Solver (GRG/Simplex/Evolutionary + reports/save/load/reset), and all 19 Analysis ToolPak statistical tools (regression, ANOVA, descriptive stats, correlation, t-test, histogram, moving average, etc.).",
            json!({
                "function": string("Quick Analysis total function (sum|average|count|min|max|percentTotal|runningTotal)"),
                "direction": string("Quick Analysis axis: columns|rows"),
                "type": string("Quick Analysis sparkline type: line|column|winLoss"),
                "markers": boolean("Show markers on Quick Analysis line sparklines"),
                "set": string("Formula cell for goal_seek"),
                "to": num("Target value for goal_seek"),
                "changing": string("Changing cell(s) for goal_seek/scenario_add"),
                "range": string(RANGE),
                "rowInput": string("Row input cell for data_table"),
                "columnInput": string("Column input cell for data_table"),
                "name": string("Scenario name"),
                "values": {"type": "array", "description": "Scenario values"},
                "resultCells": string("Result cells for scenario_summary"),
                "timeline": string("Timeline range for forecast_sheet"),
                "periods": int("Forecast horizon periods"),
                "objective": string("Solver objective formula cell"),
                "goal": string("Solver goal: max|min|value"),
                "value": num("Target value when goal=value"),
                "variables": string("Solver decision variable cells"),
                "constraints": {"type": "array", "description": "Solver constraints, e.g. [\"B2:B4 >= 0\", \"B5 <= 100\"]"},
                "method": string("Solver method: grg|simplex|evolutionary"),
                "reports": {"type": "array", "items": {"type": "string"}, "description": "Solver reports: answer|sensitivity|limits"},
                "tool": string("Analysis ToolPak tool: descriptive|regression|anovaSingle|correlation|covariance|histogram|movingAverage|exponentialSmoothing|tTestPaired|tTestEqual|tTestUnequal|fTest|zTest|rankPercentile|sampling|randomNumberGeneration|fourierAnalysis|anovaTwoFactorWith|anovaTwoFactorWithout"),
                "output": string("Top-left output cell for analysis_toolpak"),
                "from": string("Saved solver model range (for solver_load_model)"),
                "overwrite": boolean("Allow overwriting non-empty output cells"),
                "labels": boolean("First row/column contains labels (analysis_toolpak)"),
                "nonNegative": boolean("Constrain variables >= 0 (solver)"),
                "confidence": num("Confidence level (forecast_sheet / analysis_toolpak)"),
                "seasonality": any_val("Forecast seasonality: \"auto\" | 0 | integer"),
                "inputY": string("Regression Y input range (analysis_toolpak)"),
                "inputX": string("Regression X input range (analysis_toolpak)"),
            }),
            false,
        ),
        domain_tool(
            "manage_review",
            "Comments, notes, protection & review",
            "Create/reply/resolve/delete threaded comments, add/show/convert notes, protect/unprotect sheets and workbook structure, check workbook statistics, check accessibility, spell check, and thesaurus.",
            json!({
                "cell": string("Target cell"),
                "range": string(RANGE),
                "sheet": string("Optional sheet name"),
                "text": string("Comment or note text"),
                "author": string("Comment/note author"),
                "resolved": boolean("Resolve/reopen comment thread"),
                "on": boolean("Toggle on/off"),
                "password": string("Optional sheet/workbook protection password"),
                "word": string("Word for dictionary/spelling/thesaurus"),
                "to": string("Replacement spelling"),
                "all": boolean("Replace all occurrences (change_spelling)"),
            }),
            false,
        ),
        domain_tool(
            "insert_object",
            "Shapes, links, controls, equations, WordArt & ink",
            "Insert and edit shapes, text boxes, pictures, hyperlinks, symbols, icons, LaTeX equations, WordArt, checkboxes, form controls (button/slider/spin button), ink strokes, and arrange/move/align/group/rotate/delete floating objects.",
            json!({
                "kind": string("Object or shape kind (rectangle|ellipse|arrow|line|textBox|chart|image|shape|slicer|equation|control)"),
                "id": int("Object/control id"),
                "ids": {"type": "array", "items": {"type": "integer"}, "description": "Object ids (for align/group)"},
                "at": string("Top-left anchor cell, e.g. \"D2\""),
                "cell": string("Target cell (for hyperlink/equation/checkbox)"),
                "range": string(RANGE),
                "text": string("Text content or link label"),
                "name": string("Icon or control name"),
                "target": string("Hyperlink target URL, mailto:, file, or Sheet2!A1"),
                "url": string("URL to open"),
                "latex": string("LaTeX math expression (for equation)"),
                "char": string("Unicode symbol character (for symbol)"),
                "style": any_val("WordArt preset name or index"),
                "path": string("Picture file path"),
                "base64": string("Inline base64 image data"),
                "width": num("Width in points"),
                "height": num("Height in points"),
                "fill": color("Fill hex color"),
                "line": color("Outline hex color"),
                "color": color("Accent/stroke hex color"),
                "link": string("Linked cell reference for form controls, e.g. \"$B$1\""),
                "min": int("Control minimum value"),
                "max": int("Control maximum value"),
                "step": int("Control step increment"),
                "value": num("Control numeric value"),
                "points": {"type": "array", "description": "Ink stroke [[x,y], ...] points"},
                "mode": string("Anchor mode: moveAndSize|moveOnly|absolute"),
                "align": string("Alignment: left|center|right|top|middle|bottom"),
                "command": string("Command id assigned to a button"),
                "macro": string("Macro name assigned to a button"),
            }),
            false,
        ),
        domain_tool(
            "configure_view",
            "View, freeze panes, zoom & windows",
            "Freeze/unfreeze panes (top row, first column, or cell), split view, zoom, toggle gridlines/headings/formula bar/zeros/RTL/tabs/ruler, switch normal/page layout/page break preview, manage custom views, status bar stats, and open/switch/arrange/close windows.",
            json!({
                "sheet": string("Optional target sheet name"),
                "cell": string("Cell for freeze_panes (e.g. \"A2\" freezes row 1)"),
                "on": boolean("Toggle view option on/off"),
                "percent": int("Zoom percentage (10..400)"),
                "save": string("Custom view name to save"),
                "show": string("Custom view name to activate"),
                "delete": string("Custom view name to delete"),
                "arrange": string("Window arrangement: tiled|horizontal|vertical|cascade"),
                "index": int("Window/workbook index"),
                "force": boolean("Force close even if unsaved"),
            }),
            false,
        ),
        domain_tool(
            "page_layout",
            "Page setup, themes & export (PDF/CSV/HTML)",
            "Configure page setup, orientation, margins, paper size, print area, print titles, headers/footers, scale-to-fit, page breaks, print gridlines/headings, sheet background, workbook themes/colors/fonts, preview printing, export PDF/CSV/HTML/bytes, and edit workbook properties.",
            json!({
                "sheet": string("Optional target sheet name"),
                "range": string(RANGE),
                "path": string("Destination file path for export/background"),
                "orientation": string("portrait|landscape"),
                "paper": string("Paper size, e.g. Letter|A4|Legal|A3"),
                "preset": string("Margin preset: normal|wide|narrow"),
                "name": string("Theme name: Craft|Slate|Meadow|Ember|Ocean|Orchid|Graphite"),
                "header": string("Header format string"),
                "footer": string("Footer format string"),
                "rows": string("Print title rows, e.g. \"1:1\""),
                "cols": string("Print title columns, e.g. \"A:A\""),
                "scale": int("Print scale percentage (10..400)"),
                "width": int("Fit width pages (0 = auto)"),
                "height": int("Fit height pages (0 = auto)"),
                "fitToPage": boolean("Fit sheet to page"),
                "fitWidth": int("Page setup fit width pages"),
                "fitHeight": int("Page setup fit height pages"),
                "on": boolean("Toggle print gridlines/headings"),
                "clear": boolean("Clear print area or background"),
                "format": string("save_bytes format: xlsx|csv|tsv|json|html"),
                "sheets": string("Export sheets scope: active|all"),
                "title": string("Workbook title property"),
                "author": string("Workbook author property"),
            }),
            false,
        ),
        domain_tool(
            "run_automation",
            "Python cells, macros, scripts & undo history",
            "Set/configure Python-in-Excel cells, list/get/save/run/check/delete/rename/record/debug macros, list/create/run/delete/record/trust Automate command scripts, stop running actions, and inspect undo/redo history.",
            json!({
                "cell": string("Target cell (for python_set/python_output)"),
                "code": string("Python source code (for python_set)"),
                "output": any_val("Python output mode (\"value\"|\"object\") or macro output anchor cell"),
                "mode": string("Python output mode: value|object"),
                "name": string("Macro or script name"),
                "to": string("New name (for macro_rename)"),
                "macro": {"type": "object", "description": "Full macro definition (for macro_save)"},
                "inputs": any_val("Macro inputs map or range reference"),
                "commands": {"type": "array", "description": "Script command list [{command, params}]"},
                "stop": boolean("Stop recording"),
                "cancel": boolean("Cancel recording without saving"),
                "trusted": boolean("Trust workbook scripts"),
                "replace": boolean("Overwrite existing macro"),
                "approve": boolean("Approve macro execution"),
                "overwrite": boolean("Overwrite conflicting cells"),
            }),
            false,
        ),
        tool(
            "ui_control",
            "Desktop UI control",
            "Invoke desktop UI-only actions on a running GridCraft window (`--connect 7979`): ui.inspect, ui.ribbon {tab}, ui.set {dark,formulaBar,ribbonCollapsed,animations,interfaceScale}, ui.backstage {page}, ui.pythonMode {on}, ui.object.select {id,kind}, ui.message.dismiss, app.language.set {language}, app.language.english, app.language.japanese, engine.journal.",
            obj(
                json!({
                    "method": enumeration(
                        "Allowed UI/diagnostic control method",
                        &[
                            "ui.inspect",
                            "ui.ribbon",
                            "ui.set",
                            "ui.backstage",
                            "ui.pythonMode",
                            "ui.object.select",
                            "ui.message.dismiss",
                            "app.language.set",
                            "app.language.english",
                            "app.language.japanese",
                            "engine.journal",
                        ],
                    ),
                    "params": params_schema(),
                }),
                &["method"],
            ),
            false,
        ),
        tool(craft_control::agents::FOLDERS_TOOL, "Agent folders", craft_control::agents::FOLDERS_TOOL_DESCRIPTION, obj(json!({}), &[]), true),
    ]
}

// ---------- argument validation ----------

fn type_matches(t: &str, v: &Value) -> bool {
    match t {
        "string" => v.is_string(),
        "number" => v.is_number(),
        "integer" => v.is_u64() || v.is_i64(),
        "boolean" => v.is_boolean(),
        "array" => v.is_array(),
        "object" => v.is_object(),
        "null" => v.is_null(),
        _ => true,
    }
}

/// Checks a value against a (sub)schema: `type`, `enum`, `oneOf`, array `items`, and for objects the required and known properties.
fn schema_matches(schema: &Value, v: &Value) -> bool {
    if let Some(t) = schema["type"].as_str()
        && !type_matches(t, v)
    {
        return false;
    }
    if let Some(allowed) = schema["enum"].as_array()
        && !allowed.contains(v)
    {
        return false;
    }
    if let Some(alts) = schema["oneOf"].as_array()
        && !alts.iter().any(|alt| schema_matches(alt, v))
    {
        return false;
    }
    if let Some(xs) = v.as_array()
        && !xs.iter().all(|x| schema_matches(&schema["items"], x))
    {
        return false;
    }
    if let Some(o) = v.as_object() {
        if schema["required"].as_array().into_iter().flatten().filter_map(Value::as_str).any(|r| o.get(r).is_none_or(Value::is_null)) {
            return false;
        }
        if let Some(props) = schema["properties"].as_object() {
            return o.iter().all(|(k, x)| props.get(k).is_some_and(|ps| x.is_null() || schema_matches(ps, x)));
        }
    }
    true
}

/// Validates `args` against the tool's schema: unknown tool, missing required properties,
/// top-level type mismatches and values matching none of a `oneOf` are JSON-RPC "invalid params" errors.
pub(crate) fn check_arguments(name: &str, args: &Value) -> Result<(), String> {
    let defs = tool_definitions();
    let def = defs.iter().find(|d| d["name"] == name).ok_or_else(|| format!("unknown tool `{name}`"))?;
    let schema = &def["inputSchema"];
    let Some(a) = args.as_object() else { return Err("tool arguments must be an object".into()) };
    for r in schema["required"].as_array().into_iter().flatten().filter_map(Value::as_str) {
        if a.get(r).is_none_or(Value::is_null) {
            return Err(format!("{name}: missing required argument `{r}`"));
        }
    }
    let props = schema["properties"].as_object();
    let allow_extra = schema.get("additionalProperties").and_then(Value::as_bool).unwrap_or(false);
    for (k, v) in a {
        let Some(p) = props.and_then(|p| p.get(k)) else {
            if allow_extra {
                continue;
            }
            return Err(format!("{name}: unknown argument `{k}`"));
        };
        let ok = match &p["type"] {
            Value::String(t) => type_matches(t, v),
            Value::Array(ts) => ts.iter().filter_map(Value::as_str).any(|t| type_matches(t, v)),
            _ => true,
        };
        if !ok {
            return Err(format!("{name}: argument `{k}` must be of type {}", p["type"]));
        }
        if let Some(allowed) = p["enum"].as_array()
            && !allowed.contains(v)
        {
            return Err(format!("{name}: `{k}` must be one of {}", Value::Array(allowed.clone())));
        }
        if (p["oneOf"].is_array() || p["items"]["oneOf"].is_array()) && !schema_matches(p, v) {
            return Err(format!("{name}: argument `{k}` does not match the schema: {}", p["description"]));
        }
    }
    Ok(())
}

// ---------- implementations ----------

type Args = Map<String, Value>;

fn req_str<'a>(a: &'a Args, k: &str) -> Result<&'a str, String> {
    a.get(k).and_then(Value::as_str).ok_or_else(|| format!("missing string argument `{k}`"))
}

fn exec(b: &mut dyn Backend, cmd: &str, params: Value) -> Result<Value, String> {
    b.call("engine.execute", json!({"command": cmd, "params": params}))
}

/// Copies the listed keys (when present and non-null) into a params object.
fn pick(a: &Args, keys: &[&str]) -> Value {
    Value::Object(keys.iter().filter_map(|k| a.get(*k).filter(|v| !v.is_null()).map(|v| (k.to_string(), v.clone()))).collect())
}

fn resolve_cmd_name(raw: &str) -> &str {
    let trimmed = raw.trim();
    if gridcraft_engine::find_command(trimmed).is_some() {
        return trimmed;
    }
    gridcraft_engine::resolve_command_alias(trimmed).unwrap_or(trimmed)
}

fn format_range(b: &mut dyn Backend, a: &Args) -> Result<Value, String> {
    let range = req_str(a, "range")?;
    let mut steps: Vec<(&str, Value)> = Vec::new();
    let r = json!(range);
    if let Some(v) = a.get("bold").and_then(Value::as_bool) {
        steps.push(("home.bold", json!({"range": r, "on": v})));
    }
    if let Some(v) = a.get("italic").and_then(Value::as_bool) {
        steps.push(("home.italic", json!({"range": r, "on": v})));
    }
    if let Some(v) = a.get("underline").and_then(Value::as_bool) {
        steps.push(("home.underline", json!({"range": r, "on": v})));
    }
    if let Some(v) = a.get("strikethrough").and_then(Value::as_bool) {
        steps.push(("home.strikethrough", json!({"range": r, "on": v})));
    }
    if let Some(v) = a.get("fontName").and_then(Value::as_str) {
        steps.push(("home.fontName", json!({"range": r, "name": v})));
    }
    if let Some(v) = a.get("fontSize").and_then(Value::as_f64) {
        steps.push(("home.fontSize", json!({"range": r, "size": v})));
    }
    if let Some(v) = a.get("fontColor").and_then(Value::as_str) {
        steps.push(("home.fontColor", json!({"range": r, "color": v})));
    }
    if let Some(v) = a.get("fillColor").and_then(Value::as_str) {
        steps.push(("home.fillColor", json!({"range": r, "color": v})));
    }
    if let Some(v) = a.get("numberFormat").and_then(Value::as_str) {
        steps.push(("home.numberFormat", json!({"range": r, "format": v})));
    }
    if let Some(v) = a.get("horizontalAlign").and_then(Value::as_str) {
        let id = match v {
            "left" => "home.alignLeft",
            "center" => "home.alignCenter",
            "right" => "home.alignRight",
            "justify" => "home.justify",
            other => return Err(format!("horizontalAlign `{other}` must be left, center, right or justify")),
        };
        steps.push((id, json!({"range": r})));
    }
    if let Some(v) = a.get("verticalAlign").and_then(Value::as_str) {
        let id = match v {
            "top" => "home.alignTop",
            "middle" => "home.alignMiddle",
            "bottom" => "home.alignBottom",
            other => return Err(format!("verticalAlign `{other}` must be top, middle or bottom")),
        };
        steps.push((id, json!({"range": r})));
    }
    if let Some(v) = a.get("wrapText").and_then(Value::as_bool) {
        steps.push(("home.wrapText", json!({"range": r, "on": v})));
    }
    if let Some(v) = a.get("shrinkToFit").and_then(Value::as_bool) {
        steps.push(("home.shrinkToFit", json!({"range": r, "on": v})));
    }
    if let Some(v) = a.get("indent").and_then(Value::as_u64) {
        steps.push(("home.formatCells", json!({"range": r, "style": {"align": {"indent": v.min(15)}}})));
    }
    if let Some(v) = a.get("orientation").filter(|v| !v.is_null()) {
        steps.push(("home.orientation", json!({"range": r, "angle": v})));
    }
    if let Some(v) = a.get("cellStyle").and_then(Value::as_str) {
        steps.push(("home.cellStyle", json!({"range": r, "name": v})));
    }
    if let Some(v) = a.get("lockCell").and_then(Value::as_bool) {
        steps.push(("home.lockCell", json!({"range": r, "on": v})));
    }
    match a.get("borders") {
        None | Some(Value::Null) => {}
        Some(Value::String(preset)) => steps.push(("home.borders", json!({"range": r, "preset": preset}))),
        Some(Value::Object(o)) => {
            let mut p = Value::Object(o.clone());
            p["range"] = r.clone();
            steps.push(("home.borders", p));
        }
        Some(_) => return Err("`borders` must be a preset name or {preset, style?, color?}".into()),
    }
    if steps.is_empty() {
        return Err("nothing to apply: give at least one of bold, italic, underline, strikethrough, fontName, fontSize, fontColor, fillColor, numberFormat, horizontalAlign, verticalAlign, wrapText, shrinkToFit, indent, orientation, cellStyle, lockCell, borders".into());
    }
    let mut applied = Vec::new();
    let sheet = a.get("sheet").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty());
    for (id, mut p) in steps {
        if let Some(sh) = sheet
            && let Some(obj) = p.as_object_mut()
            && gridcraft_engine::core::split_sheet(range).0.is_none()
        {
            obj.entry("sheet").or_insert_with(|| json!(sh));
        }
        exec(b, id, p).map_err(|e| format!("{id}: {e} (applied before the failure: {applied:?})"))?;
        applied.push(id);
    }
    Ok(json!({"range": range, "applied": applied}))
}

fn execute_commands(b: &mut dyn Backend, a: &Args) -> Result<Value, String> {
    let items = a.get("commands").and_then(Value::as_array).ok_or("missing `commands` array")?;
    if items.len() > 200 {
        return Err("too many commands in one batch (max 200)".into());
    }
    let stop_on_error = a.get("stopOnError").and_then(Value::as_bool).unwrap_or(false);
    let mut results = Vec::with_capacity(items.len());
    let mut failed = 0usize;
    for (index, item) in items.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            failed += 1;
            results.push(json!({"index": index, "ok": false, "error": "entry must be an object"}));
            if stop_on_error {
                break;
            }
            continue;
        };
        let raw = obj.get("command").and_then(Value::as_str).unwrap_or("");
        let resolved = resolve_cmd_name(raw);
        let p = match obj.get("params") {
            None | Some(Value::Null) => json!({}),
            Some(v @ Value::Object(_)) => v.clone(),
            Some(_) => {
                failed += 1;
                results.push(json!({"index": index, "command": resolved, "ok": false, "error": "`params` must be an object"}));
                if stop_on_error {
                    break;
                }
                continue;
            }
        };
        match exec(b, resolved, p) {
            Ok(v) => results.push(json!({"index": index, "command": resolved, "ok": true, "result": v})),
            Err(e) => {
                failed += 1;
                results.push(json!({"index": index, "command": resolved, "ok": false, "error": e}));
                if stop_on_error {
                    break;
                }
            }
        }
    }
    Ok(json!({"ran": results.len(), "failed": failed, "results": results}))
}

fn describe_command(b: &mut dyn Backend, a: &Args) -> Result<Value, String> {
    let raw = req_str(a, "command")?;
    let resolved = resolve_cmd_name(raw);
    let all = b.call("engine.commands", json!({}))?;
    let hit = all
        .as_array()
        .and_then(|arr| arr.iter().find(|c| c.get("id").and_then(Value::as_str).is_some_and(|id| id.eq_ignore_ascii_case(resolved))))
        .cloned();
    match hit {
        Some(v) => Ok(v),
        None => Err(format!("unknown command `{raw}`")),
    }
}

fn ui_control(b: &mut dyn Backend, a: &Args) -> Result<Value, String> {
    let method = req_str(a, "method")?;
    let p = match a.get("params") {
        None | Some(Value::Null) => json!({}),
        Some(v @ Value::Object(_)) => v.clone(),
        Some(_) => return Err("`params` must be an object".into()),
    };
    if method != "engine.journal" && !b.has_ui() {
        return Err(NO_UI.into());
    }
    b.call(method, p)
}

fn sort_range(b: &mut dyn Backend, a: &Args) -> Result<Value, String> {
    let keys = a.get("keys").and_then(Value::as_array).ok_or("`keys` must be an array")?;
    if keys.is_empty() {
        return Err("`keys` needs at least one sort level".into());
    }
    let mut norm = Vec::with_capacity(keys.len());
    for k in keys {
        norm.push(match k {
            Value::String(c) => {
                // "B" or "B desc"
                let mut it = c.split_whitespace();
                let col = it.next().unwrap_or_default();
                let order = match it.next().map(str::to_ascii_lowercase).as_deref() {
                    Some("desc" | "descending") => "desc",
                    _ => "asc",
                };
                json!({"column": col, "order": order})
            }
            Value::Object(o) => {
                let mut o = o.clone();
                o.entry("order").or_insert(json!("asc"));
                Value::Object(o)
            }
            _ => return Err("each sort key is a column letter or {column, order}".into()),
        });
    }
    let mut p = pick(a, &["range", "sheet", "header"]);
    p["keys"] = Value::Array(norm);
    exec(b, "data.sort", p)
}

fn filter(b: &mut dyn Backend, a: &Args) -> Result<Value, String> {
    if a.get("sheet").and_then(Value::as_str).is_some_and(|s| !s.trim().is_empty()) {
        return exec(b, "data.filterBy", pick(a, &["range", "sheet", "column", "values", "custom", "top", "blanks", "clear"]));
    }
    if let Some(r) = a.get("range").and_then(Value::as_str) {
        exec(b, "selection.set", json!({"range": r}))?;
    }
    exec(b, "data.filterBy", pick(a, &["column", "values", "custom", "top", "blanks", "clear"]))
}

fn save_workbook(b: &mut dyn Backend, a: &Args) -> Result<Value, String> {
    if a.get("path").and_then(Value::as_str).is_none() {
        let info = b.call("document.inspect", json!({}))?;
        if info.get("path").is_none_or(Value::is_null) {
            return Err("this workbook has never been saved: pass `path` (e.g. \"/tmp/book.xlsx\")".into());
        }
    }
    exec(b, "file.save", pick(a, &["path"]))
}

fn screenshot(b: &mut dyn Backend, a: &Args) -> Result<Value, String> {
    if !b.has_ui() {
        return Err(NO_UI.into());
    }
    b.call("ui.screenshot", json!({"path": req_str(a, "path")?}))
}

fn dispatch(b: &mut dyn Backend, name: &str, a: &Args) -> Result<Value, String> {
    match name {
        "execute_command" => {
            let cmd = resolve_cmd_name(req_str(a, "command")?);
            let p = match a.get("params") {
                None | Some(Value::Null) => json!({}),
                Some(v @ Value::Object(_)) => v.clone(),
                Some(_) => return Err("`params` must be an object".into()),
            };
            exec(b, cmd, p)
        }
        "execute_commands" => execute_commands(b, a),
        "describe_command" => describe_command(b, a),
        "list_commands" => b.call("engine.commands", pick(a, &["search"])),
        "list_windows" => exec(b, "window.list", json!({})),
        "inspect_workbook" => b.call("document.inspect", json!({})),
        "read_range" => b.call("sheet.read", pick(a, &["range", "sheet", "formulas", "formatted"])),
        "write_range" => exec(b, "range.setValues", pick(a, &["range", "sheet", "values", "parse"])),
        "set_cell" => exec(b, "cell.set", pick(a, &["cell", "sheet", "input"])),
        "get_cell" => exec(b, "cell.get", pick(a, &["cell", "sheet"])),
        "evaluate_formula" => {
            let f = req_str(a, "formula")?;
            let formula = if f.starts_with('=') { f.to_string() } else { format!("={f}") };
            let mut p = pick(a, &["cell"]);
            if let Some(sh) = a.get("sheet").and_then(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) {
                let raw_cell = p.get("cell").and_then(Value::as_str).unwrap_or("A1");
                if gridcraft_engine::core::split_sheet(raw_cell).0.is_none() {
                    let qsh = gridcraft_engine::formula::quote_sheet(sh);
                    p["cell"] = json!(format!("{qsh}!{raw_cell}"));
                }
            }
            p["formula"] = json!(formula);
            let v = exec(b, "formulas.evaluate", p)?;
            Ok(json!({"formula": formula, "result": v}))
        }
        "select" => exec(b, "selection.set", pick(a, &["range", "sheet", "active"])),
        "format_range" => format_range(b, a),
        "insert_chart" => exec(b, "insert.chart", pick(a, &["range", "sheet", "type", "subtype", "title", "at"])),
        "create_table" => {
            let p = pick(a, &["range", "sheet", "style", "header", "name"]);
            match exec(b, "insert.table", p.clone()) {
                Ok(v) => Ok(v),
                Err(e) if e.contains("overlap") && a.get("style").is_some() && a.get("header").and_then(Value::as_bool) != Some(false) => {
                    exec(b, "home.formatAsTable", p)
                }
                Err(e) => Err(e),
            }
        }
        "sort_range" => sort_range(b, a),
        "filter" => filter(b, a),
        "open_workbook" => exec(b, "file.open", pick(a, &["path"])),
        "save_workbook" => save_workbook(b, a),
        "new_workbook" => exec(b, "file.new", pick(a, &["sample"])),
        "undo" => exec(b, "edit.undo", pick(a, &["steps"])),
        "redo" => exec(b, "edit.redo", pick(a, &["steps"])),
        "screenshot" => screenshot(b, a),
        "list_functions" => exec(b, "formulas.functions", pick(a, &["search", "category"])),
        "ui_control" => ui_control(b, a),
        "manage_sheets"
        | "manage_rows_columns"
        | "edit_range"
        | "find_replace"
        | "manage_table"
        | "manage_chart"
        | "manage_pivot"
        | "manage_slicer"
        | "conditional_format"
        | "insert_sparkline"
        | "data_tools"
        | "manage_formulas"
        | "analyze_data"
        | "manage_review"
        | "insert_object"
        | "configure_view"
        | "page_layout"
        | "run_automation" => {
            let (cmd, params) = gridcraft_engine::resolve_domain_action(name, a)?;
            exec(b, cmd, params)
        }
        craft_control::agents::FOLDERS_TOOL => b.call(crate::agents::FOLDERS_METHOD, json!({})),
        other => Err(format!("unknown tool `{other}`")),
    }
}

/// Sends every engine call of one tool to the window its `window`/`doc` argument names.
struct Targeted<'a> {
    inner: &'a mut dyn Backend,
    target: Map<String, Value>,
}

impl Backend for Targeted<'_> {
    fn call(&mut self, method: &str, params: Value) -> Result<Value, String> {
        let envelope = if method == "engine.execute" {
            params
        } else if gridcraft_engine::find_command(method).is_some() {
            json!({"command": method, "params": params})
        } else {
            return self.inner.call(method, params);
        };
        let mut envelope = envelope;
        if let Some(o) = envelope.as_object_mut() {
            o.extend(self.target.clone());
        }
        self.inner.call("engine.execute", envelope)
    }
    fn has_ui(&self) -> bool {
        self.inner.has_ui()
    }
    fn describe(&self) -> String {
        self.inner.describe()
    }
}

/// Runs one tool. Failures become `isError` results with a readable message.
pub fn call_tool(b: &mut dyn Backend, name: &str, args: &Value) -> ToolResult {
    let empty = Map::new();
    let a = match args {
        Value::Object(o) => o,
        Value::Null => &empty,
        _ => return ToolResult::error("tool arguments must be a JSON object"),
    };
    let target: Map<String, Value> =
        ["window", "doc"].iter().filter_map(|k| a.get(*k).filter(|v| !v.is_null()).map(|v| (k.to_string(), v.clone()))).collect();
    let r =
        if target.is_empty() || UNTARGETED.contains(&name) { dispatch(b, name, a) } else { dispatch(&mut Targeted { inner: b, target }, name, a) };
    match r {
        Ok(v) => ToolResult::json(&v),
        Err(e) => ToolResult::error(format!("{name}: {e}")),
    }
}
