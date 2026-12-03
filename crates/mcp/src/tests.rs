#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::io::{BufRead, BufReader, Write};

use serde_json::{Value, json};

use crate::{Backend, Headless, PROTOCOL_VERSION, Remote, Server, control_addr, tool_definitions};

fn server() -> Server {
    Server::new(Box::new(Headless::new()))
}

fn rpc(s: &mut Server, id: u64, method: &str, params: Value) -> Value {
    let line = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}).to_string();
    let reply = s.handle_line(&line).expect("reply");
    let v: Value = serde_json::from_str(&reply).expect("reply is JSON");
    assert_eq!(v["jsonrpc"], "2.0");
    assert_eq!(v["id"], id);
    v
}

fn call(s: &mut Server, name: &str, args: Value) -> Value {
    let v = rpc(s, 99, "tools/call", json!({"name": name, "arguments": args}));
    assert!(v.get("error").is_none(), "{v}");
    v["result"].clone()
}

fn text_of(result: &Value) -> String {
    result["content"].as_array().unwrap().iter().filter(|c| c["type"] == "text").map(|c| c["text"].as_str().unwrap().to_string()).collect()
}

/// Call a tool that must succeed; returns its JSON payload.
fn ok(s: &mut Server, name: &str, args: Value) -> Value {
    let r = call(s, name, args);
    assert_eq!(r["isError"], false, "{name}: {r}");
    serde_json::from_str(&text_of(&r)).unwrap_or(Value::Null)
}

/// Call a tool that must fail; returns its message.
fn fails(s: &mut Server, name: &str, args: Value) -> String {
    let r = call(s, name, args);
    assert_eq!(r["isError"], true, "{name} should fail: {r}");
    text_of(&r)
}

fn err_code(v: &Value) -> i64 {
    v["error"]["code"].as_i64().unwrap_or_else(|| panic!("expected an error: {v}"))
}

fn tmp(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("gridcraft-mcp-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

// ---------- protocol ----------

#[test]
fn initialize_and_version_negotiation() {
    let mut s = server();
    let v =
        rpc(&mut s, 1, "initialize", json!({"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}));
    let r = &v["result"];
    assert_eq!(r["protocolVersion"], PROTOCOL_VERSION);
    assert_eq!(r["serverInfo"]["name"], "gridcraft");
    assert!(r["capabilities"]["tools"].is_object());
    assert!(r["capabilities"]["resources"].is_object());
    assert!(r["instructions"].as_str().unwrap().contains("headless"));
    // Older supported version is echoed back; unknown versions get ours.
    let v = rpc(&mut s, 2, "initialize", json!({"protocolVersion": "2024-11-05"}));
    assert_eq!(v["result"]["protocolVersion"], "2024-11-05");
    let v = rpc(&mut s, 3, "initialize", json!({"protocolVersion": "1999-01-01"}));
    assert_eq!(v["result"]["protocolVersion"], PROTOCOL_VERSION);
    assert!(!s.is_initialized());
    assert_eq!(s.handle_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#), None);
    assert!(s.is_initialized());
    assert_eq!(rpc(&mut s, 4, "ping", json!({}))["result"], json!({}));
    assert_eq!(rpc(&mut s, 5, "prompts/list", json!({}))["result"]["prompts"], json!([]));
}

#[test]
fn tools_list_has_schemas() {
    let mut s = server();
    let v = rpc(&mut s, 1, "tools/list", json!({}));
    let tools = v["result"]["tools"].as_array().unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
    for want in [
        "execute_command",
        "list_commands",
        "inspect_workbook",
        "read_range",
        "write_range",
        "set_cell",
        "get_cell",
        "evaluate_formula",
        "select",
        "format_range",
        "insert_chart",
        "create_table",
        "sort_range",
        "filter",
        "open_workbook",
        "save_workbook",
        "new_workbook",
        "undo",
        "redo",
        "screenshot",
        "list_functions",
        "list_windows",
    ] {
        assert!(names.contains(&want), "missing tool {want}");
    }
    for t in tools {
        assert_eq!(t["inputSchema"]["type"], "object", "{t}");
        assert!(t["description"].as_str().unwrap().len() > 20, "{t}");
        let name = t["name"].as_str().unwrap();
        assert!(name.chars().all(|c| c.is_ascii_lowercase() || c == '_'), "{name} is not snake_case");
        for r in t["inputSchema"]["required"].as_array().into_iter().flatten() {
            assert!(t["inputSchema"]["properties"].get(r.as_str().unwrap()).is_some(), "{name}: required {r} not in properties");
        }
    }
    assert_eq!(tools.len(), tool_definitions().len());
}

#[test]
fn malformed_input_never_panics() {
    let mut s = server();
    assert_eq!(s.handle_line("   "), None);
    let parse = |s: &mut Server, l: &str| -> Value { serde_json::from_str(&s.handle_line(l).unwrap()).unwrap() };
    assert_eq!(err_code(&parse(&mut s, "{not json")), -32700);
    assert_eq!(err_code(&parse(&mut s, "\"just a string\"")), -32600);
    assert_eq!(err_code(&parse(&mut s, "[]")), -32600);
    assert_eq!(err_code(&parse(&mut s, r#"{"jsonrpc":"2.0","id":1}"#)), -32600);
    assert_eq!(err_code(&parse(&mut s, r#"{"jsonrpc":"2.0","id":{"x":1},"method":"ping"}"#)), -32600);
    assert_eq!(err_code(&parse(&mut s, r#"{"jsonrpc":"2.0","id":1,"method":"ping","params":[1,2]}"#)), -32602);
    // Unknown method.
    assert_eq!(err_code(&rpc(&mut s, 1, "nope/nothing", json!({}))), -32601);
    // Bad tools/call params.
    assert_eq!(err_code(&rpc(&mut s, 2, "tools/call", json!({}))), -32602);
    assert_eq!(err_code(&rpc(&mut s, 3, "tools/call", json!({"name": "no_such_tool"}))), -32602);
    assert_eq!(err_code(&rpc(&mut s, 4, "tools/call", json!({"name": "set_cell", "arguments": "x"}))), -32602);
    assert_eq!(err_code(&rpc(&mut s, 5, "tools/call", json!({"name": "set_cell", "arguments": {"cell": "A1"}}))), -32602);
    assert_eq!(err_code(&rpc(&mut s, 6, "tools/call", json!({"name": "set_cell", "arguments": {"cell": 5, "input": "x"}}))), -32602);
    assert_eq!(err_code(&rpc(&mut s, 7, "tools/call", json!({"name": "insert_chart", "arguments": {"range": "A1", "type": "piechart"}}))), -32602);
    assert_eq!(err_code(&rpc(&mut s, 8, "tools/call", json!({"name": "get_cell", "arguments": {"cell": "A1", "bogus": 1}}))), -32602);
    assert_eq!(err_code(&rpc(&mut s, 9, "resources/read", json!({}))), -32602);
    assert_eq!(err_code(&rpc(&mut s, 10, "resources/read", json!({"uri": "gridcraft://nope"}))), -32002);
    // Responses and unknown notifications are ignored.
    assert_eq!(s.handle_line(r#"{"jsonrpc":"2.0","id":7,"result":{}}"#), None);
    assert_eq!(s.handle_line(r#"{"jsonrpc":"2.0","method":"notifications/whatever"}"#), None);
    // A batch still gets answers.
    let v = parse(&mut s, r#"[{"jsonrpc":"2.0","id":1,"method":"ping"},{"jsonrpc":"2.0","method":"notifications/initialized"}]"#);
    assert_eq!(v.as_array().unwrap().len(), 1);
    // Tool-level errors are isError results, not protocol errors.
    assert!(fails(&mut s, "set_cell", json!({"cell": "not a cell!!", "input": "1"})).contains("set_cell"));
    assert!(fails(&mut s, "execute_command", json!({"command": "no.such.command"})).contains("unknown command"));
    fails(&mut s, "read_range", json!({"range": "ZZZZZZZZ99999999999"}));
    fails(&mut s, "format_range", json!({"range": "A1"}));
    fails(&mut s, "sort_range", json!({"keys": []}));
    fails(&mut s, "open_workbook", json!({"path": "/definitely/not/here.xlsx"}));
    fails(&mut s, "save_workbook", json!({}));
    assert!(fails(&mut s, "screenshot", json!({"path": "/tmp/x.png"})).contains("no UI in headless mode"));
}

#[test]
fn every_tool_survives_hostile_arguments() {
    let hostile = [json!({}), json!({"range": "A1:XFD1048576"}), json!({"range": "", "cell": "", "path": "", "formula": "", "command": ""})];
    for t in tool_definitions() {
        let name = t["name"].as_str().unwrap();
        for args in &hostile {
            let mut s = server();
            // Either a protocol error or a tool result; never a panic.
            let _ =
                s.handle_line(&json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}}).to_string());
        }
    }
}

#[test]
fn resources() {
    let mut s = server();
    let v = rpc(&mut s, 1, "resources/list", json!({}));
    let uris: Vec<&str> = v["result"]["resources"].as_array().unwrap().iter().map(|r| r["uri"].as_str().unwrap()).collect();
    assert_eq!(uris, ["gridcraft://workbook", "gridcraft://commands", "gridcraft://functions"]);
    for uri in uris {
        let v = rpc(&mut s, 2, "resources/read", json!({"uri": uri}));
        let text = v["result"]["contents"][0]["text"].as_str().unwrap();
        let parsed: Value = serde_json::from_str(text).unwrap();
        assert!(!parsed.is_null(), "{uri}");
    }
    let v = rpc(&mut s, 3, "resources/read", json!({"uri": "gridcraft://functions"}));
    assert!(v["result"]["contents"][0]["text"].as_str().unwrap().contains("VLOOKUP"));
}

#[test]
fn basic_tools() {
    let mut s = server();
    let cmds = ok(&mut s, "list_commands", json!({"search": "bold"}));
    assert!(cmds.as_array().unwrap().iter().any(|c| c["id"] == "home.bold"));
    let all = ok(&mut s, "list_commands", json!({}));
    assert!(all.as_array().unwrap().len() > 100);
    let f = ok(&mut s, "list_functions", json!({"search": "vlookup"}));
    assert!(f.as_array().unwrap().iter().any(|x| x["name"] == "VLOOKUP"));
    assert_eq!(ok(&mut s, "evaluate_formula", json!({"formula": "SUM(1,2,3)"}))["result"], json!(6.0));
    ok(&mut s, "set_cell", json!({"cell": "A1", "input": "5"}));
    // #697: a number for `input` is entered, not rejected or cleared.
    ok(&mut s, "set_cell", json!({"cell": "B1", "input": 42.5}));
    assert_eq!(ok(&mut s, "get_cell", json!({"cell": "B1"}))["value"], json!(42.5));
    ok(&mut s, "execute_command", json!({"command": "cell.set", "params": {"cell": "A2", "input": "=A1*2"}}));
    assert_eq!(ok(&mut s, "get_cell", json!({"cell": "A2"}))["value"], json!(10.0));
    assert_eq!(ok(&mut s, "evaluate_formula", json!({"formula": "=A1+A2", "cell": "C1"}))["result"], json!(15.0));
    ok(&mut s, "undo", json!({}));
    assert_eq!(ok(&mut s, "get_cell", json!({"cell": "A2"}))["value"], Value::Null);
    ok(&mut s, "redo", json!({}));
    assert_eq!(ok(&mut s, "get_cell", json!({"cell": "A2"}))["value"], json!(10.0));
    ok(&mut s, "select", json!({"range": "A1:A2"}));
    assert_eq!(ok(&mut s, "inspect_workbook", json!({}))["selection"], "A1:A2");
    ok(&mut s, "new_workbook", json!({"sample": "sales"}));
    let info = ok(&mut s, "inspect_workbook", json!({}));
    assert!(info["sheets"][0]["cells"].as_u64().unwrap() > 10, "{info}");
}

#[test]
fn sort_and_filter() {
    let mut s = server();
    ok(&mut s, "write_range", json!({"range": "A1", "values": [["Name", "Score"], ["b", 2], ["c", 3], ["a", 1]]}));
    ok(&mut s, "sort_range", json!({"range": "A1:B4", "keys": [{"column": "B", "order": "desc"}], "header": true}));
    let v = ok(&mut s, "read_range", json!({"range": "A2:A4"}));
    assert_eq!(v["values"], json!([["c"], ["b"], ["a"]]));
    ok(&mut s, "sort_range", json!({"range": "A1:B4", "keys": ["A"], "header": true}));
    let v = ok(&mut s, "read_range", json!({"range": "A2:A4"}));
    assert_eq!(v["values"], json!([["a"], ["b"], ["c"]]));
    ok(&mut s, "filter", json!({"range": "A1:B4", "column": "A", "values": ["a", "c"]}));
    let info = ok(&mut s, "inspect_workbook", json!({}));
    assert_eq!(info["sheets"][0]["autofilter"], "A1:B4");
}

#[test]
fn save_and_open_roundtrip() {
    let mut s = server();
    ok(&mut s, "write_range", json!({"range": "B2", "values": [[1, 2], [3, "=SUM(B2:C2)+B3"]]}));
    let path = tmp("roundtrip.xlsx");
    let p = path.to_string_lossy().to_string();
    ok(&mut s, "save_workbook", json!({"path": p}));
    ok(&mut s, "save_workbook", json!({}));
    ok(&mut s, "new_workbook", json!({}));
    ok(&mut s, "open_workbook", json!({"path": p}));
    let v = ok(&mut s, "read_range", json!({"range": "B2:C3", "formulas": true}));
    assert_eq!(v["values"], json!([[1.0, 2.0], [3.0, "=SUM(B2:C2)+B3"]]));
    let v = ok(&mut s, "read_range", json!({"range": "C3"}));
    assert_eq!(v["values"], json!([[6.0]]));
    let _ = std::fs::remove_file(path);
}

/// #2255: `parse: false` on `write_range` stores strings as the text they are, so a dd.mm.yyyy
/// date or a thousands separator survives, and the result names the strings the default read.
#[test]
fn write_range_can_store_strings_as_text() {
    let mut s = server();
    let row = json!([["05.04.2026", "2.500", "4.25 %", "=1+1"]]);
    let stored = ok(&mut s, "write_range", json!({"range": "A1", "parse": false, "values": row}));
    assert_eq!(stored["convertedCount"], 0, "nothing was read: {stored}");
    let v = ok(&mut s, "read_range", json!({"range": "A1:D1"}));
    assert_eq!(v["values"], json!([["05.04.2026", "2.500", "4.25 %", 2.0]]), "{v}");
    // Without it the strings are read like typed input, and the result says which.
    let read = ok(&mut s, "write_range", json!({"range": "A3", "values": row}));
    assert_eq!(read["convertedCount"], 3, "{read}");
    assert_eq!(read["converted"][0], json!({"cell": "A3", "input": "05.04.2026", "stored": "5/4/2026"}), "{read}");
}

/// An agent builds a small monthly budget through MCP tool calls only.
#[test]
fn agent_builds_a_budget() {
    let mut s = server();
    rpc(&mut s, 1, "initialize", json!({"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": {"name": "agent", "version": "1"}}));
    s.handle_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#);

    ok(
        &mut s,
        "write_range",
        json!({"range": "A1", "values": [
            ["Category", "January", "February", "March"],
            ["Rent", 1200, 1200, 1250],
            ["Groceries", 410.5, 389.25, 402],
            ["Utilities", 150, 162, 140],
            ["Transport", 90, 85, 110],
        ]}),
    );
    ok(&mut s, "set_cell", json!({"cell": "A6", "input": "Total"}));
    for col in ["B", "C", "D"] {
        ok(&mut s, "set_cell", json!({"cell": format!("{col}6"), "input": format!("=SUM({col}2:{col}5)")}));
    }
    ok(&mut s, "set_cell", json!({"cell": "E1", "input": "Quarter"}));
    ok(
        &mut s,
        "write_range",
        json!({"range": "E2", "values": [["=SUM(B2:D2)"], ["=SUM(B3:D3)"], ["=SUM(B4:D4)"], ["=SUM(B5:D5)"], ["=SUM(B6:D6)"]]}),
    );

    let fmt =
        ok(&mut s, "format_range", json!({"range": "A1:E1", "bold": true, "fillColor": "#DDEBF7", "horizontalAlign": "center", "borders": "bottom"}));
    assert_eq!(fmt["applied"].as_array().unwrap().len(), 4, "{fmt}");
    ok(&mut s, "format_range", json!({"range": "B2:E6", "numberFormat": "#,##0.00"}));
    ok(&mut s, "format_range", json!({"range": "A6:E6", "bold": true, "borders": {"preset": "top", "style": "double"}}));

    ok(&mut s, "create_table", json!({"range": "A1:E5", "style": "TableStyleLight9"}));
    ok(&mut s, "insert_chart", json!({"range": "A1:D5", "type": "column", "title": "Monthly spend", "at": "G2"}));

    // Read back computed values.
    let totals = ok(&mut s, "read_range", json!({"range": "B6:E6"}));
    let row = totals["values"][0].as_array().unwrap();
    let nums: Vec<f64> = row.iter().map(|v| v.as_f64().unwrap()).collect();
    assert!((nums[0] - 1850.5).abs() < 1e-9, "{nums:?}");
    assert!((nums[1] - 1836.25).abs() < 1e-9, "{nums:?}");
    assert!((nums[2] - 1902.0).abs() < 1e-9, "{nums:?}");
    assert!((nums[3] - 5588.75).abs() < 1e-9, "{nums:?}");
    let shown = ok(&mut s, "read_range", json!({"range": "E6", "formatted": true}));
    assert_eq!(shown["values"][0][0], "5,588.75");
    let formulas = ok(&mut s, "read_range", json!({"range": "B6", "formulas": true}));
    assert_eq!(formulas["values"][0][0], "=SUM(B2:B5)");
    let cell = ok(&mut s, "get_cell", json!({"cell": "A1"}));
    assert_eq!(cell["style"]["font"]["bold"], true, "{cell}");

    let info = ok(&mut s, "inspect_workbook", json!({}));
    let sheet = &info["sheets"][0];
    assert_eq!(sheet["tables"].as_array().unwrap().len(), 1, "{info}");
    assert_eq!(sheet["tables"][0]["range"], "A1:E5");
    assert_eq!(sheet["charts"].as_array().unwrap().len(), 1, "{info}");
    assert_eq!(sheet["charts"][0]["title"], "Monthly spend");

    // Change an input: totals follow.
    ok(&mut s, "set_cell", json!({"cell": "B2", "input": "1300"}));
    let v = ok(&mut s, "read_range", json!({"range": "E6"}));
    assert!((v["values"][0][0].as_f64().unwrap() - 5688.75).abs() < 1e-9);
    // And the whole thing evaluates without touching the sheet.
    let v = ok(&mut s, "evaluate_formula", json!({"formula": "=AVERAGE(B6:D6)"}));
    assert!((v["result"].as_f64().unwrap() - (1950.5 + 1836.25 + 1902.0) / 3.0).abs() < 1e-9);
}

// ---------- serve loop + remote ----------

#[test]
fn serve_loop_over_buffers() {
    let input = concat!(
        r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
        "\n",
        "garbage\n",
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"evaluate_formula","arguments":{"formula":"=2*21"}}}"#,
        "\n"
    );
    let mut out = Vec::new();
    let mut s = server();
    s.serve(input.as_bytes(), &mut out).unwrap();
    let lines: Vec<Value> = String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[1]["error"]["code"], -32700);
    assert!(lines[2]["result"]["content"][0]["text"].as_str().unwrap().contains("42"));
}

/// Streams `len` bytes of `a` from one reused buffer, then `tail`: a huge line costs no memory to
/// produce, so only the server can make it expensive.
struct HugeLine {
    left: u64,
    tail: &'static [u8],
    chunk: Vec<u8>,
}

impl std::io::Read for HugeLine {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let buf = std::io::BufRead::fill_buf(self)?;
        let n = buf.len().min(out.len());
        out[..n].copy_from_slice(&buf[..n]);
        std::io::BufRead::consume(self, n);
        Ok(n)
    }
}

impl std::io::BufRead for HugeLine {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        if self.left > 0 {
            let n = self.chunk.len().min(usize::try_from(self.left).unwrap_or(usize::MAX));
            return Ok(&self.chunk[..n]);
        }
        Ok(self.tail)
    }
    fn consume(&mut self, n: usize) {
        if self.left > 0 {
            self.left -= n as u64;
        } else {
            self.tail = &self.tail[n..];
        }
    }
}

#[test]
fn a_line_without_newline_keeps_at_most_the_limit_in_memory() {
    // #2164: the whole line was buffered before its size was checked (4 GiB here; any size a
    // client cares to send).
    let mut input =
        HugeLine { left: 4 << 30, tail: concat!("\n", r#"{"jsonrpc":"2.0","id":7,"method":"ping"}"#, "\n").as_bytes(), chunk: vec![b'a'; 1 << 20] };
    assert!(matches!(craft_mcp_server::read_message(&mut input, crate::server::MAX_LINE).unwrap(), Some(craft_mcp_server::Incoming::Refused(_))));
    match craft_mcp_server::read_message(&mut input, crate::server::MAX_LINE).unwrap() {
        Some(craft_mcp_server::Incoming::Line(line)) => assert!(line.starts_with(r#"{"jsonrpc""#)),
        other => panic!("expected Line, got {other:?}"),
    }
    assert_eq!(craft_mcp_server::read_message(&mut input, crate::server::MAX_LINE).unwrap(), None);
}

#[test]
fn serve_loop_bounds_a_line_without_newline() {
    // #2164: a 4 GiB line was read whole before its size was checked. Now the server keeps at
    // most 16 MB of it, answers that it is too large, and reads the next message normally.
    let input =
        HugeLine { left: 4 << 30, tail: concat!("\n", r#"{"jsonrpc":"2.0","id":7,"method":"ping"}"#, "\n").as_bytes(), chunk: vec![b'a'; 1 << 20] };
    let mut out = Vec::new();
    server().serve(input, &mut out).unwrap();
    let lines: Vec<Value> = String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["error"]["code"], -32600);
    assert!(lines[0]["error"]["message"].as_str().unwrap().contains("too large"));
    assert_eq!(lines[1]["id"], 7);
    assert!(lines[1].get("result").is_some(), "{}", lines[1]);
}

#[test]
fn cell_set_without_input_is_error() {
    let mut s = server();
    ok(&mut s, "set_cell", json!({"cell": "B2", "input": "keep"}));
    fails(&mut s, "execute_command", json!({"command": "cell.set", "params": {"cell": "B2"}}));
    fails(&mut s, "execute_command", json!({"command": "cell.set", "params": {}}));
    assert_eq!(ok(&mut s, "get_cell", json!({"cell": "B2"}))["text"], "keep");
    // An explicit empty string still clears.
    ok(&mut s, "execute_command", json!({"command": "cell.set", "params": {"cell": "B2", "input": ""}}));
    assert_eq!(ok(&mut s, "get_cell", json!({"cell": "B2"}))["text"], "");
}

#[test]
fn remote_backend_over_tcp() {
    // A fake app: answers engine.execute by running a headless session; closes after the first
    // request to exercise the reconnect path.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let handle = std::thread::spawn(move || {
        let mut h = Headless::new();
        for (i, stream) in listener.incoming().take(2).enumerate() {
            let stream = stream.unwrap();
            let mut w = stream.try_clone().unwrap();
            let mut r = BufReader::new(stream);
            // Every connection starts with the token, as the app requires.
            let mut first = String::new();
            r.read_line(&mut first).unwrap();
            let hello = crate::control_auth::check_first_line(&first, "secret-token-0123456789").unwrap();
            w.write_all(format!("{hello}\n").as_bytes()).unwrap();
            loop {
                let mut line = String::new();
                if r.read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                let req: Value = serde_json::from_str(&line).unwrap();
                let reply = match h.call(req["method"].as_str().unwrap(), req["params"].clone()) {
                    Ok(v) => json!({"id": req["id"], "ok": true, "result": v}),
                    Err(e) => json!({"id": req["id"], "ok": false, "error": e}),
                };
                w.write_all(format!("{reply}\n").as_bytes()).unwrap();
                if i == 0 {
                    break; // drop the first connection
                }
            }
        }
    });
    let addr = control_addr(&port.to_string());
    assert_eq!(addr, format!("127.0.0.1:{port}"));
    let mut s = Server::new(Box::new(Remote::connect_with_token(&addr, "secret-token-0123456789".into()).unwrap()));
    assert_eq!(ok(&mut s, "evaluate_formula", json!({"formula": "=1+1"}))["result"], json!(2.0));
    // Second call reconnects transparently.
    ok(&mut s, "set_cell", json!({"cell": "A1", "input": "7"}));
    assert_eq!(ok(&mut s, "get_cell", json!({"cell": "A1"}))["value"], json!(7.0));
    let msg = fails(&mut s, "execute_command", json!({"command": "nope"}));
    assert!(msg.contains("unknown command"), "{msg}");
    drop(s);
    handle.join().unwrap();
    assert!(Remote::connect_with_token("127.0.0.1:1", "x".into()).is_err());
    // A network address is refused before anything, the token included, is sent.
    let err = Remote::connect_with_token("192.0.2.1:7979", "x".into()).err().unwrap();
    assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied, "{err}");
}

#[test]
fn control_auth_handshake_and_compare() {
    use crate::control_auth::{auth_line, check_first_line, constant_time_eq, hex};
    let token = "0123456789abcdef0123456789abcdef";
    let ok = check_first_line(&auth_line(7, token), token).unwrap();
    assert_eq!((ok["id"].clone(), ok["ok"].clone()), (json!(7), json!(true)));
    // Wrong or missing token, another method, and non-JSON are all refused the same way.
    let wrong = check_first_line(&auth_line(1, "0123456789abcdef0123456789abcdee"), token).unwrap_err();
    for bad in [
        auth_line(1, ""),
        r#"{"id":1,"method":"auth","params":{}}"#.into(),
        r#"{"id":1,"method":"app.save","params":{"path":"/tmp/x","token":"0123456789abcdef0123456789abcdef"}}"#.into(),
        "POST / HTTP/1.1".into(),
        String::new(),
    ] {
        assert_eq!(check_first_line(&bad, token).unwrap_err(), wrong, "{bad}");
    }
    // An empty configured token never matches an empty given one.
    assert!(check_first_line(&auth_line(1, ""), "").is_err());
    assert!(constant_time_eq(b"abc", b"abc"));
    assert!(!constant_time_eq(b"abc", b"abd"));
    assert!(!constant_time_eq(b"abc", b"abcd"));
    assert_eq!(hex(&[0x00, 0xab, 0xff]), "00abff");
}

#[test]
fn a_relative_token_root_is_refused_before_it_is_selected() {
    // The app may point the tokens at its own private profile, but only at an absolute folder: a
    // relative one would resolve against whatever directory the process was started in. (A
    // successful selection is process-wide, so this test only exercises the refusal.)
    assert!(crate::control_auth::set_token_root(std::path::PathBuf::from("relative/tokens")).is_err());
    assert!(crate::control_auth::set_token_root(std::path::PathBuf::from("")).is_err());
}

#[cfg(unix)]
#[test]
fn control_token_file_is_private() {
    use std::os::unix::fs::PermissionsExt;
    // Unique port per run so parallel tests don't share a file; the folder is the real one.
    let port = 40_000 + (std::process::id() % 20_000) as u16;
    let path = crate::control_auth::write_token_file(port, "tok-0123456789abcdef").unwrap();
    assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
    assert_eq!(std::fs::metadata(path.parent().unwrap()).unwrap().permissions().mode() & 0o777, 0o700);
    // A looser leftover is replaced, not reused.
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o666)).unwrap();
    crate::control_auth::write_token_file(port, "tok-1123456789abcdef").unwrap();
    assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
    assert_eq!(std::fs::read_to_string(&path).unwrap().trim(), "tok-1123456789abcdef");
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn file_commands_without_a_file_fail() {
    let mut s = server();
    // `file.save` on Book1, which has no file yet, would ask for one too.
    for command in ["file.open", "file.saveAs", "file.save", "data.getData", "data.fromTextCsv"] {
        let msg = fails(&mut s, "execute_command", json!({"command": command}));
        assert!(msg.contains("missing") && msg.contains("never open dialogs"), "{command}: {msg}");
        fails(&mut s, "execute_command", json!({"command": command, "params": {}}));
    }
}

// ---------- cell references ----------

fn cmd_fails(s: &mut Server, command: &str, params: Value) -> String {
    fails(s, "execute_command", json!({"command": command, "params": params}))
}

fn a1_display(s: &mut Server) -> String {
    ok(s, "get_cell", json!({"cell": "A1"}))["text"].as_str().unwrap_or("").to_string()
}

#[test]
fn set_cell_invalid_ref_is_error() {
    let mut s = server();
    for bad in ["ZZZZ0", "B0", "A", "1", "A1:B2", "not a cell", "", "XFE1", "A1048577"] {
        fails(&mut s, "set_cell", json!({"cell": bad, "input": "x"}));
    }
    assert_eq!(a1_display(&mut s), "");
}

#[test]
fn cell_ref_boundaries_still_work() {
    let mut s = server();
    ok(&mut s, "set_cell", json!({"cell": "A1", "input": "first"}));
    ok(&mut s, "set_cell", json!({"cell": "$B$2", "input": "abs"}));
    ok(&mut s, "set_cell", json!({"cell": "XFD1048576", "input": "last"}));
    ok(&mut s, "set_cell", json!({"cell": "xfd1", "input": "lower"}));
    assert_eq!(ok(&mut s, "get_cell", json!({"cell": "B2"}))["text"], "abs");
    assert_eq!(ok(&mut s, "get_cell", json!({"cell": "XFD1048576"}))["text"], "last");
    assert_eq!(ok(&mut s, "get_cell", json!({"cell": "XFD1"}))["text"], "lower");
    assert_eq!(a1_display(&mut s), "first");
    // Ranges are still ranges for the commands that take them.
    ok(&mut s, "read_range", json!({"range": "A1:B2"}));
    ok(&mut s, "read_range", json!({"range": "$A$1:$B$2"}));
    // The active sheet's own name is an accepted prefix; an absent cell still means the selection.
    ok(&mut s, "set_cell", json!({"cell": "Sheet1!C3", "input": "named"}));
    assert_eq!(ok(&mut s, "get_cell", json!({"cell": "C3"}))["text"], "named");
    ok(&mut s, "execute_command", json!({"command": "formulas.tracePrecedents", "params": {}}));
}

#[test]
fn bad_ref_in_command_is_error() {
    let mut s = server();
    ok(&mut s, "set_cell", json!({"cell": "A1", "input": "7"}));
    for (cmd, key) in [("view.freezePanes", "cell"), ("formulas.tracePrecedents", "cell"), ("formulas.traceDependents", "cell"), ("cell.get", "cell")]
    {
        cmd_fails(&mut s, cmd, json!({ key: "B0" }));
        cmd_fails(&mut s, cmd, json!({ key: "nonsense" }));
    }
    assert_eq!(a1_display(&mut s), "7");
}

#[test]
fn other_sheet_prefix_is_error() {
    let mut s = server();
    ok(&mut s, "execute_command", json!({"command": "home.insertSheet", "params": {"name": "Other"}}));
    ok(&mut s, "execute_command", json!({"command": "sheet.activate", "params": {"sheet": 0}}));
    fails(&mut s, "set_cell", json!({"cell": "Nope!B2", "input": "x"}));
    // A command that cannot honour a sheet prefix must not drop it and use the active sheet.
    cmd_fails(&mut s, "formulas.tracePrecedents", json!({"cell": "Other!B2"}));
    ok(&mut s, "set_cell", json!({"cell": "Sheet1!B2", "input": "here"}));
    assert_eq!(ok(&mut s, "get_cell", json!({"cell": "B2"}))["text"], "here");
    // cell.set resolves another existing sheet itself and writes there, not to the active sheet.
    ok(&mut s, "set_cell", json!({"cell": "Other!B3", "input": "there"}));
    assert_eq!(ok(&mut s, "get_cell", json!({"cell": "B3"}))["text"], "");
    let r = ok(&mut s, "read_range", json!({"range": "Other!B3"}));
    assert!(r.to_string().contains("there"), "{r}");
}

#[test]
fn cross_sheet_cell_refs_resolve() {
    let mut s = server();
    ok(&mut s, "execute_command", json!({"command": "home.insertSheet", "params": {"name": "Other"}}));
    ok(&mut s, "execute_command", json!({"command": "home.insertSheet", "params": {"name": "My Sheet"}}));
    ok(&mut s, "execute_command", json!({"command": "sheet.activate", "params": {"sheet": 0}}));
    ok(&mut s, "set_cell", json!({"cell": "Other!B3", "input": "there"}));
    ok(&mut s, "set_cell", json!({"cell": "'My Sheet'!A1", "input": "quoted"}));
    // Reads honour the prefix.
    assert_eq!(ok(&mut s, "get_cell", json!({"cell": "Other!B3"}))["text"], "there");
    assert_eq!(ok(&mut s, "get_cell", json!({"cell": "'My Sheet'!A1"}))["text"], "quoted");
    assert_eq!(ok(&mut s, "get_cell", json!({"cell": "B3"}))["text"], "");
    // Cell-level commands that resolve their own sheet land on it.
    ok(&mut s, "execute_command", json!({"command": "review.newComment", "params": {"cell": "Other!B3", "text": "note"}}));
    let c = ok(&mut s, "get_cell", json!({"cell": "Other!B3"}));
    assert!(c.to_string().contains("note"), "{c}");
    let c = ok(&mut s, "get_cell", json!({"cell": "B3"}));
    assert!(!c.to_string().contains("note"), "{c}");
    // The active sheet may be a quoted name with spaces.
    ok(&mut s, "execute_command", json!({"command": "sheet.activate", "params": {"sheet": "My Sheet"}}));
    ok(&mut s, "execute_command", json!({"command": "view.freezePanes", "params": {"cell": "'My Sheet'!B2"}}));
    // Freeze Panes honours another sheet's prefix (or `sheet`) and leaves the active sheet alone.
    ok(&mut s, "execute_command", json!({"command": "view.freezePanes", "params": {"cell": "Other!C4"}}));
    let sheets = ok(&mut s, "inspect_workbook", json!({}))["sheets"].clone();
    assert_eq!((sheets[1]["freeze"].clone(), sheets[2]["freeze"].clone()), (json!([3, 2]), json!([1, 1])), "{sheets}");
    // A prefix naming a different sheet than the `sheet` argument is an error, not resolved in favour of either.
    cmd_fails(&mut s, "cell.get", json!({"cell": "Other!B3", "sheet": "Sheet1"}));
}

#[test]
fn text_to_columns_destination_follows_its_sheet() {
    let mut s = server();
    ok(&mut s, "execute_command", json!({"command": "home.insertSheet", "params": {"name": "Other"}}));
    ok(&mut s, "execute_command", json!({"command": "sheet.activate", "params": {"sheet": 0}}));
    ok(&mut s, "set_cell", json!({"cell": "Other!A1", "input": "a,b"}));
    ok(
        &mut s,
        "execute_command",
        json!({"command": "data.textToColumns", "params": {"range": "Other!A1", "delimiters": [","], "destination": "Other!D1"}}),
    );
    let r = ok(&mut s, "read_range", json!({"range": "Other!D1:E1"}));
    assert!(r.to_string().contains('a') && r.to_string().contains('b'), "{r}");
    // An unparsable destination and a prefix that contradicts the command's sheet are errors, not A1.
    cmd_fails(&mut s, "data.textToColumns", json!({"range": "Other!A1", "delimiters": [","], "destination": "D0"}));
    cmd_fails(&mut s, "data.textToColumns", json!({"range": "Other!A1", "delimiters": [","], "destination": "Sheet1!D1"}));
}

#[test]
fn invalid_borders_are_invalid_params() {
    let mut s = server();
    let bad = |s: &mut Server, id: u64, borders: Value| {
        let v = rpc(s, id, "tools/call", json!({"name": "format_range", "arguments": {"range": "A1", "borders": borders}}));
        assert_eq!(err_code(&v), -32602, "{v}");
    };
    bad(&mut s, 1, json!(123));
    bad(&mut s, 2, json!("bogus"));
    bad(&mut s, 3, json!({"preset": "bogus"}));
    bad(&mut s, 4, json!({"style": "thick"}));
    ok(&mut s, "format_range", json!({"range": "A1", "borders": "all"}));
    ok(&mut s, "format_range", json!({"range": "B1", "borders": {"preset": "all", "style": "thick", "color": "#123456"}}));
}

#[test]
fn invalid_sort_keys_are_invalid_params() {
    let mut s = server();
    ok(&mut s, "write_range", json!({"range": "A1", "values": [["b"], ["c"], ["a"]]}));
    for (id, keys) in [(1, json!([123])), (2, json!([{"order": "desc"}])), (3, json!([{"column": "A", "order": "sideways"}]))] {
        let v = rpc(&mut s, id, "tools/call", json!({"name": "sort_range", "arguments": {"range": "A1:A3", "keys": keys}}));
        assert_eq!(err_code(&v), -32602, "{v}");
    }
    ok(&mut s, "sort_range", json!({"range": "A1:A3", "keys": ["A", {"column": "A", "order": "desc"}]}));
}

#[test]
fn a_window_argument_routes_tools_to_that_window() {
    let mut s = server();
    ok(&mut s, "set_cell", json!({"cell": "A1", "input": "book one"}));
    ok(&mut s, "new_workbook", json!({}));
    let windows = ok(&mut s, "list_windows", json!({}));
    let rows = windows.as_array().unwrap();
    assert_eq!(rows.len(), 2, "{windows}");
    let (w1, book1) = (rows[0]["window"].as_u64().unwrap(), rows[0]["doc"].as_u64().unwrap());
    assert_eq!((rows[0]["title"].as_str(), rows[1]["active"].as_bool()), (Some("Book1"), Some(true)));

    // Book2 stays active; reads and writes go to Book1's window.
    ok(&mut s, "set_cell", json!({"cell": "B1", "input": "=A1", "window": w1}));
    let got = ok(&mut s, "get_cell", json!({"cell": "B1", "doc": book1}));
    assert!(got.to_string().contains("book one"), "{got}");
    let book2 = ok(&mut s, "read_range", json!({"range": "A1:B1"}));
    assert!(!book2.to_string().contains("book one"), "{book2}");
    let info = ok(&mut s, "inspect_workbook", json!({"window": w1}));
    assert!(info.to_string().contains("Book1"), "{info}");
    assert!(fails(&mut s, "get_cell", json!({"cell": "A1", "window": 999})).contains("no open window"));

    // A second window on Book1 gets a numbered title.
    ok(&mut s, "execute_command", json!({"command": "view.newWindow", "window": w1}));
    let titles: Vec<String> =
        ok(&mut s, "list_windows", json!({})).as_array().unwrap().iter().map(|r| r["title"].as_str().unwrap().to_string()).collect();
    assert_eq!(titles, ["Book1:1", "Book2", "Book1:2"]);
}

#[test]
fn stdio_cancel_and_batch_transcript() {
    let input = concat!(
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-06-18\"}}\n",
        "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n",
        "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/cancelled\",\"params\":{\"requestId\":1,\"reason\":\"client\"}}\n",
        "[]\n",
        "[{\"jsonrpc\":\"2.0\",\"method\":\"notifications/cancelled\",\"params\":{\"requestId\":9}}]\n",
        "[{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"ping\"},{\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\"}]\n",
        "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"ping\",\"params\":{}}\n"
    );
    let mut s = server();
    let mut out = Vec::new();
    s.serve(input.as_bytes(), &mut out).unwrap();
    assert!(s.is_initialized());

    let replies: Vec<Value> = std::str::from_utf8(&out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(replies.len(), 4, "{replies:?}");
    assert_eq!(replies[0]["id"], 1);
    assert_eq!(replies[0]["result"]["serverInfo"]["name"], "gridcraft");
    assert_eq!(replies[1]["id"], Value::Null);
    assert_eq!(replies[1]["error"]["code"], -32600);
    assert_eq!(replies[2], json!([{"jsonrpc": "2.0", "id": 2, "result": {}}]));
    assert_eq!(replies[3], json!({"jsonrpc": "2.0", "id": 3, "result": {}}));
}

#[test]
fn qa_every_mcp_tool_and_feature_domain_works_end_to_end() {
    use std::collections::BTreeSet;

    let mut s = server();
    let all_tools: BTreeSet<String> = tool_definitions().iter().map(|t| t["name"].as_str().unwrap().to_string()).collect();
    assert_eq!(all_tools.len(), 43, "expected 43 MCP tools, got {}: {all_tools:?}", all_tools.len());
    let mut tested: BTreeSet<String> = BTreeSet::new();

    let mut run_ok = |s: &mut Server, name: &str, args: Value| -> Value {
        tested.insert(name.to_string());
        ok(s, name, args)
    };

    // 1. Discovery, windows & core workbook tools
    assert!(!run_ok(&mut s, "list_windows", json!({})).as_array().unwrap().is_empty());
    assert!(run_ok(&mut s, "list_commands", json!({"search": "pivot"})).as_array().unwrap().len() >= 10);
    let desc_alias = run_ok(&mut s, "describe_command", json!({"command": "sheet.add"}));
    assert_eq!(desc_alias["id"], "home.insertSheet", "alias sheet.add must resolve to home.insertSheet");
    assert!(run_ok(&mut s, "list_functions", json!({"search": "SUMIFS"})).as_array().unwrap().iter().any(|f| f["name"] == "SUMIFS"));

    // 2. Intuitive aliases in execute_command & batch execute_commands
    run_ok(&mut s, "execute_command", json!({"command": "sheet.add", "params": {"name": "AliasSheet"}}));
    let batch = run_ok(
        &mut s,
        "execute_commands",
        json!({
            "commands": [
                {"command": "sheet.activate", "params": {"sheet": "Sheet1"}},
                {"command": "cell.set", "params": {"cell": "A1", "input": "Hello"}},
                {"command": "bold", "params": {"range": "A1", "on": true}},
                {"command": "freeze", "params": {"cell": "A2"}},
                {"command": "unfreeze"}
            ],
            "stopOnError": true
        }),
    );
    assert_eq!(batch["failed"], 0, "batch failed: {batch}");

    // 3. manage_sheets (all actions)
    run_ok(&mut s, "manage_sheets", json!({"action": "add", "name": "TempSheet"}));
    run_ok(&mut s, "manage_sheets", json!({"action": "rename", "sheet": "TempSheet", "name": "RenamedSheet"}));
    run_ok(&mut s, "manage_sheets", json!({"action": "tab_color", "sheet": "RenamedSheet", "color": "#2E7D32"}));
    run_ok(&mut s, "manage_sheets", json!({"action": "copy", "sheet": "RenamedSheet", "to": 0}));
    run_ok(&mut s, "manage_sheets", json!({"action": "move", "sheet": "RenamedSheet", "to": 1}));
    run_ok(&mut s, "manage_sheets", json!({"action": "hide", "sheet": "RenamedSheet"}));
    run_ok(&mut s, "manage_sheets", json!({"action": "unhide", "sheet": "RenamedSheet"}));
    run_ok(&mut s, "manage_sheets", json!({"action": "activate", "sheet": "Sheet1"}));
    run_ok(&mut s, "manage_sheets", json!({"action": "next"}));
    run_ok(&mut s, "manage_sheets", json!({"action": "previous"}));
    run_ok(&mut s, "manage_sheets", json!({"action": "delete", "sheet": "AliasSheet"}));
    run_ok(&mut s, "manage_sheets", json!({"action": "activate", "sheet": "Sheet1"}));

    // 4. Data writing, reading, formulas, select, extended format_range
    run_ok(
        &mut s,
        "write_range",
        json!({
            "range": "A1",
            "values": [
                ["Region", "Product", "Qty", "Price", "Total"],
                ["East", "Laptop", 2, 1500, "=C2*D2"],
                ["West", "Mouse", 10, 40, "=C3*D3"],
                ["East", "Monitor", 4, 300, "=C4*D4"],
                ["West", "Laptop", 3, 1500, "=C5*D5"]
            ]
        }),
    );
    run_ok(&mut s, "set_cell", json!({"cell": "A6", "input": "TOTAL"}));
    run_ok(&mut s, "set_cell", json!({"cell": "E6", "input": "=SUM(E2:E5)"}));
    assert_eq!(run_ok(&mut s, "get_cell", json!({"cell": "E6"}))["value"], json!(9100.0));
    assert_eq!(run_ok(&mut s, "read_range", json!({"range": "E2:E5"}))["values"][0][0], json!(3000.0));
    assert_eq!(run_ok(&mut s, "evaluate_formula", json!({"formula": "=AVERAGE(E2:E5)"}))["result"], json!(2275.0));
    run_ok(&mut s, "select", json!({"range": "A1:E5"}));

    let fmt = run_ok(
        &mut s,
        "format_range",
        json!({
            "range": "A1:E1",
            "bold": true,
            "italic": false,
            "underline": false,
            "strikethrough": false,
            "fontName": "Calibri",
            "fontSize": 11,
            "fontColor": "#FFFFFF",
            "fillColor": "#1D6F42",
            "horizontalAlign": "center",
            "verticalAlign": "middle",
            "wrapText": false,
            "shrinkToFit": false,
            "indent": 0,
            "borders": {"preset": "bottom", "style": "thin", "color": "#94A3B8"},
            "lockCell": true
        }),
    );
    assert!(fmt["applied"].as_array().unwrap().len() >= 10, "{fmt}");

    // 5. manage_rows_columns
    run_ok(&mut s, "manage_rows_columns", json!({"action": "row_height", "rows": "1:1", "points": 24}));
    run_ok(&mut s, "manage_rows_columns", json!({"action": "column_width", "cols": "A:E", "chars": 16}));
    run_ok(&mut s, "manage_rows_columns", json!({"action": "autofit_columns", "cols": "A:E"}));
    run_ok(&mut s, "manage_rows_columns", json!({"action": "autofit_rows", "rows": "1:6"}));
    run_ok(&mut s, "manage_rows_columns", json!({"action": "hide_rows", "rows": "6:6"}));
    run_ok(&mut s, "manage_rows_columns", json!({"action": "unhide_rows", "rows": "6:6"}));
    run_ok(&mut s, "manage_rows_columns", json!({"action": "hide_columns", "cols": "E:E"}));
    run_ok(&mut s, "manage_rows_columns", json!({"action": "unhide_columns", "cols": "E:E"}));
    run_ok(&mut s, "manage_rows_columns", json!({"action": "insert_rows", "rows": "7:7", "count": 1}));
    run_ok(&mut s, "manage_rows_columns", json!({"action": "delete_rows", "rows": "7:7"}));
    run_ok(&mut s, "manage_rows_columns", json!({"action": "insert_columns", "cols": "F:F"}));
    run_ok(&mut s, "manage_rows_columns", json!({"action": "delete_columns", "cols": "F:F"}));
    run_ok(&mut s, "manage_rows_columns", json!({"action": "merge", "range": "A8:C8"}));
    run_ok(&mut s, "manage_rows_columns", json!({"action": "unmerge", "range": "A8:C8"}));

    // 6. edit_range & find_replace
    run_ok(&mut s, "edit_range", json!({"action": "copy", "range": "A1:E1"}));
    run_ok(&mut s, "edit_range", json!({"action": "paste", "at": "A10"}));
    run_ok(&mut s, "edit_range", json!({"action": "paste_special", "what": "values"}));
    run_ok(&mut s, "edit_range", json!({"action": "range_fill", "range": "A11:B11", "input": "Tag"}));
    run_ok(&mut s, "edit_range", json!({"action": "fill_down", "range": "A11:A12"}));
    run_ok(&mut s, "edit_range", json!({"action": "fill_series", "range": "C11:C14", "type": "linear", "step": 1}));
    run_ok(&mut s, "edit_range", json!({"action": "selection_stats"}));
    run_ok(&mut s, "find_replace", json!({"action": "find", "what": "Laptop", "all": true}));
    run_ok(&mut s, "find_replace", json!({"action": "replace", "what": "Tag", "with": "Done", "all": true}));
    run_ok(&mut s, "find_replace", json!({"action": "go_to", "reference": "A1:E5"}));
    run_ok(&mut s, "find_replace", json!({"action": "go_to_special", "kind": "formulas"}));
    run_ok(&mut s, "edit_range", json!({"action": "clear_all", "range": "A10:E14"}));

    // 7. create_table, manage_table, manage_slicer, sort_range, filter
    run_ok(&mut s, "create_table", json!({"range": "A1:E5", "name": "SalesTbl"}));
    run_ok(&mut s, "manage_table", json!({"action": "style", "table": "SalesTbl", "style": "TableStyleLight9"}));
    run_ok(&mut s, "manage_table", json!({"action": "total_row", "table": "SalesTbl", "on": true}));
    run_ok(&mut s, "manage_table", json!({"action": "total_function", "table": "SalesTbl", "column": "Total", "function": "sum"}));
    run_ok(&mut s, "manage_table", json!({"action": "banded_rows", "table": "SalesTbl", "on": true}));
    let sl = run_ok(&mut s, "manage_slicer", json!({"action": "insert", "table": "SalesTbl", "column": "Region", "at": "G2"}));
    let sl_id = sl["slicer"].as_u64().or_else(|| sl["id"].as_u64()).unwrap_or(1);
    run_ok(&mut s, "manage_slicer", json!({"action": "toggle", "slicer": sl_id, "value": "East"}));
    run_ok(&mut s, "manage_slicer", json!({"action": "clear", "slicer": sl_id}));
    run_ok(&mut s, "manage_slicer", json!({"action": "delete", "slicer": sl_id}));
    run_ok(&mut s, "manage_table", json!({"action": "total_row", "table": "SalesTbl", "on": false}));
    run_ok(&mut s, "sort_range", json!({"range": "A1:E5", "keys": [{"column": "E", "order": "desc"}], "header": true}));
    run_ok(&mut s, "filter", json!({"range": "A1:E5", "column": "A", "values": ["East"]}));
    run_ok(&mut s, "data_tools", json!({"action": "clear_filter"}));

    // 8. insert_chart & manage_chart
    let ch = run_ok(&mut s, "insert_chart", json!({"range": "A1:E5", "type": "column", "title": "Sales", "at": "G2"}));
    let ch_id = ch["chart"].as_u64().unwrap();
    run_ok(&mut s, "manage_chart", json!({"action": "set", "chart": ch_id, "title": "Updated Sales", "dataLabels": true}));
    run_ok(&mut s, "manage_chart", json!({"action": "change_type", "chart": ch_id, "type": "bar"}));
    run_ok(&mut s, "manage_chart", json!({"action": "change_colors", "chart": ch_id, "palette": "accent1"}));
    run_ok(&mut s, "manage_chart", json!({"action": "add_element", "chart": ch_id, "element": "legend", "on": true, "position": "bottom"}));
    run_ok(&mut s, "manage_chart", json!({"action": "quick_layout", "chart": ch_id, "layout": 2}));
    run_ok(&mut s, "manage_chart", json!({"action": "recommendations", "range": "A1:E5"}));
    run_ok(&mut s, "manage_chart", json!({"action": "delete", "chart": ch_id}));

    // 9. manage_pivot (PivotTable + PivotChart)
    let pv = run_ok(
        &mut s,
        "manage_pivot",
        json!({"action": "create", "source": "Sheet1!A1:E5", "destination": "new", "rows": ["Region"], "values": [{"field": "Total", "func": "sum"}]}),
    );
    let pv_name = pv["name"].as_str().unwrap().to_string();
    assert!(!run_ok(&mut s, "manage_pivot", json!({"action": "list"})).as_array().unwrap().is_empty());
    run_ok(&mut s, "manage_pivot", json!({"action": "fields", "pivot": pv_name}));
    run_ok(&mut s, "manage_pivot", json!({"action": "style", "pivot": pv_name, "style": "PivotStyleMedium9"}));
    run_ok(&mut s, "manage_pivot", json!({"action": "grand_totals", "pivot": pv_name, "mode": "on"}));
    run_ok(&mut s, "manage_pivot", json!({"action": "refresh", "pivot": pv_name}));
    run_ok(&mut s, "manage_pivot", json!({"action": "pivot_chart", "pivot": pv_name, "type": "column", "at": "F2"}));
    run_ok(&mut s, "manage_pivot", json!({"action": "delete", "pivot": pv_name}));

    // Switch back to Sheet1 for remaining domain QA
    run_ok(&mut s, "manage_sheets", json!({"action": "activate", "sheet": "Sheet1"}));

    // 10. conditional_format & insert_sparkline
    run_ok(
        &mut s,
        "conditional_format",
        json!({"action": "add", "range": "E2:E5", "rule": {"type": "cellIs", "operator": "greaterThan", "value": 1000, "preset": "greenFill"}}),
    );
    run_ok(&mut s, "conditional_format", json!({"action": "add", "range": "C2:C5", "rule": {"type": "dataBar", "color": "#4A4AE8"}}));
    run_ok(&mut s, "conditional_format", json!({"action": "clear", "range": "C2:C5"}));
    run_ok(&mut s, "insert_sparkline", json!({"range": "C2:E2", "location": "F2", "type": "line", "markers": true}));

    // 11. data_tools (validation, outline, text_to_columns, remove_duplicates, csv import)
    run_ok(&mut s, "data_tools", json!({"action": "validation", "range": "C2:C5", "type": "whole", "operator": "greaterOrEqual", "formula1": "1"}));
    let val_chk = run_ok(&mut s, "data_tools", json!({"action": "validate", "cell": "C2", "input": "5"}));
    assert_eq!(val_chk["ok"], true);
    run_ok(&mut s, "data_tools", json!({"action": "circle_invalid"}));
    run_ok(&mut s, "data_tools", json!({"action": "group", "rows": "2:4"}));
    run_ok(&mut s, "data_tools", json!({"action": "outline_settings", "summaryBelow": true}));
    run_ok(&mut s, "data_tools", json!({"action": "ungroup", "rows": "2:4"}));
    run_ok(&mut s, "data_tools", json!({"action": "from_text_csv", "text": "K,V\na,1\na,1\nb,2", "sheet": "CsvImport"}));
    run_ok(&mut s, "data_tools", json!({"action": "remove_duplicates", "range": "A1:B4", "header": true}));
    run_ok(&mut s, "data_tools", json!({"action": "queries_connections"}));
    run_ok(&mut s, "manage_sheets", json!({"action": "activate", "sheet": "Sheet1"}));

    // 12. manage_formulas (defined names, auditing, calculation)
    run_ok(&mut s, "manage_formulas", json!({"action": "define_name", "name": "SalesTotals", "refersTo": "=Sheet1!$E$2:$E$5"}));
    let names = run_ok(&mut s, "manage_formulas", json!({"action": "list_names"}));
    assert!(names.to_string().contains("SalesTotals"));
    run_ok(&mut s, "manage_formulas", json!({"action": "calculate_now"}));
    run_ok(&mut s, "manage_formulas", json!({"action": "calculation_options", "mode": "automatic"}));
    run_ok(&mut s, "manage_formulas", json!({"action": "trace_precedents", "cell": "E2"}));
    run_ok(&mut s, "manage_formulas", json!({"action": "remove_arrows"}));
    run_ok(&mut s, "manage_formulas", json!({"action": "error_checking"}));
    run_ok(&mut s, "manage_formulas", json!({"action": "evaluate_steps", "cell": "E2"}));
    run_ok(&mut s, "manage_formulas", json!({"action": "watch_window", "add": "Sheet1!E2"}));
    run_ok(&mut s, "manage_formulas", json!({"action": "delete_name", "name": "SalesTotals"}));

    // 13. analyze_data (Goal Seek, Scenarios, Solver LP, Analysis ToolPak)
    run_ok(&mut s, "manage_sheets", json!({"action": "add", "name": "Analysis"}));
    run_ok(&mut s, "set_cell", json!({"cell": "A1", "input": "2"}));
    run_ok(&mut s, "set_cell", json!({"cell": "A2", "input": "=A1*5+10"}));
    let gs = run_ok(&mut s, "analyze_data", json!({"action": "goal_seek", "set": "A2", "to": 35, "changing": "A1"}));
    assert_eq!(gs["converged"], true, "goal_seek failed: {gs}");
    assert!((run_ok(&mut s, "get_cell", json!({"cell": "A1"}))["value"].as_f64().unwrap() - 5.0).abs() < 1e-2);

    run_ok(&mut s, "analyze_data", json!({"action": "scenario_add", "name": "Base", "changing": "A1", "values": [5]}));
    run_ok(&mut s, "analyze_data", json!({"action": "scenario_add", "name": "High", "changing": "A1", "values": [10]}));
    run_ok(&mut s, "analyze_data", json!({"action": "scenario_list"}));
    run_ok(&mut s, "analyze_data", json!({"action": "scenario_show", "name": "High"}));
    run_ok(&mut s, "analyze_data", json!({"action": "scenario_delete", "name": "High"}));

    // Solver LP: maximize 3*B1 + 2*B2 subject to B1 + B2 <= 10, B1 <= 6
    run_ok(&mut s, "write_range", json!({"range": "B1", "values": [[0], [0], ["=3*B1+2*B2"], ["=B1+B2"]]}));
    let sol = run_ok(
        &mut s,
        "analyze_data",
        json!({
            "action": "solver",
            "objective": "B3",
            "goal": "max",
            "variables": "B1:B2",
            "constraints": ["B4 <= 10", "B1 <= 6"],
            "method": "simplex"
        }),
    );
    assert_eq!(sol["status"], "optimal", "solver failed: {sol}");
    assert!((sol["objective"].as_f64().unwrap() - 26.0).abs() < 1e-4, "{sol}");
    run_ok(&mut s, "analyze_data", json!({"action": "solver_reset"}));

    // Analysis ToolPak descriptive statistics
    run_ok(&mut s, "write_range", json!({"range": "D1", "values": [["Val"], [10], [20], [30], [40], [50]]}));
    run_ok(
        &mut s,
        "analyze_data",
        json!({"action": "analysis_toolpak", "tool": "descriptive", "range": "D1:D6", "output": "F1", "params": {"labels": true}}),
    );

    // 14. manage_review (comments, notes, protection, stats, accessibility, spelling)
    run_ok(&mut s, "manage_review", json!({"action": "new_comment", "cell": "A1", "text": "Check assumption", "author": "QA"}));
    run_ok(&mut s, "manage_review", json!({"action": "reply_comment", "cell": "A1", "text": "Confirmed", "author": "QA"}));
    run_ok(&mut s, "manage_review", json!({"action": "resolve_comment", "cell": "A1", "resolved": true}));
    run_ok(&mut s, "manage_review", json!({"action": "delete_comment", "cell": "A1"}));
    run_ok(&mut s, "manage_review", json!({"action": "new_note", "cell": "A2", "text": "Legacy note"}));
    run_ok(&mut s, "manage_review", json!({"action": "protect_sheet", "password": "pw"}));
    run_ok(&mut s, "manage_review", json!({"action": "unprotect_sheet", "password": "pw"}));
    run_ok(&mut s, "manage_review", json!({"action": "workbook_statistics"}));
    run_ok(&mut s, "manage_review", json!({"action": "check_accessibility"}));
    run_ok(&mut s, "manage_review", json!({"action": "add_to_dictionary", "word": "GridCraft"}));
    let sp = call(&mut s, "manage_review", json!({"action": "spelling"}));
    assert!(sp["isError"] == false || text_of(&sp).contains("No dictionary is available"), "unexpected spelling result: {sp}");

    // 15. insert_object (shapes, textbox, hyperlink, symbol, equation, WordArt, checkbox, controls, ink)
    let sh_obj = run_ok(&mut s, "insert_object", json!({"action": "shape", "kind": "rectangle", "at": "H2", "text": "Box"}));
    let sh_id = sh_obj["id"].as_u64().or_else(|| sh_obj["shape"].as_u64()).unwrap_or(1);
    run_ok(&mut s, "insert_object", json!({"action": "move", "kind": "shape", "id": sh_id, "at": "I2"}));
    run_ok(&mut s, "insert_object", json!({"action": "delete", "kind": "shape", "id": sh_id}));
    run_ok(&mut s, "insert_object", json!({"action": "text_box", "at": "H6", "text": "Callout"}));
    run_ok(&mut s, "insert_object", json!({"action": "hyperlink", "cell": "A5", "target": "https://example.com", "text": "Docs"}));
    run_ok(&mut s, "insert_object", json!({"action": "symbol", "char": "€"}));
    run_ok(&mut s, "insert_object", json!({"action": "equation", "latex": "E = mc^2", "at": "H10"}));
    run_ok(&mut s, "insert_object", json!({"action": "word_art", "text": "Q4 Report", "at": "H14", "style": "Classic"}));
    run_ok(&mut s, "insert_object", json!({"action": "checkbox", "range": "A6:A6"}));
    run_ok(&mut s, "insert_object", json!({"action": "toggle_checkbox", "cell": "A6"}));
    let btn = run_ok(&mut s, "insert_object", json!({"action": "slider", "at": "H18", "link": "$A$7", "min": 0, "max": 100, "value": 42}));
    let ctrl_id = btn["control"].as_u64().unwrap();
    run_ok(&mut s, "insert_object", json!({"action": "control_set_value", "id": ctrl_id, "value": 55}));
    run_ok(&mut s, "insert_object", json!({"action": "control_list"}));
    run_ok(&mut s, "insert_object", json!({"action": "ink_stroke", "points": [[10.0, 10.0], [50.0, 40.0]]}));
    run_ok(&mut s, "insert_object", json!({"action": "selection_pane"}));

    // 16. configure_view (freeze, zoom, gridlines, page views, custom views)
    run_ok(&mut s, "configure_view", json!({"action": "freeze_panes", "cell": "B2"}));
    run_ok(&mut s, "configure_view", json!({"action": "unfreeze_panes"}));
    run_ok(&mut s, "configure_view", json!({"action": "zoom", "percent": 120}));
    run_ok(&mut s, "configure_view", json!({"action": "zoom_100"}));
    run_ok(&mut s, "configure_view", json!({"action": "gridlines", "on": true}));
    run_ok(&mut s, "configure_view", json!({"action": "headings", "on": true}));
    run_ok(&mut s, "configure_view", json!({"action": "page_layout"}));
    run_ok(&mut s, "configure_view", json!({"action": "normal"}));
    run_ok(&mut s, "configure_view", json!({"action": "custom_views", "save": "DefaultView"}));

    // 17. page_layout (page setup, theme, print preview, PDF/CSV/HTML export, properties)
    run_ok(&mut s, "page_layout", json!({"action": "orientation", "orientation": "landscape"}));
    run_ok(&mut s, "page_layout", json!({"action": "margins", "preset": "narrow"}));
    run_ok(&mut s, "page_layout", json!({"action": "size", "paper": "A4"}));
    run_ok(&mut s, "page_layout", json!({"action": "print_area", "range": "A1:F10"}));
    run_ok(&mut s, "page_layout", json!({"action": "header_footer", "header": "&CQuarterly Report"}));
    run_ok(&mut s, "page_layout", json!({"action": "theme", "name": "Ocean"}));
    run_ok(&mut s, "page_layout", json!({"action": "print_preview"}));
    run_ok(&mut s, "page_layout", json!({"action": "properties", "title": "QA Workbook", "author": "GridCraft QA"}));
    let pdf_path = tmp("qa_all_tools.pdf").to_string_lossy().to_string();
    let csv_path = tmp("qa_all_tools.csv").to_string_lossy().to_string();
    let html_path = tmp("qa_all_tools.html").to_string_lossy().to_string();
    run_ok(&mut s, "page_layout", json!({"action": "export_pdf", "path": pdf_path}));
    run_ok(&mut s, "page_layout", json!({"action": "export_csv", "path": csv_path}));
    run_ok(&mut s, "page_layout", json!({"action": "export_html", "path": html_path}));
    run_ok(&mut s, "page_layout", json!({"action": "save_bytes", "format": "csv"}));
    let _ = std::fs::remove_file(&pdf_path);
    let _ = std::fs::remove_file(&csv_path);
    let _ = std::fs::remove_file(&html_path);

    // 18. run_automation (Python cell, scripts, macros, undo history)
    run_ok(&mut s, "run_automation", json!({"action": "python_set", "cell": "C10", "code": "1 + 1"}));
    run_ok(&mut s, "run_automation", json!({"action": "python_output", "cell": "C10", "mode": "value"}));
    run_ok(
        &mut s,
        "run_automation",
        json!({"action": "script_new", "name": "BoldA1", "commands": [{"command": "home.bold", "params": {"range": "A1", "on": true}}]}),
    );
    run_ok(&mut s, "run_automation", json!({"action": "script_list"}));
    run_ok(&mut s, "run_automation", json!({"action": "script_run", "name": "BoldA1"}));
    run_ok(&mut s, "run_automation", json!({"action": "script_delete", "name": "BoldA1"}));
    run_ok(&mut s, "run_automation", json!({"action": "macro_list"}));
    run_ok(&mut s, "run_automation", json!({"action": "history_list"}));

    // 19. File save/open/new, undo/redo, inspect, ui_control, screenshot
    let wb_path = tmp("qa_full_mcp.xlsx").to_string_lossy().to_string();
    run_ok(&mut s, "save_workbook", json!({"path": wb_path}));
    run_ok(&mut s, "undo", json!({"steps": 1}));
    run_ok(&mut s, "redo", json!({"steps": 1}));
    assert!(!run_ok(&mut s, "inspect_workbook", json!({}))["sheets"].as_array().unwrap().is_empty());
    run_ok(&mut s, "new_workbook", json!({}));
    run_ok(&mut s, "open_workbook", json!({"path": wb_path}));
    let _ = std::fs::remove_file(&wb_path);

    // ui_control: engine.journal works in headless; UI-only methods report NO_UI cleanly.
    run_ok(&mut s, "ui_control", json!({"method": "engine.journal"}));
    assert!(fails(&mut s, "ui_control", json!({"method": "ui.inspect"})).contains("no UI in headless mode"));
    tested.insert("screenshot".into());
    assert!(fails(&mut s, "screenshot", json!({"path": "/tmp/qa.png"})).contains("no UI in headless mode"));

    // Prove 100% of all 43 MCP tools were tested!
    let untested: Vec<&String> = all_tools.difference(&tested).collect();
    assert!(untested.is_empty(), "untested MCP tools remaining: {untested:?}");
}

#[test]
fn cross_sheet_tools_target_non_active_sheet_without_mutating_sheet1() {
    let mut s = server();
    ok(&mut s, "write_range", json!({"range": "A1", "values": [["Item", "Qty"], ["Pen", 5], ["Book", 12]]}));
    ok(&mut s, "create_table", json!({"range": "A1:B3", "name": "Sheet1Tbl", "style": "TableStyleMedium2"}));

    // Add Sheet2, populate it, create a table on it, then switch back to Sheet1!
    ok(&mut s, "manage_sheets", json!({"action": "add", "name": "Sheet2"}));
    ok(&mut s, "write_range", json!({"sheet": "Sheet2", "range": "A1", "values": [["Fruit", "Total"], ["Apple", 30], ["Banana", 10], ["Mango", 20]]}));
    ok(&mut s, "manage_sheets", json!({"action": "activate", "sheet": "Sheet1"}));

    // Target Sheet2 while Sheet1 stays active: create_table, restyle via create_table, format_range, sort_range, filter, chart!
    ok(&mut s, "create_table", json!({"sheet": "Sheet2", "range": "A1:B4", "name": "Sheet2Tbl", "style": "TableStyleMedium2"}));
    ok(&mut s, "create_table", json!({"sheet": "Sheet2", "range": "A1:B4", "style": "TableStyleLight9"}));
    ok(&mut s, "manage_table", json!({"action": "style", "sheet": "Sheet2", "table": 1, "style": "TableStyleMedium4"}));
    ok(&mut s, "format_range", json!({"sheet": "Sheet2", "range": "A1:B1", "bold": true}));
    ok(&mut s, "sort_range", json!({"sheet": "Sheet2", "range": "A1:B4", "keys": [{"column": "B", "order": "desc"}], "header": true}));
    ok(&mut s, "filter", json!({"sheet": "Sheet2", "range": "A1:B4", "column": "A", "values": ["Apple", "Mango"]}));
    let ch = ok(&mut s, "insert_chart", json!({"sheet": "Sheet2", "range": "A1:B4", "type": "column", "title": "Fruit Chart"}));
    let ch_id = ch["chart"].as_u64().unwrap();
    ok(&mut s, "manage_chart", json!({"action": "set", "sheet": "Sheet2", "chart": ch_id, "title": "Fruit Renamed"}));

    let info = ok(&mut s, "inspect_workbook", json!({}));
    assert_eq!(info["activeSheet"], 0, "Sheet1 must remain active");
    assert_eq!(info["sheets"][0]["tables"][0]["style"], "TableStyleMedium2", "Sheet1 table style must be untouched");
    assert!(info["sheets"][0]["charts"].as_array().unwrap().is_empty(), "Sheet1 must have no chart");
    assert_eq!(info["sheets"][1]["tables"][0]["style"], "TableStyleMedium4", "Sheet2 table style must be updated");
    assert_eq!(info["sheets"][1]["charts"][0]["title"], "Fruit Renamed");

    let vals = ok(&mut s, "read_range", json!({"sheet": "Sheet2", "range": "A1:B4"}))["values"].clone();
    assert_eq!(vals[1][0], "Apple");
    assert_eq!(vals[1][1], 30.0);
    assert_eq!(vals[2][0], "Mango");
}
