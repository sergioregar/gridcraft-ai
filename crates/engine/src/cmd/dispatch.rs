//! Shared command-alias resolution and domain-action dispatch for MCP and the built-in AI Agent.
//!
//! Every GridCraft feature lives in [`super::command_specs`] (388+ registered engine commands).
//! This module provides two pure, read-only mapping layers shared by both `gridcraft-mcp` and
//! `gridcraft-ui-egui` (zero UI dependencies):
//!
//! 1. [`resolve_command_alias`]: maps intuitive LLM/SLM command names (e.g. `sheet.add`,
//!    `row.insert`, `freeze`, `pivot.create`, `comment.add`, `export.pdf`) to GridCraft's exact
//!    canonical ribbon command IDs (`home.insertSheet`, `home.insertRows`, `view.freezePanes`, …).
//! 2. [`resolve_domain_action`]: maps every action of the 18 high-level domain tools
//!    (`manage_sheets`, `manage_rows_columns`, `edit_range`, `find_replace`, `manage_table`,
//!    `manage_chart`, `manage_pivot`, `manage_slicer`, `conditional_format`, `insert_sparkline`,
//!    `data_tools`, `manage_formulas`, `analyze_data`, `manage_review`, `insert_object`,
//!    `configure_view`, `page_layout`, `run_automation`) directly to `(command_id, params)`.

use serde_json::{Map, Value, json};

/// Canonical command aliases for intuitive names models often emit in `execute_command`.
pub const COMMAND_ALIASES: &[(&str, &str)] = &[
    // Sheets
    ("sheet.add", "home.insertSheet"),
    ("sheet.insert", "home.insertSheet"),
    ("sheet.new", "home.insertSheet"),
    ("sheet.create", "home.insertSheet"),
    ("sheets.add", "home.insertSheet"),
    ("sheets.insert", "home.insertSheet"),
    ("worksheet.add", "home.insertSheet"),
    ("add_sheet", "home.insertSheet"),
    ("insert_sheet", "home.insertSheet"),
    ("new_sheet", "home.insertSheet"),
    ("create_sheet", "home.insertSheet"),
    ("sheet.delete", "home.deleteSheet"),
    ("sheet.remove", "home.deleteSheet"),
    ("sheets.delete", "home.deleteSheet"),
    ("delete_sheet", "home.deleteSheet"),
    ("remove_sheet", "home.deleteSheet"),
    ("sheet.copy", "sheet.move"),
    ("sheet.duplicate", "sheet.move"),
    ("copy_sheet", "sheet.move"),
    ("duplicate_sheet", "sheet.move"),
    ("sheet.select", "sheet.activate"),
    ("sheet.switch", "sheet.activate"),
    ("switch_sheet", "sheet.activate"),
    ("activate_sheet", "sheet.activate"),
    ("sheet.color", "sheet.tabColor"),
    ("tab.color", "sheet.tabColor"),
    ("tab_color", "sheet.tabColor"),
    ("rename_sheet", "sheet.rename"),
    ("hide_sheet", "sheet.hide"),
    ("unhide_sheet", "sheet.unhide"),
    // Rows, columns & cells
    ("row.insert", "home.insertRows"),
    ("rows.insert", "home.insertRows"),
    ("sheet.insertRows", "home.insertRows"),
    ("insert_row", "home.insertRows"),
    ("insert_rows", "home.insertRows"),
    ("row.delete", "home.deleteRows"),
    ("rows.delete", "home.deleteRows"),
    ("sheet.deleteRows", "home.deleteRows"),
    ("delete_row", "home.deleteRows"),
    ("delete_rows", "home.deleteRows"),
    ("col.insert", "home.insertColumns"),
    ("cols.insert", "home.insertColumns"),
    ("column.insert", "home.insertColumns"),
    ("columns.insert", "home.insertColumns"),
    ("sheet.insertColumns", "home.insertColumns"),
    ("insert_col", "home.insertColumns"),
    ("insert_column", "home.insertColumns"),
    ("insert_columns", "home.insertColumns"),
    ("col.delete", "home.deleteColumns"),
    ("cols.delete", "home.deleteColumns"),
    ("column.delete", "home.deleteColumns"),
    ("columns.delete", "home.deleteColumns"),
    ("sheet.deleteColumns", "home.deleteColumns"),
    ("delete_col", "home.deleteColumns"),
    ("delete_column", "home.deleteColumns"),
    ("delete_columns", "home.deleteColumns"),
    ("row.height", "home.rowHeight"),
    ("rows.height", "home.rowHeight"),
    ("set_row_height", "home.rowHeight"),
    ("col.width", "home.columnWidth"),
    ("cols.width", "home.columnWidth"),
    ("column.width", "home.columnWidth"),
    ("columns.width", "home.columnWidth"),
    ("set_column_width", "home.columnWidth"),
    ("autofit", "home.autofitColumnWidth"),
    ("autofit.columns", "home.autofitColumnWidth"),
    ("autofit_columns", "home.autofitColumnWidth"),
    ("col.autofit", "home.autofitColumnWidth"),
    ("column.autofit", "home.autofitColumnWidth"),
    ("autofit.rows", "home.autofitRowHeight"),
    ("autofit_rows", "home.autofitRowHeight"),
    ("row.autofit", "home.autofitRowHeight"),
    ("row.hide", "home.hideRows"),
    ("hide_rows", "home.hideRows"),
    ("row.unhide", "home.unhideRows"),
    ("unhide_rows", "home.unhideRows"),
    ("col.hide", "home.hideColumns"),
    ("column.hide", "home.hideColumns"),
    ("hide_columns", "home.hideColumns"),
    ("col.unhide", "home.unhideColumns"),
    ("column.unhide", "home.unhideColumns"),
    ("unhide_columns", "home.unhideColumns"),
    ("merge", "home.mergeCells"),
    ("cell.merge", "home.mergeCells"),
    ("cells.merge", "home.mergeCells"),
    ("merge_cells", "home.mergeCells"),
    ("merge_center", "home.mergeCenter"),
    ("mergeAndCenter", "home.mergeCenter"),
    ("unmerge", "home.unmergeCells"),
    ("cell.unmerge", "home.unmergeCells"),
    ("unmerge_cells", "home.unmergeCells"),
    // Formatting
    ("fill", "home.fillColor"),
    ("bgColor", "home.fillColor"),
    ("background_color", "home.fillColor"),
    ("fill_color", "home.fillColor"),
    ("textColor", "home.fontColor"),
    ("font_color", "home.fontColor"),
    ("fontFamily", "home.fontName"),
    ("font_name", "home.fontName"),
    ("font_size", "home.fontSize"),
    ("number_format", "home.numberFormat"),
    ("numfmt", "home.numberFormat"),
    ("border", "home.borders"),
    ("set_borders", "home.borders"),
    ("wrap", "home.wrapText"),
    ("wrap_text", "home.wrapText"),
    ("align.left", "home.alignLeft"),
    ("align.center", "home.alignCenter"),
    ("align.right", "home.alignRight"),
    ("align.top", "home.alignTop"),
    ("align.middle", "home.alignMiddle"),
    ("align.bottom", "home.alignBottom"),
    ("condformat.add", "home.conditionalFormat"),
    ("condFormat", "home.conditionalFormat"),
    ("conditional_format", "home.conditionalFormat"),
    ("condformat.clear", "home.clearRules"),
    ("clear_rules", "home.clearRules"),
    // Editing, clipboard, find & replace
    ("clear", "edit.clearAll"),
    ("clear_all", "edit.clearAll"),
    ("range.clear", "edit.clearAll"),
    ("clear_contents", "edit.clearContents"),
    ("range.clearContents", "edit.clearContents"),
    ("clear_formats", "edit.clearFormats"),
    ("range.clearFormats", "edit.clearFormats"),
    ("paste_special", "edit.pasteSpecial"),
    ("go_to", "edit.goTo"),
    ("goto", "edit.goTo"),
    ("goto_special", "edit.goToSpecial"),
    ("go_to_special", "edit.goToSpecial"),
    ("fill_down", "edit.fillDown"),
    ("fill_right", "edit.fillRight"),
    ("fill_up", "edit.fillUp"),
    ("fill_left", "edit.fillLeft"),
    ("fill_series", "edit.fillSeries"),
    ("auto_fill", "edit.autoFill"),
    ("flash_fill", "data.flashFill"),
    // Data, sort, filter, pivot, solver, what-if, forecast, toolpak
    ("sort_asc", "data.sortAscending"),
    ("sort_desc", "data.sortDescending"),
    ("filter_by", "data.filterBy"),
    ("clear_filter", "data.clearFilter"),
    ("remove_duplicates", "data.removeDuplicates"),
    ("dedupe", "data.removeDuplicates"),
    ("text_to_columns", "data.textToColumns"),
    ("validation.set", "data.validation"),
    ("data_validation", "data.validation"),
    ("group_rows", "data.group"),
    ("goal_seek", "data.goalSeek"),
    ("forecast.create", "data.forecastSheet"),
    ("forecast", "data.forecastSheet"),
    ("solver.solve", "data.solver"),
    ("solver.run", "data.solver"),
    ("toolpak", "data.analysisToolPak"),
    ("data.analysis", "data.analysisToolPak"),
    ("pivot.create", "insert.pivotTable"),
    ("pivot.add", "insert.pivotTable"),
    ("create_pivot", "insert.pivotTable"),
    ("pivot.chart", "insert.pivotChart"),
    // Insert objects, charts, tables, sparklines, slicers
    ("chart.create", "insert.chart"),
    ("chart.add", "insert.chart"),
    ("chart.insert", "insert.chart"),
    ("add_chart", "insert.chart"),
    ("table.create", "insert.table"),
    ("table.add", "insert.table"),
    ("table.insert", "insert.table"),
    ("sparkline.add", "insert.sparkline"),
    ("sparkline.create", "insert.sparkline"),
    ("sparkline.insert", "insert.sparkline"),
    ("slicer.add", "insert.slicer"),
    ("slicer.create", "insert.slicer"),
    ("slicer.insert", "insert.slicer"),
    ("hyperlink", "insert.link"),
    ("hyperlink.add", "insert.link"),
    ("link.add", "insert.link"),
    ("link.insert", "insert.link"),
    ("add_link", "insert.link"),
    ("shape.add", "insert.shape"),
    ("shape.insert", "insert.shape"),
    ("add_shape", "insert.shape"),
    ("textbox.add", "insert.textBox"),
    ("textbox.insert", "insert.textBox"),
    ("picture.add", "insert.picture"),
    ("picture.insert", "insert.picture"),
    ("image.add", "insert.picture"),
    ("image.insert", "insert.picture"),
    ("equation.add", "insert.equation"),
    ("equation.insert", "insert.equation"),
    ("wordart.add", "insert.wordArt"),
    ("wordart.insert", "insert.wordArt"),
    ("checkbox.add", "insert.checkbox"),
    ("checkbox.insert", "insert.checkbox"),
    ("button.add", "insert.button"),
    ("button.insert", "insert.button"),
    ("slider.add", "insert.slider"),
    ("slider.insert", "insert.slider"),
    ("spinbutton.add", "insert.spinButton"),
    ("icon.add", "insert.icons"),
    ("symbol.insert", "insert.symbol"),
    // Formulas & names
    ("name.define", "formulas.defineName"),
    ("name.add", "formulas.defineName"),
    ("name.create", "formulas.defineName"),
    ("define_name", "formulas.defineName"),
    ("namedRange.add", "formulas.defineName"),
    ("name.delete", "formulas.deleteName"),
    ("name.remove", "formulas.deleteName"),
    ("delete_name", "formulas.deleteName"),
    ("name.list", "formulas.nameManager"),
    ("names.list", "formulas.nameManager"),
    ("auto_sum", "formulas.autoSum"),
    ("recalc", "formulas.calculateNow"),
    ("recalculate", "formulas.calculateNow"),
    ("calculate", "formulas.calculateNow"),
    ("show_formulas", "formulas.showFormulas"),
    ("trace_precedents", "formulas.tracePrecedents"),
    ("trace_dependents", "formulas.traceDependents"),
    ("trace_error", "formulas.traceError"),
    ("error_check", "formulas.errorChecking"),
    // Review, comments, notes & protection
    ("comment.add", "review.newComment"),
    ("comment.new", "review.newComment"),
    ("comment.create", "review.newComment"),
    ("add_comment", "review.newComment"),
    ("new_comment", "review.newComment"),
    ("comment.delete", "review.deleteComment"),
    ("delete_comment", "review.deleteComment"),
    ("comment.reply", "review.replyComment"),
    ("reply_comment", "review.replyComment"),
    ("comment.resolve", "review.resolveComment"),
    ("resolve_comment", "review.resolveComment"),
    ("note.add", "review.newNote"),
    ("note.new", "review.newNote"),
    ("add_note", "review.newNote"),
    ("new_note", "review.newNote"),
    ("protect", "review.protectSheet"),
    ("protect.sheet", "review.protectSheet"),
    ("sheet.protect", "review.protectSheet"),
    ("protect_sheet", "review.protectSheet"),
    ("unprotect", "review.unprotectSheet"),
    ("unprotect.sheet", "review.unprotectSheet"),
    ("sheet.unprotect", "review.unprotectSheet"),
    ("unprotect_sheet", "review.unprotectSheet"),
    ("protect.workbook", "review.protectWorkbook"),
    ("workbook.protect", "review.protectWorkbook"),
    ("protect_workbook", "review.protectWorkbook"),
    ("spellcheck", "review.spelling"),
    ("check_accessibility", "review.checkAccessibility"),
    ("workbook_stats", "review.workbookStatistics"),
    // View, page layout, export & automation
    ("freeze", "view.freezePanes"),
    ("freeze_panes", "view.freezePanes"),
    ("sheet.freeze", "view.freezePanes"),
    ("unfreeze", "view.unfreezePanes"),
    ("unfreeze_panes", "view.unfreezePanes"),
    ("sheet.unfreeze", "view.unfreezePanes"),
    ("freeze_top_row", "view.freezeTopRow"),
    ("freeze_first_column", "view.freezeFirstColumn"),
    ("export.pdf", "file.exportPdf"),
    ("export_pdf", "file.exportPdf"),
    ("pdf.export", "file.exportPdf"),
    ("export.csv", "file.exportCsv"),
    ("export_csv", "file.exportCsv"),
    ("csv.export", "file.exportCsv"),
    ("export.html", "file.exportHtml"),
    ("export_html", "file.exportHtml"),
    ("html.export", "file.exportHtml"),
    ("print_area", "pageLayout.printArea"),
    ("page_setup", "pageLayout.pageSetup"),
    ("header_footer", "pageLayout.headerFooter"),
    ("python.run", "python.set"),
    ("cell.python", "python.set"),
    ("macro.create", "macro.save"),
    ("macro.add", "macro.save"),
    ("script.create", "automate.newScript"),
    ("script.add", "automate.newScript"),
    ("script.run", "automate.runScript"),
    ("script.list", "automate.allScripts"),
];

/// Map an intuitive model-supplied command alias (e.g. `"sheet.add"`, `"freeze"`, `"pivot.create"`)
/// or unique short suffix (e.g. `"bold"` -> `"home.bold"`, `"exportPdf"` -> `"file.exportPdf"`)
/// to its exact canonical GridCraft command ID.
pub fn resolve_command_alias(raw: &str) -> Option<&'static str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some((_, id)) = COMMAND_ALIASES.iter().find(|(alias, _)| alias.eq_ignore_ascii_case(trimmed)) {
        return Some(*id);
    }
    if !trimmed.contains('.') {
        let suffix = format!(".{}", trimmed.to_ascii_lowercase());
        let mut hit: Option<&'static str> = None;
        for spec in super::command_specs() {
            if spec.id.to_ascii_lowercase().ends_with(&suffix) {
                if hit.is_some() {
                    return None; // ambiguous suffix
                }
                hit = Some(spec.id);
            }
        }
        if hit.is_some() {
            return hit;
        }
    }
    None
}

/// Complete static table of `(domain_tool_name, action_name, engine_command_id)` mappings.
/// Used both at runtime and in automated QA tests to guarantee every action resolves to a real
/// registered command in [`super::command_specs`].
pub const DOMAIN_ACTION_MAP: &[(&str, &str, &str)] = &[
    // 1. manage_sheets
    ("manage_sheets", "add", "home.insertSheet"),
    ("manage_sheets", "delete", "home.deleteSheet"),
    ("manage_sheets", "rename", "sheet.rename"),
    ("manage_sheets", "activate", "sheet.activate"),
    ("manage_sheets", "next", "sheet.next"),
    ("manage_sheets", "previous", "sheet.previous"),
    ("manage_sheets", "move", "sheet.move"),
    ("manage_sheets", "copy", "sheet.move"),
    ("manage_sheets", "hide", "sheet.hide"),
    ("manage_sheets", "unhide", "sheet.unhide"),
    ("manage_sheets", "tab_color", "sheet.tabColor"),
    // 2. manage_rows_columns
    ("manage_rows_columns", "insert_rows", "home.insertRows"),
    ("manage_rows_columns", "delete_rows", "home.deleteRows"),
    ("manage_rows_columns", "insert_columns", "home.insertColumns"),
    ("manage_rows_columns", "delete_columns", "home.deleteColumns"),
    ("manage_rows_columns", "insert_cells", "home.insertCells"),
    ("manage_rows_columns", "delete_cells", "home.deleteCells"),
    ("manage_rows_columns", "move_columns", "sheet.moveColumns"),
    ("manage_rows_columns", "row_height", "home.rowHeight"),
    ("manage_rows_columns", "column_width", "home.columnWidth"),
    ("manage_rows_columns", "default_width", "home.defaultWidth"),
    ("manage_rows_columns", "autofit_columns", "home.autofitColumnWidth"),
    ("manage_rows_columns", "autofit_rows", "home.autofitRowHeight"),
    ("manage_rows_columns", "hide_rows", "home.hideRows"),
    ("manage_rows_columns", "unhide_rows", "home.unhideRows"),
    ("manage_rows_columns", "hide_columns", "home.hideColumns"),
    ("manage_rows_columns", "unhide_columns", "home.unhideColumns"),
    ("manage_rows_columns", "merge", "home.mergeCells"),
    ("manage_rows_columns", "merge_across", "home.mergeAcross"),
    ("manage_rows_columns", "merge_center", "home.mergeCenter"),
    ("manage_rows_columns", "unmerge", "home.unmergeCells"),
    // 3. edit_range
    ("edit_range", "clear_all", "edit.clearAll"),
    ("edit_range", "clear_contents", "edit.clearContents"),
    ("edit_range", "clear_formats", "edit.clearFormats"),
    ("edit_range", "clear_comments", "edit.clearComments"),
    ("edit_range", "clear_hyperlinks", "edit.clearHyperlinks"),
    ("edit_range", "copy", "edit.copy"),
    ("edit_range", "cut", "edit.cut"),
    ("edit_range", "paste", "edit.paste"),
    ("edit_range", "paste_special", "edit.pasteSpecial"),
    ("edit_range", "clear_clipboard", "edit.clearClipboard"),
    ("edit_range", "insert_copied_cells", "home.insertCopiedCells"),
    ("edit_range", "fill_down", "edit.fillDown"),
    ("edit_range", "fill_up", "edit.fillUp"),
    ("edit_range", "fill_left", "edit.fillLeft"),
    ("edit_range", "fill_right", "edit.fillRight"),
    ("edit_range", "fill_series", "edit.fillSeries"),
    ("edit_range", "auto_fill", "edit.autoFill"),
    ("edit_range", "flash_fill", "edit.flashFill"),
    ("edit_range", "range_fill", "range.fill"),
    ("edit_range", "move_range", "range.move"),
    ("edit_range", "format_painter", "edit.formatPainter"),
    ("edit_range", "select_all", "edit.selectAll"),
    ("edit_range", "select_current_region", "selection.currentRegion"),
    ("edit_range", "select_row", "selection.row"),
    ("edit_range", "select_column", "selection.column"),
    ("edit_range", "selection_stats", "selection.stats"),
    // 4. find_replace
    ("find_replace", "find", "edit.find"),
    ("find_replace", "replace", "edit.replace"),
    ("find_replace", "go_to", "edit.goTo"),
    ("find_replace", "go_to_special", "edit.goToSpecial"),
    // 5. manage_table
    ("manage_table", "format_as_table", "home.formatAsTable"),
    ("manage_table", "rename", "table.rename"),
    ("manage_table", "resize", "table.resize"),
    ("manage_table", "style", "table.style"),
    ("manage_table", "total_row", "table.totalRow"),
    ("manage_table", "total_function", "table.totalFunction"),
    ("manage_table", "header_row", "table.headerRow"),
    ("manage_table", "banded_rows", "table.bandedRows"),
    ("manage_table", "banded_columns", "table.bandedColumns"),
    ("manage_table", "first_column", "table.firstColumn"),
    ("manage_table", "last_column", "table.lastColumn"),
    ("manage_table", "remove_duplicates", "table.removeDuplicates"),
    ("manage_table", "convert_to_range", "table.convertToRange"),
    ("manage_table", "insert_slicer", "table.insertSlicer"),
    ("manage_table", "summarize_pivot", "table.summarizePivot"),
    // 6. manage_chart
    ("manage_chart", "set", "chart.set"),
    ("manage_chart", "change_type", "chart.changeType"),
    ("manage_chart", "change_colors", "chart.changeColors"),
    ("manage_chart", "add_element", "chart.addElement"),
    ("manage_chart", "quick_layout", "chart.quickLayout"),
    ("manage_chart", "select_data", "chart.selectData"),
    ("manage_chart", "set_values_range", "chart.setValuesRange"),
    ("manage_chart", "switch_row_column", "chart.switchRowColumn"),
    ("manage_chart", "format_selection", "chart.formatSelection"),
    ("manage_chart", "shape_fill", "chart.shapeFill"),
    ("manage_chart", "shape_outline", "chart.shapeOutline"),
    ("manage_chart", "move", "chart.move"),
    ("manage_chart", "delete", "chart.delete"),
    ("manage_chart", "recommendations", "insert.chartRecommendations"),
    ("manage_chart", "recommended_chart", "insert.recommendedCharts"),
    // 7. manage_pivot
    ("manage_pivot", "create", "insert.pivotTable"),
    ("manage_pivot", "list", "pivot.list"),
    ("manage_pivot", "fields", "pivot.fields"),
    ("manage_pivot", "add_field", "pivot.addField"),
    ("manage_pivot", "remove_field", "pivot.removeField"),
    ("manage_pivot", "move_field", "pivot.moveField"),
    ("manage_pivot", "value_settings", "pivot.valueSettings"),
    ("manage_pivot", "filter", "pivot.filter"),
    ("manage_pivot", "sort", "pivot.sort"),
    ("manage_pivot", "group", "pivot.group"),
    ("manage_pivot", "collapse", "pivot.collapse"),
    ("manage_pivot", "layout", "pivot.layout"),
    ("manage_pivot", "report_layout", "pivot.reportLayout"),
    ("manage_pivot", "style", "pivot.style"),
    ("manage_pivot", "subtotals", "pivot.subtotals"),
    ("manage_pivot", "grand_totals", "pivot.grandTotals"),
    ("manage_pivot", "calculated_field", "pivot.calculatedField"),
    ("manage_pivot", "change_source", "pivot.changeSource"),
    ("manage_pivot", "options", "pivot.options"),
    ("manage_pivot", "show_details", "pivot.showDetails"),
    ("manage_pivot", "refresh", "pivot.refresh"),
    ("manage_pivot", "delete", "pivot.delete"),
    ("manage_pivot", "pivot_chart", "insert.pivotChart"),
    ("manage_pivot", "recommended", "insert.recommendedPivotTables"),
    // 8. manage_slicer
    ("manage_slicer", "insert", "insert.slicer"),
    ("manage_slicer", "toggle", "slicer.toggle"),
    ("manage_slicer", "clear", "slicer.clear"),
    ("manage_slicer", "select_all", "slicer.selectAll"),
    ("manage_slicer", "delete", "slicer.delete"),
    // 9. conditional_format
    ("conditional_format", "add", "home.conditionalFormat"),
    ("conditional_format", "clear", "home.clearRules"),
    ("conditional_format", "manage", "home.manageRules"),
    // 10. insert_sparkline (single-action tool, also accepts action="insert")
    ("insert_sparkline", "insert", "insert.sparkline"),
    // 11. data_tools
    ("data_tools", "remove_duplicates", "data.removeDuplicates"),
    ("data_tools", "text_to_columns", "data.textToColumns"),
    ("data_tools", "flash_fill", "data.flashFill"),
    ("data_tools", "validation", "data.validation"),
    ("data_tools", "validate", "data.validate"),
    ("data_tools", "validation_list", "data.validationList"),
    ("data_tools", "circle_invalid", "data.circleInvalid"),
    ("data_tools", "advanced_filter", "data.advancedFilter"),
    ("data_tools", "clear_filter", "data.clearFilter"),
    ("data_tools", "reapply_filter", "data.reapply"),
    ("data_tools", "group", "data.group"),
    ("data_tools", "ungroup", "data.ungroup"),
    ("data_tools", "show_detail", "data.showDetail"),
    ("data_tools", "hide_detail", "data.hideDetail"),
    ("data_tools", "show_levels", "data.showLevels"),
    ("data_tools", "outline_settings", "data.outlineSettings"),
    ("data_tools", "subtotal", "data.subtotal"),
    ("data_tools", "consolidate", "data.consolidate"),
    ("data_tools", "from_table_range", "data.fromTableRange"),
    ("data_tools", "from_text_csv", "data.fromTextCsv"),
    ("data_tools", "get_data", "data.getData"),
    ("data_tools", "queries_connections", "data.queriesConnections"),
    ("data_tools", "refresh_all", "data.refreshAll"),
    // 12. manage_formulas
    ("manage_formulas", "define_name", "formulas.defineName"),
    ("manage_formulas", "delete_name", "formulas.deleteName"),
    ("manage_formulas", "list_names", "formulas.nameManager"),
    ("manage_formulas", "create_from_selection", "formulas.createFromSelection"),
    ("manage_formulas", "paste_name", "formulas.pasteName"),
    ("manage_formulas", "auto_sum", "formulas.autoSum"),
    ("manage_formulas", "calculate_now", "formulas.calculateNow"),
    ("manage_formulas", "calculate_sheet", "formulas.calculateSheet"),
    ("manage_formulas", "calculation_options", "formulas.calculationOptions"),
    ("manage_formulas", "convert_to_number", "formulas.convertToNumber"),
    ("manage_formulas", "show_formulas", "formulas.showFormulas"),
    ("manage_formulas", "trace_precedents", "formulas.tracePrecedents"),
    ("manage_formulas", "trace_dependents", "formulas.traceDependents"),
    ("manage_formulas", "trace_error", "formulas.traceError"),
    ("manage_formulas", "select_precedents", "formulas.selectPrecedents"),
    ("manage_formulas", "select_dependents", "formulas.selectDependents"),
    ("manage_formulas", "remove_arrows", "formulas.removeArrows"),
    ("manage_formulas", "error_checking", "formulas.errorChecking"),
    ("manage_formulas", "evaluate_steps", "formulas.evaluateFormula"),
    ("manage_formulas", "watch_window", "formulas.watchWindow"),
    ("manage_formulas", "recently_used", "formulas.recentlyUsed"),
    // 13. analyze_data
    ("analyze_data", "goal_seek", "data.goalSeek"),
    ("analyze_data", "data_table", "data.dataTable"),
    ("analyze_data", "scenario_add", "data.scenarioAdd"),
    ("analyze_data", "scenario_show", "data.scenarioShow"),
    ("analyze_data", "scenario_delete", "data.scenarioDelete"),
    ("analyze_data", "scenario_list", "data.scenarioManager"),
    ("analyze_data", "scenario_summary", "data.scenarioSummary"),
    ("analyze_data", "forecast_sheet", "data.forecastSheet"),
    ("analyze_data", "solver", "data.solver"),
    ("analyze_data", "solver_report", "data.solverReport"),
    ("analyze_data", "solver_save_model", "data.solverSaveModel"),
    ("analyze_data", "solver_load_model", "data.solverLoadModel"),
    ("analyze_data", "solver_reset", "data.solverReset"),
    ("analyze_data", "analysis_toolpak", "data.analysisToolPak"),
    // 14. manage_review
    ("manage_review", "new_comment", "review.newComment"),
    ("manage_review", "reply_comment", "review.replyComment"),
    ("manage_review", "resolve_comment", "review.resolveComment"),
    ("manage_review", "delete_comment", "review.deleteComment"),
    ("manage_review", "next_comment", "review.nextComment"),
    ("manage_review", "previous_comment", "review.previousComment"),
    ("manage_review", "show_comments", "review.showComments"),
    ("manage_review", "new_note", "review.newNote"),
    ("manage_review", "show_note", "review.showNote"),
    ("manage_review", "show_all_notes", "review.showAllNotes"),
    ("manage_review", "convert_to_comments", "review.convertToComments"),
    ("manage_review", "protect_sheet", "review.protectSheet"),
    ("manage_review", "unprotect_sheet", "review.unprotectSheet"),
    ("manage_review", "protect_workbook", "review.protectWorkbook"),
    ("manage_review", "workbook_statistics", "review.workbookStatistics"),
    ("manage_review", "check_accessibility", "review.checkAccessibility"),
    ("manage_review", "spelling", "review.spelling"),
    ("manage_review", "change_spelling", "review.changeSpelling"),
    ("manage_review", "add_to_dictionary", "review.addToDictionary"),
    ("manage_review", "thesaurus", "review.thesaurus"),
    // 15. insert_object
    ("insert_object", "shape", "insert.shape"),
    ("insert_object", "text_box", "insert.textBox"),
    ("insert_object", "set_text", "shape.setText"),
    ("insert_object", "picture", "insert.picture"),
    ("insert_object", "hyperlink", "insert.link"),
    ("insert_object", "open_link", "link.open"),
    ("insert_object", "symbol", "insert.symbol"),
    ("insert_object", "icon", "insert.icons"),
    ("insert_object", "equation", "insert.equation"),
    ("insert_object", "edit_equation", "equation.edit"),
    ("insert_object", "word_art", "insert.wordArt"),
    ("insert_object", "format_word_art", "wordArt.set"),
    ("insert_object", "checkbox", "insert.checkbox"),
    ("insert_object", "toggle_checkbox", "cell.toggleCheckbox"),
    ("insert_object", "button", "insert.button"),
    ("insert_object", "slider", "insert.slider"),
    ("insert_object", "spin_button", "insert.spinButton"),
    ("insert_object", "control_list", "control.list"),
    ("insert_object", "control_format", "control.format"),
    ("insert_object", "control_set_value", "control.setValue"),
    ("insert_object", "control_assign", "control.assign"),
    ("insert_object", "control_press", "control.press"),
    ("insert_object", "ink_stroke", "draw.stroke"),
    ("insert_object", "ink_to_shape", "draw.inkToShape"),
    ("insert_object", "draw_pen", "draw.pen"),
    ("insert_object", "draw_eraser", "draw.eraser"),
    ("insert_object", "draw_lasso", "draw.lasso"),
    ("insert_object", "move", "object.move"),
    ("insert_object", "delete", "object.delete"),
    ("insert_object", "set_anchor_mode", "object.setAnchorMode"),
    ("insert_object", "align", "arrange.align"),
    ("insert_object", "group", "arrange.group"),
    ("insert_object", "rotate", "arrange.rotate"),
    ("insert_object", "bring_forward", "arrange.bringForward"),
    ("insert_object", "send_backward", "arrange.sendBackward"),
    ("insert_object", "selection_pane", "arrange.selectionPane"),
    // 16. configure_view
    ("configure_view", "freeze_panes", "view.freezePanes"),
    ("configure_view", "freeze_top_row", "view.freezeTopRow"),
    ("configure_view", "freeze_first_column", "view.freezeFirstColumn"),
    ("configure_view", "unfreeze_panes", "view.unfreezePanes"),
    ("configure_view", "split", "view.split"),
    ("configure_view", "zoom", "view.zoom"),
    ("configure_view", "zoom_100", "view.zoom100"),
    ("configure_view", "zoom_to_selection", "view.zoomToSelection"),
    ("configure_view", "gridlines", "view.gridlines"),
    ("configure_view", "headings", "view.headings"),
    ("configure_view", "formula_bar", "view.formulaBar"),
    ("configure_view", "show_zeros", "view.showZeros"),
    ("configure_view", "right_to_left", "view.rightToLeft"),
    ("configure_view", "show_sheet_tabs", "view.showSheetTabs"),
    ("configure_view", "show_outline_symbols", "view.showOutlineSymbols"),
    ("configure_view", "show_objects", "view.showObjects"),
    ("configure_view", "show_horizontal_scrollbar", "view.showHorizontalScrollBar"),
    ("configure_view", "show_vertical_scrollbar", "view.showVerticalScrollBar"),
    ("configure_view", "ruler", "view.ruler"),
    ("configure_view", "normal", "view.normal"),
    ("configure_view", "page_layout", "view.pageLayout"),
    ("configure_view", "page_break_preview", "view.pageBreakPreview"),
    ("configure_view", "custom_views", "view.customViews"),
    ("configure_view", "status_bar", "view.statusBar"),
    ("configure_view", "new_window", "view.newWindow"),
    ("configure_view", "activate_window", "window.activate"),
    ("configure_view", "close_window", "window.close"),
    ("configure_view", "hide_window", "view.hideWindow"),
    ("configure_view", "unhide_window", "view.unhideWindow"),
    ("configure_view", "arrange_all", "view.arrangeAll"),
    ("configure_view", "switch_windows", "view.switchWindows"),
    // 17. page_layout
    ("page_layout", "page_setup", "pageLayout.pageSetup"),
    ("page_layout", "orientation", "pageLayout.orientation"),
    ("page_layout", "margins", "pageLayout.margins"),
    ("page_layout", "size", "pageLayout.size"),
    ("page_layout", "print_area", "pageLayout.printArea"),
    ("page_layout", "print_titles", "pageLayout.printTitles"),
    ("page_layout", "header_footer", "pageLayout.headerFooter"),
    ("page_layout", "scale_to_fit", "pageLayout.scaleToFit"),
    ("page_layout", "breaks", "pageLayout.breaks"),
    ("page_layout", "print_gridlines", "pageLayout.printGridlines"),
    ("page_layout", "print_headings", "pageLayout.printHeadings"),
    ("page_layout", "background", "pageLayout.background"),
    ("page_layout", "theme", "pageLayout.theme"),
    ("page_layout", "theme_colors", "pageLayout.themeColors"),
    ("page_layout", "theme_fonts", "pageLayout.themeFonts"),
    ("page_layout", "theme_effects", "pageLayout.themeEffects"),
    ("page_layout", "print_preview", "file.printPreview"),
    ("page_layout", "print", "file.print"),
    ("page_layout", "export_pdf", "file.exportPdf"),
    ("page_layout", "export_csv", "file.exportCsv"),
    ("page_layout", "export_html", "file.exportHtml"),
    ("page_layout", "save_bytes", "file.saveBytes"),
    ("page_layout", "properties", "file.properties"),
    ("page_layout", "file_options", "file.options"),
    ("page_layout", "close_workbook", "file.close"),
    // 18. run_automation
    ("run_automation", "python_set", "python.set"),
    ("run_automation", "python_output", "python.output"),
    ("run_automation", "macro_list", "macro.list"),
    ("run_automation", "macro_get", "macro.get"),
    ("run_automation", "macro_save", "macro.save"),
    ("run_automation", "macro_run", "macro.run"),
    ("run_automation", "macro_check", "macro.check"),
    ("run_automation", "macro_delete", "macro.delete"),
    ("run_automation", "macro_rename", "macro.rename"),
    ("run_automation", "macro_record", "macro.record"),
    ("run_automation", "macro_debug", "macro.debug"),
    ("run_automation", "script_list", "automate.allScripts"),
    ("run_automation", "script_new", "automate.newScript"),
    ("run_automation", "script_run", "automate.runScript"),
    ("run_automation", "script_delete", "automate.deleteScript"),
    ("run_automation", "record_actions", "automate.recordActions"),
    ("run_automation", "trust_scripts", "automate.trustScripts"),
    ("run_automation", "stop_action", "automate.stopAction"),
    ("run_automation", "history_list", "history.list"),
];

/// Return all valid action names for one domain tool.
pub fn domain_tool_actions(tool: &str) -> Vec<&'static str> {
    DOMAIN_ACTION_MAP.iter().filter(|(t, _, _)| *t == tool).map(|(_, a, _)| *a).collect()
}

/// Merge `params` (if present as an object or JSON string) with top-level arguments, skipping
/// wrapper keys (`action`, `params`, `window`, `doc`).
fn merge_domain_params(args: &Map<String, Value>) -> Map<String, Value> {
    let mut out = match args.get("params") {
        Some(Value::Object(o)) => o.clone(),
        Some(Value::String(s)) => serde_json::from_str::<Value>(s).ok().and_then(|v| v.as_object().cloned()).unwrap_or_default(),
        _ => Map::new(),
    };
    for (k, v) in args {
        if v.is_null() || matches!(k.as_str(), "action" | "params" | "window" | "doc") {
            continue;
        }
        out.entry(k.clone()).or_insert_with(|| v.clone());
    }
    out
}

/// Resolve a domain tool invocation `(tool, args)` into `(canonical_command_id, engine_params)`.
pub fn resolve_domain_action(tool: &str, args: &Map<String, Value>) -> Result<(&'static str, Value), String> {
    if tool == "insert_sparkline" {
        let p = merge_domain_params(args);
        return Ok(("insert.sparkline", Value::Object(p)));
    }
    let raw_action = args.get("action").and_then(Value::as_str).map(str::trim).unwrap_or("");
    if raw_action.is_empty() {
        let valid = domain_tool_actions(tool);
        return Err(format!("missing `action` for `{tool}`; valid actions: {}", valid.join(", ")));
    }
    let Some((_, _, cmd_id)) = DOMAIN_ACTION_MAP.iter().find(|(t, a, _)| *t == tool && a.eq_ignore_ascii_case(raw_action)) else {
        let valid = domain_tool_actions(tool);
        return Err(format!("unknown action `{raw_action}` for `{tool}`; valid actions: {}", valid.join(", ")));
    };
    let mut p = merge_domain_params(args);

    // Ergonomic parameter normalization for common action semantics.
    if tool == "manage_sheets" && raw_action.eq_ignore_ascii_case("copy") {
        p.insert("copy".into(), json!(true));
    }
    if tool == "conditional_format" && raw_action.eq_ignore_ascii_case("clear") && !p.contains_key("range") && !p.contains_key("sheet") {
        p.insert("sheet".into(), json!(true));
    }

    Ok((cmd_id, Value::Object(p)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cmd::find_command;

    #[test]
    fn every_command_alias_maps_to_a_real_registered_engine_command() {
        for &(alias, target) in COMMAND_ALIASES {
            assert!(find_command(target).is_some(), "alias `{alias}` targets nonexistent command `{target}`");
        }
        assert_eq!(resolve_command_alias("sheet.add"), Some("home.insertSheet"));
        assert_eq!(resolve_command_alias("SHEET.DELETE"), Some("home.deleteSheet"));
        assert_eq!(resolve_command_alias("freeze"), Some("view.freezePanes"));
        assert_eq!(resolve_command_alias("pivot.create"), Some("insert.pivotTable"));
    }

    #[test]
    fn every_domain_action_maps_to_a_real_registered_engine_command() {
        for &(tool, action, target) in DOMAIN_ACTION_MAP {
            assert!(find_command(target).is_some(), "domain tool `{tool}` action `{action}` targets nonexistent command `{target}`");
        }
    }
}
