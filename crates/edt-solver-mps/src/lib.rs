//! Streaming free-format MPS and `.mps.gz` parser compliant with MIPLIB 2017 conventions.

use edt_solver_core::ColIdx;
use edt_solver_core::problem::{
    ConstraintRow, IndicatorConstraint, MipProblem, ObjSense, RowSense, VarType, Variable,
};
use flate2::read::GzDecoder;
use rustc_hash::FxHashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use thiserror::Error;

const MPS_INF_BOUND: f64 = 1e20;

/// Errors raised while reading or parsing an MPS file.
#[derive(Debug, Error)]
pub enum MpsError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("parse error on line {line}: {message}")]
    Parse { line: usize, message: String },
    #[error("unsupported MPS section '{section}' on line {line}")]
    UnsupportedSection { line: usize, section: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Section {
    None,
    ObjSense,
    ObjName,
    Rows,
    Columns,
    Rhs,
    Ranges,
    Bounds,
    Indicators,
    Endata,
}

#[derive(Debug, Clone, Copy)]
struct RawIndicator {
    row_idx: usize,
    col_idx: usize,
    active_val: bool,
    line_no: usize,
}

#[derive(Debug, Clone)]
struct RawRow {
    name: String,
    sense: RowSense,
    rhs: f64,
    lhs: f64,
    has_rhs: bool,
    cols: Vec<ColIdx>,
    vals: Vec<f64>,
}

#[derive(Debug, Clone)]
struct RawVar {
    name: String,
    is_int: bool,
    lb: Option<f64>,
    ub: Option<f64>,
    obj: f64,
}

/// Reads an uncompressed `.mps` or gzip-compressed `.mps.gz` file from disk.
///
/// # Errors
/// Returns `MpsError` if the file cannot be opened or violates MPS syntax.
pub fn read_mps_file(path: &Path) -> Result<MipProblem, MpsError> {
    let file = File::open(path)?;
    let is_gz = path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gz"));
    if is_gz {
        let reader = BufReader::new(GzDecoder::new(file));
        parse_mps(reader)
    } else {
        let reader = BufReader::new(file);
        parse_mps(reader)
    }
}

#[derive(Debug, Clone, Copy)]
enum ActiveVec {
    Rhs = 0,
    Range = 1,
    Bound = 2,
}

struct ObjSpec {
    sense: ObjSense,
    declared_name: Option<String>,
    row_name: Option<String>,
    offset: f64,
}

struct MpsParserState {
    section: Section,
    name: String,
    obj: ObjSpec,
    rows: Vec<RawRow>,
    row_map: FxHashMap<String, usize>,
    vars: Vec<RawVar>,
    var_map: FxHashMap<String, usize>,
    indicators: Vec<RawIndicator>,
    indicator_row_seen: FxHashMap<usize, usize>,
    in_int_block: bool,
    active_vecs: [Option<String>; 3],
    has_unsorted_row: bool,
}

impl Default for MpsParserState {
    fn default() -> Self {
        Self {
            section: Section::None,
            name: String::from("unnamed"),
            obj: ObjSpec {
                sense: ObjSense::Minimize,
                declared_name: None,
                row_name: None,
                offset: 0.0,
            },
            rows: Vec::new(),
            row_map: FxHashMap::default(),
            vars: Vec::new(),
            var_map: FxHashMap::default(),
            indicators: Vec::new(),
            indicator_row_seen: FxHashMap::default(),
            in_int_block: false,
            active_vecs: [None, None, None],
            has_unsorted_row: false,
        }
    }
}

impl MpsParserState {
    fn accept_active_vec(&mut self, kind: ActiveVec, name: Option<&str>) -> bool {
        let Some(vn) = name else {
            return true;
        };
        let slot = &mut self.active_vecs[kind as usize];
        match slot {
            None => {
                *slot = Some(vn.to_string());
                true
            }
            Some(active) => active == vn,
        }
    }

    fn parse_header(&mut self, trimmed: &str, line_no: usize) -> Result<bool, MpsError> {
        let mut parts = trimmed.split_whitespace();
        let header = parts.next().unwrap_or("");
        match header {
            "NAME" => {
                if let Some(n) = parts.next() {
                    self.name = n.to_string();
                }
                self.section = Section::None;
            }
            "OBJSENSE" => {
                if let Some(s) = parts.next() {
                    self.obj.sense = parse_sense_token(s, line_no)?;
                    self.section = Section::None;
                } else {
                    self.section = Section::ObjSense;
                }
            }
            "OBJNAME" => {
                if let Some(n) = parts.next() {
                    self.obj.declared_name = Some(n.to_string());
                    self.section = Section::None;
                } else {
                    self.section = Section::ObjName;
                }
            }
            "ROWS" => self.section = Section::Rows,
            "COLUMNS" => self.section = Section::Columns,
            "RHS" => self.section = Section::Rhs,
            "RANGES" => self.section = Section::Ranges,
            "BOUNDS" => self.section = Section::Bounds,
            "INDICATORS" => self.section = Section::Indicators,
            "ENDATA" => {
                self.section = Section::Endata;
                return Ok(true);
            }
            other => {
                return Err(MpsError::UnsupportedSection {
                    line: line_no,
                    section: other.to_string(),
                });
            }
        }
        Ok(false)
    }

    fn parse_row_line(&mut self, tokens: &[&str], line_no: usize) -> Result<(), MpsError> {
        if tokens.len() < 2 {
            return Err(MpsError::Parse {
                line: line_no,
                message: "ROWS entry requires sense and name".to_string(),
            });
        }
        let sense = match tokens[0] {
            "N" => RowSense::Free,
            "L" => RowSense::Le,
            "G" => RowSense::Ge,
            "E" => RowSense::Eq,
            s => {
                return Err(MpsError::Parse {
                    line: line_no,
                    message: format!("unknown row sense '{s}'"),
                });
            }
        };
        let rname = tokens[1].to_string();
        if sense == RowSense::Free {
            let is_declared = self.obj.declared_name.as_deref() == Some(rname.as_str());
            if is_declared || (self.obj.declared_name.is_none() && self.obj.row_name.is_none()) {
                self.obj.row_name = Some(rname);
                return Ok(());
            }
        }
        let (lhs, rhs) = match sense {
            RowSense::Le => (f64::NEG_INFINITY, 0.0),
            RowSense::Ge => (0.0, f64::INFINITY),
            RowSense::Eq => (0.0, 0.0),
            RowSense::Free => (f64::NEG_INFINITY, f64::INFINITY),
        };
        let idx = self.rows.len();
        self.row_map.insert(rname.clone(), idx);
        self.rows.push(RawRow {
            name: rname,
            sense,
            rhs,
            lhs,
            has_rhs: false,
            cols: Vec::new(),
            vals: Vec::new(),
        });
        Ok(())
    }

    fn parse_column_line(&mut self, tokens: &[&str], line_no: usize) -> Result<(), MpsError> {
        if tokens.len() >= 3 && tokens[1] == "'MARKER'" {
            match tokens[2] {
                "'INTORG'" => self.in_int_block = true,
                "'INTEND'" => self.in_int_block = false,
                _ => {}
            }
            return Ok(());
        }
        if tokens.len() < 3 || !(tokens.len() - 1).is_multiple_of(2) {
            return Err(MpsError::Parse {
                line: line_no,
                message: "COLUMNS entry requires variable name and (row, value) pairs".to_string(),
            });
        }
        let vname = tokens[0];
        let col_idx = if let Some(&idx) = self.var_map.get(vname) {
            if self.in_int_block {
                self.vars[idx].is_int = true;
            }
            idx
        } else {
            let idx = self.vars.len();
            self.var_map.insert(vname.to_string(), idx);
            self.vars.push(RawVar {
                name: vname.to_string(),
                is_int: self.in_int_block,
                lb: None,
                ub: None,
                obj: 0.0,
            });
            idx
        };

        for pair in tokens[1..].as_chunks::<2>().0 {
            let rname = pair[0];
            let val = parse_mps_float(pair[1], line_no, "COLUMNS", false)?;
            if val == 0.0 {
                continue;
            }
            if self.obj.row_name.as_deref() == Some(rname) {
                self.vars[col_idx].obj += val;
            } else if let Some(&r_idx) = self.row_map.get(rname) {
                let row = &mut self.rows[r_idx];
                let c = ColIdx(col_idx as u32);
                match row.cols.last().copied() {
                    Some(last) if last == c => {
                        if let Some(last_v) = row.vals.last_mut() {
                            *last_v += val;
                        }
                    }
                    Some(last) if last > c => {
                        self.has_unsorted_row = true;
                        row.cols.push(c);
                        row.vals.push(val);
                    }
                    _ => {
                        row.cols.push(c);
                        row.vals.push(val);
                    }
                }
            } else {
                return Err(MpsError::Parse {
                    line: line_no,
                    message: format!("unknown row '{rname}' in COLUMNS"),
                });
            }
        }
        Ok(())
    }

    fn parse_rhs_line(&mut self, tokens: &[&str], line_no: usize) -> Result<(), MpsError> {
        let (vec_name, pairs) = split_optional_vector_name(tokens, line_no, "RHS")?;
        if !self.accept_active_vec(ActiveVec::Rhs, vec_name) {
            return Ok(());
        }
        for pair in pairs.as_chunks::<2>().0 {
            let rname = pair[0];
            let val = parse_mps_float(pair[1], line_no, "RHS", false)?;
            if self.obj.row_name.as_deref() == Some(rname) {
                self.obj.offset = -val;
            } else if let Some(&r_idx) = self.row_map.get(rname) {
                let row = &mut self.rows[r_idx];
                row.has_rhs = true;
                match row.sense {
                    RowSense::Le => {
                        row.rhs = if val >= MPS_INF_BOUND {
                            f64::INFINITY
                        } else {
                            val
                        };
                    }
                    RowSense::Ge => {
                        row.lhs = if val <= -MPS_INF_BOUND {
                            f64::NEG_INFINITY
                        } else {
                            val
                        };
                    }
                    RowSense::Eq => {
                        row.lhs = val;
                        row.rhs = val;
                    }
                    RowSense::Free => {}
                }
            }
        }
        Ok(())
    }

    fn parse_range_line(&mut self, tokens: &[&str], line_no: usize) -> Result<(), MpsError> {
        let (vec_name, pairs) = split_optional_vector_name(tokens, line_no, "RANGES")?;
        if !self.accept_active_vec(ActiveVec::Range, vec_name) {
            return Ok(());
        }
        for pair in pairs.as_chunks::<2>().0 {
            let rname = pair[0];
            let rval = parse_mps_float(pair[1], line_no, "RANGES", false)?;
            if let Some(&r_idx) = self.row_map.get(rname) {
                let row = &mut self.rows[r_idx];
                match row.sense {
                    RowSense::Ge => row.rhs = row.lhs + rval.abs(),
                    RowSense::Le => row.lhs = row.rhs - rval.abs(),
                    RowSense::Eq if rval > 0.0 => row.rhs = row.lhs + rval,
                    RowSense::Eq => row.lhs = row.rhs + rval,
                    RowSense::Free => {}
                }
            }
        }
        Ok(())
    }

    fn parse_bound_line(&mut self, tokens: &[&str], line_no: usize) -> Result<(), MpsError> {
        let entry = parse_bound_entry(tokens, line_no)?;
        if !self.accept_active_vec(ActiveVec::Bound, entry.bname) {
            return Ok(());
        }
        let Some(&v_idx) = self.var_map.get(entry.vname) else {
            return Err(MpsError::Parse {
                line: line_no,
                message: format!("unknown variable '{}' in BOUNDS", entry.vname),
            });
        };
        apply_bound(&mut self.vars[v_idx], entry.btype, entry.raw_val, line_no)
    }

    fn parse_indicator_line(&mut self, tokens: &[&str], line_no: usize) -> Result<(), MpsError> {
        if tokens.len() != 4 {
            return Err(MpsError::Parse {
                line: line_no,
                message: "INDICATORS entry requires 'IF <row> <var> <0|1>'".to_string(),
            });
        }
        if tokens[0] != "IF" {
            return Err(MpsError::Parse {
                line: line_no,
                message: format!(
                    "unsupported INDICATORS keyword '{}' (only 'IF' is supported)",
                    tokens[0]
                ),
            });
        }
        let rname = tokens[1];
        let vname = tokens[2];
        let Some(&row_idx) = self.row_map.get(rname) else {
            return Err(MpsError::Parse {
                line: line_no,
                message: format!("unknown row '{rname}' in INDICATORS"),
            });
        };
        if self.indicator_row_seen.contains_key(&row_idx) {
            return Err(MpsError::Parse {
                line: line_no,
                message: format!("duplicate INDICATORS entry for row '{rname}'"),
            });
        }
        let Some(&col_idx) = self.var_map.get(vname) else {
            return Err(MpsError::Parse {
                line: line_no,
                message: format!("unknown variable '{vname}' in INDICATORS"),
            });
        };
        let active_val = match tokens[3] {
            "0" | "0.0" => false,
            "1" | "1.0" => true,
            other => {
                return Err(MpsError::Parse {
                    line: line_no,
                    message: format!("invalid INDICATORS active value '{other}' (expected 0 or 1)"),
                });
            }
        };
        self.indicator_row_seen.insert(row_idx, line_no);
        self.indicators.push(RawIndicator {
            row_idx,
            col_idx,
            active_val,
            line_no,
        });
        Ok(())
    }

    fn finish(self) -> Result<MipProblem, MpsError> {
        if self.section != Section::Endata {
            return Err(MpsError::Parse {
                line: 0,
                message: "missing ENDATA section".to_string(),
            });
        }
        let final_vars: Vec<Variable> = self
            .vars
            .into_iter()
            .map(|v| {
                let (lb, ub) = match (v.is_int, v.lb, v.ub) {
                    (true, None, None) => (0.0, 1.0),
                    (_, lb, ub) => (lb.unwrap_or(0.0), ub.unwrap_or(f64::INFINITY)),
                };
                let var_type = if !v.is_int {
                    VarType::Continuous
                } else if lb.abs() <= 1e-12 && (ub - 1.0).abs() <= 1e-12 {
                    VarType::Binary
                } else {
                    VarType::Integer
                };
                Variable {
                    name: v.name,
                    var_type,
                    lb,
                    ub,
                    obj: v.obj,
                }
            })
            .collect();
        for ind in &self.indicators {
            let bin_var = &final_vars[ind.col_idx];
            if !matches!(bin_var.var_type, VarType::Binary | VarType::Integer)
                || bin_var.lb < -1e-12
                || bin_var.ub > 1.0 + 1e-12
            {
                return Err(MpsError::Parse {
                    line: ind.line_no,
                    message: format!(
                        "INDICATORS variable '{}' must be a 0-1 integer variable (got {:?} in [{}, {}])",
                        bin_var.name, bin_var.var_type, bin_var.lb, bin_var.ub
                    ),
                });
            }
        }
        let has_unsorted = self.has_unsorted_row;
        let mut all_rows: Vec<Option<ConstraintRow>> = self
            .rows
            .into_iter()
            .map(|r| Some(finalize_raw_row(r, has_unsorted)))
            .collect();
        let mut final_indicators = Vec::with_capacity(self.indicators.len());
        for ind in self.indicators {
            if let Some(row) = all_rows[ind.row_idx].take() {
                final_indicators.push(IndicatorConstraint {
                    row,
                    bin_col: ColIdx(ind.col_idx as u32),
                    active_val: ind.active_val,
                });
            }
        }
        let final_rows: Vec<ConstraintRow> = all_rows.into_iter().flatten().collect();
        Ok(MipProblem::new(
            self.name,
            self.obj.row_name.unwrap_or_else(|| "OBJ".to_string()),
            self.obj.sense,
            self.obj.offset,
            final_vars,
            final_rows,
        )
        .with_indicators(final_indicators))
    }
}

fn finalize_raw_row(mut r: RawRow, has_unsorted_row: bool) -> ConstraintRow {
    if has_unsorted_row && r.cols.len() > 1 {
        let mut pairs: Vec<(ColIdx, f64)> = r.cols.into_iter().zip(r.vals).collect();
        pairs.sort_by_key(|&(c, _)| c);
        let (mut cols, mut vals) = (
            Vec::with_capacity(pairs.len()),
            Vec::with_capacity(pairs.len()),
        );
        for (c, v) in pairs {
            if cols.last().copied() == Some(c) {
                if let Some(last_v) = vals.last_mut() {
                    *last_v += v;
                }
            } else {
                cols.push(c);
                vals.push(v);
            }
        }
        r.cols = cols;
        r.vals = vals;
    }
    if r.vals.contains(&0.0) {
        let (cols, vals) = r
            .cols
            .into_iter()
            .zip(r.vals)
            .filter(|&(_, v)| v != 0.0)
            .unzip();
        r.cols = cols;
        r.vals = vals;
    }
    ConstraintRow {
        name: r.name,
        sense: r.sense,
        lhs: r.lhs,
        rhs: r.rhs,
        cols: r.cols,
        vals: r.vals,
    }
}

/// Parses an MPS stream from any buffered reader.
///
/// # Errors
/// Returns `MpsError` on malformed lines or unsupported sections.
pub fn parse_mps<R: BufRead>(mut reader: R) -> Result<MipProblem, MpsError> {
    let mut state = MpsParserState::default();
    let mut line = String::with_capacity(256);
    let mut line_no = 0usize;

    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        line_no += 1;
        if line.is_empty() || line.starts_with('*') {
            continue;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !line.starts_with(' ') && !line.starts_with('\t') {
            if state.parse_header(trimmed, line_no)? {
                break;
            }
            continue;
        }
        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }
        match state.section {
            Section::ObjSense => {
                state.obj.sense = parse_sense_token(tokens[0], line_no)?;
                state.section = Section::None;
            }
            Section::ObjName => {
                state.obj.declared_name = Some(tokens[0].to_string());
                state.section = Section::None;
            }
            Section::Rows => state.parse_row_line(&tokens, line_no)?,
            Section::Columns => state.parse_column_line(&tokens, line_no)?,
            Section::Rhs => state.parse_rhs_line(&tokens, line_no)?,
            Section::Ranges => state.parse_range_line(&tokens, line_no)?,
            Section::Bounds => state.parse_bound_line(&tokens, line_no)?,
            Section::Indicators => state.parse_indicator_line(&tokens, line_no)?,
            Section::None | Section::Endata => {}
        }
    }
    state.finish()
}

fn parse_sense_token(tok: &str, line: usize) -> Result<ObjSense, MpsError> {
    if tok.eq_ignore_ascii_case("MIN") || tok.eq_ignore_ascii_case("MINIMIZE") {
        Ok(ObjSense::Minimize)
    } else if tok.eq_ignore_ascii_case("MAX") || tok.eq_ignore_ascii_case("MAXIMIZE") {
        Ok(ObjSense::Maximize)
    } else {
        Err(MpsError::Parse {
            line,
            message: format!("invalid OBJSENSE '{tok}'"),
        })
    }
}

fn split_optional_vector_name<'a>(
    tokens: &'a [&'a str],
    line: usize,
    section: &str,
) -> Result<(Option<&'a str>, &'a [&'a str]), MpsError> {
    if tokens.len() >= 3 && (tokens.len() - 1).is_multiple_of(2) {
        Ok((Some(tokens[0]), &tokens[1..]))
    } else if tokens.len() >= 2 && tokens.len().is_multiple_of(2) {
        Ok((None, tokens))
    } else {
        Err(MpsError::Parse {
            line,
            message: format!("malformed {section} line"),
        })
    }
}

fn parse_mps_float(
    raw: &str,
    line: usize,
    section: &str,
    allow_inf: bool,
) -> Result<f64, MpsError> {
    let val: f64 = raw.parse().map_err(|_| MpsError::Parse {
        line,
        message: format!("invalid {section} float '{raw}'"),
    })?;
    if val.is_nan() || (!allow_inf && !val.is_finite()) {
        return Err(MpsError::Parse {
            line,
            message: format!("non-finite {section} float '{raw}'"),
        });
    }
    Ok(val)
}

fn normalize_bound_inf(val: f64) -> f64 {
    if val >= MPS_INF_BOUND {
        f64::INFINITY
    } else if val <= -MPS_INF_BOUND {
        f64::NEG_INFINITY
    } else {
        val
    }
}

struct BoundEntry<'a> {
    btype: &'a str,
    bname: Option<&'a str>,
    vname: &'a str,
    raw_val: Option<&'a str>,
}

fn parse_bound_entry<'a>(tokens: &'a [&'a str], line: usize) -> Result<BoundEntry<'a>, MpsError> {
    let btype = tokens[0];
    let mk = |bname, vname, raw_val| BoundEntry {
        btype,
        bname,
        vname,
        raw_val,
    };
    match btype {
        "FR" | "MI" | "PL" | "BV" if tokens.len() == 2 => Ok(mk(None, tokens[1], None)),
        "FR" | "MI" | "PL" | "BV" if tokens.len() >= 3 => Ok(mk(Some(tokens[1]), tokens[2], None)),
        "LO" | "UP" | "FX" | "LI" | "UI" if tokens.len() == 3 => {
            Ok(mk(None, tokens[1], Some(tokens[2])))
        }
        "LO" | "UP" | "FX" | "LI" | "UI" if tokens.len() >= 4 => {
            Ok(mk(Some(tokens[1]), tokens[2], Some(tokens[3])))
        }
        "FR" | "MI" | "PL" | "BV" | "LO" | "UP" | "FX" | "LI" | "UI" => Err(MpsError::Parse {
            line,
            message: format!("malformed {btype} BOUNDS line"),
        }),
        other => Err(MpsError::Parse {
            line,
            message: format!("unsupported bound type '{other}'"),
        }),
    }
}

fn apply_bound(
    var: &mut RawVar,
    btype: &str,
    raw_val: Option<&str>,
    line: usize,
) -> Result<(), MpsError> {
    let parse_val = |allow_inf| {
        let raw = raw_val.ok_or_else(|| MpsError::Parse {
            line,
            message: "BOUNDS entry missing numeric value".to_string(),
        })?;
        parse_mps_float(raw, line, "BOUNDS", allow_inf)
    };
    match btype {
        "LO" | "LI" => {
            var.is_int |= btype == "LI";
            var.lb = Some(normalize_bound_inf(parse_val(true)?));
            if btype == "LI" && var.ub.is_none() {
                var.ub = Some(f64::INFINITY);
            }
        }
        "UP" | "UI" => {
            var.is_int |= btype == "UI";
            var.ub = Some(normalize_bound_inf(parse_val(true)?));
        }
        "FX" => {
            let val = parse_val(false)?;
            if val.abs() >= MPS_INF_BOUND {
                return Err(MpsError::Parse {
                    line,
                    message: format!("invalid FX bound value '{val}'"),
                });
            }
            (var.lb, var.ub) = (Some(val), Some(val));
        }
        "FR" => {
            (var.lb, var.ub) = (Some(f64::NEG_INFINITY), Some(f64::INFINITY));
        }
        "MI" => var.lb = Some(f64::NEG_INFINITY),
        "PL" => var.ub = Some(f64::INFINITY),
        "BV" => {
            (var.is_int, var.lb, var.ub) = (true, Some(0.0), Some(1.0));
        }
        other => {
            return Err(MpsError::Parse {
                line,
                message: format!("unsupported bound type '{other}'"),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn parses_tiny_milp_with_intorg_and_bounds() -> Result<(), MpsError> {
        let mps = "\
NAME          tiny_knapsack
ROWS
 N  obj
 L  cap
COLUMNS
    MARK0000  'MARKER'                 'INTORG'
    x1        obj       -5.0           cap       2.0
    x2        obj       -8.0           cap       3.0
    MARK0001  'MARKER'                 'INTEND'
    y1        obj       -1.5           cap       1.0
RHS
    rhs1      cap        4.0
    rhs1      obj        2.0
BOUNDS
 UP bnd1      y1         2.5
ENDATA
";
        let prob = parse_mps(Cursor::new(mps))?;
        assert_eq!(prob.name, "tiny_knapsack");
        assert_eq!(prob.num_vars(), 3);
        assert_eq!(prob.num_rows(), 1);
        assert!((prob.obj_offset - (-2.0)).abs() < 1e-12);
        assert_eq!(prob.vars[0].var_type, VarType::Binary);
        assert_eq!(prob.vars[1].var_type, VarType::Binary);
        assert_eq!(prob.vars[2].var_type, VarType::Continuous);
        assert!((prob.vars[2].ub - 2.5).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn merges_unsorted_duplicate_entries_and_drops_cancelling_zeros() -> Result<(), MpsError> {
        let mps = "\
NAME          dup_cols
ROWS
 N  obj
 L  r1
COLUMNS
    x1        obj       -2.0           r1        1.5
    x2        obj       -3.0           r1        4.0
    x1        r1         2.5           obj       -1.0
    x2        r1        -4.0
RHS
    rhs1      r1        10.0
ENDATA
";
        let prob = parse_mps(Cursor::new(mps))?;
        assert_eq!(prob.num_vars(), 2);
        assert_eq!(prob.num_rows(), 1);
        assert!((prob.vars[0].obj - (-3.0)).abs() < 1e-12);
        assert!((prob.vars[1].obj - (-3.0)).abs() < 1e-12);
        // x1 had 1.5 + 2.5 = 4.0; x2 had 4.0 - 4.0 = 0.0 (dropped).
        assert_eq!(prob.rows[0].cols, vec![ColIdx(0)]);
        assert!((prob.rows[0].vals[0] - 4.0).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn intorg_with_lo_without_up_keeps_infinite_upper_bound() -> Result<(), MpsError> {
        let mps = "\
NAME          intorg_lo_no_up
ROWS
 N  obj
 L  r1
COLUMNS
    MARK0000  'MARKER'                 'INTORG'
    x_bin     obj       1.0            r1        1.0
    x_neg_lo  obj       1.0            r1        1.0
    x_zero_lo obj       1.0            r1        1.0
    x_one_lo  obj       1.0            r1        1.0
    x_mi      obj       1.0            r1        1.0
    MARK0001  'MARKER'                 'INTEND'
    y_li_zero obj       1.0            r1        1.0
RHS
    rhs1      r1        100.0
BOUNDS
 LO BND       x_neg_lo  -8469
 LO BND       x_zero_lo 0
 LO BND       x_one_lo  1
 MI BND       x_mi
 LI BND       y_li_zero 0
ENDATA
";
        let prob = parse_mps(Cursor::new(mps))?;
        assert_eq!(prob.vars[0].var_type, VarType::Binary);
        assert_eq!(prob.vars[0].lb, 0.0);
        assert_eq!(prob.vars[0].ub, 1.0);

        for &(idx, exp_lb) in &[(1, -8469.0), (2, 0.0), (3, 1.0), (5, 0.0)] {
            assert_eq!(prob.vars[idx].var_type, VarType::Integer);
            assert!((prob.vars[idx].lb - exp_lb).abs() < 1e-12);
            assert!(prob.vars[idx].ub.is_infinite() && prob.vars[idx].ub.is_sign_positive());
        }

        assert_eq!(prob.vars[4].var_type, VarType::Integer);
        assert!(prob.vars[4].lb.is_infinite() && prob.vars[4].lb.is_sign_negative());
        assert!(prob.vars[4].ub.is_infinite() && prob.vars[4].ub.is_sign_positive());
        Ok(())
    }

    #[test]
    fn mi_bound_leaves_upper_bound_infinite() -> Result<(), MpsError> {
        let mps = "\
NAME          mi_ub
ROWS
 N  obj
 L  c1
COLUMNS
    x         obj       -1.0           c1        1.0
RHS
    rhs1      c1         5.0
BOUNDS
 MI BND1      x
ENDATA
";
        let prob = parse_mps(Cursor::new(mps))?;
        assert!(prob.vars[0].lb.is_infinite() && prob.vars[0].lb.is_sign_negative());
        assert!(prob.vars[0].ub.is_infinite() && prob.vars[0].ub.is_sign_positive());
        Ok(())
    }

    #[test]
    fn nameless_bounds_handle_three_and_two_token_forms() -> Result<(), MpsError> {
        let mps = "\
NAME          nameless_bounds
ROWS
 N  obj
 L  c1
COLUMNS
    x         obj       -1.0           c1        1.0
    y         obj       -1.0           c1        1.0
    z         obj        1.0           c1        1.0
    w         obj        1.0           c1        1.0
RHS
    rhs1      c1        50.0
BOUNDS
 UP x         7.0
 BV y
 MI z
 FR w
ENDATA
";
        let prob = parse_mps(Cursor::new(mps))?;
        assert!((prob.vars[0].ub - 7.0).abs() < 1e-12);
        assert_eq!(prob.vars[1].var_type, VarType::Binary);
        assert!((prob.vars[1].ub - 1.0).abs() < 1e-12);
        assert!(prob.vars[2].lb.is_infinite() && prob.vars[2].lb.is_sign_negative());
        assert!(prob.vars[2].ub.is_infinite() && prob.vars[2].ub.is_sign_positive());
        assert!(prob.vars[3].lb.is_infinite() && prob.vars[3].lb.is_sign_negative());
        assert!(prob.vars[3].ub.is_infinite() && prob.vars[3].ub.is_sign_positive());
        Ok(())
    }

    #[test]
    fn unknown_variable_in_bounds_returns_parse_error() {
        let mps = "\
NAME          unknown_bnd
ROWS
 N  obj
 L  c1
COLUMNS
    x         obj       -1.0           c1        1.0
RHS
    rhs1      c1         5.0
BOUNDS
 UP BND1      ghost      3.0
ENDATA
";
        assert!(matches!(
            parse_mps(Cursor::new(mps)),
            Err(MpsError::Parse { .. })
        ));
    }

    #[test]
    fn large_infinity_sentinel_bounds_and_rhs_map_to_infinity() -> Result<(), MpsError> {
        let mps = "\
NAME          inf_sentinels
ROWS
 N  obj
 L  c1
 G  c2
COLUMNS
    x         obj       -1.0           c1        1.0
    y         obj        1.0           c2        1.0
RHS
    rhs1      c1        1e25
    rhs1      c2       -1e25
BOUNDS
 UP BND1      x         1e20
 LO BND1      y        -1e20
ENDATA
";
        let prob = parse_mps(Cursor::new(mps))?;
        assert!(prob.vars[0].ub.is_infinite() && prob.vars[0].ub.is_sign_positive());
        assert!(prob.vars[1].lb.is_infinite() && prob.vars[1].lb.is_sign_negative());
        assert!(prob.rows[0].rhs.is_infinite() && prob.rows[0].rhs.is_sign_positive());
        assert!(prob.rows[1].lhs.is_infinite() && prob.rows[1].lhs.is_sign_negative());
        Ok(())
    }

    #[test]
    fn negative_up_and_ui_bounds_preserve_default_zero_lower_bound() -> Result<(), MpsError> {
        let mps = "\
NAME          neg_up
ROWS
 N  obj
 L  c1
COLUMNS
    x         obj       -1.0           c1        1.0
    y         obj       -1.0           c1        1.0
RHS
    rhs1      c1        50.0
BOUNDS
 UP BND1      x         -5.0
 UI BND1      y         -2.0
ENDATA
";
        let prob = parse_mps(Cursor::new(mps))?;
        assert!((prob.vars[0].lb - 0.0).abs() < 1e-12);
        assert!((prob.vars[0].ub - (-5.0)).abs() < 1e-12);
        assert!((prob.vars[1].lb - 0.0).abs() < 1e-12);
        assert!((prob.vars[1].ub - (-2.0)).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn rejects_non_finite_coefficients_rhs_ranges_and_nan_bounds() {
        let bad_cases = [
            "NAME t\nROWS\n N obj\n L c1\nCOLUMNS\n x obj nan\n x c1 1\nRHS\n r c1 5\nENDATA\n",
            "NAME t\nROWS\n N obj\n L c1\nCOLUMNS\n x obj inf\n x c1 1\nRHS\n r c1 5\nENDATA\n",
            "NAME t\nROWS\n N obj\n L c1\nCOLUMNS\n x obj 1\n x c1 1\nRHS\n r c1 nan\nENDATA\n",
            "NAME t\nROWS\n N obj\n L c1\nCOLUMNS\n x obj 1\n x c1 1\nRHS\n r c1 5\nRANGES\n rg c1 nan\nENDATA\n",
            "NAME t\nROWS\n N obj\n L c1\nCOLUMNS\n x obj 1\n x c1 1\nRHS\n r c1 5\nBOUNDS\n UP B x nan\nENDATA\n",
            "NAME t\nROWS\n N obj\n L c1\nCOLUMNS\n x obj 1\n x c1 1\nRHS\n r c1 5\nBOUNDS\n FX B x 1e30\nENDATA\n",
        ];
        for case in bad_cases {
            assert!(
                matches!(parse_mps(Cursor::new(case)), Err(MpsError::Parse { .. })),
                "expected parse error for:\n{case}"
            );
        }
    }

    #[test]
    fn parses_indicators_section_and_moves_rows_preserving_order() -> Result<(), MpsError> {
        let mps = "\
NAME          ind_demo
ROWS
 N  obj
 L  reg1
 L  ind_le
 G  ind_ge
 E  ind_eq
 L  reg2
COLUMNS
    x         obj       -1.0           reg1      1.0
    x         ind_le     1.0           ind_ge    1.0
    x         ind_eq     1.0           reg2      1.0
    MARK0000  'MARKER'                 'INTORG'
    z0        obj        2.0
    z1        obj        3.0
    zf        obj        0.0
    MARK0001  'MARKER'                 'INTEND'
RHS
    rhs1      reg1      10.0           ind_le    4.0
    rhs1      ind_ge     2.0           ind_eq    6.0
    rhs1      reg2      20.0
BOUNDS
 UP BND1      x         10.0
 FX BND1      zf         1.0
INDICATORS
 IF ind_eq    z0         0
 IF ind_le    z1         1
 IF ind_ge    zf         1
ENDATA
";
        let prob = parse_mps(Cursor::new(mps))?;
        assert_eq!(prob.num_rows(), 2);
        assert_eq!(prob.rows[0].name, "reg1");
        assert_eq!(prob.rows[1].name, "reg2");
        assert_eq!(prob.num_indicators(), 3);

        assert_eq!(prob.indicators[0].row.name, "ind_eq");
        assert_eq!(prob.indicators[0].row.sense, RowSense::Eq);
        assert_eq!(prob.indicators[0].bin_col, ColIdx(1));
        assert!(!prob.indicators[0].active_val);

        assert_eq!(prob.indicators[1].row.name, "ind_le");
        assert_eq!(prob.indicators[1].row.sense, RowSense::Le);
        assert_eq!(prob.indicators[1].bin_col, ColIdx(2));
        assert!(prob.indicators[1].active_val);

        assert_eq!(prob.indicators[2].row.name, "ind_ge");
        assert_eq!(prob.indicators[2].row.sense, RowSense::Ge);
        assert_eq!(prob.indicators[2].bin_col, ColIdx(3));
        assert!(prob.indicators[2].active_val);
        Ok(())
    }

    #[test]
    fn rejects_invalid_indicators_entries() {
        let base = "\
NAME          bad_ind
ROWS
 N  obj
 L  r1
COLUMNS
    x         obj        1.0           r1        1.0
    MARK0000  'MARKER'                 'INTORG'
    z         obj        1.0
    g         obj        1.0
    MARK0001  'MARKER'                 'INTEND'
RHS
    rhs1      r1         5.0
BOUNDS
 UP BND1      x         10.0
 UP BND1      g          5.0
INDICATORS
";
        let bad_tails = [
            " IF ghost z 1\nENDATA\n",
            " IF r1 ghost 1\nENDATA\n",
            " IF r1 z 2\nENDATA\n",
            " ONLYIF r1 z 1\nENDATA\n",
            " IF r1 z\nENDATA\n",
            " IF r1 x 1\nENDATA\n",
            " IF r1 g 1\nENDATA\n",
            " IF r1 z 1\n IF r1 z 0\nENDATA\n",
        ];
        for tail in bad_tails {
            let mps = format!("{base}{tail}");
            assert!(
                matches!(parse_mps(Cursor::new(mps)), Err(MpsError::Parse { .. })),
                "expected parse error for INDICATORS tail:\n{tail}"
            );
        }
    }
}
