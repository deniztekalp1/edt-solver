//! Streaming free-format MPS and `.mps.gz` parser compliant with MIPLIB 2017 conventions.

use edt_solver_core::ColIdx;
use edt_solver_core::problem::{ConstraintRow, MipProblem, ObjSense, RowSense, VarType, Variable};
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
    Endata,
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
    lb: f64,
    ub: f64,
    has_lb: bool,
    has_ub: bool,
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

/// Parses an MPS stream from any buffered reader.
///
/// # Errors
/// Returns `MpsError` on malformed lines or unsupported sections.
#[allow(clippy::too_many_lines)]
pub fn parse_mps<R: BufRead>(mut reader: R) -> Result<MipProblem, MpsError> {
    let mut section = Section::None;
    let mut name = String::from("unnamed");
    let mut obj_sense = ObjSense::Minimize;
    let mut declared_obj_name: Option<String> = None;
    let mut obj_row_name: Option<String> = None;
    let mut obj_offset = 0.0_f64;

    let mut rows: Vec<RawRow> = Vec::new();
    let mut row_map: FxHashMap<String, usize> = FxHashMap::default();
    let mut vars: Vec<RawVar> = Vec::new();
    let mut var_map: FxHashMap<String, usize> = FxHashMap::default();

    let mut in_int_block = false;
    let mut active_rhs: Option<String> = None;
    let mut active_range: Option<String> = None;
    let mut active_bound: Option<String> = None;
    let mut line = String::with_capacity(256);
    let mut line_no = 0usize;
    let mut has_unsorted_row = false;

    loop {
        line.clear();
        let bytes_read = reader.read_line(&mut line)?;
        if bytes_read == 0 {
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

        // Section headers start at column 0 (no leading whitespace).
        if !line.starts_with(' ') && !line.starts_with('\t') {
            let mut parts = trimmed.split_whitespace();
            let header = parts.next().unwrap_or("");
            match header {
                "NAME" => {
                    if let Some(n) = parts.next() {
                        name = n.to_string();
                    }
                    section = Section::None;
                }
                "OBJSENSE" => {
                    if let Some(s) = parts.next() {
                        obj_sense = parse_sense_token(s, line_no)?;
                        section = Section::None;
                    } else {
                        section = Section::ObjSense;
                    }
                }
                "OBJNAME" => {
                    if let Some(n) = parts.next() {
                        declared_obj_name = Some(n.to_string());
                        section = Section::None;
                    } else {
                        section = Section::ObjName;
                    }
                }
                "ROWS" => section = Section::Rows,
                "COLUMNS" => section = Section::Columns,
                "RHS" => section = Section::Rhs,
                "RANGES" => section = Section::Ranges,
                "BOUNDS" => section = Section::Bounds,
                "ENDATA" => {
                    section = Section::Endata;
                    break;
                }
                other => {
                    return Err(MpsError::UnsupportedSection {
                        line: line_no,
                        section: other.to_string(),
                    });
                }
            }
            continue;
        }

        let tokens: Vec<&str> = trimmed.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }

        match section {
            Section::ObjSense => {
                obj_sense = parse_sense_token(tokens[0], line_no)?;
                section = Section::None;
            }
            Section::ObjName => {
                declared_obj_name = Some(tokens[0].to_string());
                section = Section::None;
            }
            Section::Rows => {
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
                    let is_declared = declared_obj_name.as_deref() == Some(rname.as_str());
                    if is_declared || (declared_obj_name.is_none() && obj_row_name.is_none()) {
                        obj_row_name = Some(rname.clone());
                        continue;
                    }
                }
                let (lhs, rhs) = match sense {
                    RowSense::Le => (f64::NEG_INFINITY, 0.0),
                    RowSense::Ge => (0.0, f64::INFINITY),
                    RowSense::Eq => (0.0, 0.0),
                    RowSense::Free => (f64::NEG_INFINITY, f64::INFINITY),
                };
                let idx = rows.len();
                row_map.insert(rname.clone(), idx);
                rows.push(RawRow {
                    name: rname,
                    sense,
                    rhs,
                    lhs,
                    has_rhs: false,
                    cols: Vec::new(),
                    vals: Vec::new(),
                });
            }
            Section::Columns => {
                if tokens.len() >= 3 && tokens[1] == "'MARKER'" {
                    match tokens[2] {
                        "'INTORG'" => in_int_block = true,
                        "'INTEND'" => in_int_block = false,
                        _ => {}
                    }
                    continue;
                }
                if tokens.len() < 3 || !(tokens.len() - 1).is_multiple_of(2) {
                    return Err(MpsError::Parse {
                        line: line_no,
                        message: "COLUMNS entry requires variable name and (row, value) pairs"
                            .to_string(),
                    });
                }
                let vname = tokens[0];
                let col_idx = if let Some(&idx) = var_map.get(vname) {
                    if in_int_block {
                        vars[idx].is_int = true;
                    }
                    idx
                } else {
                    let idx = vars.len();
                    var_map.insert(vname.to_string(), idx);
                    vars.push(RawVar {
                        name: vname.to_string(),
                        is_int: in_int_block,
                        lb: 0.0,
                        ub: f64::INFINITY,
                        has_lb: false,
                        has_ub: false,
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
                    if obj_row_name.as_deref() == Some(rname) {
                        vars[col_idx].obj += val;
                    } else if let Some(&r_idx) = row_map.get(rname) {
                        let row = &mut rows[r_idx];
                        let c = ColIdx(col_idx as u32);
                        match row.cols.last().copied() {
                            Some(last) if last == c => {
                                if let Some(last_v) = row.vals.last_mut() {
                                    *last_v += val;
                                }
                            }
                            Some(last) if last > c => {
                                has_unsorted_row = true;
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
            }
            Section::Rhs => {
                // Free-format RHS lines can omit the vector name when there are 2 or 4 tokens.
                let (vec_name, pairs) = split_optional_vector_name(&tokens, line_no, "RHS")?;
                if let Some(vn) = vec_name {
                    match &active_rhs {
                        None => active_rhs = Some(vn.to_string()),
                        Some(active) if active != vn => continue,
                        Some(_) => {}
                    }
                }
                for pair in pairs.as_chunks::<2>().0 {
                    let rname = pair[0];
                    let val = parse_mps_float(pair[1], line_no, "RHS", false)?;
                    if obj_row_name.as_deref() == Some(rname) {
                        obj_offset = -val;
                    } else if let Some(&r_idx) = row_map.get(rname) {
                        let row = &mut rows[r_idx];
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
            }
            Section::Ranges => {
                let (vec_name, pairs) = split_optional_vector_name(&tokens, line_no, "RANGES")?;
                if let Some(vn) = vec_name {
                    match &active_range {
                        None => active_range = Some(vn.to_string()),
                        Some(active) if active != vn => continue,
                        Some(_) => {}
                    }
                }
                for pair in pairs.as_chunks::<2>().0 {
                    let rname = pair[0];
                    let rval = parse_mps_float(pair[1], line_no, "RANGES", false)?;
                    if let Some(&r_idx) = row_map.get(rname) {
                        let row = &mut rows[r_idx];
                        match row.sense {
                            RowSense::Ge => {
                                row.rhs = row.lhs + rval.abs();
                            }
                            RowSense::Le => {
                                row.lhs = row.rhs - rval.abs();
                            }
                            RowSense::Eq => {
                                if rval > 0.0 {
                                    row.rhs = row.lhs + rval;
                                } else {
                                    row.lhs = row.rhs + rval;
                                }
                            }
                            RowSense::Free => {}
                        }
                    }
                }
            }
            Section::Bounds => {
                let entry = parse_bound_entry(&tokens, line_no)?;
                if let Some(bn) = entry.bname {
                    match &active_bound {
                        None => active_bound = Some(bn.to_string()),
                        Some(active) if active != bn => continue,
                        Some(_) => {}
                    }
                }
                let Some(&v_idx) = var_map.get(entry.vname) else {
                    return Err(MpsError::Parse {
                        line: line_no,
                        message: format!("unknown variable '{}' in BOUNDS", entry.vname),
                    });
                };
                apply_bound(&mut vars[v_idx], entry.btype, entry.raw_val, line_no)?;
            }
            Section::None | Section::Endata => {}
        }
    }

    if section != Section::Endata {
        return Err(MpsError::Parse {
            line: 0,
            message: "missing ENDATA section".to_string(),
        });
    }

    // Finalize variable types and default bounds for INTORG variables with no BOUNDS entries.
    let final_vars: Vec<Variable> = vars
        .into_iter()
        .map(|mut v| {
            if v.is_int && !v.has_lb && !v.has_ub {
                v.ub = 1.0;
            }
            let var_type = if v.is_int {
                if (v.lb - 0.0).abs() <= 1e-12 && (v.ub - 1.0).abs() <= 1e-12 {
                    VarType::Binary
                } else {
                    VarType::Integer
                }
            } else {
                VarType::Continuous
            };
            Variable {
                name: v.name,
                var_type,
                lb: v.lb,
                ub: v.ub,
                obj: v.obj,
            }
        })
        .collect();

    let final_rows: Vec<ConstraintRow> = rows
        .into_iter()
        .map(|mut r| {
            if has_unsorted_row && r.cols.len() > 1 {
                let mut pairs: Vec<(ColIdx, f64)> = r.cols.into_iter().zip(r.vals).collect();
                pairs.sort_by_key(|&(c, _)| c);
                let mut merged_cols = Vec::with_capacity(pairs.len());
                let mut merged_vals = Vec::with_capacity(pairs.len());
                for (c, v) in pairs {
                    if merged_cols.last().copied() == Some(c) {
                        if let Some(last_v) = merged_vals.last_mut() {
                            *last_v += v;
                        }
                    } else {
                        merged_cols.push(c);
                        merged_vals.push(v);
                    }
                }
                r.cols = merged_cols;
                r.vals = merged_vals;
            }
            // Drop any exact-zero entries produced by cancelling duplicate entries.
            if r.vals.contains(&0.0) {
                let mut clean_cols = Vec::with_capacity(r.cols.len());
                let mut clean_vals = Vec::with_capacity(r.vals.len());
                for (c, v) in r.cols.into_iter().zip(r.vals) {
                    if v != 0.0 {
                        clean_cols.push(c);
                        clean_vals.push(v);
                    }
                }
                r.cols = clean_cols;
                r.vals = clean_vals;
            }
            ConstraintRow {
                name: r.name,
                sense: r.sense,
                lhs: r.lhs,
                rhs: r.rhs,
                cols: r.cols,
                vals: r.vals,
            }
        })
        .collect();

    Ok(MipProblem::new(
        name,
        obj_row_name.unwrap_or_else(|| "OBJ".to_string()),
        obj_sense,
        obj_offset,
        final_vars,
        final_rows,
    ))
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
            var.lb = normalize_bound_inf(parse_val(true)?);
            var.has_lb = true;
            if btype == "LI" && !var.has_ub {
                var.ub = f64::INFINITY;
                var.has_ub = true;
            }
        }
        "UP" | "UI" => {
            var.is_int |= btype == "UI";
            var.ub = normalize_bound_inf(parse_val(true)?);
            var.has_ub = true;
        }
        "FX" => {
            let val = parse_val(false)?;
            if val.abs() >= MPS_INF_BOUND {
                return Err(MpsError::Parse {
                    line,
                    message: format!("invalid FX bound value '{val}'"),
                });
            }
            (var.lb, var.ub, var.has_lb, var.has_ub) = (val, val, true, true);
        }
        "FR" => {
            (var.lb, var.ub, var.has_lb, var.has_ub) =
                (f64::NEG_INFINITY, f64::INFINITY, true, true);
        }
        "MI" => (var.lb, var.has_lb) = (f64::NEG_INFINITY, true),
        "PL" => (var.ub, var.has_ub) = (f64::INFINITY, true),
        "BV" => {
            (var.is_int, var.lb, var.ub, var.has_lb, var.has_ub) = (true, 0.0, 1.0, true, true);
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
}
