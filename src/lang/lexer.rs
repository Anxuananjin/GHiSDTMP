//! L1 — GHiSDTMP lexer: indentation + `#[attr]` aware token stream.
//!
//! Pure function of the source text: no I/O, no GPU, no compiler state.

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Ident(String),
    Int(u32),
    Float(f32),
    Str(String),
    Sym(String),
    Newline,
    Indent,
    Dedent,
    Eof,
}

fn is_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}
fn is_ident_cont(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Tokenize the source into a flat stream with Newline / Indent / Dedent tokens.
/// Newlines inside (...) or [...] are ignored (implicit line continuation, like
/// Python); indentation is measured in spaces (tab = 4 spaces).
pub fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let mut out: Vec<Tok> = Vec::new();
    let mut indents: Vec<usize> = vec![0];
    let mut depth: i32 = 0; // () and [] nesting
    let mut brace: i32 = 0; // { } blocks: newlines are kept but indentation is not significant
    let lines: Vec<&str> = src.split('\n').collect();
    for (lineno0, raw) in lines.iter().enumerate() {
        let lineno = lineno0 + 1;
        let line = raw.trim_end_matches('\r');
        let chars: Vec<char> = line.chars().collect();
        let mut idx = 0usize;
        let mut indent = 0usize;
        while idx < chars.len() {
            match chars[idx] {
                ' ' => {
                    indent += 1;
                    idx += 1;
                }
                '\t' => {
                    indent += 4;
                    idx += 1;
                }
                _ => break,
            }
        }
        let rest: String = chars[idx..].iter().collect();
        let rest_trim = rest.trim_start();
        let blank_or_comment = rest_trim.is_empty()
            || (rest_trim.starts_with('#') && !rest_trim.starts_with("#["))
            || rest_trim.starts_with("//");
        if depth == 0 {
            if blank_or_comment {
                continue;
            }
            let top = *indents.last().unwrap();
            if indent > top {
                indents.push(indent);
                out.push(Tok::Indent);
            } else if indent < top {
                while *indents.last().unwrap() > indent {
                    indents.pop();
                    out.push(Tok::Dedent);
                }
                if *indents.last().unwrap() != indent {
                    return Err(format!(
                        "第 {lineno} 行：缩进不一致（{indent} 个空格对不齐任何上级缩进）"
                    ));
                }
            }
        }
        let mut j = idx;
        while j < chars.len() {
            let c = chars[j];
            if c == ' ' || c == '\t' {
                j += 1;
                continue;
            }
            if c == '#' {
                if j + 1 < chars.len() && chars[j + 1] == '[' {
                    out.push(Tok::Sym("#".to_string()));
                    j += 1;
                    continue;
                }
                break; // Python-style comment
            }
            if c == '/' && j + 1 < chars.len() && chars[j + 1] == '/' {
                break; // Rust-style comment
            }
            if c == '"' {
                j += 1;
                let start = j;
                while j < chars.len() && chars[j] != '"' {
                    j += 1;
                }
                if j >= chars.len() {
                    return Err(format!("第 {lineno} 行：字符串缺少结束引号"));
                }
                out.push(Tok::Str(chars[start..j].iter().collect()));
                j += 1;
                continue;
            }
            if c.is_ascii_digit() {
                let start = j;
                while j < chars.len() && chars[j].is_ascii_digit() {
                    j += 1;
                }
                let mut is_float = false;
                if j + 1 < chars.len() && chars[j] == '.' && chars[j + 1].is_ascii_digit() {
                    is_float = true;
                    j += 1;
                    while j < chars.len() && chars[j].is_ascii_digit() {
                        j += 1;
                    }
                }
                let s: String = chars[start..j].iter().collect();
                if is_float {
                    let v: f32 = s
                        .parse()
                        .map_err(|_| format!("第 {lineno} 行：非法浮点数 {s}"))?;
                    out.push(Tok::Float(v));
                } else {
                    let v: u32 = s
                        .parse()
                        .map_err(|_| format!("第 {lineno} 行：非法整数 {s}"))?;
                    out.push(Tok::Int(v));
                }
                continue;
            }
            if is_ident_start(c) {
                let start = j;
                while j < chars.len() && is_ident_cont(chars[j]) {
                    j += 1;
                }
                out.push(Tok::Ident(chars[start..j].iter().collect()));
                continue;
            }
            if j + 1 < chars.len() {
                let two: String = [c, chars[j + 1]].iter().collect();
                if [
                    "..", "<=", ">=", "==", "!=", "&&", "||", "<<", ">>", "->", "+=", "-=", "*=",
                    "/=",
                ]
                .iter()
                .any(|x| *x == two)
                {
                    out.push(Tok::Sym(two));
                    j += 2;
                    continue;
                }
            }
            if "(){}[],:;.=+-*/%<>!@&|".contains(c) {
                if c == '(' || c == '[' {
                    depth += 1;
                }
                if c == ')' || c == ']' {
                    depth -= 1;
                }
                if c == '{' {
                    brace += 1;
                }
                if c == '}' {
                    brace -= 1;
                }
                if depth < 0 || brace < 0 {
                    return Err(format!("第 {lineno} 行：括号不匹配"));
                }
                out.push(Tok::Sym(c.to_string()));
                j += 1;
                continue;
            }
            return Err(format!("第 {lineno} 行：意外字符 '{c}'"));
        }
        if depth == 0 {
            out.push(Tok::Newline);
        }
    }
    if depth != 0 {
        return Err("源码结束：括号没有闭合".to_string());
    }
    if brace != 0 {
        return Err("源码结束：'{' 没有闭合".to_string());
    }
    while indents.len() > 1 {
        indents.pop();
        out.push(Tok::Dedent);
    }
    out.push(Tok::Eof);
    Ok(out)
}
