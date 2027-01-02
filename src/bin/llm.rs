// GHiSDTMP local LLM inference engine.
//
// Pure Rust host + `.Ghisprog` kernels (hand-written GHiSDTMP -> AMDGPU ISA -> HIP).
// Supports GGUF (Qwen3 family): Q4_K / Q6_K / F16 / F32 tensors, F16 KV cache.
// No Python, no libtorch, no ggml/llama.cpp runtime: weights are repacked once on
// load into the lane-interleaved layouts the GHiSDTMP GEMV kernels consume.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;
use std::sync::atomic::{AtomicU64, Ordering};
static PROF_NS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
static PROF_CNT: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
fn prof_add(slot: usize, t: Instant) {
    if std::env::var("GHISLLM_PROF").is_ok() || std::env::var("GHISLLM_PROF2").is_ok() {
        PROF_NS[slot].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        PROF_CNT[slot].fetch_add(1, Ordering::Relaxed);
    }
}

use ghisdtmp::compile::build_cached;
use ghisdtmp::host::{find_root, find_tools};
use ghisdtmp::runtime::{gpu, Arg, Gpu, GpuBuffer, GpuProgram, GraphExec, Kernel};

// ===========================================================================
// float16 helpers (host side)
// ===========================================================================

pub fn f16_to_f32(h: u16) -> f32 {
    let s = (h >> 15) & 1;
    let e = (h >> 10) & 0x1f;
    let m = (h & 0x3ff) as f32;
    let sign = if s == 1 { -1.0f32 } else { 1.0f32 };
    if e == 0 {
        if m == 0.0 {
            sign * 0.0
        } else {
            sign * m * 5.9604645e-8
        }
    } else if e == 31 {
        if m == 0.0 {
            sign * f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        sign * (1.0 + m / 1024.0) * 2f32.powi(e as i32 - 15)
    }
}

pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let mut e = ((bits >> 23) & 0xff) as i32;
    let mut m = bits & 0x7fffff;
    if e == 255 {
        return sign | 0x7c00 | ((m >> 13) as u16) | if m != 0 { 0x200 } else { 0 };
    }
    e = e - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        m |= 0x800000;
        let shift = (14 - e) as u32;
        let mut out = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (out & 1) == 1) {
            out += 1;
        }
        return sign | (out as u16);
    }
    let out0 = m >> 13;
    let rem = m & 0x1fff;
    let round = rem > 0x1000 || (rem == 0x1000 && (out0 & 1) == 1);
    let mut out = out0 + if round { 1 } else { 0 };
    let mut ee = e as u16;
    if out == 0x400 {
        out = 0;
        ee += 1;
        if ee >= 31 {
            return sign | 0x7c00;
        }
    }
    sign | (ee << 10) | (out as u16)
}

// ===========================================================================
// GGUF reader
// ===========================================================================

#[derive(Clone, Debug)]
pub enum Kv {
    U(u64),
    I(i64),
    F(f64),
    B(bool),
    S(String),
    Arr(Vec<Kv>),
    None,
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub dims: Vec<u64>,
    pub ty: u32,
    pub off: u64,
}

pub struct Gguf {
    pub path: PathBuf,
    pub data_offset: u64,
    pub tensors: HashMap<String, TensorInfo>,
    pub tensor_order: Vec<String>,
    pub kv: HashMap<String, Kv>,
    pub alignment: u64,
}

fn rd_u32(r: &mut impl Read) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}
fn rd_u64(r: &mut impl Read) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}
fn rd_str(r: &mut impl Read) -> Result<String, String> {
    let n = rd_u64(r)? as usize;
    let mut b = vec![0u8; n];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&b).into_owned())
}
fn rd_val(r: &mut impl Read, ty: u32) -> Result<Kv, String> {
    Ok(match ty {
        0 => Kv::U(rd_u8(r)? as u64),
        1 => Kv::I(rd_u8(r)? as i8 as i64),
        2 => Kv::U(rd_u16(r)? as u64),
        3 => Kv::I(rd_u16(r)? as i16 as i64),
        4 => Kv::U(rd_u32(r)? as u64),
        5 => Kv::I(rd_u32(r)? as i32 as i64),
        6 => Kv::F(f32::from_bits(rd_u32(r)?) as f64),
        7 => Kv::B(rd_u8(r)? != 0),
        8 => Kv::S(rd_str(r)?),
        9 => {
            let at = rd_u32(r)?;
            let n = rd_u64(r)? as usize;
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(rd_val(r, at)?);
            }
            Kv::Arr(v)
        }
        10 => Kv::U(rd_u64(r)?),
        11 => Kv::I(rd_u64(r)? as i64),
        12 => Kv::F(f64::from_bits(rd_u64(r)?)),
        _ => return Err(format!("未知 GGUF 值类型 {ty}")),
    })
}
fn rd_u8(r: &mut impl Read) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b[0])
}
fn rd_u16(r: &mut impl Read) -> Result<u16, String> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u16::from_le_bytes(b))
}

impl Gguf {
    pub fn open(path: &str) -> Result<Gguf, String> {
        let f = File::open(path).map_err(|e| format!("打开 {path} 失败: {e}"))?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != b"GGUF" {
            return Err("不是 GGUF 文件".to_string());
        }
        let ver = rd_u32(&mut r)?;
        if ver < 2 || ver > 3 {
            return Err(format!("不支持的 GGUF 版本 {ver}"));
        }
        let n_tensors = rd_u64(&mut r)? as usize;
        let n_kv = rd_u64(&mut r)? as usize;
        let mut kv: HashMap<String, Kv> = HashMap::new();
        for _ in 0..n_kv {
            let k = rd_str(&mut r)?;
            let ty = rd_u32(&mut r)?;
            let v = rd_val(&mut r, ty)?;
            kv.insert(k, v);
        }
        let mut tensors = HashMap::new();
        let mut order = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = rd_str(&mut r)?;
            let nd = rd_u32(&mut r)? as usize;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(rd_u64(&mut r)?);
            }
            let ty = rd_u32(&mut r)?;
            let off = rd_u64(&mut r)?;
            order.push(name.clone());
            tensors.insert(name, TensorInfo { dims, ty, off });
        }
        let alignment = match kv.get("general.alignment") {
            Some(Kv::U(a)) => *a,
            _ => 32,
        };
        let pos = r.stream_position().map_err(|e| e.to_string())?;
        let data_offset = (pos + alignment - 1) / alignment * alignment;
        Ok(Gguf {
            path: PathBuf::from(path),
            data_offset,
            tensors,
            tensor_order: order,
            kv,
            alignment,
        })
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("缺少张量 {name}"))
    }

    pub fn kv_u32(&self, k: &str) -> Option<u32> {
        match self.kv.get(k) {
            Some(Kv::U(v)) => Some(*v as u32),
            Some(Kv::I(v)) => Some(*v as u32),
            _ => None,
        }
    }
    pub fn kv_f32(&self, k: &str) -> Option<f32> {
        match self.kv.get(k) {
            Some(Kv::F(v)) => Some(*v as f32),
            _ => None,
        }
    }
    pub fn kv_str(&self, k: &str) -> Option<&str> {
        match self.kv.get(k) {
            Some(Kv::S(s)) => Some(s.as_str()),
            _ => None,
        }
    }
    pub fn kv_arr(&self, k: &str) -> Option<&[Kv]> {
        match self.kv.get(k) {
            Some(Kv::Arr(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn n_elements(&self, info: &TensorInfo) -> usize {
        info.dims.iter().product::<u64>() as usize
    }

    pub fn row_size_bytes(&self, ty: u32, ne0: usize) -> usize {
        match ty {
            0 => ne0 * 4,
            1 => ne0 * 2,
            12 => ne0 / 256 * 144,
            14 => ne0 / 256 * 210,
            _ => 0,
        }
    }

    /// Read the raw bytes of a tensor (natural GGUF layout).
    pub fn read_tensor(&self, name: &str) -> Result<Vec<u8>, String> {
        let info = self.tensor(name)?;
        let ne0 = info.dims[0] as usize;
        let n_rows: usize = info.dims[1..].iter().product::<u64>() as usize;
        let rs = self.row_size_bytes(info.ty, ne0);
        if rs == 0 {
            return Err(format!("张量 {name} 类型 {} 尚不支持", info.ty));
        }
        let total = rs * n_rows;
        let mut f = File::open(&self.path).map_err(|e| e.to_string())?;
        f.seek(SeekFrom::Start(self.data_offset + info.off)).map_err(|e| e.to_string())?;
        let mut buf = vec![0u8; total];
        f.read_exact(&mut buf).map_err(|e| format!("读取张量 {name} 失败: {e}"))?;
        Ok(buf)
    }
}

// ===========================================================================
// GPT-2 byte-level BPE tokenizer (Qwen2 pre-tokenization)
// ===========================================================================

fn gpt2_alphabet() -> (Vec<u8>, Vec<char>) {
    let mut bs: Vec<u8> = Vec::new();
    bs.extend(0x21u8..=0x7e);
    bs.extend(0xa1u8..=0xac);
    bs.extend(0xaeu8..=0xff);
    let mut cs: Vec<char> = bs.iter().map(|b| *b as char).collect();
    let mut n = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(char::from_u32(256 + n).unwrap_or('?'));
            n += 1;
        }
    }
    (bs, cs)
}

fn token_str_to_bytes(s: &str, byte_to_char: &HashMap<u8, char>, char_to_byte: &HashMap<char, u8>) -> Vec<u8> {
    let _ = byte_to_char;
    let mut out = Vec::new();
    for ch in s.chars() {
        if let Some(b) = char_to_byte.get(&ch) {
            out.push(*b);
        } else {
            let mut tmp = [0u8; 4];
            out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
        }
    }
    out
}

pub struct Tokenizer {
    pub id_to_text: Vec<Vec<u8>>,
    pub vocab: HashMap<Vec<u8>, u32>,
    pub merges: HashMap<(Vec<u8>, Vec<u8>), u32>,
    pub token_type: Vec<u32>,
    pub eos: u32,
    pub bos: u32,
    pub im_start: u32,
    pub im_end: u32,
    pub endoftext: u32,
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}
fn is_number(c: char) -> bool {
    c.is_numeric()
}
fn is_space(c: char) -> bool {
    c.is_whitespace()
}
fn is_nl(c: char) -> bool {
    c == '\n' || c == '\r'
}

/// Length (in chars) of the next Qwen2 pre-tokenized piece starting at `i`.
fn piece_len(c: &[char], i: usize) -> usize {
    let n = c.len();
    let ch = c[i];
    // 1. contractions: 's 't 're 've 'm 'll 'd (case-insensitive)
    if ch == '\'' {
        let tail: String = c[i + 1..n.min(i + 3)].iter().collect::<String>().to_lowercase();
        for pat in ["s", "t", "m", "d"] {
            if tail.starts_with(pat) {
                return 1 + 1;
            }
        }
        for pat in ["re", "ve", "ll"] {
            if tail.starts_with(pat) {
                return 1 + 2;
            }
        }
    }
    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
    if is_letter(ch) {
        let mut j = i;
        while j < n && is_letter(c[j]) {
            j += 1;
        }
        return j - i;
    }
    if !is_nl(ch) && !is_number(ch) && i + 1 < n && is_letter(c[i + 1]) {
        let mut j = i + 1;
        while j < n && is_letter(c[j]) {
            j += 1;
        }
        return j - i;
    }
    // 3. \p{N}  (single digit)
    if is_number(ch) {
        return 1;
    }
    // 4. ` ?[^\s\p{L}\p{N}]+[\r\n]*`
    {
        let mut s = i;
        if ch == ' ' {
            s = i + 1;
        }
        if s < n && !is_space(c[s]) && !is_letter(c[s]) && !is_number(c[s]) {
            let mut j = s;
            while j < n && !is_space(c[j]) && !is_letter(c[j]) && !is_number(c[j]) {
                j += 1;
            }
            while j < n && is_nl(c[j]) {
                j += 1;
            }
            return j - i;
        }
    }
    // 5. \s*[\r\n]+
    if is_space(ch) {
        let mut j = i;
        while j < n && is_space(c[j]) {
            j += 1;
        }
        let mut last_nl: Option<usize> = None;
        for k in i..j {
            if is_nl(c[k]) {
                last_nl = Some(k);
            }
        }
        // greedy \s* must stop right before the final newline run
        if let Some(m) = last_nl {
            // the pattern is \s*[\r\n]+ : \s* can cover [i..k), [\r\n]+ covers [k..m+1)
            // choose the longest match => k=i (all whitespace is a valid [\r\n]+ prefix?) no:
            // [\r\n]+ only matches newlines, so \s* must cover up to the start of the trailing newline run.
            let mut k = m + 1;
            while k > i && is_nl(c[k - 1]) {
                k -= 1;
            }
            // [i..k) is whitespace before the final newline run, [k..m+1) is newlines.
            // Greedy \s* could eat more only if those chars were newlines (they are consumed by [\r\n]+),
            // so longest match ends at m+1.
            return m + 1 - i;
        }
        // 6. \s+(?!\S)
        if j == n {
            return j - i;
        } else if j - i > 1 {
            return j - 1 - i;
        }
        // single space before a non-space: fall through to 7 (same length 1)
        return 1;
    }
    // 7. fallback single char
    1
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer, String> {
        let (bs, cs) = gpt2_alphabet();
        let mut byte_to_char = HashMap::new();
        let mut char_to_byte = HashMap::new();
        for (b, c) in bs.iter().zip(cs.iter()) {
            byte_to_char.insert(*b, *c);
            char_to_byte.insert(*c, *b);
        }
        let toks = g.kv_arr("tokenizer.ggml.tokens").ok_or("GGUF 缺少 tokenizer.ggml.tokens")?;
        let types = g.kv_arr("tokenizer.ggml.token_type");
        let mut id_to_text = Vec::with_capacity(toks.len());
        let mut vocab = HashMap::new();
        let mut token_type = Vec::with_capacity(toks.len());
        for (i, t) in toks.iter().enumerate() {
            let s = match t {
                Kv::S(s) => s.clone(),
                _ => String::new(),
            };
            let bytes = token_str_to_bytes(&s, &byte_to_char, &char_to_byte);
            id_to_text.push(bytes.clone());
            let ty = types
                .and_then(|a| a.get(i))
                .map(|v| match v {
                    Kv::I(x) => *x as u32,
                    Kv::U(x) => *x as u32,
                    _ => 1,
                })
                .unwrap_or(1);
            token_type.push(ty);
            if ty == 1 {
                vocab.entry(bytes).or_insert(i as u32);
            }
        }
        let mut merges = HashMap::new();
        if let Some(ms) = g.kv_arr("tokenizer.ggml.merges") {
            for (rank, m) in ms.iter().enumerate() {
                if let Kv::S(s) = m {
                    let mut it = s.splitn(2, ' ');
                    let a = it.next().unwrap_or("");
                    let b = it.next().unwrap_or("");
                    let ab = token_str_to_bytes(a, &byte_to_char, &char_to_byte);
                    let bb = token_str_to_bytes(b, &byte_to_char, &char_to_byte);
                    merges.insert((ab, bb), rank as u32);
                }
            }
        }
        let eos = g.kv_u32("tokenizer.ggml.eos_token_id").unwrap_or(151645);
        let bos = g.kv_u32("tokenizer.ggml.bos_token_id").unwrap_or(151643);
        let find = |v: &Tokenizer, s: &str| -> u32 {
            v.id_to_text
                .iter()
                .position(|b| b.as_slice() == s.as_bytes())
                .map(|x| x as u32)
                .unwrap_or(0)
        };
        let mut t = Tokenizer {
            id_to_text,
            vocab,
            merges,
            token_type,
            eos,
            bos,
            im_start: 0,
            im_end: 0,
            endoftext: 0,
        };
        t.im_start = 151644;
        t.im_end = 151645;
        t.endoftext = find(&t, "<｜end▁of▁sentence｜>");
        Ok(t)
    }

    fn bpe(&self, piece: &[u8]) -> Vec<u32> {
        if piece.is_empty() {
            return Vec::new();
        }
        if let Some(id) = self.vocab.get(piece) {
            return vec![*id];
        }
        let mut syms: Vec<Vec<u8>> = piece.iter().map(|b| vec![*b]).collect();
        loop {
            let mut best: Option<(usize, u32)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(r) = self.merges.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    match best {
                        Some((_, br)) if br <= *r => {}
                        _ => best = Some((i, *r)),
                    }
                }
            }
            match best {
                Some((i, _)) => {
                    let b = syms.remove(i + 1);
                    syms[i].extend_from_slice(&b);
                }
                None => break,
            }
        }
        let mut out = Vec::with_capacity(syms.len());
        for s in syms {
            match self.vocab.get(&s) {
                Some(id) => out.push(*id),
                None => {
                    for b in s {
                        if let Some(id) = self.vocab.get(&vec![b]) {
                            out.push(*id);
                        }
                    }
                }
            }
        }
        out
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let chars: Vec<(usize, char)> = text.char_indices().collect();
        let cs: Vec<char> = chars.iter().map(|(_, c)| *c).collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < cs.len() {
            let len = piece_len(&cs, i).max(1);
            let b0 = chars[i].0;
            let b1 = if i + len < cs.len() { chars[i + len].0 } else { text.len() };
            out.extend(self.bpe(&text.as_bytes()[b0..b1]));
            i += len;
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for id in ids {
            if let Some(b) = self.id_to_text.get(*id as usize) {
                bytes.extend_from_slice(b);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn is_eos(&self, id: u32) -> bool {
        id == self.eos || id == self.im_end || (self.endoftext != 0 && id == self.endoftext)
    }
}

// ===========================================================================
// weight repacking into GHiSDTMP GEMV layouts
// ===========================================================================

fn le32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn pack_q4k(raw: &[u8], k: usize, n_rows: usize, lpr: usize) -> Vec<u32> {
    let r = 64 / lpr;
    let nb = k / 256;
    let bb = nb / lpr;
    let groups = n_rows / r;
    let mut out = vec![0u32; groups * bb * 36 * 64];
    for g in 0..groups {
        for ri in 0..r {
            let row = g * r + ri;
            for b in 0..nb {
                let q = b / bb;
                let bbk = b % bb;
                let base = g * (bb * 36 * 64) + bbk * 36 * 64 + q * r + ri;
                let src = (row * nb + b) * 144;
                for w in 0..36 {
                    out[base + w * 64] = le32(raw, src + w * 4);
                }
            }
        }
    }
    out
}

fn pack_q6k(raw: &[u8], k: usize, n_rows: usize, lpr: usize) -> Vec<u32> {
    // Repack Q6_K into 69 words per block: 0=d(f16), 1..4=scales, 5..68 int8 weights (q-32).
    let r = 64 / lpr;
    let nb = k / 256;
    let bb = nb / lpr;
    let groups = n_rows / r;
    let mut out = vec![0u32; groups * bb * 69 * 64];
    for g in 0..groups {
        for ri in 0..r {
            let row = g * r + ri;
            for b in 0..nb {
                let q = b / bb;
                let bbk = b % bb;
                let base = g * (bb * 69 * 64) + bbk * 69 * 64 + q * r + ri;
                let src = (row * nb + b) * 210;
                let d = u16::from_le_bytes([raw[src + 208], raw[src + 209]]) as u32;
                out[base] = d;
                for w in 0..4 {
                    out[base + (1 + w) * 64] = le32(raw, src + 192 + w * 4);
                }
                let ql = &raw[src..src + 128];
                let qh = &raw[src + 128..src + 192];
                for word in 0..64 {
                    let mut wv = 0u32;
                    for j in 0..4 {
                        let e = word * 4 + j;
                        let hh = e / 128;
                        let rr = e % 128;
                        let l = rr % 32;
                        let qlb = if (rr % 64) >= 32 { l + 32 } else { l };
                        let qlb_byte = ql[hh * 64 + qlb];
                        let high = if rr >= 64 { qlb_byte >> 4 } else { qlb_byte & 0xF };
                        let qh_byte = qh[hh * 32 + l];
                        let sh = ((rr / 32) * 2) as u32;
                        let hi2 = (qh_byte >> sh) & 3;
                        let q6 = (high as i32) | ((hi2 as i32) << 4);
                        let w8 = (q6 - 32) as i8 as u8;
                        wv |= (w8 as u32) << (8 * j);
                    }
                    out[base + (5 + word) * 64] = wv;
                }
            }
        }
    }
    out
}

fn pack_f16(raw: &[u8], k: usize, n_rows: usize, lpr: usize) -> Vec<u32> {
    let r = 64 / lpr;
    let groups = n_rows / r;
    let pairs = (k / 2) / lpr;
    let mut out = vec![0u32; groups * 64 * pairs];
    for g in 0..groups {
        for lane in 0..64 {
            let q = lane / r;
            let ri = lane % r;
            let row = g * r + ri;
            for p in 0..pairs {
                let e = q * (k / lpr) + p * 2;
                let off = (row * k + e) * 2;
                let lo = u16::from_le_bytes([raw[off], raw[off + 1]]) as u32;
                let hi = u16::from_le_bytes([raw[off + 2], raw[off + 3]]) as u32;
                out[g * 64 * pairs + p * 64 + lane] = lo | (hi << 16);
            }
        }
    }
    out
}

// ===========================================================================
// model
// ===========================================================================

pub const WKIND_Q4K: u32 = 0;
pub const WKIND_Q6K: u32 = 1;
pub const WKIND_F16: u32 = 2;

/// GGUF model descriptor: architecture hyper-parameters + tensor-name mapping.
///
/// One place that knows how a GGUF file describes a transformer: which metadata
/// keys hold the dimensions, and which tensors belong to a layer. Adding a new
/// architecture family means adding a branch here, not touching the loader.
pub struct ModelSpec {
    /// `general.architecture` (e.g. "qwen3", "llama")
    pub arch: String,
    /// `general.name` (e.g. "DeepSeek R1 0528 Qwen3 8B")
    pub name: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub yarn_type: String,
    pub yarn_factor: f32,
    pub yarn_orig: f32,
    /// qwen3 has per-head q/k RMSNorm (attn_q_norm / attn_k_norm); llama does not.
    pub has_qk_norm: bool,
}

impl ModelSpec {
    /// Read the descriptor from GGUF metadata. `max_ctx` is accepted for future
    /// per-arch context limits; unknown architectures fall back to qwen3 shapes.
    pub fn from_gguf(g: &Gguf) -> ModelSpec {
        let arch = g.kv_str("general.architecture").unwrap_or("qwen3").to_string();
        let name = g.kv_str("general.name").unwrap_or("").to_string();
        let get = |k: &str, d: u32| g.kv_u32(k).unwrap_or(d);
        let n_embd = get(&format!("{arch}.embedding_length"), 4096) as usize;
        let n_head = get(&format!("{arch}.attention.head_count"), 32) as usize;
        let head_dim = get(&format!("{arch}.attention.key_length"), (n_embd / n_head.max(1)) as u32) as usize;
        let n_layer = get(&format!("{arch}.block_count"), 36) as usize;
        ModelSpec {
            n_layer,
            n_embd,
            n_ff: get(&format!("{arch}.feed_forward_length"), 12288) as usize,
            n_head,
            n_kv: get(&format!("{arch}.attention.head_count_kv"), 8) as usize,
            head_dim,
            eps: g.kv_f32(&format!("{arch}.attention.layer_norm_rms_epsilon")).unwrap_or(1e-6),
            rope_base: g.kv_f32(&format!("{arch}.rope.freq_base")).unwrap_or(10000.0),
            yarn_type: g.kv_str(&format!("{arch}.rope.scaling.type")).unwrap_or("").to_string(),
            yarn_factor: g.kv_f32(&format!("{arch}.rope.scaling.factor")).unwrap_or(1.0),
            yarn_orig: get(&format!("{arch}.rope.scaling.original_context_length"), 32768) as f32,
            has_qk_norm: g.tensor("blk.0.attn_q_norm.weight").is_ok(),
            arch,
            name,
        }
    }
    /// Layer tensor name: `blk.{l}.{suffix}` (GGUF llama.cpp naming for every
    /// supported family: qwen3 and llama share these role names).
    pub fn blk(&self, l: usize, suffix: &str) -> String {
        format!("blk.{l}.{suffix}")
    }
    /// Global (non-layer) tensor name, e.g. "token_embd.weight".
    pub fn global(&self, suffix: &str) -> String {
        suffix.to_string()
    }
}

#[derive(Clone)]
pub struct WPack {
    pub kind: u32,
    pub lpr: usize,
    pub k: usize,
    pub n_rows: usize,
    pub wbase: u32,
    pub kernel: String,
}

pub struct LayW {
    pub attn_norm: u32,
    pub ffn_norm: u32,
    pub q_norm: u32,
    pub k_norm: u32,
    pub q: WPack,
    pub k: WPack,
    pub v: WPack,
    pub o: WPack,
    pub gate: WPack,
    pub up: WPack,
    pub down: WPack,
}

pub struct Llm {
    pub gpu: &'static Gpu,
    pub progs: Vec<GpuProgram>,
    pub cfg_n_layer: usize,
    pub cfg_n_embd: usize,
    pub cfg_n_ff: usize,
    pub cfg_n_head: usize,
    pub cfg_n_kv: usize,
    pub cfg_head_dim: usize,
    pub cfg_eps: f32,
    pub max_ctx: usize,
    pub wbuf: GpuBuffer,
    pub misc: GpuBuffer,
    pub kvbuf: GpuBuffer,
    pub x: GpuBuffer,
    pub h: GpuBuffer,
    pub qbuf: GpuBuffer,
    pub kbuf: GpuBuffer,
    pub qk: GpuBuffer,
    pub vbuf: GpuBuffer,
    pub qn: GpuBuffer,
    pub kn: GpuBuffer,
    pub obuf: GpuBuffer,
    pub gate: GpuBuffer,
    pub up: GpuBuffer,
    pub gu: GpuBuffer,
    pub act: GpuBuffer,
    pub attn: GpuBuffer,
    pub logits: GpuBuffer,
    pub cos_t: GpuBuffer,
    pub sin_t: GpuBuffer,
    pub xq: GpuBuffer,
    pub xs: GpuBuffer,
    pub xb: GpuBuffer,
    pub posbuf: GpuBuffer,
    pub nt_batch: usize,
    /// gfx1100 (RDNA3) WMMA tile path: only on a measured gfx1100 device and only
    /// when explicitly enabled (GHIS_WMMA_TILES=1). Off for every other gfx11.
    pub wmma_tiles: bool,
    pub tok_b: GpuBuffer,
    pub pos_b: GpuBuffer,
    pub x_b: GpuBuffer,
    pub h_b: GpuBuffer,
    pub q_b: GpuBuffer,
    pub k_b: GpuBuffer,
    pub v_b: GpuBuffer,
    pub qn_b: GpuBuffer,
    pub kn_b: GpuBuffer,
    pub attn_b: GpuBuffer,
    pub gate_b: GpuBuffer,
    pub up_b: GpuBuffer,
    pub act_b: GpuBuffer,
    pub logits_b: GpuBuffer,
    pub xq_b: GpuBuffer,
    pub xs_b: GpuBuffer,
    pub xb_b: GpuBuffer,
    pub graph: Option<GraphExec>,
    pub layers: Vec<LayW>,
    pub out_norm: u32,
    pub embed_base: u32,
    pub output: WPack,
    pub vocab: usize,
    pub lpr_4096: usize,
    pub lpr_12288: usize,
    pub timings: [f64; 8],
    pub tok: Tokenizer,
}

/// Dump `n` f32 values starting at float offset `off` of `buf` into a little-endian file.
fn dump_f32_row(gpu: &Gpu, buf: &GpuBuffer, off: usize, n: usize, path: &str) {
    if gpu.sync().is_err() { return; }
    let mut v = vec![0f32; n];
    let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
    if let Err(e) = buf.download_at(off * 4, bytes) { eprintln!("dump {path}: {e}"); return; }
    let mut b = Vec::with_capacity(n * 4);
    for xv in &v { b.extend_from_slice(&xv.to_le_bytes()); }
    let _ = std::fs::write(path, &b);
}

fn load_prog(gpu: &'static Gpu, root: &Path, tools: &Path, cache: &Path, work: &Path, file: &str) -> Result<GpuProgram, String> {
    let src = std::fs::read_to_string(root.join("kernels").join("llm").join(file))
        .map_err(|e| format!("读取内核 {file} 失败: {e}"))?;
    let (path, infos) = build_cached(&src, tools, work, cache)?;
    let bytes = std::fs::read(&path).map_err(|e| e.to_string())?;
    gpu.load_program(&bytes, infos)
}

fn rope_tables(cfg_base: f32, cfg_head_dim: usize, max_ctx: usize, yarn: bool, factor: f32, orig_ctx: f32) -> (Vec<f32>, Vec<f32>) {
    let half = cfg_head_dim / 2;
    let mut inv = vec![0f32; half];
    for i in 0..half {
        inv[i] = 1.0 / cfg_base.powf((2 * i) as f32 / cfg_head_dim as f32);
    }
    let (mut low, mut high) = (0f32, half as f32);
    let mut mscale = 1.0f32;
    let mut freq_scale = 1.0f32;
    if yarn && factor > 1.0 {
        freq_scale = 1.0 / factor;
        let corr = |n_rot: f32| -> f32 {
            cfg_head_dim as f32 * (orig_ctx / (2.0 * std::f32::consts::PI * n_rot)).ln() / (2.0 * cfg_base.ln())
        };
        // llama.cpp: rope_yarn_corr_dims uses floor(beta_fast=32) and ceil(beta_slow=1).
        low = corr(32.0).floor();
        high = corr(1.0).ceil();
        mscale = 1.0 + 0.1 * (1.0 / freq_scale).ln();
    }
    let mut cos_t = vec![0f32; max_ctx * half];
    let mut sin_t = vec![0f32; max_ctx * half];
    for pos in 0..max_ctx {
        for i in 0..half {
            let theta_extrap = pos as f32 * inv[i];
            let mut theta = theta_extrap * freq_scale;
            let mut ms = 1.0f32;
            if yarn && factor > 1.0 {
                // llama.cpp rope_yarn_ramp: 1 - clamp((i - low)/(high - low)); high-frequency dims
                // (small i) keep theta_extrap, low-frequency dims get the interpolated freq_scale.
                let ramp_mix = 1.0 - ((i as f32 - low) / (high - low)).clamp(0.0, 1.0);
                theta = theta * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
                ms = mscale;
            }
            cos_t[pos * half + i] = theta.cos() * ms;
            sin_t[pos * half + i] = theta.sin() * ms;
        }
    }
    (cos_t, sin_t)
}

impl Llm {
    pub fn new(path: &str, max_ctx: usize) -> Result<Llm, String> {
        let gguf = Gguf::open(path)?;
        let tok = Tokenizer::from_gguf(&gguf)?;
        let spec = ModelSpec::from_gguf(&gguf);
        let arch = spec.arch.clone();
        let (n_layer, n_embd, n_ff) = (spec.n_layer, spec.n_embd, spec.n_ff);
        let (n_head, n_kv, head_dim) = (spec.n_head, spec.n_kv, spec.head_dim);
        let eps = spec.eps;
        let rope_base = spec.rope_base;
        let yarn_type = spec.yarn_type.clone();
        let yarn_factor = spec.yarn_factor;
        let yarn_orig = spec.yarn_orig;
        let yarn_on = match std::env::var("GHIS_YARN") {
            Ok(v) => v != "0",
            Err(_) => yarn_type == "yarn" && yarn_factor > 1.0,
        };
        let lpr_4096: usize = std::env::var("GHIS_LLM_LPR").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let lpr_12288: usize = 4;

        let root = find_root();
        let tools = find_tools(&root).ok_or_else(|| "未找到 GHiSDTMP 工具 (tools/ghis)".to_string())?;
        let gpu = gpu(&root)?;
        let cache = root.join("data").join("ghis_cache");
        let work = root.join("tmp").join("ghis");
        let files = [
            "q4k_gemv_l4_k4096.Ghisprog",
            "q4k_gemv_l8_k4096.Ghisprog",
            "q4k_gemv_l4_k12288.Ghisprog",
            "q6k_i8_gemv_l4_k4096.Ghisprog",
            "q6k_i8_gemv_l4_k12288.Ghisprog",
            "f16_gemv_l8_k4096.Ghisprog",
            "embed_q4k.Ghisprog",
            "rmsnorm_rows.Ghisprog",
            "rope128.Ghisprog",
            "rope_qkv.Ghisprog",
            "kv_store.Ghisprog",
            "attn_decode.Ghisprog",
            "silu_mul.Ghisprog",
            "quant_q8.Ghisprog",
            "q4k_q8_gemv_l4_k4096.Ghisprog",
            "q4k_q8_gemv_l8_k4096.Ghisprog",
            "q4k_q8_gemv_l4_k12288.Ghisprog",
            "q4k_q8_gemv_b8_l4_k4096.Ghisprog",
            "q4k_q8_gemv_b8_l4_k12288.Ghisprog",
            "q6k_i8_gemv_b8_l4_k4096.Ghisprog",
            "q6k_i8_gemv_b8_l4_k12288.Ghisprog",
            "f16_gemv_b8_l8_k4096.Ghisprog",
            "embed_q4k_b.Ghisprog",
            "rope_qkv_b.Ghisprog",
            "attn_batch.Ghisprog",
        ];
        let mut progs = Vec::new();
        for f in files {
            progs.push(load_prog(gpu, &root, &tools, &cache, &work, f)?);
        }
        let t_load = Instant::now();

        // ---- weights: repack everything into one u32 buffer ----
        let mut words: Vec<u32> = Vec::new();
        let wbase = |w: &mut Vec<u32>| -> u32 {
            let b = w.len() as u32;
            b
        };
        // embedding (raw Q4_K natural layout, no repack)
        let emb_raw = gguf.read_tensor(&spec.global("token_embd.weight"))?;
        let embed_base = wbase(&mut words);
        for c in emb_raw.chunks_exact(4) {
            words.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        drop(emb_raw);
        let vocab = gguf.tensor(&spec.global("token_embd.weight"))?.dims[1] as usize;

        let mut misc: Vec<f32> = Vec::new();
        let mut add_norm = |g: &Gguf, name: &str, dst: &mut Vec<f32>| -> Result<u32, String> {
            let raw = g.read_tensor(name)?;
            let base = dst.len() as u32;
            for c in raw.chunks_exact(4) {
                dst.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(base)
        };
        let out_norm = add_norm(&gguf, &spec.global("output_norm.weight"), &mut misc)?;
        let mut layers = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let p = format!("blk.{l}");
            let an = add_norm(&gguf, &spec.blk(l, "attn_norm.weight"), &mut misc)?;
            let fnm = add_norm(&gguf, &spec.blk(l, "ffn_norm.weight"), &mut misc)?;
            let qnrm = if spec.has_qk_norm { add_norm(&gguf, &spec.blk(l, "attn_q_norm.weight"), &mut misc)? } else { 0 };
            let knrm = if spec.has_qk_norm { add_norm(&gguf, &spec.blk(l, "attn_k_norm.weight"), &mut misc)? } else { 0 };
            let mut pack = |name: String, k: usize, n_rows: usize, lpr: usize, dst: &mut Vec<u32>| -> Result<WPack, String> {
                let info = gguf.tensor(&name)?;
                let raw = gguf.read_tensor(&name)?;
                let base = dst.len() as u32;
                let (kind, kernel) = match info.ty {
                    12 => {
                        dst.extend(pack_q4k(&raw, k, n_rows, lpr));
                        (WKIND_Q4K, format!("q4k_gemv_l{lpr}_k{k}"))
                    }
                    14 => {
                        dst.extend(pack_q6k(&raw, k, n_rows, lpr));
                        (WKIND_Q6K, format!("q6k_i8_gemv_l{lpr}_k{k}"))
                    }
                    1 => {
                        dst.extend(pack_f16(&raw, k, n_rows, lpr));
                        (WKIND_F16, format!("f16_gemv_l{lpr}_k{k}"))
                    }
                    t => return Err(format!("张量 {name} 类型 {t} 尚不支持")),
                };
                Ok(WPack { kind, lpr, k, n_rows, wbase: base, kernel })
            };
            let q = pack(spec.blk(l, "attn_q.weight"), n_embd, n_embd, lpr_4096, &mut words)?;
            let kk = pack(spec.blk(l, "attn_k.weight"), n_embd, n_kv * head_dim, lpr_4096, &mut words)?;
            let v = pack(spec.blk(l, "attn_v.weight"), n_embd, n_kv * head_dim, 8, &mut words)?;
            let o = pack(spec.blk(l, "attn_output.weight"), n_embd, n_embd, lpr_4096, &mut words)?;
            let gate = pack(spec.blk(l, "ffn_gate.weight"), n_embd, n_ff, lpr_4096, &mut words)?;
            let up = pack(spec.blk(l, "ffn_up.weight"), n_embd, n_ff, lpr_4096, &mut words)?;
            let down = pack(spec.blk(l, "ffn_down.weight"), n_ff, n_embd, lpr_12288, &mut words)?;
            layers.push(LayW {
                attn_norm: an,
                ffn_norm: fnm,
                q_norm: qnrm,
                k_norm: knrm,
                q,
                k: kk,
                v,
                o,
                gate,
                up,
                down,
            });
        }
        let output = {
            let info = gguf.tensor("output.weight")?;
            let raw = gguf.read_tensor("output.weight")?;
            let base = words.len() as u32;
            if info.ty != 14 {
                return Err("output.weight 需要 Q6_K".to_string());
            }
            let lpr = 4;
            words.extend(pack_q6k(&raw, n_embd, vocab, lpr));
            WPack {
                kind: WKIND_Q6K,
                lpr,
                k: n_embd,
                n_rows: vocab,
                wbase: base,
                kernel: format!("q6k_i8_gemv_l{lpr}_k{n_embd}"),
            }
        };

        let wbytes = words.len() * 4;
        let wbuf = Gpu::alloc(gpu, wbytes)?;
        {
            let ptr = words.as_ptr() as *const u8;
            let slice = unsafe { std::slice::from_raw_parts(ptr, words.len() * 4) };
            wbuf.upload(slice)?;
        }
        drop(words);
        let mbytes = (misc.len() * 4).max(16);
        let misc_buf = Gpu::alloc(gpu, mbytes)?;
        {
            let slice = unsafe { std::slice::from_raw_parts(misc.as_ptr() as *const u8, misc.len() * 4) };
            misc_buf.upload(slice)?;
        }
        drop(misc);

        let kv_words = n_layer * n_kv * max_ctx * 64;
        let kvbuf = Gpu::alloc(gpu, kv_words * 2 * 4)?;
        kvbuf.upload(&vec![0u8; 16])?;

        let f32buf = |n: usize| -> Result<GpuBuffer, String> {
            let b = Gpu::alloc(gpu, n.max(4) * 4)?;
            Ok(b)
        };
        let ff = n_ff;
        let x = f32buf(n_embd)?;
        let h = f32buf(n_embd)?;
        let qbuf = f32buf(n_embd)?;
        let kbuf = f32buf(n_kv * head_dim)?;
        let qk = f32buf(n_embd + n_kv * head_dim)?;
        let vbuf = f32buf(n_kv * head_dim)?;
        let qn = f32buf(n_embd)?;
        let kn = f32buf(n_kv * head_dim)?;
        let obuf = f32buf(n_embd)?;
        let gate = f32buf(ff)?;
        let up = f32buf(ff)?;
        let gu = f32buf(ff * 2)?;
        let act = f32buf(ff)?;
        let attn = f32buf(n_embd)?;
        let logits = f32buf(vocab)?;
        let (cos, sin) = rope_tables(rope_base, head_dim, max_ctx, yarn_on, yarn_factor, yarn_orig);
        let cos_t = f32buf(cos.len())?;
        cos_t.upload_f32(&cos)?;
        let sin_t = f32buf(sin.len())?;
        sin_t.upload_f32(&sin)?;
        let xq = Gpu::alloc(gpu, (n_ff / 4).max(16) * 4)?;
        let xs = f32buf(n_ff / 32)?;
        let xb = Gpu::alloc(gpu, (n_ff / 32).max(16) * 4)?;
        let posbuf = Gpu::alloc(gpu, 16)?;
        posbuf.upload(&[0u8; 4])?;
        // ---- batch (prefill) buffers: NT tokens per call ----
        let nt_batch: usize = std::env::var("GHISLLM_NT").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        let f32b = |n: usize| -> Result<GpuBuffer, String> { Ok(Gpu::alloc(gpu, (n * 4).max(16))?) };
        let tok_b = Gpu::alloc(gpu, (nt_batch * 4).max(16))?;
        let pos_b = Gpu::alloc(gpu, (nt_batch * 4).max(16))?;
        pos_b.upload(&vec![0u8; nt_batch * 4])?;
        let x_b = f32b(nt_batch * n_embd)?;
        let h_b = f32b(nt_batch * n_embd)?;
        let q_b = f32b(nt_batch * n_embd)?;
        let k_b = f32b(nt_batch * n_kv * head_dim)?;
        let v_b = f32b(nt_batch * n_kv * head_dim)?;
        let qn_b = f32b(nt_batch * n_embd)?;
        let kn_b = f32b(nt_batch * n_kv * head_dim)?;
        let attn_b = f32b(nt_batch * n_embd)?;
        let gate_b = f32b(nt_batch * n_ff)?;
        let up_b = f32b(nt_batch * n_ff)?;
        let act_b = f32b(nt_batch * n_ff)?;
        let logits_b = f32b(nt_batch * vocab)?;
        let xq_b = Gpu::alloc(gpu, (nt_batch * n_ff / 4).max(16) * 4)?;
        let xs_b = f32b(nt_batch * n_ff / 32)?;
        let xb_b = Gpu::alloc(gpu, (nt_batch * n_ff / 32).max(16) * 4)?;
        // WMMA tiles: gfx1100 only, and only when explicitly opted in (needs a measured
        // gfx1100 machine; never enabled on gfx1101/1102/1103/1150 etc.).
        let wmma_tiles = gpu.is_gfx1100()
            && std::env::var("GHIS_WMMA_TILES").map(|v| v == "1").unwrap_or(false);

        eprintln!(
            "[ghisllm] 模型 {} ({}) 层={} d={} ff={} heads={}/{} hd={} vocab={} 权重 {:.2} GB 准备 {:.1}s yarn={} lpr={} arch={} wmma={}",
            arch,
            spec.name,
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_kv,
            head_dim,
            vocab,
            wbytes as f64 / 1e9,
            t_load.elapsed().as_secs_f64(),
            yarn_on,
            lpr_4096,
            gpu.device_arch(),
            if wmma_tiles { "on" } else { "off" }
        );

        Ok(Llm {
            gpu,
            progs,
            cfg_n_layer: n_layer,
            cfg_n_embd: n_embd,
            cfg_n_ff: n_ff,
            cfg_n_head: n_head,
            cfg_n_kv: n_kv,
            cfg_head_dim: head_dim,
            cfg_eps: eps,
            max_ctx,
            wbuf,
            misc: misc_buf,
            kvbuf,
            x,
            h,
            qbuf,
            kbuf,
            qk,
            vbuf,
            qn,
            kn,
            obuf,
            gate,
            up,
            gu,
            act,
            attn,
            logits,
            cos_t,
            sin_t,
            xq,
            xs,
            xb,
            posbuf,
            nt_batch,
            wmma_tiles,
            tok_b,
            pos_b,
            x_b,
            h_b,
            q_b,
            k_b,
            v_b,
            qn_b,
            kn_b,
            attn_b,
            gate_b,
            up_b,
            act_b,
            logits_b,
            xq_b,
            xs_b,
            xb_b,
            graph: None,
            layers,
            out_norm,
            embed_base,
            output,
            vocab,
            lpr_4096,
            lpr_12288,
            timings: [0.0; 8],
            tok,
        })
    }

    fn kern(&self, name: &str) -> Result<&Kernel, String> {
        for p in &self.progs {
            if let Ok(k) = p.kernel(name) {
                return Ok(k);
            }
        }
        Err(format!("没有内核 {name}"))
    }

    fn gemv(&self, wp: &WPack, x: &GpuBuffer, y: &GpuBuffer, resid: &GpuBuffer, add_res: u32) -> Result<(), String> {
        let _pt = Instant::now();
        let prof = std::env::var("GHISLLM_PROF").is_ok();
        let k = self.kern(&wp.kernel)?;
        let r = (64 / wp.lpr) as u32;
        let grid = ((wp.n_rows as u32 + r - 1) / r, 1, 1);
        self.gpu.launch(
            k,
            grid,
            &[
                Arg::Buffer(&self.wbuf),
                Arg::Buffer(x),
                Arg::Buffer(y),
                Arg::Buffer(resid),
                Arg::U32(wp.n_rows as u32),
                Arg::U32(wp.wbase),
                Arg::U32(add_res),
            ],
        )?;
        if prof { let _ = self.gpu.sync(); prof_add(wp.kind as usize, _pt); }
        Ok(())
    }

    fn quant(&self, x: &GpuBuffer, n_elems: usize) -> Result<(), String> {
        self.quant_into(x, n_elems, &self.xq, &self.xs, &self.xb)
    }
    /// Quantize `n_elems` f32 values from `x` into the given q8 buffers (batch-sized when needed).
    fn quant_into(&self, x: &GpuBuffer, n_elems: usize, xq: &GpuBuffer, xs: &GpuBuffer, xb: &GpuBuffer) -> Result<(), String> {
        let _pt = Instant::now();
        let prof2 = std::env::var("GHISLLM_PROF2").is_ok();
        let k = self.kern("quant_q8")?;
        let ng = (n_elems / 32) as u32;
        let grid = ((ng + 63) / 64, 1, 1);
        self.gpu.launch(
            k,
            grid,
            &[
                Arg::Buffer(x),
                Arg::Buffer(xq),
                Arg::Buffer(xs),
                Arg::Buffer(xb),
                Arg::U32(ng),
            ],
        )?;
        if prof2 { let _ = self.gpu.sync(); prof_add(3, _pt); }
        Ok(())
    }
    fn quant_batch(&self, x: &GpuBuffer, n_elems: usize) -> Result<(), String> {
        self.quant_into(x, n_elems, &self.xq_b, &self.xs_b, &self.xb_b)
    }

    fn gemv_q8(&self, wp: &WPack, y: &GpuBuffer, resid: &GpuBuffer, add_res: u32) -> Result<(), String> {
        let _pt = Instant::now();
        let prof = std::env::var("GHISLLM_PROF").is_ok();
        let name = match wp.kind {
            WKIND_Q4K => wp.kernel.replacen("q4k_gemv", "q4k_q8_gemv", 1),
            _ => wp.kernel.clone(),
        };
        let k = self.kern(&name)?;
        let r = (64 / wp.lpr) as u32;
        let grid = ((wp.n_rows as u32 + r - 1) / r, 1, 1);
        self.gpu.launch(
            k,
            grid,
            &[
                Arg::Buffer(&self.wbuf),
                Arg::Buffer(&self.xq),
                Arg::Buffer(&self.xs),
                Arg::Buffer(&self.xb),
                Arg::Buffer(y),
                Arg::Buffer(resid),
                Arg::U32(wp.n_rows as u32),
                Arg::U32(wp.wbase),
                Arg::U32(add_res),
            ],
        )?;
        if prof { let _ = self.gpu.sync(); prof_add(wp.kind as usize, _pt); }
        Ok(())
    }

    fn q8_on() -> bool {
        std::env::var("GHIS_Q8").map(|v| v != "0").unwrap_or(true)
    }
    fn mm(&self, wp: &WPack, x: &GpuBuffer, y: &GpuBuffer, resid: &GpuBuffer, add_res: u32) -> Result<(), String> {
        // Q6_K 只有 int8 dot4 内核；Q4_K 可由 GHIS_Q8=0 切回 f32 路径做对照。
        if wp.kind == WKIND_Q6K || (wp.kind == WKIND_Q4K && Self::q8_on()) {
            self.quant(x, wp.k)?;
            self.gemv_q8(wp, y, resid, add_res)
        } else {
            self.gemv(wp, x, y, resid, add_res)
        }
    }

    fn uses_q8(wp: &WPack) -> bool {
        wp.kind == WKIND_Q6K || (wp.kind == WKIND_Q4K && Self::q8_on())
    }
    /// Like mm(), but assumes the activation buffer `x` was already quantized (self.xq/xs/xb).
    fn mm_preq(&self, wp: &WPack, x: &GpuBuffer, y: &GpuBuffer, resid: &GpuBuffer, add_res: u32) -> Result<(), String> {
        if Self::uses_q8(wp) { self.gemv_q8(wp, y, resid, add_res) } else { self.gemv(wp, x, y, resid, add_res) }
    }

    fn rmsnorm(&self, x: &GpuBuffer, woff: u32, y: &GpuBuffer, n_rows: u32, dim: u32, xbase: u32, ybase: u32) -> Result<(), String> {
        let _pt = Instant::now();
        let prof = std::env::var("GHISLLM_PROF2").is_ok();
        let k = self.kern("rmsnorm_rows")?;
        self.gpu.launch(
            k,
            (n_rows, 1, 1),
            &[
                Arg::Buffer(x),
                Arg::Buffer(&self.misc),
                Arg::Buffer(y),
                Arg::U32(dim),
                Arg::F32(self.cfg_eps),
                Arg::U32(xbase),
                Arg::U32(woff),
                Arg::U32(ybase),
            ],
        )?;
        if prof { let _ = self.gpu.sync(); prof_add(4, _pt); }
        Ok(())
    }

    fn dbgstat(&self, b: &GpuBuffer, name: &str, dbg: bool) {
        if !dbg { return; }
        let mut v = vec![0f32; b.bytes() / 4];
        if b.download_f32(&mut v).is_err() { return; }
        let mut nan = 0usize;
        let mut mx = 0f32;
        let mut sum = 0f64;
        for x in &v {
            if !x.is_finite() { nan += 1; } else { mx = mx.max(x.abs()); sum += *x as f64; }
        }
        eprintln!("[dbg {name}] n={} nan={} max={:.4} mean={:.5} first={:.4?}", v.len(), nan, mx, sum / v.len() as f64, &v[..4.min(v.len())]);
    }

    /// Launch all transformer layers, final norm and output projection (no debug syncs).
    /// Positions come from self.posbuf so the whole sequence is graph-capturable.
    fn forward_layers(&mut self) -> Result<(), String> {
        let d = self.cfg_n_embd as u32;
        let hd = self.cfg_head_dim as u32;
        let ab_s = std::env::var("GHIS_ABLATE").unwrap_or_default();
        let ab = |n: &str| -> bool { ab_s.split(',').any(|x| x == n) };
        let nlayer = self.cfg_n_layer;
        for l in 0..nlayer {
            let lw = &self.layers[l];
            let kbase = (l * self.cfg_n_kv * self.max_ctx * 64) as u32;
            let vbase = (nlayer * self.cfg_n_kv * self.max_ctx * 64 + l * self.cfg_n_kv * self.max_ctx * 64) as u32;
            let dbg0 = l == 0 && std::env::var("GHIS_PF_DBG").is_ok();
            if !ab("rms") { self.rmsnorm(&self.x, lw.attn_norm, &self.h, 1, d, 0, 0)?; }
            if dbg0 { dump_f32_row(self.gpu, &self.h, 0, d as usize, "tmp/d_an.bin"); }
            if !ab("quant") && (Self::uses_q8(&lw.q) || Self::uses_q8(&lw.k) || Self::uses_q8(&lw.v)) { self.quant(&self.h, d as usize)?; }
            // q and k are packed adjacently with identical layout: one GEMV over the
            // combined [q; k] rows, output in the contiguous qk buffer (q at 0, k at n_embd).
            let qk_merge = lw.q.kind == lw.k.kind && lw.q.k == lw.k.k && lw.q.lpr == lw.k.lpr;
            if !ab("qk") {
            if qk_merge {
                let qk_w = WPack { n_rows: lw.q.n_rows + lw.k.n_rows, ..lw.q.clone() };
                self.mm_preq(&qk_w, &self.h, &self.qk, &self.x, 0)?;
            } else {
                self.mm_preq(&lw.q, &self.h, &self.qbuf, &self.x, 0)?;
                self.mm_preq(&lw.k, &self.h, &self.kbuf, &self.x, 0)?;
            }
            }
            if !ab("v") { self.mm_preq(&lw.v, &self.h, &self.vbuf, &self.x, 0)?; }
            if dbg0 {
                if qk_merge {
                    dump_f32_row(self.gpu, &self.qk, 0, d as usize, "tmp/d_q.bin");
                    dump_f32_row(self.gpu, &self.qk, d as usize, (self.cfg_n_kv * self.cfg_head_dim) as usize, "tmp/d_k.bin");
                } else {
                    dump_f32_row(self.gpu, &self.qbuf, 0, d as usize, "tmp/d_q.bin");
                    dump_f32_row(self.gpu, &self.kbuf, 0, (self.cfg_n_kv * self.cfg_head_dim) as usize, "tmp/d_k.bin");
                }
                dump_f32_row(self.gpu, &self.vbuf, 0, (self.cfg_n_kv * self.cfg_head_dim) as usize, "tmp/d_v.bin");
            }
            if !ab("qnorm") {
            if qk_merge {
                self.rmsnorm(&self.qk, lw.q_norm, &self.qn, self.cfg_n_head as u32, hd, 0, 0)?;
                self.rmsnorm(&self.qk, lw.k_norm, &self.kn, self.cfg_n_kv as u32, hd, self.cfg_n_embd as u32, 0)?;
                if dbg0 { dump_f32_row(self.gpu, &self.kn, 0, (self.cfg_n_kv * self.cfg_head_dim) as usize, "tmp/d_kn.bin"); }
            } else {
                self.rmsnorm(&self.qbuf, lw.q_norm, &self.qn, self.cfg_n_head as u32, hd, 0, 0)?;
                self.rmsnorm(&self.kbuf, lw.k_norm, &self.kn, self.cfg_n_kv as u32, hd, 0, 0)?;
            }
            }
            if !ab("rope") {
                let k = self.kern("rope_qkv")?;
                self.gpu.launch(k, (self.cfg_n_head as u32, 1, 1), &[
                    Arg::Buffer(&self.qn), Arg::Buffer(&self.kn), Arg::Buffer(&self.vbuf), Arg::Buffer(&self.kvbuf),
                    Arg::Buffer(&self.cos_t), Arg::Buffer(&self.sin_t),
                    Arg::U32(kbase), Arg::U32(vbase), Arg::U32(self.max_ctx as u32), Arg::Buffer(&self.posbuf),
                ])?;
            }
            if dbg0 { dump_f32_row(self.gpu, &self.qn, 0, d as usize, "tmp/d_qn_rope.bin"); }
            if !ab("attn") {
                let k = self.kern("attn_decode")?;
                self.gpu.launch(k, (self.cfg_n_head as u32, 1, 1), &[
                    Arg::Buffer(&self.qn), Arg::Buffer(&self.kvbuf), Arg::Buffer(&self.attn),
                    Arg::U32(kbase), Arg::U32(vbase), Arg::U32(self.max_ctx as u32), Arg::Buffer(&self.posbuf),
                ])?;
            }
            if dbg0 { dump_f32_row(self.gpu, &self.attn, 0, d as usize, "tmp/d_attn.bin"); }
            if !ab("o") { self.mm(&lw.o, &self.attn, &self.x, &self.x, 1)?; }
            if dbg0 { dump_f32_row(self.gpu, &self.x, 0, d as usize, "tmp/d_xo.bin"); }
            if !ab("rms") { self.rmsnorm(&self.x, lw.ffn_norm, &self.h, 1, d, 0, 0)?; }
            if dbg0 { dump_f32_row(self.gpu, &self.h, 0, d as usize, "tmp/d_fn.bin"); }
            if !ab("quant") && (Self::uses_q8(&lw.gate) || Self::uses_q8(&lw.up)) { self.quant(&self.h, d as usize)?; }
            let gu_merge = lw.gate.kind == lw.up.kind && lw.gate.k == lw.up.k && lw.gate.lpr == lw.up.lpr;
            if gu_merge {
                // gate and up are packed adjacently with identical layout: one GEMV into the
                // contiguous gu buffer (gate at 0, up at n_ff); silu_mul reads both halves there.
                if !ab("gu") {
                let gu_w = WPack { n_rows: lw.gate.n_rows + lw.up.n_rows, ..lw.gate.clone() };
                self.mm_preq(&gu_w, &self.h, &self.gu, &self.x, 0)?;
                }
                if dbg0 {
                    dump_f32_row(self.gpu, &self.gu, 0, self.cfg_n_ff, "tmp/d_gate.bin");
                    dump_f32_row(self.gpu, &self.gu, self.cfg_n_ff, self.cfg_n_ff, "tmp/d_up.bin");
                }
                if !ab("silu") {
                let k = self.kern("silu_mul")?;
                let n = self.cfg_n_ff as u32;
                self.gpu.launch(k, ((n + 63) / 64, 1, 1), &[
                    Arg::Buffer(&self.gu), Arg::Buffer(&self.gu), Arg::Buffer(&self.act), Arg::U32(n), Arg::U32(n),
                ])?;
                }
            } else {
                self.mm_preq(&lw.gate, &self.h, &self.gate, &self.x, 0)?;
                self.mm_preq(&lw.up, &self.h, &self.up, &self.x, 0)?;
                let k = self.kern("silu_mul")?;
                let n = self.cfg_n_ff as u32;
                self.gpu.launch(k, ((n + 63) / 64, 1, 1), &[
                    Arg::Buffer(&self.gate), Arg::Buffer(&self.up), Arg::Buffer(&self.act), Arg::U32(n), Arg::U32(0),
                ])?;
            }
            if dbg0 { dump_f32_row(self.gpu, &self.act, 0, self.cfg_n_ff, "tmp/d_act.bin"); }
            if !ab("down") { self.mm(&lw.down, &self.act, &self.x, &self.x, 1)?; }
            if std::env::var("GHIS_PF_DBG").is_ok() {
                self.gpu.sync()?;
                let mut v = vec![0f32; self.cfg_n_embd];
                self.x.download_f32(&mut v)?;
                let mut b = Vec::with_capacity(v.len() * 4);
                for xv in &v { b.extend_from_slice(&xv.to_le_bytes()); }
                let _ = std::fs::write(format!("tmp/dec_l{l}.bin"), &b);
            }
        }
        if !ab("rms") { self.rmsnorm(&self.x, self.out_norm, &self.h, 1, d, 0, 0)?; }
        if !ab("out") { self.mm(&self.output, &self.h, &self.logits, &self.x, 0)?; }
        Ok(())
    }

    fn forward_debug(&mut self, dbg: bool, _dump: bool) -> Result<(), String> {
        let d = self.cfg_n_embd as u32;
        let hd = self.cfg_head_dim as u32;
        let lpr = 4usize;
        let r = (64 / lpr) as u32;
        let nkvd = (self.cfg_n_kv * self.cfg_head_dim) as u32;
        let _ = (r, nkvd, hd, d);
        let t0 = Instant::now();
        self.dbgstat(&self.x, "emb", dbg);
        let nlayer = self.cfg_n_layer;
        for l in 0..nlayer {
            let lw = &self.layers[l];
            let kbase = (l * self.cfg_n_kv * self.max_ctx * 64) as u32;
            let vbase = (nlayer * self.cfg_n_kv * self.max_ctx * 64 + l * self.cfg_n_kv * self.max_ctx * 64) as u32;
            self.rmsnorm(&self.x, lw.attn_norm, &self.h, 1, d, 0, 0)?;
            if l == 0 && std::env::var("GHISLLM_DUMP").map(|v| v == "q0").unwrap_or(false) {
                let mut b = vec![0f32; self.cfg_n_embd];
                self.gpu.sync()?; self.h.download_f32(&mut b)?;
                let mut out = Vec::with_capacity(b.len() * 4);
                for xv in &b { out.extend_from_slice(&xv.to_le_bytes()); }
                let _ = std::fs::write("tmp/h0.bin", &out);
            }
            self.mm(&lw.q, &self.h, &self.qbuf, &self.x, 0)?;
            if l == 0 && std::env::var("GHISLLM_DUMP").map(|v| v == "q0").unwrap_or(false) {
                let mut b = vec![0f32; self.cfg_n_embd];
                self.gpu.sync()?; self.qbuf.download_f32(&mut b)?;
                let mut out = Vec::with_capacity(b.len() * 4);
                for xv in &b { out.extend_from_slice(&xv.to_le_bytes()); }
                let _ = std::fs::write("tmp/q0.bin", &out);
            }
            self.mm(&lw.k, &self.h, &self.kbuf, &self.x, 0)?;
            self.mm(&lw.v, &self.h, &self.vbuf, &self.x, 0)?;
            if dbg && l == 0 { self.gpu.sync()?; self.dbgstat(&self.h, "h0", dbg); self.dbgstat(&self.qbuf, "q0", dbg); self.dbgstat(&self.kbuf, "k0", dbg); self.dbgstat(&self.vbuf, "v0", dbg); }
            self.rmsnorm(&self.qbuf, lw.q_norm, &self.qn, self.cfg_n_head as u32, hd, 0, 0)?;
            self.rmsnorm(&self.kbuf, lw.k_norm, &self.kn, self.cfg_n_kv as u32, hd, 0, 0)?;
            {
                let k = self.kern("rope128")?;
                self.gpu.launch(
                    k,
                    (self.cfg_n_head as u32, 1, 1),
                    &[
                        Arg::Buffer(&self.qn),
                        Arg::Buffer(&self.cos_t),
                        Arg::Buffer(&self.sin_t),
                        Arg::Buffer(&self.posbuf),
                    ],
                )?;
                self.gpu.launch(
                    k,
                    (self.cfg_n_kv as u32, 1, 1),
                    &[
                        Arg::Buffer(&self.kn),
                        Arg::Buffer(&self.cos_t),
                        Arg::Buffer(&self.sin_t),
                        Arg::Buffer(&self.posbuf),
                    ],
                )?;
            }
            {
                let k = self.kern("kv_store")?;
                self.gpu.launch(
                    k,
                    (self.cfg_n_kv as u32, 1, 1),
                    &[
                        Arg::Buffer(&self.kn),
                        Arg::Buffer(&self.vbuf),
                        Arg::Buffer(&self.kvbuf),
                        Arg::U32(kbase),
                        Arg::U32(vbase),
                        Arg::U32(self.max_ctx as u32),
                        Arg::Buffer(&self.posbuf),
                    ],
                )?;
            }
            let t1 = Instant::now();
            {
                let k = self.kern("attn_decode")?;
                self.gpu.launch(
                    k,
                    (self.cfg_n_head as u32, 1, 1),
                    &[
                        Arg::Buffer(&self.qn),
                        Arg::Buffer(&self.kvbuf),
                        Arg::Buffer(&self.attn),
                        Arg::U32(kbase),
                        Arg::U32(vbase),
                        Arg::U32(self.max_ctx as u32),
                        Arg::Buffer(&self.posbuf),
                    ],
                )?;
            }
            if dbg && l == 0 { self.gpu.sync()?; self.dbgstat(&self.qn, "qn0", dbg); self.dbgstat(&self.kn, "kn0", dbg); self.dbgstat(&self.attn, "attn0", dbg); }
            self.mm(&lw.o, &self.attn, &self.x, &self.x, 1)?;
            if dbg && l == 0 { self.gpu.sync()?; self.dbgstat(&self.x, "xo0", dbg); }
            self.timings[0] += t1.elapsed().as_secs_f64();
            self.rmsnorm(&self.x, lw.ffn_norm, &self.h, 1, d, 0, 0)?;
            self.mm(&lw.gate, &self.h, &self.gate, &self.x, 0)?;
            self.mm(&lw.up, &self.h, &self.up, &self.x, 0)?;
            {
                let k = self.kern("silu_mul")?;
                let n = self.cfg_n_ff as u32;
                self.gpu.launch(
                    k,
                    ((n + 63) / 64, 1, 1),
                    &[
                        Arg::Buffer(&self.gate),
                        Arg::Buffer(&self.up),
                        Arg::Buffer(&self.act),
                        Arg::U32(n),
                        Arg::U32(0),
                    ],
                )?;
            }
            if dbg && l == 0 { self.gpu.sync()?; self.dbgstat(&self.gate, "gate0", dbg); self.dbgstat(&self.up, "up0", dbg); self.dbgstat(&self.act, "act0", dbg); }
            if dbg {
                self.gpu.sync()?;
                self.dbgstat(&self.gate, &format!("gate{l}"), dbg);
                self.dbgstat(&self.up, &format!("up{l}"), dbg);
                self.dbgstat(&self.act, &format!("act{l}"), dbg);
                self.dbgstat(&self.x, &format!("xb{l}"), dbg);
            }
            self.mm(&lw.down, &self.act, &self.x, &self.x, 1)?;
            if dbg && l == 0 { self.gpu.sync()?; self.dbgstat(&self.x, "xf0", dbg); }
            if dbg && l > 0 { self.gpu.sync()?; self.dbgstat(&self.x, &format!("x_l{l}"), dbg); }
            if let Ok(dump) = std::env::var("GHISLLM_DUMP") {
                if dump.split(',').any(|d| d == format!("{l}")) {
                    self.gpu.sync()?;
                    let mut v = vec![0f32; self.cfg_n_embd];
                    self.x.download_f32(&mut v)?;
                    let mut b = Vec::with_capacity(v.len() * 4);
                    for xv in &v { b.extend_from_slice(&xv.to_le_bytes()); }
                    let _ = std::fs::write(format!("tmp/x_l{l}.bin"), &b);
                }
            }
            let _ = nkvd;
        }
        self.rmsnorm(&self.x, self.out_norm, &self.h, 1, d, 0, 0)?;
        self.mm(&self.output, &self.h, &self.logits, &self.x, 0)?;
        self.gpu.sync()?;
        if dbg { self.dbgstat(&self.x, "xfin", dbg); self.dbgstat(&self.h, "hfin", dbg); self.dbgstat(&self.logits, "logits", dbg); }
        self.timings[1] += t0.elapsed().as_secs_f64();
        Ok(())
    }

    fn gemv_batch(&self, wp: &WPack, nt: usize, xq: &GpuBuffer, xs: &GpuBuffer, xb: &GpuBuffer, x: &GpuBuffer, y: &GpuBuffer, resid: &GpuBuffer, add_res: u32) -> Result<(), String> {
        let r = (64 / wp.lpr) as u32;
        let grid = ((wp.n_rows as u32 + r - 1) / r, 1, 1);
        if wp.kind == WKIND_F16 {
            let name = wp.kernel.replacen("f16_gemv", &format!("f16_gemv_b{nt}"), 1);
            let k = self.kern(&name)?;
            self.gpu.launch(k, grid, &[
                Arg::Buffer(&self.wbuf), Arg::Buffer(x), Arg::Buffer(y), Arg::Buffer(resid),
                Arg::U32(wp.n_rows as u32), Arg::U32(wp.wbase), Arg::U32(add_res),
            ])
        } else if wp.kind == WKIND_Q4K {
            let name = wp.kernel.replacen("q4k_gemv", &format!("q4k_q8_gemv_b{nt}"), 1);
            let k = self.kern(&name)?;
            self.gpu.launch(k, grid, &[
                Arg::Buffer(&self.wbuf), Arg::Buffer(xq), Arg::Buffer(xs), Arg::Buffer(xb),
                Arg::Buffer(y), Arg::Buffer(resid), Arg::U32(wp.n_rows as u32), Arg::U32(wp.wbase), Arg::U32(add_res),
            ])
        } else {
            let name = wp.kernel.replacen("q6k_i8_gemv", &format!("q6k_i8_gemv_b{nt}"), 1);
            let k = self.kern(&name)?;
            self.gpu.launch(k, grid, &[
                Arg::Buffer(&self.wbuf), Arg::Buffer(xq), Arg::Buffer(xs), Arg::Buffer(xb),
                Arg::Buffer(y), Arg::Buffer(resid), Arg::U32(wp.n_rows as u32), Arg::U32(wp.wbase), Arg::U32(add_res),
            ])
        }
    }

    /// Prefill `nt_batch` tokens at once (weights read once for all tokens).
    /// `pos0` is the absolute position of toks[0]; logits land in `logits_b` ([nt, vocab]).
    pub fn forward_prefill(&mut self, toks: &[u32], pos0: usize) -> Result<(), String> {
        let nt = toks.len();
        if nt == 0 || nt != self.nt_batch {
            return Err(format!("forward_prefill 需要恰好 {} 个 token，得到 {}", self.nt_batch, nt));
        }
        let d = self.cfg_n_embd as u32;
        let hd = self.cfg_head_dim as u32;
        let nlayer = self.cfg_n_layer;
        let nkv = self.cfg_n_kv as u32;
        let mut tb = Vec::with_capacity(nt * 4);
        for t in toks { tb.extend_from_slice(&t.to_le_bytes()); }
        self.tok_b.upload_async(&tb)?;
        let mut pb = Vec::with_capacity(nt * 4);
        for i in 0..nt { pb.extend_from_slice(&((pos0 + i) as u32).to_le_bytes()); }
        self.pos_b.upload_async(&pb)?;
        {
            let k = self.kern("embed_q4k_b")?;
            self.gpu.launch(k, (nt as u32, 1, 1), &[
                Arg::Buffer(&self.wbuf), Arg::Buffer(&self.tok_b), Arg::Buffer(&self.x_b), Arg::U32(self.embed_base),
            ])?;
        }
        let nmax = (pos0 + nt) as u32;
        for l in 0..nlayer {
            let lw = &self.layers[l];
            let kbase = (l * self.cfg_n_kv * self.max_ctx * 64) as u32;
            let vbase = (nlayer * self.cfg_n_kv * self.max_ctx * 64 + l * self.cfg_n_kv * self.max_ctx * 64) as u32;
            self.rmsnorm(&self.x_b, lw.attn_norm, &self.h_b, nt as u32, d, 0, 0)?;
            let pfdbg = l == 0 && std::env::var("GHIS_PF_DBG").is_ok();
            let pfoff = (nt - 1) * d as usize;
            if pfdbg { dump_f32_row(self.gpu, &self.h_b, pfoff, d as usize, "tmp/p_an.bin"); }
            let q8_qkv = Self::uses_q8(&lw.q) || Self::uses_q8(&lw.k) || Self::uses_q8(&lw.v);
            if q8_qkv { self.quant_batch(&self.h_b, nt * d as usize)?; }
            self.gemv_batch(&lw.q, nt, &self.xq_b, &self.xs_b, &self.xb_b, &self.h_b, &self.q_b, &self.x_b, 0)?;
            self.gemv_batch(&lw.k, nt, &self.xq_b, &self.xs_b, &self.xb_b, &self.h_b, &self.k_b, &self.x_b, 0)?;
            self.gemv_batch(&lw.v, nt, &self.xq_b, &self.xs_b, &self.xb_b, &self.h_b, &self.v_b, &self.x_b, 0)?;
            if pfdbg {
                dump_f32_row(self.gpu, &self.q_b, pfoff, d as usize, "tmp/p_q.bin");
                dump_f32_row(self.gpu, &self.k_b, (nt - 1) * (nkv * hd) as usize, (nkv * hd) as usize, "tmp/p_k.bin");
                dump_f32_row(self.gpu, &self.v_b, (nt - 1) * (nkv * hd) as usize, (nkv * hd) as usize, "tmp/p_v.bin");
            }
            self.rmsnorm(&self.q_b, lw.q_norm, &self.qn_b, (nt * self.cfg_n_head) as u32, hd, 0, 0)?;
            self.rmsnorm(&self.k_b, lw.k_norm, &self.kn_b, (nt * self.cfg_n_kv) as u32, hd, 0, 0)?;
            if pfdbg { dump_f32_row(self.gpu, &self.kn_b, (nt - 1) * (nkv * hd) as usize, (nkv * hd) as usize, "tmp/p_kn.bin"); }
            {
                let k = self.kern("rope_qkv_b")?;
                self.gpu.launch(k, (self.cfg_n_head as u32, nt as u32, 1), &[
                    Arg::Buffer(&self.qn_b), Arg::Buffer(&self.kn_b), Arg::Buffer(&self.v_b), Arg::Buffer(&self.kvbuf),
                    Arg::Buffer(&self.cos_t), Arg::Buffer(&self.sin_t),
                    Arg::U32(kbase), Arg::U32(vbase), Arg::U32(self.max_ctx as u32),
                    Arg::Buffer(&self.pos_b), Arg::U32(d), Arg::U32(nkv * hd),
                ])?;
            }
            if pfdbg { dump_f32_row(self.gpu, &self.qn_b, pfoff, d as usize, "tmp/p_qn_rope.bin"); }
            {
                let k = self.kern("attn_batch")?;
                self.gpu.launch(k, (self.cfg_n_head as u32, nt as u32, 1), &[
                    Arg::Buffer(&self.qn_b), Arg::Buffer(&self.kvbuf), Arg::Buffer(&self.attn_b),
                    Arg::U32(kbase), Arg::U32(vbase), Arg::U32(self.max_ctx as u32),
                    Arg::Buffer(&self.pos_b), Arg::U32(d), Arg::U32(nmax),
                ])?;
            }
            if pfdbg { dump_f32_row(self.gpu, &self.attn_b, pfoff, d as usize, "tmp/p_attn.bin"); }
            if Self::uses_q8(&lw.o) { self.quant_batch(&self.attn_b, nt * d as usize)?; }
            self.gemv_batch(&lw.o, nt, &self.xq_b, &self.xs_b, &self.xb_b, &self.attn_b, &self.x_b, &self.x_b, 1)?;
            if pfdbg { dump_f32_row(self.gpu, &self.x_b, pfoff, d as usize, "tmp/p_xo.bin"); }
            self.rmsnorm(&self.x_b, lw.ffn_norm, &self.h_b, nt as u32, d, 0, 0)?;
            if pfdbg { dump_f32_row(self.gpu, &self.h_b, pfoff, d as usize, "tmp/p_fn.bin"); }
            if Self::uses_q8(&lw.gate) || Self::uses_q8(&lw.up) { self.quant_batch(&self.h_b, nt * d as usize)?; }
            self.gemv_batch(&lw.gate, nt, &self.xq_b, &self.xs_b, &self.xb_b, &self.h_b, &self.gate_b, &self.x_b, 0)?;
            self.gemv_batch(&lw.up, nt, &self.xq_b, &self.xs_b, &self.xb_b, &self.h_b, &self.up_b, &self.x_b, 0)?;
            if pfdbg {
                dump_f32_row(self.gpu, &self.gate_b, (nt - 1) * self.cfg_n_ff, self.cfg_n_ff, "tmp/p_gate.bin");
                dump_f32_row(self.gpu, &self.up_b, (nt - 1) * self.cfg_n_ff, self.cfg_n_ff, "tmp/p_up.bin");
            }
            {
                let k = self.kern("silu_mul")?;
                let n = (nt * self.cfg_n_ff) as u32;
                self.gpu.launch(k, ((n + 63) / 64, 1, 1), &[
                    Arg::Buffer(&self.gate_b), Arg::Buffer(&self.up_b), Arg::Buffer(&self.act_b), Arg::U32(n), Arg::U32(0),
                ])?;
            }
            if pfdbg { dump_f32_row(self.gpu, &self.act_b, (nt - 1) * self.cfg_n_ff, self.cfg_n_ff, "tmp/p_act.bin"); }
            if Self::uses_q8(&lw.down) { self.quant_batch(&self.act_b, nt * self.cfg_n_ff)?; }
            self.gemv_batch(&lw.down, nt, &self.xq_b, &self.xs_b, &self.xb_b, &self.act_b, &self.x_b, &self.x_b, 1)?;
            if std::env::var("GHIS_PF_DBG").is_ok() {
                self.gpu.sync()?;
                let off = (nt - 1) * self.cfg_n_embd * 4;
                let mut v = vec![0f32; self.cfg_n_embd];
                let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, self.cfg_n_embd * 4) };
                self.x_b.download_at(off, bytes)?;
                let mut b = Vec::with_capacity(v.len() * 4);
                for xv in &v { b.extend_from_slice(&xv.to_le_bytes()); }
                let _ = std::fs::write(format!("tmp/pf_l{l}.bin"), &b);
            }
        }
        self.rmsnorm(&self.x_b, self.out_norm, &self.h_b, nt as u32, d, 0, 0)?;
        if Self::uses_q8(&self.output) { self.quant_batch(&self.h_b, nt * d as usize)?; }
        self.gemv_batch(&self.output, nt, &self.xq_b, &self.xs_b, &self.xb_b, &self.h_b, &self.logits_b, &self.x_b, 0)?;
        self.gpu.sync()?;
        Ok(())
    }

    /// Download logits row `row` from the batch logits buffer ([nt, vocab]).
    pub fn logits_batch_row(&self, row: usize) -> Result<Vec<f32>, String> {
        let mut v = vec![0f32; self.vocab];
        let off = row * self.vocab * 4;
        let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, self.vocab * 4) };
        self.logits_b.download_at(off, bytes)?;
        Ok(v)
    }

    pub fn forward_token(&mut self, tok: u32, pos: usize) -> Result<(), String> {
        let d = self.cfg_n_embd as u32;
        // dynamic per-token position -> device param buffer (stream-ordered)
        self.posbuf.upload_async(&(pos as u32).to_le_bytes())?;
        // embedding row -> x
        {
            let k = self.kern("embed_q4k")?;
            let wbase = self.embed_base + tok * (d / 256) * 36;
            self.gpu.launch(k, (1, 1, 1), &[Arg::Buffer(&self.wbuf), Arg::Buffer(&self.x), Arg::U32(wbase)])?;
        }
        let dbg = std::env::var("GHISLLM_DBG").is_ok();
        let dump = std::env::var("GHISLLM_DUMP").is_ok();
        if dbg || dump {
            return self.forward_debug(dbg, dump);
        }
        let graph_on = std::env::var("GHISLLM_GRAPH").map(|v| v != "0").unwrap_or(true)
            && std::env::var("GHISLLM_PROF").is_err()
            && std::env::var("GHISLLM_PROF2").is_err()
            && std::env::var("GHIS_PF_DBG").is_err();
        if graph_on {
            if self.graph.is_none() {
                self.gpu.begin_capture()?;
                if let Err(e) = self.forward_layers() {
                    let _ = self.gpu.end_capture();
                    return Err(e);
                }
                let g = self.gpu.end_capture()?;
                self.graph = Some(g);
            }
            let g = self.graph.as_ref().unwrap();
            self.gpu.graph_launch(g)?;
        } else {
            self.forward_layers()?;
        }
        self.gpu.sync()?;
        Ok(())
    }

    pub fn encode(&self, s: &str) -> Vec<u32> {
        self.tok.encode(s)
    }
    pub fn decode(&self, ids: &[u32]) -> String {
        self.tok.decode(ids)
    }
    pub fn is_eos(&self, id: u32) -> bool {
        self.tok.is_eos(id)
    }
    pub fn cfg_tok_text(&self, id: usize) -> &[u8] {
        self.tok.id_to_text.get(id).map(|v| v.as_slice()).unwrap_or(&[])
    }

    pub fn logits_vec(&self) -> Result<Vec<f32>, String> {
        let mut v = vec![0f32; self.vocab];
        self.logits.download_f32(&mut v)?;
        Ok(v)
    }
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, x) in v.iter().enumerate() {
        if *x > bv {
            bv = *x;
            best = i;
        }
    }
    best as u32
}

fn log_softmax(v: &[f32], i: usize) -> f32 {
    let m = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0f32;
    for x in v {
        s += (x - m).exp();
    }
    (v[i] - m) - s.ln()
}

// ===========================================================================
// CLI
// ===========================================================================

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f32(&mut self) -> f32 {
        ((self.next() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

fn sample(logits: &[f32], temp: f32, top_k: usize, top_p: f32, rng: &mut Rng) -> u32 {
    if temp <= 0.0 {
        return argmax(logits);
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
    let keep = if top_k == 0 { idx.len() } else { top_k.min(idx.len()) };
    idx.truncate(keep);
    let mut probs: Vec<f32> = idx.iter().map(|&i| ((logits[i] - m) / temp).exp()).collect();
    let s: f32 = probs.iter().sum();
    for p in probs.iter_mut() {
        *p /= s;
    }
    // top-p
    let mut acc = 0f32;
    let mut cut = probs.len();
    for (i, p) in probs.iter().enumerate() {
        acc += *p;
        if acc >= top_p {
            cut = i + 1;
            break;
        }
    }
    let tot: f32 = probs[..cut].iter().sum();
    let mut r = rng.f32() * tot;
    for i in 0..cut {
        r -= probs[i];
        if r <= 0.0 {
            return idx[i] as u32;
        }
    }
    idx[cut - 1] as u32
}


fn dequant_q4k_row(raw: &[u8], k: usize) -> Vec<f32> {
    let nb = k / 256;
    let mut y = vec![0f32; k];
    for b in 0..nb {
        let blk = &raw[b * 144..(b + 1) * 144];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let sc = &blk[4..16];
        let qs = &blk[16..144];
        let get = |j: usize| -> (u8, u8) {
            if j < 4 {
                (sc[j] & 63, sc[j + 4] & 63)
            } else {
                (
                    (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4),
                    (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
                )
            }
        };
        for g in 0..4 {
            let (s0, m0) = get(2 * g);
            let (s1, m1) = get(2 * g + 1);
            for l in 0..32 {
                let q = qs[g * 32 + l];
                y[b * 256 + g * 64 + l] = d * s0 as f32 * (q & 15) as f32 - dmin * m0 as f32;
                y[b * 256 + g * 64 + 32 + l] = d * s1 as f32 * (q >> 4) as f32 - dmin * m1 as f32;
            }
        }
    }
    y
}

fn dequant_q6k_row(raw: &[u8], k: usize) -> Vec<f32> {
    let nb = k / 256;
    let mut y = vec![0f32; k];
    for b in 0..nb {
        let blk = &raw[b * 210..(b + 1) * 210];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        for n in 0..2 {
            for l in 0..32 {
                let is = l / 16;
                let h = qh[n * 32 + l];
                let q1 = ((ql[n * 64 + l] & 0xF) | ((h & 3) << 4)) as i32 - 32;
                let q2 = ((ql[n * 64 + 32 + l] & 0xF) | (((h >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[n * 64 + l] >> 4) | (((h >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[n * 64 + 32 + l] >> 4) | (((h >> 6) & 3) << 4)) as i32 - 32;
                let s = |i: usize| sc[n * 8 + i] as i8 as f32;
                let base = b * 256 + n * 128;
                y[base + l] = d * s(is) * q1 as f32;
                y[base + l + 32] = d * s(is + 2) * q2 as f32;
                y[base + l + 64] = d * s(is + 4) * q3 as f32;
                y[base + l + 96] = d * s(is + 6) * q4 as f32;
            }
        }
    }
    y
}

fn maxabs_diff(a: &[f32], b: &[f32]) -> (f32, usize) {
    let mut m = 0f32;
    let mut idx = 0usize;
    for i in 0..a.len().min(b.len()) {
        let d = (a[i] - b[i]).abs();
        if d.is_nan() || d > m {
            m = d;
            idx = i;
        }
    }
    (m, idx)
}

fn selftest(path: &str) -> Result<(), String> {
    let gguf = Gguf::open(path)?;
    let mut llm = Llm::new(path, 4096)?;
    let gpu = llm.gpu;
    let d = llm.cfg_n_embd;
    let tok: u32 = 9707;

    // 1. embedding
    {
        let k = llm.kern("embed_q4k")?;
        let wbase = llm.embed_base + tok * (d as u32 / 256) * 36;
        gpu.launch(k, (1, 1, 1), &[Arg::Buffer(&llm.wbuf), Arg::Buffer(&llm.x), Arg::U32(wbase)])?;
        gpu.sync()?;
        let mut x = vec![0f32; d];
        llm.x.download_f32(&mut x)?;
        let emb = gguf.read_tensor("token_embd.weight")?;
        let row = &emb[tok as usize * (d / 256) * 144..(tok as usize + 1) * (d / 256) * 144];
        let cpu = dequant_q4k_row(row, d);
        let (m, i) = maxabs_diff(&x, &cpu);
        println!("[embed] max_diff={m:.6e} at {i}: gpu={} cpu={}", x[i], cpu[i]);
    }

    // 2. Q4_K gemv on attn_q layer 0, first 16 output rows
    {
        let lw = &llm.layers[0];
        let xin: Vec<f32> = (0..d).map(|i| (((i * 37) % 101) as f32 - 50.0) / 100.0).collect();
        let mut xb = Gpu::alloc(gpu, d * 4)?;
        xb.upload_f32(&xin)?;
        let raw = gguf.read_tensor("blk.0.attn_q.weight")?;
        let k = d / 256 * 144;
        let mut exp = vec![0f32; 16 * d];
        for r in 0..16 {
            let row = dequant_q4k_row(&raw[r * k..(r + 1) * k], d);
            for j in 0..d {
                exp[r * d + j] = row[j];
            }
        }
        let mut out = vec![0f32; lw.q.n_rows];
        llm.gemv(&lw.q, &xb, &llm.qbuf, &llm.x, 0)?;
        gpu.sync()?;
        llm.qbuf.download_f32(&mut out)?;
        let mut worst = 0f32;
        for r in 0..16 {
            let dot: f32 = (0..d).map(|j| exp[r * d + j] * xin[j]).sum();
            let dd = (dot - out[r]).abs();
            if dd > worst {
                worst = dd;
            }
            if r < 4 {
                println!("[q4k gemv row {r}] gpu={:.6} cpu={:.6} diff={:.3e}", out[r], dot, dd);
            }
        }
        println!("[q4k gemv] worst diff over 16 rows = {worst:.3e}");

        // 2a. quant_q8 + q4k_q8 gemv (per-32-group scales)
        let ngrp = d / 32;
        llm.quant(&xb, d)?;
        gpu.sync()?;
        let mut xqg = vec![0u8; d];
        llm.xq.download(&mut xqg)?;
        let mut xsg = vec![0f32; ngrp];
        llm.xs.download_f32(&mut xsg)?;
        let mut xbg = vec![0u32; ngrp];
        {
            let bytes = unsafe { std::slice::from_raw_parts_mut(xbg.as_mut_ptr() as *mut u8, ngrp * 4) };
            llm.xb.download(bytes)?;
        }
        let mut badq = 0usize;
        let mut xs_diff = 0f32;
        let mut xb_bad = 0usize;
        for g in 0..ngrp {
            let mut amax = 0f32;
            for j in 0..32 { amax = amax.max(xin[g * 32 + j].abs()); }
            let den = amax.max(1e-30f32);
            let inv = 127.0 / den;
            let mut sum = 0i32;
            for k in 0..8 {
                let mut wv = 0u32;
                for b in 0..4 {
                    let idx = g * 32 + k * 4 + b;
                    let tt = xin[idx] * inv;
                    let qv = if tt >= 0.0 { (tt + 0.5) as i32 } else { (tt - 0.5) as i32 };
                    sum += qv;
                    wv |= ((qv as u32) & 255) << (8 * b);
                }
                let got = u32::from_le_bytes([xqg[(g * 8 + k) * 4], xqg[(g * 8 + k) * 4 + 1], xqg[(g * 8 + k) * 4 + 2], xqg[(g * 8 + k) * 4 + 3]]);
                if got != wv { badq += 1; if badq < 6 { println!("[quant] grp {g} word {k}: gpu={got:08x} cpu={wv:08x}"); } }
            }
            xs_diff = xs_diff.max((xsg[g] - den / 127.0).abs());
            if xbg[g] != sum as u32 { xb_bad += 1; if xb_bad < 4 { println!("[quant] grp {g} xb gpu={} cpu={}", xbg[g], sum); } }
        }
        println!("[quant] bad words = {badq}, xb_bad = {xb_bad}, xs max diff = {xs_diff:.3e}, xb0 gpu={}", xbg[0]);

        let mut out8 = vec![0f32; lw.q.n_rows];
        llm.gemv_q8(&lw.q, &llm.qbuf, &llm.x, 0)?;
        gpu.sync()?;
        llm.qbuf.download_f32(&mut out8)?;
        let mut w8 = 0f32; let mut w8i = 0usize;
        for r in 0..16 { let dd = (out8[r] - out[r]).abs(); if dd > w8 { w8 = dd; w8i = r; } }
        println!("[q8 gemv] worst diff vs f32 = {w8:.3e} (row {w8i})  row0 q8={} f32={}", out8[0], out[0]);
        // exact check: CPU dot of dequantized weights with the GPU-quantized activation
        let rawq = gguf.read_tensor("blk.0.attn_q.weight")?;
        let krow = d / 256 * 144;
        let mut xdq = vec![0f32; d];
        for j in 0..d { xdq[j] = xsg[j / 32] * (xqg[j] as i8) as f32; }
        let mut wex = 0f32; let mut wexi = 0usize;
        for r in 0..16 {
            let row = dequant_q4k_row(&rawq[r * krow..(r + 1) * krow], d);
            let dot: f32 = (0..d).map(|j| row[j] * xdq[j]).sum();
            let dd = (dot - out8[r]).abs();
            if dd > wex { wex = dd; wexi = r; }
        }
        println!("[q8 gemv exact] worst diff (CPU dot with GPU-quantized x) = {wex:.3e} (row {wexi})");
    }

    // 2b. Q4_K gemv K=12288 on ffn_down layer 4, first 16 rows
    {
        let lw = &llm.layers[4];
        let xin: Vec<f32> = (0..llm.cfg_n_ff).map(|i| (((i * 13) % 97) as f32 - 48.0) / 100.0).collect();
        let mut xb = Gpu::alloc(gpu, llm.cfg_n_ff * 4)?;
        xb.upload_f32(&xin)?;
        let raw = gguf.read_tensor("blk.4.ffn_down.weight")?;
        let k = llm.cfg_n_ff / 256 * 144;
        let mut exp = vec![0f32; 16 * llm.cfg_n_ff];
        for r in 0..16 {
            let row = dequant_q4k_row(&raw[r * k..(r + 1) * k], llm.cfg_n_ff);
            for j in 0..llm.cfg_n_ff { exp[r * llm.cfg_n_ff + j] = row[j]; }
        }
        let mut out = vec![0f32; lw.down.n_rows];
        llm.gemv(&lw.down, &xb, &llm.gate, &llm.x, 0)?;
        gpu.sync()?;
        llm.gate.download_f32(&mut out)?;
        let mut worst = 0f32; let mut widx = 0;
        for r in 0..16 {
            let dot: f32 = (0..llm.cfg_n_ff).map(|j| exp[r * llm.cfg_n_ff + j] * xin[j]).sum();
            let dd = (dot - out[r]).abs();
            if dd > worst { worst = dd; widx = r; }
        }
        println!("[q4k gemv k12288] worst diff over 16 rows = {worst:.3e} (row {widx}) gpu0={} ", out[0]);
    }

    // 3. Q6_K gemv on ffn_down layer 0, first 8 rows (int8 dot4 path)
    {
        let lw = &llm.layers[0];
        let xin: Vec<f32> = (0..llm.cfg_n_ff).map(|i| (((i * 13) % 97) as f32 - 48.0) / 100.0).collect();
        let mut xb = Gpu::alloc(gpu, llm.cfg_n_ff * 4)?;
        xb.upload_f32(&xin)?;
        let raw = gguf.read_tensor("blk.0.ffn_down.weight")?;
        let k = llm.cfg_n_ff / 256 * 210;
        let mut out = vec![0f32; lw.down.n_rows];
        llm.mm(&lw.down, &xb, &llm.gate, &llm.x, 0)?;
        gpu.sync()?;
        llm.gate.download_f32(&mut out)?;
        let mut worst = 0f32;
        for r in 0..8 {
            let row = dequant_q6k_row(&raw[r * k..(r + 1) * k], llm.cfg_n_ff);
            let dot: f32 = (0..llm.cfg_n_ff).map(|j| row[j] * xin[j]).sum();
            let dd = (dot - out[r]).abs();
            if dd > worst {
                worst = dd;
            }
            println!("[q6k i8 gemv row {r}] gpu={:.6} cpu={:.6} diff={:.3e}", out[r], dot, dd);
        }
        println!("[q6k i8 gemv] worst diff over 8 rows = {worst:.3e} (includes q8 activation quant)");
    }

    // 4. F16 gemv on attn_v layer 0 (k=4096, lpr=8? check kernel name)
    {
        let lw = &llm.layers[0];
        let xin: Vec<f32> = (0..d).map(|i| (((i * 29) % 89) as f32 - 44.0) / 100.0).collect();
        let mut xb = Gpu::alloc(gpu, d * 4)?;
        xb.upload_f32(&xin)?;
        let raw = gguf.read_tensor("blk.0.attn_v.weight")?;
        let nkv = llm.cfg_n_kv * llm.cfg_head_dim;
        let mut out = vec![0f32; lw.v.n_rows];
        llm.gemv(&lw.v, &xb, &llm.kbuf, &llm.x, 0)?;
        gpu.sync()?;
        llm.kbuf.download_f32(&mut out)?;
        let mut worst = 0f32;
        for r in 0..4 {
            let row: Vec<f32> = (0..d).map(|j| f16_to_f32(u16::from_le_bytes([raw[(r * d + j) * 2], raw[(r * d + j) * 2 + 1]]))).collect();
            let dot: f32 = (0..d).map(|j| row[j] * xin[j]).sum();
            let dd = (dot - out[r]).abs();
            if dd > worst {
                worst = dd;
            }
            println!("[f16 gemv row {r}] gpu={:.6} cpu={:.6} diff={:.3e}", out[r], dot, dd);
        }
        let _ = (nkv, worst);
    }

    // 5. rmsnorm
    {
        let xin: Vec<f32> = (0..d).map(|i| (((i * 7) % 53) as f32 - 26.0) / 50.0).collect();
        let mut xb = Gpu::alloc(gpu, d * 4)?;
        xb.upload_f32(&xin)?;
        let nm = llm.cfg_n_layer;
        let woff = llm.layers[0].attn_norm;
        llm.rmsnorm(&xb, woff, &llm.h, 1, d as u32, 0, 0)?;
        gpu.sync()?;
        let mut h = vec![0f32; d];
        llm.h.download_f32(&mut h)?;
        let mut misc = vec![0f32; 8192];
        let n = misc.len().min(8192); llm.misc.download_f32(&mut misc[..n])?;
        let sq: f32 = xin.iter().map(|v| v * v).sum();
        let inv = 1.0 / (sq / d as f32 + llm.cfg_eps).sqrt();
        let mut worst = 0f32;
        for i in 0..d {
            let e = xin[i] * inv * misc[woff as usize + i];
            worst = worst.max((e - h[i]).abs());
        }
        println!("[rmsnorm] worst diff = {worst:.3e} (n_layer={nm})");
    }
    Ok(())
}

/// GPU-only timing: capture `rep` launches into one HIP graph, then time graph launches.
/// Removes host submission overhead from the measurement.
fn bench_op_graph<F: FnMut() -> Result<(), String>>(gpu: &'static Gpu, name: &str, bytes: f64, rep: usize, mut f: F) -> Result<(), String> {
    gpu.sync()?;
    gpu.begin_capture()?;
    let mut cap_err: Option<String> = None;
    for _ in 0..rep {
        if let Err(e) = f() {
            cap_err = Some(e);
            break;
        }
    }
    let g = gpu.end_capture();
    if let Some(e) = cap_err {
        return Err(e);
    }
    let g = g?;
    gpu.sync()?;
    gpu.graph_launch(&g)?;
    gpu.sync()?;
    let rounds = 5usize;
    let t0 = Instant::now();
    for _ in 0..rounds {
        gpu.graph_launch(&g)?;
    }
    gpu.sync()?;
    let secs = t0.elapsed().as_secs_f64() / (rep * rounds) as f64;
    println!(
        "[benchg] {:<30} {:9.2} us/call  {:7.1} GB/s",
        name,
        secs * 1e6,
        bytes / 1e9 / secs.max(1e-12)
    );
    Ok(())
}

fn bench_op<F: FnMut() -> Result<(), String>>(gpu: &'static Gpu, name: &str, bytes: f64, rep: usize, mut f: F) -> Result<(), String> {
    f()?;
    gpu.sync()?;
    let t0 = Instant::now();
    for _ in 0..rep {
        f()?;
    }
    gpu.sync()?;
    let secs = t0.elapsed().as_secs_f64() / rep as f64;
    println!(
        "[bench] {:<30} {:9.2} us/call  {:7.1} GB/s",
        name,
        secs * 1e6,
        bytes / 1e9 / secs.max(1e-12)
    );
    Ok(())
}

fn pcheck(path: &str) -> Result<(), String> {
    let mut llm = Llm::new(path, 4096)?;
    let gpu = llm.gpu;
    let d = llm.cfg_n_embd;
    let ff = llm.cfg_n_ff;
    let nt = llm.nt_batch;
    let nkv_hd = llm.cfg_n_kv * llm.cfg_head_dim;
    let xin: Vec<f32> = (0..nt * d).map(|i| (((i * 13 + 7) % 97) as f32 - 48.0) / 50.0).collect();
    llm.h_b.upload_f32(&xin)?;
    llm.quant_batch(&llm.h_b, nt * d)?;
    llm.gemv_batch(&llm.layers[0].q, nt, &llm.xq_b, &llm.xs_b, &llm.xb_b, &llm.h_b, &llm.q_b, &llm.x_b, 0)?;
    llm.gemv_batch(&llm.layers[0].v, nt, &llm.xq_b, &llm.xs_b, &llm.xb_b, &llm.h_b, &llm.v_b, &llm.x_b, 0)?;
    let xff: Vec<f32> = (0..nt * ff).map(|i| (((i * 17 + 3) % 89) as f32 - 44.0) / 50.0).collect();
    llm.act_b.upload_f32(&xff)?;
    llm.quant_batch(&llm.act_b, nt * ff)?;
    llm.gemv_batch(&llm.layers[4].down, nt, &llm.xq_b, &llm.xs_b, &llm.xb_b, &llm.act_b, &llm.x_b, &llm.x_b, 0)?;
    gpu.sync()?;
    let mut qb = vec![0f32; nt * d];
    llm.q_b.download_f32(&mut qb)?;
    let mut vb = vec![0f32; nt * nkv_hd];
    llm.v_b.download_f32(&mut vb)?;
    let mut db = vec![0f32; nt * d];
    llm.x_b.download_f32(&mut db)?;
    let (mut wq, mut wv, mut wd) = (0f32, 0f32, 0f32);
    for t in 0..nt {
        llm.h.upload_f32(&xin[t * d..(t + 1) * d])?;
        llm.quant(&llm.h, d)?;
        llm.gemv_q8(&llm.layers[0].q, &llm.qbuf, &llm.x, 0)?;
        gpu.sync()?;
        let mut o = vec![0f32; d];
        llm.qbuf.download_f32(&mut o)?;
        for r in 0..d { wq = wq.max((o[r] - qb[t * d + r]).abs()); }
        llm.gemv(&llm.layers[0].v, &llm.h, &llm.vbuf, &llm.x, 0)?;
        gpu.sync()?;
        let mut ov = vec![0f32; nkv_hd];
        llm.vbuf.download_f32(&mut ov)?;
        for r in 0..nkv_hd { wv = wv.max((ov[r] - vb[t * nkv_hd + r]).abs()); }
        llm.act.upload_f32(&xff[t * ff..(t + 1) * ff])?;
        llm.mm(&llm.layers[4].down, &llm.act, &llm.qbuf, &llm.x, 0)?;
        gpu.sync()?;
        let mut od = vec![0f32; d];
        llm.qbuf.download_f32(&mut od)?;
        for r in 0..d { wd = wd.max((od[r] - db[t * d + r]).abs()); }
    }
    println!("[pcheck] q(Q4K k4096) batch-vs-single worst={wq:.3e}");
    println!("[pcheck] v(F16)      batch-vs-single worst={wv:.3e}");
    println!("[pcheck] down(l4)    batch-vs-single worst={wd:.3e}");
    // ---- end to end: forward_prefill vs per-token decode ----
    let toks: Vec<u32> = (0..nt).map(|i| 100u32 + (i as u32) * 37).collect();
    llm.forward_prefill(&toks, 0)?;
    let lb = llm.logits_batch_row(nt - 1)?;
    // dump layer0 kv words (head0, pos nt-1) after prefill
    {
        gpu.sync()?;
        let mut w = [0u8; 64 * 4];
        for hh in [0usize, 7] {
            let koff = (0usize * llm.cfg_n_kv * llm.max_ctx * 64 + hh * llm.max_ctx * 64 + (nt - 1) * 64) * 4;
            let voff = ((llm.cfg_n_layer * llm.cfg_n_kv * llm.max_ctx) * 64 + hh * llm.max_ctx * 64 + (nt - 1) * 64) * 4;
            llm.kvbuf.download_at(koff, &mut w)?;
            let _ = std::fs::write(format!("tmp/p_kv_k{hh}.bin"), &w);
            llm.kvbuf.download_at(voff, &mut w)?;
            let _ = std::fs::write(format!("tmp/p_kv_v{hh}.bin"), &w);
        }
    }
    llm.graph = None;
    let mut last: Vec<f32> = Vec::new();
    for (i, t) in toks.iter().enumerate() {
        llm.forward_token(*t, i)?;
        if i == nt - 1 { last = llm.logits_vec()?; }
    }
    {
        gpu.sync()?;
        let mut w = [0u8; 64 * 4];
        for hh in [0usize, 7] {
            let koff = (0usize * llm.cfg_n_kv * llm.max_ctx * 64 + hh * llm.max_ctx * 64 + (nt - 1) * 64) * 4;
            let voff = ((llm.cfg_n_layer * llm.cfg_n_kv * llm.max_ctx) * 64 + hh * llm.max_ctx * 64 + (nt - 1) * 64) * 4;
            llm.kvbuf.download_at(koff, &mut w)?;
            let _ = std::fs::write(format!("tmp/d_kv_k{hh}.bin"), &w);
            llm.kvbuf.download_at(voff, &mut w)?;
            let _ = std::fs::write(format!("tmp/d_kv_v{hh}.bin"), &w);
        }
    }
    let mut worst = 0f32; let mut wi = 0usize; let mut btop = (0u32, f32::NEG_INFINITY); let mut dtop = (0u32, f32::NEG_INFINITY);
    for i in 0..lb.len() {
        let dd = (lb[i] - last[i]).abs();
        if dd > worst { worst = dd; wi = i; }
        if lb[i] > btop.1 { btop = (i as u32, lb[i]); }
        if last[i] > dtop.1 { dtop = (i as u32, last[i]); }
    }
    println!("[pcheck] e2e logits batch-vs-decode worst={worst:.3e} at {wi}; batch top1={} decode top1={}", btop.0, dtop.0);
    // ---- stepwise: embed_b ----
    {
        let mut tb2 = Vec::new();
        for t in &toks { tb2.extend_from_slice(&t.to_le_bytes()); }
        llm.tok_b.upload_async(&tb2)?;
        let kb = llm.kern("embed_q4k_b")?;
        llm.gpu.launch(kb, (nt as u32, 1, 1), &[
            Arg::Buffer(&llm.wbuf), Arg::Buffer(&llm.tok_b), Arg::Buffer(&llm.x_b), Arg::U32(llm.embed_base),
        ])?;
        gpu.sync()?;
        let mut e_b = vec![0f32; nt * d];
        llm.x_b.download_f32(&mut e_b)?;
        let mut we = 0f32;
        let ks = llm.kern("embed_q4k")?;
        for t in 0..nt {
            let wbase = llm.embed_base + toks[t] * (d as u32 / 256) * 36;
            llm.gpu.launch(ks, (1, 1, 1), &[Arg::Buffer(&llm.wbuf), Arg::Buffer(&llm.x), Arg::U32(wbase)])?;
            gpu.sync()?;
            let mut e_s = vec![0f32; d];
            llm.x.download_f32(&mut e_s)?;
            for i in 0..d { we = we.max((e_s[i] - e_b[t * d + i]).abs()); }
        }
        println!("[pstep] embed_b worst={we:.3e}");
    }
    // ---- stepwise: rope_qkv_b vs rope_qkv ----
    {
        let xq: Vec<f32> = (0..nt * llm.cfg_n_embd).map(|i| (((i * 7 + 11) % 53) as f32 - 26.0) / 40.0).collect();
        llm.qn_b.upload_f32(&xq)?;
        let xk: Vec<f32> = (0..nt * nkv_hd).map(|i| (((i * 5 + 3) % 47) as f32 - 23.0) / 40.0).collect();
        llm.kn_b.upload_f32(&xk)?;
        llm.v_b.upload_f32(&xk)?;
        let mut pb2 = Vec::new();
        for i in 0..nt { pb2.extend_from_slice(&(i as u32).to_le_bytes()); }
        llm.pos_b.upload(&pb2)?;
        let kvlen = llm.kvbuf.bytes();
        llm.kvbuf.upload(&vec![0u8; kvlen])?;
        let kb = llm.kern("rope_qkv_b")?;
        llm.gpu.launch(kb, (llm.cfg_n_head as u32, nt as u32, 1), &[
            Arg::Buffer(&llm.qn_b), Arg::Buffer(&llm.kn_b), Arg::Buffer(&llm.v_b), Arg::Buffer(&llm.kvbuf),
            Arg::Buffer(&llm.cos_t), Arg::Buffer(&llm.sin_t),
            Arg::U32(0), Arg::U32(llm.cfg_n_layer as u32 * llm.cfg_n_kv as u32 * llm.max_ctx as u32 * 64),
            Arg::U32(llm.max_ctx as u32), Arg::Buffer(&llm.pos_b),
            Arg::U32(d as u32), Arg::U32(nkv_hd as u32),
        ])?;
        gpu.sync()?;
        let mut qn_b2 = vec![0f32; nt * d];
        llm.qn_b.download_f32(&mut qn_b2)?;
        let mut kn_b2 = vec![0f32; nt * nkv_hd];
        llm.kn_b.download_f32(&mut kn_b2)?;
        {
            let mut b = Vec::with_capacity(kn_b2.len() * 4);
            for xv in &kn_b2 { b.extend_from_slice(&xv.to_le_bytes()); }
            let _ = std::fs::write("tmp/k_rope_batch.bin", &b);
        }
        // determinism check: rerun the batch kernel on the same (freshly re-uploaded) input
        {
            llm.kn_b.upload_f32(&xk)?;
            llm.qn_b.upload_f32(&xq)?;
            llm.v_b.upload_f32(&xk)?;
            llm.gpu.launch(kb, (llm.cfg_n_head as u32, nt as u32, 1), &[
                Arg::Buffer(&llm.qn_b), Arg::Buffer(&llm.kn_b), Arg::Buffer(&llm.v_b), Arg::Buffer(&llm.kvbuf),
                Arg::Buffer(&llm.cos_t), Arg::Buffer(&llm.sin_t),
                Arg::U32(0), Arg::U32(llm.cfg_n_layer as u32 * llm.cfg_n_kv as u32 * llm.max_ctx as u32 * 64),
                Arg::U32(llm.max_ctx as u32), Arg::Buffer(&llm.pos_b),
                Arg::U32(d as u32), Arg::U32(nkv_hd as u32),
            ])?;
            gpu.sync()?;
            let mut kn2 = vec![0f32; nt * nkv_hd];
            llm.kn_b.download_f32(&mut kn2)?;
            let mut wd = 0f32; let mut n = 0usize;
            for i in 0..kn2.len() { let dd = (kn2[i] - kn_b2[i]).abs(); if dd > wd { wd = dd; } if dd > 1e-6 { n += 1; } }
            println!("[pstep] rope_qkv_b repeat determinism worst={wd:.3e} ({n} elems)");
            llm.kn_b.upload_f32(&xk)?;
            llm.qn_b.upload_f32(&xq)?;
            llm.v_b.upload_f32(&xk)?;
            llm.gpu.launch(kb, (llm.cfg_n_head as u32, nt as u32, 1), &[
                Arg::Buffer(&llm.qn_b), Arg::Buffer(&llm.kn_b), Arg::Buffer(&llm.v_b), Arg::Buffer(&llm.kvbuf),
                Arg::Buffer(&llm.cos_t), Arg::Buffer(&llm.sin_t),
                Arg::U32(0), Arg::U32(llm.cfg_n_layer as u32 * llm.cfg_n_kv as u32 * llm.max_ctx as u32 * 64),
                Arg::U32(llm.max_ctx as u32), Arg::Buffer(&llm.pos_b),
                Arg::U32(d as u32), Arg::U32(nkv_hd as u32),
            ])?;
            gpu.sync()?;
        }
        let mut k_single_all: Vec<f32> = vec![0f32; nt * nkv_hd];
        // single
        llm.qn.upload_f32(&xq[0..d])?;
        let mut wq = 0f32;
        let mut wk = 0f32;
        let mut wki = (0usize, 0usize, 0usize);
        for t in 0..nt {
            llm.qn.upload_f32(&xq[t * d..(t + 1) * d])?;
            llm.kn.upload_f32(&xk[t * nkv_hd..(t + 1) * nkv_hd])?;
            llm.vbuf.upload_f32(&xk[t * nkv_hd..(t + 1) * nkv_hd])?;
            llm.posbuf.upload_async(&(t as u32).to_le_bytes())?;
            let ks = llm.kern("rope_qkv")?;
            llm.gpu.launch(ks, (llm.cfg_n_head as u32, 1, 1), &[
                Arg::Buffer(&llm.qn), Arg::Buffer(&llm.kn), Arg::Buffer(&llm.vbuf), Arg::Buffer(&llm.kvbuf),
                Arg::Buffer(&llm.cos_t), Arg::Buffer(&llm.sin_t),
                Arg::U32(0), Arg::U32(0), Arg::U32(llm.max_ctx as u32), Arg::Buffer(&llm.posbuf),
            ])?;
            gpu.sync()?;
            let mut o = vec![0f32; d];
            llm.qn.download_f32(&mut o)?;
            for i in 0..d { wq = wq.max((o[i] - qn_b2[t * d + i]).abs()); }
            let mut ko = vec![0f32; nkv_hd];
            llm.kn.download_f32(&mut ko)?;
            k_single_all[t * nkv_hd..(t + 1) * nkv_hd].copy_from_slice(&ko);
            let mut cnt_tok = 0usize;
            for i in 0..nkv_hd {
                let dd = (ko[i] - kn_b2[t * nkv_hd + i]).abs();
                if dd > 1e-5 { cnt_tok += 1; }
                if dd > wk { wk = dd; wki = (t, i / 128, i % 128); }
            }
            if cnt_tok > 0 && t == 0 {
                for hh in 0..8usize {
                    let cnt = (hh*128..(hh+1)*128).filter(|i| (ko[*i] - kn_b2[t * nkv_hd + i]).abs() > 1e-5).count();
                    print!("h{hh}:{cnt} ");
                }
                println!();
                let mut shown = 0;
                for i in 0..nkv_hd {
                    if (ko[i] - kn_b2[t * nkv_hd + i]).abs() > 1e-5 && shown < 6 {
                        println!("  [kdiff] i={i} (h{} e{}) single={} batch={}", i/128, i%128, ko[i], kn_b2[t * nkv_hd + i]);
                        shown += 1;
                    }
                }
            }
        }
        {
            let mut b = Vec::with_capacity(k_single_all.len() * 4);
            for xv in &k_single_all { b.extend_from_slice(&xv.to_le_bytes()); }
            let _ = std::fs::write("tmp/k_rope_single.bin", &b);
        }
        println!("[pstep] rope_qkv_b q worst={wq:.3e}");
        println!("[pstep] rope_qkv_b k worst={wk:.3e} at tok {}, head {}, elem {}", wki.0, wki.1, wki.2);
        // ---- CPU reference, elementwise: rotate_half pairs (i, i+64) ----
        {
            // the single-token loop above wrote its KV cache with vbase = 0 (clobbers
            // kbase = 0), so re-run the batch kernel on a clean cache for this check
            llm.kvbuf.upload(&vec![0u8; kvlen])?;
            llm.kn_b.upload_f32(&xk)?;
            llm.qn_b.upload_f32(&xq)?;
            llm.v_b.upload_f32(&xk)?;
            llm.gpu.launch(kb, (llm.cfg_n_head as u32, nt as u32, 1), &[
                Arg::Buffer(&llm.qn_b), Arg::Buffer(&llm.kn_b), Arg::Buffer(&llm.v_b), Arg::Buffer(&llm.kvbuf),
                Arg::Buffer(&llm.cos_t), Arg::Buffer(&llm.sin_t),
                Arg::U32(0), Arg::U32(llm.cfg_n_layer as u32 * llm.cfg_n_kv as u32 * llm.max_ctx as u32 * 64),
                Arg::U32(llm.max_ctx as u32), Arg::Buffer(&llm.pos_b),
                Arg::U32(d as u32), Arg::U32(nkv_hd as u32),
            ])?;
            gpu.sync()?;
            llm.qn_b.download_f32(&mut qn_b2)?;
            llm.kn_b.download_f32(&mut kn_b2)?;
            let half = llm.cfg_head_dim / 2;
            let mut cos_all = vec![0f32; llm.max_ctx * half];
            let mut sin_all = vec![0f32; llm.max_ctx * half];
            llm.cos_t.download_f32(&mut cos_all)?;
            llm.sin_t.download_f32(&mut sin_all)?;
            let mut cq = 0f32;
            let mut ck = 0f32;
            let mut ckv = 0f32;
            let vbase_w = (llm.cfg_n_layer * llm.cfg_n_kv * llm.max_ctx * 64) as usize;
            let mut kv_bytes = vec![0u8; 64 * 4];
            for t in 0..nt {
                let pos = t;
                let c = &cos_all[pos * half..(pos + 1) * half];
                let s = &sin_all[pos * half..(pos + 1) * half];
                for hh in 0..llm.cfg_n_head {
                    let base = t * d + hh * 128;
                    for e in 0..128 {
                        let exp = if e < half {
                            xq[base + e] * c[e] - xq[base + e + half] * s[e]
                        } else {
                            let i = e - half;
                            xq[base + i] * s[i] + xq[base + e] * c[i]
                        };
                        cq = cq.max((qn_b2[base + e] - exp).abs());
                    }
                }
                for h in 0..llm.cfg_n_kv {
                    let kb = t * nkv_hd + h * half * 2;
                    let mut expk = vec![0f32; half * 2];
                    for e in 0..half * 2 {
                        let exp = if e < half {
                            xk[kb + e] * c[e] - xk[kb + e + half] * s[e]
                        } else {
                            let i = e - half;
                            xk[kb + i] * s[i] + xk[kb + e] * c[i]
                        };
                        expk[e] = exp;
                        ck = ck.max((kn_b2[kb + e] - exp).abs());
                    }
                    let off = (h * llm.max_ctx * 64 + pos * 64) * 4;
                    llm.kvbuf.download_at(off, &mut kv_bytes)?;
                    for w in 0..64 {
                        let word = u32::from_le_bytes([kv_bytes[w * 4], kv_bytes[w * 4 + 1], kv_bytes[w * 4 + 2], kv_bytes[w * 4 + 3]]);
                        let g0 = f16_to_f32((word & 0xffff) as u16);
                        let g1 = f16_to_f32((word >> 16) as u16);
                        let w0 = f16_to_f32(f32_to_f16(expk[2 * w]));
                        let w1 = f16_to_f32(f32_to_f16(expk[2 * w + 1]));
                        ckv = ckv.max((g0 - w0).abs()).max((g1 - w1).abs());
                    }
                    // v words: consecutive f16 pairs of the raw v vector
                    let voff = (vbase_w + h * llm.max_ctx * 64 + pos * 64) * 4;
                    llm.kvbuf.download_at(voff, &mut kv_bytes)?;
                    for w in 0..64 {
                        let word = u32::from_le_bytes([kv_bytes[w * 4], kv_bytes[w * 4 + 1], kv_bytes[w * 4 + 2], kv_bytes[w * 4 + 3]]);
                        let g0 = f16_to_f32((word & 0xffff) as u16);
                        let g1 = f16_to_f32((word >> 16) as u16);
                        let w0 = f16_to_f32(f32_to_f16(xk[kb + 2 * w]));
                        let w1 = f16_to_f32(f32_to_f16(xk[kb + 2 * w + 1]));
                        ckv = ckv.max((g0 - w0).abs()).max((g1 - w1).abs());
                    }
                }
            }
            println!("[pstep] rope CPU-ref (rotate_half i,i+64): q={cq:.3e} k={ck:.3e} kv_f16={ckv:.3e}");
        }
    }
    // ---- stepwise: rmsnorm multi-row ----
    {
        let xr: Vec<f32> = (0..nt * d).map(|i| (((i * 19 + 5) % 83) as f32 - 41.0) / 37.0).collect();
        llm.x_b.upload_f32(&xr)?;
        llm.rmsnorm(&llm.x_b, llm.layers[0].attn_norm, &llm.h_b, nt as u32, d as u32, 0, 0)?;
        gpu.sync()?;
        let mut hr = vec![0f32; nt * d];
        llm.h_b.download_f32(&mut hr)?;
        let mut wr = 0f32;
        for t in 0..nt {
            llm.x.upload_f32(&xr[t * d..(t + 1) * d])?;
            llm.rmsnorm(&llm.x, llm.layers[0].attn_norm, &llm.h, 1, d as u32, 0, 0)?;
            gpu.sync()?;
            let mut hs = vec![0f32; d];
            llm.h.download_f32(&mut hs)?;
            for i in 0..d { wr = wr.max((hs[i] - hr[t * d + i]).abs()); }
        }
        println!("[pstep] rmsnorm multi-row worst={wr:.3e}");
    }
    // ---- stepwise: attn_batch vs attn_decode on the same KV cache ----
    {
        let xq: Vec<f32> = (0..nt * d).map(|i| (((i * 11 + 13) % 59) as f32 - 29.0) / 40.0).collect();
        llm.qn_b.upload_f32(&xq)?;
        let xk: Vec<f32> = (0..nt * nkv_hd).map(|i| (((i * 3 + 17) % 43) as f32 - 21.0) / 40.0).collect();
        llm.kn_b.upload_f32(&xk)?;
        llm.v_b.upload_f32(&xk)?;
        let mut pb2 = Vec::new();
        for i in 0..nt { pb2.extend_from_slice(&(i as u32).to_le_bytes()); }
        llm.pos_b.upload(&pb2)?;
        let kvlen = llm.kvbuf.bytes();
        llm.kvbuf.upload(&vec![0u8; kvlen])?;
        let vbase = (llm.cfg_n_layer * llm.cfg_n_kv * llm.max_ctx * 64) as u32;
        let kb = llm.kern("rope_qkv_b")?;
        llm.gpu.launch(kb, (llm.cfg_n_head as u32, nt as u32, 1), &[
            Arg::Buffer(&llm.qn_b), Arg::Buffer(&llm.kn_b), Arg::Buffer(&llm.v_b), Arg::Buffer(&llm.kvbuf),
            Arg::Buffer(&llm.cos_t), Arg::Buffer(&llm.sin_t),
            Arg::U32(0), Arg::U32(vbase), Arg::U32(llm.max_ctx as u32), Arg::Buffer(&llm.pos_b),
            Arg::U32(d as u32), Arg::U32(nkv_hd as u32),
        ])?;
        let ka = llm.kern("attn_batch")?;
        llm.gpu.launch(ka, (llm.cfg_n_head as u32, nt as u32, 1), &[
            Arg::Buffer(&llm.qn_b), Arg::Buffer(&llm.kvbuf), Arg::Buffer(&llm.attn_b),
            Arg::U32(0), Arg::U32(vbase), Arg::U32(llm.max_ctx as u32),
            Arg::Buffer(&llm.pos_b), Arg::U32(d as u32), Arg::U32(nt as u32),
        ])?;
        gpu.sync()?;
        let mut ab = vec![0f32; nt * d];
        llm.attn_b.download_f32(&mut ab)?;
        let mut qr = vec![0f32; nt * d];
        llm.qn_b.download_f32(&mut qr)?;
        let mut wa = 0f32;
        let mut wtok = 0usize;
        let kd = llm.kern("attn_decode")?;
        for t in 0..nt {
            llm.qn.upload_f32(&qr[t * d..(t + 1) * d])?;
            llm.posbuf.upload_async(&(t as u32).to_le_bytes())?;
            llm.gpu.launch(kd, (llm.cfg_n_head as u32, 1, 1), &[
                Arg::Buffer(&llm.qn), Arg::Buffer(&llm.kvbuf), Arg::Buffer(&llm.attn),
                Arg::U32(0), Arg::U32(vbase), Arg::U32(llm.max_ctx as u32), Arg::Buffer(&llm.posbuf),
            ])?;
            gpu.sync()?;
            let mut o = vec![0f32; d];
            llm.attn.download_f32(&mut o)?;
            for i in 0..d {
                let dd = (o[i] - ab[t * d + i]).abs();
                if dd > wa { wa = dd; wtok = t; }
            }
        }
        println!("[pstep] attn_batch worst={wa:.3e} (token {wtok})");
    }
    // ---- stepwise: q6k_i8_gemv_b (layer 0 down) ----
    {
        llm.act_b.upload_f32(&xff)?;
        llm.quant_batch(&llm.act_b, nt * ff)?;
        llm.gemv_batch(&llm.layers[0].down, nt, &llm.xq_b, &llm.xs_b, &llm.xb_b, &llm.act_b, &llm.x_b, &llm.x_b, 0)?;
        gpu.sync()?;
        let mut db = vec![0f32; nt * d];
        llm.x_b.download_f32(&mut db)?;
        let mut wd = 0f32;
        for t in 0..nt {
            llm.act.upload_f32(&xff[t * ff..(t + 1) * ff])?;
            llm.quant(&llm.act, ff)?;
            llm.gemv_q8(&llm.layers[0].down, &llm.qbuf, &llm.x, 0)?;
            gpu.sync()?;
            let mut od = vec![0f32; d];
            llm.qbuf.download_f32(&mut od)?;
            for r in 0..d { wd = wd.max((od[r] - db[t * d + r]).abs()); }
        }
        println!("[pstep] q6k down(l0) worst={wd:.3e}");
    }
    // ---- stepwise: o (add_res=1, Q4_K) ----
    {
        let xa: Vec<f32> = (0..nt * d).map(|i| (((i * 23 + 1) % 71) as f32 - 35.0) / 40.0).collect();
        let xr2: Vec<f32> = (0..nt * d).map(|i| (((i * 29 + 3) % 67) as f32 - 33.0) / 40.0).collect();
        llm.attn_b.upload_f32(&xa)?;
        llm.x_b.upload_f32(&xr2)?;
        llm.quant_batch(&llm.attn_b, nt * d)?;
        llm.gemv_batch(&llm.layers[4].o, nt, &llm.xq_b, &llm.xs_b, &llm.xb_b, &llm.attn_b, &llm.x_b, &llm.x_b, 1)?;
        gpu.sync()?;
        let mut ob = vec![0f32; nt * d];
        llm.x_b.download_f32(&mut ob)?;
        let mut wo = 0f32;
        for t in 0..nt {
            llm.attn.upload_f32(&xa[t * d..(t + 1) * d])?;
            llm.x.upload_f32(&xr2[t * d..(t + 1) * d])?;
            llm.mm(&llm.layers[4].o, &llm.attn, &llm.x, &llm.x, 1)?;
            gpu.sync()?;
            let mut os = vec![0f32; d];
            llm.x.download_f32(&mut os)?;
            for r in 0..d { wo = wo.max((os[r] - ob[t * d + r]).abs()); }
        }
        println!("[pstep] o(add_res=1) worst={wo:.3e}");
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("用法:");
        eprintln!("  ghisllm info <model.gguf>");
        eprintln!("  ghisllm logits <model.gguf> --ids 1,2,3 [--top 8]   打印下一 token 的 top logprobs");
        eprintln!("  ghisllm gen <model.gguf> --prompt \"...\" | --ids 1,2,3 [--max-new 64] [--temp 0] [--top-k 0] [--top-p 1.0] [--seed 1] [--ctx 4096] [--chat]");
        eprintln!("  ghisllm selftest <model.gguf>");
        eprintln!("  ghisllm bench <model.gguf> [--n 16] [--rep 100] [--ctx 4096]");
        std::process::exit(1);
    }
    let cmd = args[1].as_str();
    let path = args[2].as_str();
    let opt = |name: &str| -> Option<String> {
        let mut i = 3;
        while i < args.len() {
            if args[i] == name {
                return args.get(i + 1).cloned();
            }
            i += 1;
        }
        None
    };
    let flag = |name: &str| args[3..].iter().any(|a| a == name);
    match cmd {
        "info" => match Gguf::open(path) {
            Ok(g) => {
                for k in ["general.architecture", "general.name", "general.size_label"] {
                    if let Some(v) = g.kv_str(k) {
                        println!("{k} = {v}");
                    }
                }
                let arch = g.kv_str("general.architecture").unwrap_or("qwen3").to_string();
                for f in ["block_count", "embedding_length", "feed_forward_length", "attention.head_count", "attention.head_count_kv", "attention.key_length"] {
                    if let Some(v) = g.kv_u32(&format!("{arch}.{f}")) {
                        println!("{arch}.{f} = {v}");
                    }
                }
                if let Some(v) = g.kv_f32(&format!("{arch}.rope.freq_base")) {
                    println!("{arch}.rope.freq_base = {v}");
                }
                println!("tensors = {} data_offset = {}", g.tensor_order.len(), g.data_offset);
                let mut n_type: HashMap<u32, usize> = HashMap::new();
                for t in &g.tensors {
                    *n_type.entry(t.1.ty).or_insert(0) += 1;
                }
                println!("tensor types = {:?}", n_type);
            }
            Err(e) => {
                eprintln!("错误: {e}");
                std::process::exit(1);
            }
        },
        "selftest" => {
            if let Err(e) = selftest(path) {
                eprintln!("selftest 失败: {e}");
                std::process::exit(1);
            }
        }
        "logits" => {
            let ids_s = opt("--ids").unwrap_or_default();
            let ids: Vec<u32> = ids_s.split(',').filter(|s| !s.is_empty()).filter_map(|s| s.parse().ok()).collect();
            let top: usize = opt("--top").and_then(|v| v.parse().ok()).unwrap_or(8);
            let ctx: usize = opt("--ctx").and_then(|v| v.parse().ok()).unwrap_or(4096);
            let mut llm = match Llm::new(path, ctx) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("错误: {e}");
                    std::process::exit(1);
                }
            };
            for (pos, t) in ids.iter().enumerate() {
                if let Err(e) = llm.forward_token(*t, pos) {
                    eprintln!("前向失败: {e}");
                    std::process::exit(1);
                }
            }
            let lg = llm.logits_vec().unwrap();
            let mut order: Vec<usize> = (0..lg.len()).collect();
            order.sort_by(|&a, &b| lg[b].partial_cmp(&lg[a]).unwrap_or(std::cmp::Ordering::Equal));
            for &i in order.iter().take(top) {
                println!("{i}\t{:.6}\t{:?}", log_softmax(&lg, i), String::from_utf8_lossy(&llm.cfg_tok_text(i)));
            }
        }
        "benchgemv" => {
            let mut llm = match Llm::new(path, 4096) {
                Ok(l) => l,
                Err(e) => { eprintln!("错误: {e}"); std::process::exit(1); }
            };
            let gpu = llm.gpu;
            let lw = &llm.layers[std::env::var("GHISLLM_LAYER").ok().and_then(|v| v.parse().ok()).unwrap_or(0usize)];
            let reps: usize = opt("--reps").and_then(|v| v.parse().ok()).unwrap_or(50);
            let which = opt("--which").unwrap_or_else(|| "q".to_string());
            let wp = match which.as_str() {
                "q" => &lw.q,
                "k" => &lw.k,
                "v" => &lw.v,
                "o" => &lw.o,
                "gate" => &lw.gate,
                "down" => &lw.down,
                _ => &lw.q,
            };
            let nbytes = (wp.n_rows * wp.k) as f64 * match wp.kind { 0 => 0.5625, 1 => 0.8203125, _ => 2.0 };
            let nbytes_all = nbytes * if flag("--all") { 36.0 } else { 1.0 };
            // warmup
            let r0 = llm.mm(wp, &llm.h, &llm.gate, &llm.x, 0);
            if let Err(e) = r0 { eprintln!("bench err: {e}"); std::process::exit(1); }
            let _ = gpu.sync();
            let t0 = Instant::now();
            let all = flag("--all");
            let nl = llm.layers.len();
            if all {
                for _ in 0..reps {
                    for li in 0..nl {
                        let lw2 = &llm.layers[li];
                        let wp2 = match which.as_str() {
                            "q" => &lw2.q, "k" => &lw2.k, "v" => &lw2.v, "o" => &lw2.o,
                            "gate" => &lw2.gate, "up" => &lw2.up, "down" => &lw2.down, _ => &lw2.q,
                        };
                        let r = llm.mm(wp2, &llm.h, &llm.gate, &llm.x, 0);
                        if let Err(e) = r { eprintln!("bench err: {e}"); std::process::exit(1); }
                    }
                }
            } else {
                for _ in 0..reps {
                    let r = llm.mm(wp, &llm.h, &llm.gate, &llm.x, 0);
                    if let Err(e) = r { eprintln!("bench err: {e}"); std::process::exit(1); }
                }
            }
            let _ = gpu.sync();
            let dt = t0.elapsed().as_secs_f64();
            eprintln!("[benchgemv] kind={} kernel={} rows={} k={} bytes={:.1}MB per-call={:.3}ms effective={:.1} GB/s",
                wp.kind, wp.kernel, wp.n_rows, wp.k, nbytes / 1e6, dt * 1000.0 / (reps * if flag("--all") { 36 } else { 1 }) as f64, nbytes_all * reps as f64 / dt / 1e9);
        }
        "gen" => {
            let max_new: usize = opt("--max-new").and_then(|v| v.parse().ok()).unwrap_or(64);
            let temp: f32 = opt("--temp").and_then(|v| v.parse().ok()).unwrap_or(0.0);
            let top_k: usize = opt("--top-k").and_then(|v| v.parse().ok()).unwrap_or(0);
            let top_p: f32 = opt("--top-p").and_then(|v| v.parse().ok()).unwrap_or(1.0);
            let seed: u64 = opt("--seed").and_then(|v| v.parse().ok()).unwrap_or(1);
            let ctx: usize = opt("--ctx").and_then(|v| v.parse().ok()).unwrap_or(4096);
            let mut llm = match Llm::new(path, ctx) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("错误: {e}");
                    std::process::exit(1);
                }
            };
            let ids_s = opt("--ids");
            let prompt = opt("--prompt").unwrap_or_default();
            let mut ids: Vec<u32> = if let Some(s) = ids_s {
                s.split(',').filter(|s| !s.is_empty()).filter_map(|s| s.parse().ok()).collect()
            } else if flag("--chat") {
                let mut v = vec![151669u32];
                v.extend(llm.encode(&prompt));
                v.push(151670);
                v.push(151667);
                v.extend(llm.encode("\n\n"));
                v.push(151668);
                v.extend(llm.encode("\n\n"));
                v
            } else {
                llm.encode(&prompt)
            };
            let mut rng = Rng(seed.max(1));
            let t0 = Instant::now();
            let n_prompt = ids.len();
            let mut pos = 0usize;
            let mut batch_row: Option<usize> = None;
            let nt_b = llm.nt_batch;
            let use_batch = std::env::var("GHIS_Q8").map(|v| v != "0").unwrap_or(true)
                && std::env::var("GHISLLM_BATCH").map(|v| v != "0").unwrap_or(true);
            if use_batch && nt_b >= 2 {
                while pos + nt_b <= n_prompt {
                    if let Err(e) = llm.forward_prefill(&ids[pos..pos + nt_b], pos) {
                        eprintln!("批处理前向失败: {e}");
                        std::process::exit(1);
                    }
                    pos += nt_b;
                    batch_row = Some(nt_b - 1);
                }
            }
            for t in ids[pos..].iter() {
                match llm.forward_token(*t, pos) {
                    Ok(_) => {}
                    Err(e) => {
                        eprintln!("前向失败: {e}");
                        std::process::exit(1);
                    }
                }
                pos += 1;
                batch_row = None;
            }
            let t_prefill = t0.elapsed().as_secs_f64();
            let mut out_ids: Vec<u32> = Vec::new();
            let mut toks = 0usize;
            for step in 0..max_new {
                let lg = match batch_row.take() {
                    Some(r) => llm.logits_batch_row(r).unwrap(),
                    None => llm.logits_vec().unwrap(),
                };
                let next = sample(&lg, temp, top_k, top_p, &mut rng);
                out_ids.push(next);
                if llm.is_eos(next) {
                    break;
                }
                toks += 1;
                match llm.forward_token(next, pos) {
                    Ok(_) => {}
                    Err(e) => {
                        eprintln!("前向失败: {e}");
                        std::process::exit(1);
                    }
                }
                pos += 1;
                if pos + 1 >= ctx {
                    break;
                }
            }
            let dt = t0.elapsed().as_secs_f64() - t_prefill;
            println!("{}", llm.decode(&out_ids));
            eprintln!(
                "[ghisllm] prompt={} tok, prefill={:.2}s ({:.1} tok/s), decode={} tok in {:.2}s ({:.1} tok/s), total={:.2}s",
                n_prompt,
                t_prefill,
                n_prompt as f64 / t_prefill.max(1e-9),
                toks,
                dt,
                toks as f64 / dt.max(1e-9),
                t_prefill + dt
            );
            if std::env::var("GHISLLM_PROF").is_ok() || std::env::var("GHISLLM_PROF2").is_ok() {
                let extra = ["quant", "rmsnorm"];
                let ep: Vec<String> = (0..2).map(|j| format!("{}={:.3}s({} calls)", extra[j], PROF_NS[3 + j].load(Ordering::Relaxed) as f64 / 1e9, PROF_CNT[3 + j].load(Ordering::Relaxed))).collect();
                eprintln!("[prof2] {}", ep.join(" "));
                let names = ["q4k", "q6k", "f16"];
                let parts: Vec<String> = (0..3).map(|i| format!("{}={:.3}s({} calls, {:.3}ms/call)", names[i], PROF_NS[i].load(Ordering::Relaxed) as f64 / 1e9, PROF_CNT[i].load(Ordering::Relaxed), PROF_NS[i].load(Ordering::Relaxed) as f64 / 1e6 / PROF_CNT[i].load(Ordering::Relaxed).max(1) as f64)).collect();
                eprintln!("[prof] {} forward={:.3}s attn={:.3}s", parts.join(" "), llm.timings[1], llm.timings[0]);
            }
        }
        "bench" => {
            let r: Result<(), String> = (|| {
            let ctx: usize = opt("--ctx").and_then(|v| v.parse().ok()).unwrap_or(4096);
            let n: usize = opt("--n").and_then(|v| v.parse().ok()).unwrap_or(16);
            let mut llm = match Llm::new(path, ctx) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("错误: {e}");
                    std::process::exit(1);
                }
            };
            let gpu = llm.gpu;
            llm.forward_token(9707, 0)?;
            gpu.sync()?;
            let t0 = Instant::now();
            for i in 0..n {
                llm.forward_token(9707, i)?;
            }
            gpu.sync()?;
            let fwd = t0.elapsed().as_secs_f64() / n as f64;
            println!("[bench] forward {:.2} ms/token -> {:.1} tok/s", fwd * 1e3, 1.0 / fwd);

            let q4k_b = |rows: usize, k: usize| (rows * k / 256 * 144) as f64;
            let q6k_b = |rows: usize, k: usize| (rows * k / 256 * 210) as f64;
            let f16_b = |rows: usize, k: usize| (rows * k * 2) as f64;
            let rep: usize = opt("--rep").and_then(|v| v.parse().ok()).unwrap_or(100);
            let lw = &llm.layers[0];
            let d = llm.cfg_n_embd as u32;
            bench_op_graph(gpu, "quant 1 group (launch)", 128.0, rep * 4, || llm.quant(&llm.h, 32))?;
            bench_op_graph(gpu, "quant f32->q8 d=4096", (d * 4) as f64, rep * 4, || llm.quant(&llm.h, d as usize))?;
            bench_op_graph(gpu, "rmsnorm d=4096", (d * 8) as f64, rep * 4, || llm.rmsnorm(&llm.h, lw.attn_norm, &llm.qbuf, 1, d, 0, 0))?;
            bench_op_graph(gpu, "rmsnorm 32x128 (q_norm)", 0.0, rep * 4, || llm.rmsnorm(&llm.qbuf, lw.q_norm, &llm.qn, 32, 128, 0, 0))?;
            bench_op_graph(gpu, "rmsnorm 8x128 (k_norm)", 0.0, rep * 4, || llm.rmsnorm(&llm.kbuf, lw.k_norm, &llm.kn, 8, 128, 0, 0))?;
            llm.quant(&llm.h, d as usize)?;
            bench_op_graph(gpu, "q4k_q8 gemv q 4096x4096", q4k_b(4096, 4096), rep, || llm.gemv_q8(&lw.q, &llm.qbuf, &llm.x, 0))?;
            bench_op_graph(gpu, "mm q4k q (quant+gemv)", q4k_b(4096, 4096), rep, || llm.mm(&lw.q, &llm.h, &llm.qbuf, &llm.x, 0))?;
            bench_op_graph(gpu, "q4k_q8 gemv gate 12288x4096", q4k_b(12288, 4096), rep, || llm.gemv_q8(&lw.gate, &llm.gate, &llm.x, 0))?;
            bench_op_graph(gpu, "mm q4k gate (quant+gemv)", q4k_b(12288, 4096), rep, || llm.mm(&lw.gate, &llm.h, &llm.gate, &llm.x, 0))?;
            bench_op_graph(gpu, "mm q4k up (quant+gemv)", q4k_b(12288, 4096), rep, || llm.mm(&lw.up, &llm.h, &llm.up, &llm.x, 0))?;
            bench_op_graph(gpu, "mm q6k down (quant+gemv)", q6k_b(4096, 12288), rep, || llm.mm(&lw.down, &llm.act, &llm.x, &llm.x, 1))?;
            bench_op_graph(gpu, "mm f16 v (gemv)", f16_b(1024, 4096), rep, || llm.mm(&lw.v, &llm.h, &llm.vbuf, &llm.x, 0))?;
            bench_op_graph(gpu, "mm f16 v (direct gemv)", f16_b(1024, 4096), rep, || llm.gemv(&lw.v, &llm.h, &llm.vbuf, &llm.x, 0))?;
            bench_op_graph(gpu, "mm q6k output 151936x4096", q6k_b(151936, 4096), rep.max(1).min(4), || llm.mm(&llm.output, &llm.h, &llm.logits, &llm.x, 0))?;
            llm.quant(&llm.h, d as usize)?;
            bench_op_graph(gpu, "q6k gemv_q8 output direct", q6k_b(151936, 4096), 4, || llm.gemv_q8(&llm.output, &llm.logits, &llm.x, 0))?;
            {
                let sub = WPack { kind: llm.output.kind, lpr: llm.output.lpr, k: llm.output.k, n_rows: 32768, wbase: llm.output.wbase, kernel: llm.output.kernel.clone() };
                bench_op_graph(gpu, "q6k gemv_q8 32768 rows", q6k_b(32768, 4096), 20, || llm.gemv_q8(&sub, &llm.logits, &llm.x, 0))?;
                let sub2 = WPack { n_rows: 16384, ..sub.clone() };
                bench_op_graph(gpu, "q6k gemv_q8 16384 rows", q6k_b(16384, 4096), 20, || llm.gemv_q8(&sub2, &llm.logits, &llm.x, 0))?;
                let sub3 = WPack { n_rows: 65536, ..sub.clone() };
                bench_op_graph(gpu, "q6k gemv_q8 65536 rows", q6k_b(65536, 4096), 10, || llm.gemv_q8(&sub3, &llm.logits, &llm.x, 0))?;
                let sub4 = WPack { n_rows: 131072, ..sub.clone() };
                bench_op_graph(gpu, "q6k gemv_q8 131072 rows", q6k_b(131072, 4096), 5, || llm.gemv_q8(&sub4, &llm.logits, &llm.x, 0))?;
                let subA = WPack { n_rows: 75968, ..sub.clone() };
                let subB = WPack { n_rows: 75968, wbase: llm.output.wbase + 75968 / 16 * 4 * 69 * 64, ..sub.clone() };
                bench_op_graph(gpu, "q6k gemv_q8 151936 split2", q6k_b(151936, 4096), 4, || { llm.gemv_q8(&subA, &llm.logits, &llm.x, 0)?; llm.gemv_q8(&subB, &llm.logits, &llm.x, 0) })?;
            }
            {
                let k = llm.kern("attn_decode")?;
                let kbase = 0u32;
                let vbase = (llm.cfg_n_layer * llm.cfg_n_kv * ctx * 64) as u32;
                llm.posbuf.upload(&15u32.to_le_bytes())?;
                bench_op_graph(gpu, "attn_decode pos=15 ctx=4096", 0.0, rep, || {
                    llm.gpu.launch(
                        k,
                        (llm.cfg_n_head as u32, 1, 1),
                        &[
                            Arg::Buffer(&llm.qn),
                            Arg::Buffer(&llm.kvbuf),
                            Arg::Buffer(&llm.attn),
                            Arg::U32(kbase),
                            Arg::U32(vbase),
                            Arg::U32(ctx as u32),
                            Arg::Buffer(&llm.posbuf),
                        ],
                    )
                })?;
                bench_op_graph(gpu, "rope128 (32 heads)", 0.0, rep, || {
                    let kr = llm.kern("rope128")?;
                    llm.gpu.launch(kr, (llm.cfg_n_head as u32, 1, 1), &[
                        Arg::Buffer(&llm.qn), Arg::Buffer(&llm.cos_t), Arg::Buffer(&llm.sin_t), Arg::Buffer(&llm.posbuf),
                    ])
                })?;
                bench_op_graph(gpu, "kv_store (8 heads)", 0.0, rep, || {
                    let kr = llm.kern("kv_store")?;
                    llm.gpu.launch(kr, (llm.cfg_n_kv as u32, 1, 1), &[
                        Arg::Buffer(&llm.kn), Arg::Buffer(&llm.vbuf), Arg::Buffer(&llm.kvbuf),
                        Arg::U32(kbase), Arg::U32(vbase), Arg::U32(ctx as u32), Arg::Buffer(&llm.posbuf),
                    ])
                })?;
                bench_op_graph(gpu, "silu_mul", 0.0, rep, || {
                    let kr = llm.kern("silu_mul")?;
                    llm.gpu.launch(kr, ((llm.cfg_n_ff as u32 + 63) / 64, 1, 1), &[
                        Arg::Buffer(&llm.gate), Arg::Buffer(&llm.up), Arg::Buffer(&llm.act), Arg::U32(llm.cfg_n_ff as u32), Arg::U32(0),
                    ])
                })?;
            }
            // 逐层总时间：全部层一次 forward 的时间，和各单项的累计对比
            println!("[bench] per-token gemv copies: q={} gate={} down={} out={}", 2, 2, 2, 1);
            Ok(())
            })();
            if let Err(e) = r {
                eprintln!("bench 失败: {e}");
                std::process::exit(1);
            }
        }
        "pcheck" => {
            if let Err(e) = pcheck(path) {
                eprintln!("pcheck 失败: {e}");
                std::process::exit(1);
            }
        }
        _ => {
            eprintln!("未知命令 {cmd}");
            std::process::exit(1);
        }
    }
}
