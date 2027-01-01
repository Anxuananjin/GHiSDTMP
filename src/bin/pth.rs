// Minimal reader for PyTorch `.pth` checkpoints (zip of stored entries + pickle
// protocol 2 state_dict). Pure Rust: no LibTorch, no Python, no TorchScript.
// Shared by the GHiSDTMP inference backend and ghisc's numeric checks.
use std::collections::HashMap;
use std::path::Path;

// ---------------------------------------------------------------------------
// Minimal zip reader (stored entries only, which is how torch.save writes).
// ---------------------------------------------------------------------------
struct ZipFile {
    data: Vec<u8>,
    entries: HashMap<String, (usize, usize, u16)>, // name -> (data offset, size, method)
}

impl ZipFile {
    fn open(path: &Path) -> Result<ZipFile, String> {
        let data = std::fs::read(path).map_err(|e| format!("读取权重文件失败: {e}"))?;
        let n = data.len();
        if n < 22 {
            return Err("权重文件过短".to_string());
        }
        // End of central directory record: signature 0x06054b50, search backwards.
        let mut eocd = None;
        let start = n.saturating_sub(65557);
        let mut i = n.saturating_sub(22);
        loop {
            if data[i] == 0x50 && data[i + 1] == 0x4b && data[i + 2] == 0x05 && data[i + 3] == 0x06 {
                eocd = Some(i);
                break;
            }
            if i == start {
                break;
            }
            i -= 1;
        }
        let eocd = eocd.ok_or_else(|| "不是有效的 zip/pth 文件（找不到中央目录）".to_string())?;
        let cd_count = u16::from_le_bytes([data[eocd + 10], data[eocd + 11]]) as usize;
        let cd_offset =
            u32::from_le_bytes([data[eocd + 16], data[eocd + 17], data[eocd + 18], data[eocd + 19]])
                as usize;
        let mut pos = cd_offset;
        let mut entries = HashMap::new();
        for _ in 0..cd_count {
            if pos + 46 > n || &data[pos..pos + 4] != b"PK\x01\x02" {
                return Err("zip 中央目录损坏".to_string());
            }
            let method = u16::from_le_bytes([data[pos + 10], data[pos + 11]]);
            let comp_size = u32::from_le_bytes([
                data[pos + 20],
                data[pos + 21],
                data[pos + 22],
                data[pos + 23],
            ]) as usize;
            let name_len = u16::from_le_bytes([data[pos + 28], data[pos + 29]]) as usize;
            let extra_len = u16::from_le_bytes([data[pos + 30], data[pos + 31]]) as usize;
            let comment_len = u16::from_le_bytes([data[pos + 32], data[pos + 33]]) as usize;
            let local_off = u32::from_le_bytes([
                data[pos + 42],
                data[pos + 43],
                data[pos + 44],
                data[pos + 45],
            ]) as usize;
            let name = String::from_utf8_lossy(&data[pos + 46..pos + 46 + name_len]).to_string();
            // Local file header: name/extra lengths may differ from the central record.
            if local_off + 30 > n || &data[local_off..local_off + 4] != b"PK\x03\x04" {
                return Err("zip 局部文件头损坏".to_string());
            }
            let l_name = u16::from_le_bytes([data[local_off + 26], data[local_off + 27]]) as usize;
            let l_extra = u16::from_le_bytes([data[local_off + 28], data[local_off + 29]]) as usize;
            let data_off = local_off + 30 + l_name + l_extra;
            entries.insert(name, (data_off, comp_size, method));
            pos += 46 + name_len + extra_len + comment_len;
        }
        Ok(ZipFile { data, entries })
    }

    fn read(&self, name: &str) -> Result<&[u8], String> {
        let (off, size, method) = self
            .entries
            .get(name)
            .ok_or_else(|| format!("zip 内缺少条目 {name}"))?;
        if *method != 0 {
            return Err(format!("条目 {name} 使用了不支持的压缩方式 {method}"));
        }
        if off + size > self.data.len() {
            return Err("zip 条目数据越界".to_string());
        }
        Ok(&self.data[*off..*off + size])
    }
}

// ---------------------------------------------------------------------------
// Minimal pickle reader, enough for a torch state_dict (protocol 2-5).
// ---------------------------------------------------------------------------
#[derive(Clone, Debug)]
struct TensorRef {
    storage: String,
    offset: usize,
    shape: Vec<usize>,
}

#[derive(Clone, Debug)]
enum Val {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Tuple(Vec<Val>),
    List(Vec<Val>),
    Dict(Vec<(Val, Val)>),
    Global(String, String),
    Storage(String),
    Tensor(TensorRef),
    Other(String),
}

impl Val {
    fn as_str(&self) -> Option<&str> {
        match self {
            Val::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_dict(&self) -> Option<&Vec<(Val, Val)>> {
        match self {
            Val::Dict(d) => Some(d),
            _ => None,
        }
    }
    fn get(&self, key: &str) -> Option<&Val> {
        self.as_dict()?
            .iter()
            .find(|(k, _)| k.as_str() == Some(key))
            .map(|(_, v)| v)
    }
}

struct Pickle<'a> {
    buf: &'a [u8],
    pos: usize,
    stack: Vec<Option<Val>>, // None = MARK
    memo: Vec<Option<Val>>,
}

impl<'a> Pickle<'a> {
    fn u8(&mut self) -> Result<u8, String> {
        if self.pos >= self.buf.len() {
            return Err("pickle 数据越界".to_string());
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Ok(b)
    }
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.buf.len() {
            return Err("pickle 数据越界".to_string());
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn line(&mut self) -> Result<String, String> {
        let start = self.pos;
        while self.pos < self.buf.len() && self.buf[self.pos] != b'\n' {
            self.pos += 1;
        }
        let s = String::from_utf8_lossy(&self.buf[start..self.pos]).to_string();
        if self.pos < self.buf.len() {
            self.pos += 1;
        }
        Ok(s)
    }
    fn i32le(&mut self) -> Result<i32, String> {
        let b = self.bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn pop(&mut self) -> Result<Val, String> {
        match self.stack.pop() {
            Some(Some(v)) => Ok(v),
            _ => Err("pickle 栈损坏".to_string()),
        }
    }
    fn pop_mark(&mut self) -> Result<Vec<Val>, String> {
        let mut items = Vec::new();
        loop {
            match self.stack.pop() {
                Some(Some(v)) => items.push(v),
                Some(None) => break,
                None => return Err("pickle 缺少 MARK".to_string()),
            }
        }
        items.reverse();
        Ok(items)
    }
    fn memo_get(&self, idx: usize) -> Result<Val, String> {
        self.memo
            .get(idx)
            .and_then(|v| v.clone())
            .ok_or_else(|| "pickle memo 引用无效".to_string())
    }
    fn memo_put(&mut self, idx: usize) {
        let v = self.stack.last().and_then(|v| v.clone());
        if idx >= self.memo.len() {
            self.memo.resize(idx + 1, None);
        }
        self.memo[idx] = v;
    }

    fn reduce(func: Val, args: Val) -> Result<Val, String> {
        if let Val::Global(m, n) = &func {
            match (m.as_str(), n.as_str()) {
                ("collections", "OrderedDict") | ("collections", "defaultdict") => {
                    return Ok(Val::Dict(Vec::new()));
                }
                ("torch._utils", "_rebuild_tensor_v2") | ("torch._utils", "_rebuild_tensor") => {
                    if let Val::Tuple(items) = args {
                        if items.len() >= 4 {
                            let storage = match &items[0] {
                                Val::Storage(s) => s.clone(),
                                _ => return Err("张量持久化对象格式不符".to_string()),
                            };
                            let offset = match &items[1] {
                                Val::Int(i) => *i as usize,
                                _ => 0,
                            };
                            let shape = match &items[2] {
                                Val::Tuple(s) => s
                                    .iter()
                                    .filter_map(|v| match v {
                                        Val::Int(i) => Some(*i as usize),
                                        _ => None,
                                    })
                                    .collect(),
                                _ => Vec::new(),
                            };
                            return Ok(Val::Tensor(TensorRef {
                                storage,
                                offset,
                                shape,
                            }));
                        }
                    }
                    return Err("_rebuild_tensor 参数格式不符".to_string());
                }
                _ => {}
            }
        }
        Ok(Val::Other("reduce".to_string()))
    }

    fn run(&mut self) -> Result<Val, String> {
        let mut steps = 0usize;
        loop {
            steps += 1;
            if steps > 2_000_000 {
                return Err("pickle 解析超时".to_string());
            }
            let op = self.u8()?;
            match op {
                0x80 => {
                    let _ = self.u8()?;
                }
                0x95 => {
                    let _ = self.bytes(8)?;
                }
                b'}' => self.stack.push(Some(Val::Dict(Vec::new()))),
                b']' => self.stack.push(Some(Val::List(Vec::new()))),
                b')' => self.stack.push(Some(Val::Tuple(Vec::new()))),
                b'(' => self.stack.push(None),
                b'X' => {
                    let len = self.i32le()? as usize;
                    let s = String::from_utf8_lossy(self.bytes(len)?).to_string();
                    self.stack.push(Some(Val::Str(s)));
                }
                0x8c => {
                    let len = self.u8()? as usize;
                    let s = String::from_utf8_lossy(self.bytes(len)?).to_string();
                    self.stack.push(Some(Val::Str(s)));
                }
                0x8d => {
                    let b = self.bytes(8)?;
                    let len = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
                        as usize;
                    let s = String::from_utf8_lossy(self.bytes(len)?).to_string();
                    self.stack.push(Some(Val::Str(s)));
                }
                b'V' => {
                    let s = self.line()?;
                    self.stack.push(Some(Val::Str(s)));
                }
                b'c' => {
                    let m = self.line()?;
                    let n = self.line()?;
                    self.stack.push(Some(Val::Global(m, n)));
                }
                b'q' => {
                    let i = self.u8()? as usize;
                    self.memo_put(i);
                }
                b'r' => {
                    let i = self.i32le()? as usize;
                    self.memo_put(i);
                }
                b'p' => {
                    let i = self.line()?.parse::<usize>().unwrap_or(0);
                    self.memo_put(i);
                }
                0x94 => {
                    let i = self.memo.len();
                    self.memo_put(i);
                }
                b'h' => {
                    let i = self.u8()? as usize;
                    let v = self.memo_get(i)?;
                    self.stack.push(Some(v));
                }
                b'j' => {
                    let i = self.i32le()? as usize;
                    let v = self.memo_get(i)?;
                    self.stack.push(Some(v));
                }
                b'g' => {
                    let i = self.line()?.parse::<usize>().unwrap_or(0);
                    let v = self.memo_get(i)?;
                    self.stack.push(Some(v));
                }
                b'N' => self.stack.push(Some(Val::None)),
                0x88 => self.stack.push(Some(Val::Bool(true))),
                0x89 => self.stack.push(Some(Val::Bool(false))),
                b'K' => {
                    let v = self.u8()? as i64;
                    self.stack.push(Some(Val::Int(v)));
                }
                b'M' => {
                    let b = self.bytes(2)?;
                    self.stack
                        .push(Some(Val::Int(u16::from_le_bytes([b[0], b[1]]) as i64)));
                }
                b'J' => {
                    let v = self.i32le()? as i64;
                    self.stack.push(Some(Val::Int(v)));
                }
                b'I' => {
                    let s = self.line()?;
                    self.stack.push(Some(Val::Int(s.parse::<i64>().unwrap_or(0))));
                }
                0x8a => {
                    let n = self.u8()? as usize;
                    let b = self.bytes(n)?;
                    let mut v: i64 = 0;
                    for (i, byte) in b.iter().enumerate() {
                        v |= (*byte as i64) << (8 * i);
                    }
                    let bits = n * 8;
                    if bits < 64 && (v & (1 << (bits - 1))) != 0 {
                        v -= 1 << bits;
                    }
                    self.stack.push(Some(Val::Int(v)));
                }
                b'G' => {
                    let b = self.bytes(8)?;
                    let v = f64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                    self.stack.push(Some(Val::Float(v)));
                }
                b'F' => {
                    let s = self.line()?;
                    self.stack.push(Some(Val::Float(s.parse().unwrap_or(0.0))));
                }
                b't' => {
                    let items = self.pop_mark()?;
                    self.stack.push(Some(Val::Tuple(items)));
                }
                0x85 => {
                    let a = self.pop()?;
                    self.stack.push(Some(Val::Tuple(vec![a])));
                }
                0x86 => {
                    let a = self.pop()?;
                    let b = self.pop()?;
                    self.stack.push(Some(Val::Tuple(vec![b, a])));
                }
                0x87 => {
                    let a = self.pop()?;
                    let b = self.pop()?;
                    let c = self.pop()?;
                    self.stack.push(Some(Val::Tuple(vec![c, b, a])));
                }
                b'R' => {
                    let args = self.pop()?;
                    let func = self.pop()?;
                    let r = Self::reduce(func, args)?;
                    self.stack.push(Some(r));
                }
                b'Q' => {
                    let pid = self.pop()?;
                    if let Val::Tuple(items) = &pid {
                        // ('storage', FloatStorage global, key, 'cpu', numel)
                        let key = items
                            .iter()
                            .filter_map(|v| v.as_str())
                            .find(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit()))
                            .map(|s| s.to_string());
                        match key {
                            Some(k) => self.stack.push(Some(Val::Storage(k))),
                            None => self.stack.push(Some(Val::Other("pid".to_string()))),
                        }
                    } else {
                        self.stack.push(Some(Val::Other("pid".to_string())));
                    }
                }
                b's' => {
                    let v = self.pop()?;
                    let k = self.pop()?;
                    if let Some(Some(Val::Dict(d))) = self.stack.last_mut() {
                        if let Some(pos) = d.iter().position(|(kk, _)| kk.as_str() == k.as_str()) {
                            d[pos].1 = v;
                        } else {
                            d.push((k, v));
                        }
                    }
                }
                b'u' => {
                    let items = self.pop_mark()?;
                    if let Some(Some(Val::Dict(d))) = self.stack.last_mut() {
                        let mut it = items.into_iter();
                        while let (Some(k), Some(v)) = (it.next(), it.next()) {
                            if let Some(pos) = d.iter().position(|(kk, _)| kk.as_str() == k.as_str())
                            {
                                d[pos].1 = v;
                            } else {
                                d.push((k, v));
                            }
                        }
                    }
                }
                b'a' => {
                    let v = self.pop()?;
                    if let Some(Some(Val::List(l))) = self.stack.last_mut() {
                        l.push(v);
                    }
                }
                b'e' => {
                    let items = self.pop_mark()?;
                    if let Some(Some(Val::List(l))) = self.stack.last_mut() {
                        l.extend(items);
                    }
                }
                b'b' => {
                    let state = self.pop()?;
                    let obj = match self.stack.pop() {
                        Some(Some(o)) => o,
                        _ => return Err("pickle BUILD 栈损坏".to_string()),
                    };
                    // Torch state dicts are plain dicts/OrderedDicts; ignore BUILD state
                    // (e.g. OrderedDict._metadata) and keep the object.
                    let _ = state;
                    self.stack.push(Some(obj));
                }
                b'.' => {
                    return self
                        .stack
                        .pop()
                        .and_then(|v| v)
                        .ok_or_else(|| "pickle 结果为空".to_string());
                }
                other => {
                    return Err(format!("pickle 遇到不支持的指令 0x{other:02x}"));
                }
            }
        }
    }
}

/// Names of the tensors we store + their bytes; loaded from the .pth checkpoint.
pub struct Checkpoint {
    pub weights: HashMap<String, Vec<f32>>,
    pub shapes: HashMap<String, Vec<usize>>,
}

impl Checkpoint {
    pub fn load_pth(path: &Path) -> Result<Checkpoint, String> {
        let zip = ZipFile::open(path)?;
        let pkl = zip.read("archive/data.pkl")?;
        let mut p = Pickle {
            buf: pkl,
            pos: 0,
            stack: Vec::new(),
            memo: Vec::new(),
        };
        let root = p.run()?;
        let sd = root
            .get("params_ema")
            .or_else(|| root.get("params"))
            .unwrap_or(&root);
        let dict = sd
            .as_dict()
            .ok_or_else(|| "权重文件里找不到 state_dict".to_string())?;
        let mut weights = HashMap::new();
        let mut shapes = HashMap::new();
        for (k, v) in dict.iter() {
            let name = match k.as_str() {
                Some(s) => s.to_string(),
                None => continue,
            };
            let tref = match v {
                Val::Tensor(t) => t,
                _ => continue,
            };
            let n: usize = tref.shape.iter().product();
            let member = format!("archive/data/{}", tref.storage);
            let raw = zip.read(&member)?;
            let start = tref.offset * 4;
            let end = start + n * 4;
            if end > raw.len() {
                return Err(format!("张量 {name} 的存储越界（{} 字节）", raw.len()));
            }
            let mut vals = Vec::with_capacity(n);
            for i in 0..n {
                let o = start + i * 4;
                vals.push(f32::from_le_bytes([
                    raw[o],
                    raw[o + 1],
                    raw[o + 2],
                    raw[o + 3],
                ]));
            }
            shapes.insert(name.clone(), tref.shape.clone());
            weights.insert(name, vals);
        }
        Ok(Checkpoint { weights, shapes })
    }
}
