// Canonical JSON re-serialisation matching what the official Inkling-2-Mini chat template emits
// through transformers' `tojson` filter, i.e. Python's
//     json.dumps(json.loads(src), ensure_ascii=False, separators=(",", ":"), sort_keys=...)
//
// * compact separators, no whitespace;
// * strings decoded and re-escaped like json.dumps(ensure_ascii=False): only `"`, `\`, and control
//   characters < 0x20 are escaped (\b \f \n \r \t by name, the rest as \u00XX); `/`, DEL and all
//   non-ASCII are written raw;
// * numbers re-spelled as Python prints them: integers keep their digits ("-0" -> "0"); anything with
//   a fraction or exponent is parsed to f64 and printed with float.__repr__ (shortest round-trip,
//   "1.0", "1e-05", "1e+16"); NaN/Infinity pass through as Python writes them;
// * duplicate object keys collapse like a Python dict: first position, last value;
// * key sorting: none, top-level only (Jinja `dictsort` over tool-call args) or recursive
//   (`sort_keys=True` over tool declarations), by code point (= byte order of the UTF-8 key).
//
// TigerStyle: no allocation and no recursion. Nesting is walked with an explicit, bounded stack;
// object members and decoded keys live in a caller-provided workspace that is allocated once.
// Every limit fails loudly with an error instead of truncating.

const std = @import("std");
const tiger = @import("tiger.zig");
const tokenizer_mod = @import("tokenizer.zig");

pub const depth_max: usize = 128;
pub const object_members_max: usize = 4096;

pub const Error = error{
    InvalidJson,
    TooDeep,
    TooManyMembers,
    WorkspaceFull,
    OutputFull,
};

pub const SortKeys = enum { none, top_level, recursive };

const Member = struct {
    key_off: u32,
    key_len: u32,
    val_start: u32,
    val_end: u32,
};

pub const Workspace = struct {
    members: []Member,
    keys: []u8,

    pub fn init(members_cap: usize, key_bytes: usize) Workspace {
        return .{
            .members = tiger.alloc_host_zeroed(Member, members_cap),
            .keys = tiger.alloc_host_zeroed(u8, key_bytes),
        };
    }

    pub fn deinit(self: *Workspace) void {
        tiger.free_host_slice(Member, self.members);
        tiger.free_host_slice(u8, self.keys);
    }
};

const Frame = struct {
    is_object: bool,
    // object: members[m_next..m_end], restored to m_begin / key_mark on close
    m_begin: u32 = 0,
    m_end: u32 = 0,
    m_next: u32 = 0,
    key_mark: u32 = 0,
    // array: next element position in src
    arr_pos: usize = 0,
    first: bool = true,
};

const SortCtx = struct {
    keys: []const u8,
    fn less(ctx: SortCtx, a: Member, b: Member) bool {
        const ka = ctx.keys[a.key_off .. a.key_off + a.key_len];
        const kb = ctx.keys[b.key_off .. b.key_off + b.key_len];
        return std.mem.order(u8, ka, kb) == .lt;
    }
};

/// Re-serialise the single JSON value in `src` (surrounding whitespace allowed) into `w`.
pub fn write_value(ws: *Workspace, src: []const u8, w: *tiger.ByteWriter, sort: SortKeys) Error!void {
    var p: usize = 0;
    tokenizer_mod.skip_ws(src, &p);
    const start = p;
    tokenizer_mod.skip_json_value(src, &p);
    if (p == start) return error.InvalidJson;
    const end = p;
    tokenizer_mod.skip_ws(src, &p);
    if (p != src.len) return error.InvalidJson;

    var stack: [depth_max]Frame = undefined;
    var sp: usize = 0;
    var member_top: u32 = 0;
    var key_top: u32 = 0;

    try open_value(ws, src, start, end, w, sort != .none, &stack, &sp, &member_top, &key_top);

    var guard: usize = 0;
    const guard_max: usize = 2 * src.len + 16;
    while (sp > 0) : (guard += 1) {
        if (guard > guard_max) return error.InvalidJson;
        const f = &stack[sp - 1];
        const child_sort = sort == .recursive;
        if (f.is_object) {
            if (f.m_next == f.m_end) {
                try put_byte(w, '}');
                member_top = f.m_begin;
                key_top = f.key_mark;
                sp -= 1;
                continue;
            }
            const m = ws.members[f.m_next];
            if (f.m_next != f.m_begin) try put_byte(w, ',');
            f.m_next += 1;
            if (!w.try_append_json_escaped(ws.keys[m.key_off .. m.key_off + m.key_len])) return error.OutputFull;
            try put_byte(w, ':');
            try open_value(ws, src, m.val_start, m.val_end, w, child_sort, &stack, &sp, &member_top, &key_top);
        } else {
            var q = f.arr_pos;
            tokenizer_mod.skip_ws(src, &q);
            if (q >= src.len) return error.InvalidJson;
            if (src[q] == ']') {
                try put_byte(w, ']');
                sp -= 1;
                continue;
            }
            if (!f.first) {
                if (src[q] != ',') return error.InvalidJson;
                q += 1;
                tokenizer_mod.skip_ws(src, &q);
                try put_byte(w, ',');
            }
            const vs = q;
            tokenizer_mod.skip_json_value(src, &q);
            if (q == vs) return error.InvalidJson;
            f.arr_pos = q;
            f.first = false;
            try open_value(ws, src, vs, q, w, child_sort, &stack, &sp, &member_top, &key_top);
        }
    }
}

/// Write a scalar, or open a container (push a frame) for the value src[start..end].
fn open_value(
    ws: *Workspace,
    src: []const u8,
    start: usize,
    end: usize,
    w: *tiger.ByteWriter,
    sort_this: bool,
    stack: *[depth_max]Frame,
    sp: *usize,
    member_top: *u32,
    key_top: *u32,
) Error!void {
    const c = src[start];
    if (c == '{') {
        if (sp.* >= depth_max) return error.TooDeep;
        const m_begin = member_top.*;
        const key_mark = key_top.*;
        var p: usize = start + 1;
        tokenizer_mod.skip_ws(src, &p);
        if (p < end and src[p] == '}') {
            p += 1;
        } else {
            while (true) {
                tokenizer_mod.skip_ws(src, &p);
                if (p >= end or src[p] != '"') return error.InvalidJson;
                const key_off = key_top.*;
                const ks = p;
                const key = tokenizer_mod.parse_json_string(src, &p, ws.keys[key_off..]) orelse {
                    // parse_json_string returns null both for a malformed string and for a full buffer
                    var q = ks;
                    tokenizer_mod.skip_json_value(src, &q);
                    return if (q - ks > ws.keys.len - key_off) error.WorkspaceFull else error.InvalidJson;
                };
                tokenizer_mod.skip_ws(src, &p);
                if (p >= end or src[p] != ':') return error.InvalidJson;
                p += 1;
                tokenizer_mod.skip_ws(src, &p);
                const vs = p;
                tokenizer_mod.skip_json_value(src, &p);
                if (p == vs or p > end) return error.InvalidJson;
                // Python dict semantics: a repeated key keeps its first position and takes the last value.
                var dup: bool = false;
                var i: u32 = m_begin;
                while (i < member_top.*) : (i += 1) {
                    const m = &ws.members[i];
                    if (m.key_len == key.len and std.mem.eql(u8, ws.keys[m.key_off .. m.key_off + m.key_len], key)) {
                        m.val_start = @intCast(vs);
                        m.val_end = @intCast(p);
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    if (member_top.* - m_begin >= object_members_max) return error.TooManyMembers;
                    if (member_top.* >= ws.members.len) return error.WorkspaceFull;
                    ws.members[member_top.*] = .{ .key_off = key_off, .key_len = @intCast(key.len), .val_start = @intCast(vs), .val_end = @intCast(p) };
                    member_top.* += 1;
                    key_top.* = key_off + @as(u32, @intCast(key.len));
                }
                tokenizer_mod.skip_ws(src, &p);
                if (p >= end) return error.InvalidJson;
                if (src[p] == ',') {
                    p += 1;
                    continue;
                }
                if (src[p] == '}') {
                    p += 1;
                    break;
                }
                return error.InvalidJson;
            }
        }
        if (p != end) return error.InvalidJson;
        if (sort_this) {
            std.mem.sort(Member, ws.members[m_begin..member_top.*], SortCtx{ .keys = ws.keys }, SortCtx.less);
        }
        try put_byte(w, '{');
        stack[sp.*] = .{ .is_object = true, .m_begin = m_begin, .m_end = member_top.*, .m_next = m_begin, .key_mark = key_mark };
        sp.* += 1;
        return;
    }
    if (c == '[') {
        if (sp.* >= depth_max) return error.TooDeep;
        if (src[end - 1] != ']') return error.InvalidJson;
        try put_byte(w, '[');
        stack[sp.*] = .{ .is_object = false, .arr_pos = start + 1, .first = true };
        sp.* += 1;
        return;
    }
    if (c == '"') return write_string_token(src[start..end], w);
    return write_scalar(src[start..end], w);
}

inline fn put_byte(w: *tiger.ByteWriter, b: u8) Error!void {
    if (!w.try_append_byte(b)) return error.OutputFull;
}

inline fn put(w: *tiger.ByteWriter, s: []const u8) Error!void {
    if (!w.try_append_slice(s)) return error.OutputFull;
}

/// Write one code point the way json.dumps(ensure_ascii=False) does.
fn put_codepoint(w: *tiger.ByteWriter, cp: u32) Error!void {
    if (cp < 0x80) {
        const b: u8 = @intCast(cp);
        switch (b) {
            '"' => return put(w, "\\\""),
            '\\' => return put(w, "\\\\"),
            '\n' => return put(w, "\\n"),
            '\r' => return put(w, "\\r"),
            '\t' => return put(w, "\\t"),
            0x08 => return put(w, "\\b"),
            0x0c => return put(w, "\\f"),
            else => {
                if (b < 0x20) {
                    const hex = "0123456789abcdef";
                    const esc = [6]u8{ '\\', 'u', '0', '0', hex[b >> 4], hex[b & 0x0f] };
                    return put(w, &esc);
                }
                return put_byte(w, b);
            },
        }
    }
    var buf: [4]u8 = undefined;
    var n: usize = 0;
    if (cp < 0x800) {
        buf[0] = @intCast(0xC0 | (cp >> 6));
        buf[1] = @intCast(0x80 | (cp & 0x3F));
        n = 2;
    } else if (cp < 0x10000) {
        buf[0] = @intCast(0xE0 | (cp >> 12));
        buf[1] = @intCast(0x80 | ((cp >> 6) & 0x3F));
        buf[2] = @intCast(0x80 | (cp & 0x3F));
        n = 3;
    } else {
        buf[0] = @intCast(0xF0 | (cp >> 18));
        buf[1] = @intCast(0x80 | ((cp >> 12) & 0x3F));
        buf[2] = @intCast(0x80 | ((cp >> 6) & 0x3F));
        buf[3] = @intCast(0x80 | (cp & 0x3F));
        n = 4;
    }
    return put(w, buf[0..n]);
}

fn hex4(s: []const u8, i: usize) ?u32 {
    if (i + 4 > s.len) return null;
    var v: u32 = 0;
    for (s[i .. i + 4]) |ch| {
        const d: u32 = switch (ch) {
            '0'...'9' => ch - '0',
            'a'...'f' => ch - 'a' + 10,
            'A'...'F' => ch - 'A' + 10,
            else => return null,
        };
        v = (v << 4) | d;
    }
    return v;
}

/// Decode a JSON string token (with its quotes) and write it re-escaped, streaming (no buffer).
pub fn write_string_token(tok: []const u8, w: *tiger.ByteWriter) Error!void {
    if (tok.len < 2 or tok[0] != '"' or tok[tok.len - 1] != '"') return error.InvalidJson;
    try put_byte(w, '"');
    var i: usize = 1;
    const end = tok.len - 1;
    while (i < end) {
        const c = tok[i];
        if (c == '\\') {
            if (i + 1 >= end) return error.InvalidJson;
            const e = tok[i + 1];
            i += 2;
            switch (e) {
                '"' => try put(w, "\\\""),
                '\\' => try put(w, "\\\\"),
                '/' => try put_byte(w, '/'),
                'b' => try put(w, "\\b"),
                'f' => try put(w, "\\f"),
                'n' => try put(w, "\\n"),
                'r' => try put(w, "\\r"),
                't' => try put(w, "\\t"),
                'u' => {
                    var cp = hex4(tok, i) orelse return error.InvalidJson;
                    i += 4;
                    if (cp >= 0xD800 and cp <= 0xDBFF and i + 6 <= end and tok[i] == '\\' and tok[i + 1] == 'u') {
                        if (hex4(tok, i + 2)) |lo| {
                            if (lo >= 0xDC00 and lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                i += 6;
                            }
                        }
                    }
                    try put_codepoint(w, cp);
                },
                else => return error.InvalidJson,
            }
        } else if (c == '"') {
            return error.InvalidJson;
        } else if (c < 0x20) {
            try put_codepoint(w, c);
            i += 1;
        } else {
            // copy a run of plain bytes
            var j = i + 1;
            while (j < end and tok[j] != '\\' and tok[j] != '"' and tok[j] >= 0x20) j += 1;
            try put(w, tok[i..j]);
            i = j;
        }
    }
    try put_byte(w, '"');
}

fn write_scalar(tok: []const u8, w: *tiger.ByteWriter) Error!void {
    const literals = [_][]const u8{ "true", "false", "null", "NaN", "Infinity", "-Infinity" };
    for (literals) |lit| {
        if (std.mem.eql(u8, tok, lit)) return put(w, lit);
    }
    return write_number(tok, w);
}

/// Validate a JSON number token and write it as Python would print json.loads(tok).
pub fn write_number(tok: []const u8, w: *tiger.ByteWriter) Error!void {
    var i: usize = 0;
    if (i < tok.len and tok[i] == '-') i += 1;
    if (i >= tok.len) return error.InvalidJson;
    if (tok[i] == '0') {
        i += 1;
    } else if (tok[i] >= '1' and tok[i] <= '9') {
        while (i < tok.len and std.ascii.isDigit(tok[i])) i += 1;
    } else return error.InvalidJson;
    var is_float = false;
    if (i < tok.len and tok[i] == '.') {
        is_float = true;
        i += 1;
        const ds = i;
        while (i < tok.len and std.ascii.isDigit(tok[i])) i += 1;
        if (i == ds) return error.InvalidJson;
    }
    if (i < tok.len and (tok[i] == 'e' or tok[i] == 'E')) {
        is_float = true;
        i += 1;
        if (i < tok.len and (tok[i] == '+' or tok[i] == '-')) i += 1;
        const ds = i;
        while (i < tok.len and std.ascii.isDigit(tok[i])) i += 1;
        if (i == ds) return error.InvalidJson;
    }
    if (i != tok.len) return error.InvalidJson;
    if (!is_float) {
        if (std.mem.eql(u8, tok, "-0")) return put_byte(w, '0');
        return put(w, tok);
    }
    const v = std.fmt.parseFloat(f64, tok) catch return error.InvalidJson;
    var buf: [40]u8 = undefined;
    return put(w, format_python_float(v, &buf));
}

/// Python's float.__repr__ (== str(float)): shortest round-trip digits; scientific notation when
/// the decimal exponent is < -4 or >= 16, with a signed exponent of at least two digits.
pub fn format_python_float(v: f64, out: *[40]u8) []const u8 {
    if (std.math.isNan(v)) return "NaN";
    if (std.math.isInf(v)) return if (v > 0) "Infinity" else "-Infinity";
    var sci_buf: [64]u8 = undefined;
    const sci = std.fmt.float.render(&sci_buf, v, .{ .mode = .scientific }) catch unreachable;
    // sci looks like "-1.2345e-7", "5e0", "0e0"
    var digits: [24]u8 = undefined;
    var nd: usize = 0;
    var k: usize = 0;
    const neg = sci[0] == '-';
    if (neg) k = 1;
    while (k < sci.len and sci[k] != 'e') : (k += 1) {
        if (sci[k] != '.') {
            digits[nd] = sci[k];
            nd += 1;
        }
    }
    const exp10 = std.fmt.parseInt(i32, sci[k + 1 ..], 10) catch unreachable;
    const decpt: i32 = exp10 + 1; // value = 0.DIGITS * 10^decpt
    var o = tiger.ByteWriter.init(out);
    if (neg) o.append_byte('-');
    if (decpt <= -4 or decpt > 16) {
        o.append_byte(digits[0]);
        if (nd > 1) {
            o.append_byte('.');
            o.append_slice(digits[1..nd]);
        }
        const e = decpt - 1;
        o.append_byte('e');
        o.append_byte(if (e < 0) '-' else '+');
        const ae: u32 = @intCast(if (e < 0) -e else e);
        if (ae < 10) o.append_byte('0');
        o.append_fmt("{d}", .{ae});
    } else if (decpt <= 0) {
        o.append_slice("0.");
        var z: i32 = 0;
        while (z < -decpt) : (z += 1) o.append_byte('0');
        o.append_slice(digits[0..nd]);
    } else {
        const dp: usize = @intCast(decpt);
        if (dp >= nd) {
            o.append_slice(digits[0..nd]);
            var z: usize = nd;
            while (z < dp) : (z += 1) o.append_byte('0');
            o.append_slice(".0");
        } else {
            o.append_slice(digits[0..dp]);
            o.append_byte('.');
            o.append_slice(digits[dp..nd]);
        }
    }
    return o.slice();
}

/// JSON truthiness as Python sees the parsed value: null, false, 0, 0.0, "", [] and {} are falsy.
pub fn json_truthy(raw: []const u8) bool {
    var p: usize = 0;
    tokenizer_mod.skip_ws(raw, &p);
    if (p >= raw.len) return false;
    const s = std.mem.trimEnd(u8, raw[p..], " \t\r\n");
    if (std.mem.eql(u8, s, "null") or std.mem.eql(u8, s, "false") or std.mem.eql(u8, s, "\"\"")) return false;
    if (s[0] == '{' or s[0] == '[') {
        var q: usize = 1;
        tokenizer_mod.skip_ws(s, &q);
        return q < s.len and s[q] != '}' and s[q] != ']';
    }
    if (s[0] == '-' or std.ascii.isDigit(s[0])) {
        const v = std.fmt.parseFloat(f64, s) catch return true;
        return v != 0.0;
    }
    return true;
}

// ------------------------------------------------------------------------------------- tests

fn canon(src: []const u8, sort: SortKeys, out: []u8) ![]const u8 {
    var ws = Workspace.init(1024, 65536);
    defer ws.deinit();
    var w = tiger.ByteWriter.init(out);
    try write_value(&ws, src, &w, sort);
    return w.slice();
}

test "python float repr" {
    const cases = [_]struct { v: f64, s: []const u8 }{
        .{ .v = 1.0, .s = "1.0" },         .{ .v = 1.5, .s = "1.5" },       .{ .v = 1e5, .s = "100000.0" },
        .{ .v = 1e-7, .s = "1e-07" },      .{ .v = 1e16, .s = "1e+16" },    .{ .v = 1e15, .s = "1000000000000000.0" },
        .{ .v = 0.0001, .s = "0.0001" },   .{ .v = 0.00001, .s = "1e-05" }, .{ .v = -0.0, .s = "-0.0" },
        .{ .v = 0.1, .s = "0.1" },         .{ .v = -2.5e-5, .s = "-2.5e-05" }, .{ .v = 0.30000000000000004, .s = "0.30000000000000004" },
        .{ .v = 5e-324, .s = "5e-324" },   .{ .v = 1.7976931348623157e308, .s = "1.7976931348623157e+308" },
        .{ .v = 123.456, .s = "123.456" }, .{ .v = 0.2, .s = "0.2" },       .{ .v = 0.99, .s = "0.99" },
        .{ .v = 1234567890123456.7, .s = "1234567890123456.8" },
    };
    for (cases) |c| {
        var buf: [40]u8 = undefined;
        try std.testing.expectEqualStrings(c.s, format_python_float(c.v, &buf));
    }
}

test "canonical json" {
    var out: [4096]u8 = undefined;
    try std.testing.expectEqualStrings("{\"a\":{\"z\":1,\"y\":2},\"b\":[1,1.0,100000.0,0],\"c\":\"/x éé\"}", try canon(" { \"b\" : [1, 1.0, 1e5, -0], \"a\": {\"z\":1, \"y\":2}, \"c\": \"\\/x é\\u00e9\" } ", .top_level, &out));
    try std.testing.expectEqualStrings("{\"a\":{\"y\":2,\"z\":1}}", try canon("{\"a\":{\"z\":1,\"y\":2}}", .recursive, &out));
    try std.testing.expectEqualStrings("{\"b\":1,\"a\":3}", try canon("{\"b\":1,\"a\":2,\"a\":3}", .none, &out));
    try std.testing.expectEqualStrings("{\"B\":1,\"_\":2,\"a\":3,\"é\":4}", try canon("{\"é\":4,\"a\":3,\"_\":2,\"B\":1}", .recursive, &out));
    try std.testing.expectEqualStrings("\"\\u0007\\u001b\\n\\\"\x7f😀\"", try canon("\"\\u0007\\u001B\\n\\\"\x7f\\ud83d\\ude00\"", .none, &out));
    try std.testing.expectEqualStrings("[]", try canon("[ ]", .none, &out));
    try std.testing.expectEqualStrings("{}", try canon("{ }", .none, &out));
    try std.testing.expectError(error.InvalidJson, canon("{\"a\":1", .none, &out));
    try std.testing.expectError(error.InvalidJson, canon("{\"a\":1,}", .none, &out));
    try std.testing.expectError(error.InvalidJson, canon("[1}", .none, &out));
    try std.testing.expectError(error.InvalidJson, canon("01", .none, &out));
    try std.testing.expectError(error.InvalidJson, canon("{\"a\":1} x", .none, &out));
    var deep: [400]u8 = undefined;
    @memset(deep[0..200], '[');
    @memset(deep[200..], ']');
    try std.testing.expectError(error.TooDeep, canon(&deep, .none, &out));
    var small: [4]u8 = undefined;
    try std.testing.expectError(error.OutputFull, canon("[1,2,3]", .none, &small));
}

test "truthiness" {
    try std.testing.expect(!json_truthy("null"));
    try std.testing.expect(!json_truthy(" {} "));
    try std.testing.expect(!json_truthy("[ ]"));
    try std.testing.expect(!json_truthy("\"\""));
    try std.testing.expect(!json_truthy("0"));
    try std.testing.expect(!json_truthy("0.0"));
    try std.testing.expect(json_truthy("{\"a\":1}"));
    try std.testing.expect(json_truthy("\"x\""));
}
