//! Hand-written lexer for Bob `.pipe` scripts.
//!
//! A port of Bob's lexer (`src/lang.rt`): `#` comments, both quote styles,
//! numbers that greedily eat digits and dots, bracket tracking so newlines
//! inside `()` `[]` `{}` are plain whitespace, `;` as a statement separator at
//! depth 0, and Bob's line-joining pass (a newline is dropped when the next
//! token is `|` or the previous one is `| + - * / =`).
//!
//! The joined token stream has no newline tokens: a statement-separating
//! newline is carried as [`Token::nl_before`] on the token that follows it,
//! which is exactly equivalent to Bob's `Tok::Nl` after joining.

use std::fmt;

/// A byte range in the source plus the 1-based line and column where it starts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub line: u32,
    pub col: u32,
}

impl Span {
    pub fn new(start: usize, end: usize, line: u32, col: u32) -> Self {
        Self { start, end, line, col }
    }

    /// Extend this span to the end of `other`.
    pub fn to(self, other: Span) -> Span {
        Span { start: self.start, end: other.end, line: self.line, col: self.col }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum TokenKind {
    Ident(String),
    Number(f64),
    Str(String),
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Comma,
    Pipe,
    Equals,
    Colon,
    Dot,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    FloorDiv,
    Pow,
    EqEq,
    NotEq,
    Lt,
    Gt,
    Le,
    Ge,
    Eof,
}

impl TokenKind {
    /// How Bob's error messages show a token.
    pub fn describe(&self) -> String {
        match self {
            TokenKind::Ident(name) => format!("'{name}'"),
            TokenKind::Number(n) => fmt_num(*n),
            TokenKind::Str(text) => format!("\"{text}\""),
            TokenKind::LParen => "'('".into(),
            TokenKind::RParen => "')'".into(),
            TokenKind::LBracket => "'['".into(),
            TokenKind::RBracket => "']'".into(),
            TokenKind::LBrace => "'{'".into(),
            TokenKind::RBrace => "'}'".into(),
            TokenKind::Comma => "','".into(),
            TokenKind::Pipe => "'|'".into(),
            TokenKind::Equals => "'='".into(),
            TokenKind::Colon => "':'".into(),
            TokenKind::Dot => "'.'".into(),
            TokenKind::Plus => "'+'".into(),
            TokenKind::Minus => "'-'".into(),
            TokenKind::Star => "'*'".into(),
            TokenKind::Slash => "'/'".into(),
            TokenKind::Percent => "'%'".into(),
            TokenKind::FloorDiv => "'//'".into(),
            TokenKind::Pow => "'**'".into(),
            TokenKind::EqEq => "'=='".into(),
            TokenKind::NotEq => "'!='".into(),
            TokenKind::Lt => "'<'".into(),
            TokenKind::Gt => "'>'".into(),
            TokenKind::Le => "'<='".into(),
            TokenKind::Ge => "'>='".into(),
            TokenKind::Eof => "end of script".into(),
        }
    }
}

/// Format a number the way Bob's `Real` does: whole numbers without `.0`.
pub fn fmt_num(v: f64) -> String {
    if v.is_finite() && v == v.floor() && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

#[derive(Clone, Debug)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
    /// A statement-separating newline (or `;`) was here after line joining.
    pub nl_before: bool,
}

impl Token {
    /// Whether Bob's line-joining keeps a newline after this token.
    fn is_continuation(&self) -> bool {
        matches!(
            self.kind,
            TokenKind::Pipe
                | TokenKind::Plus
                | TokenKind::Minus
                | TokenKind::Star
                | TokenKind::Slash
                | TokenKind::Equals
        )
    }
}

#[derive(Clone, Debug)]
pub struct LexError {
    pub message: String,
    pub span: Span,
}

impl fmt::Display for LexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}: {}", self.span.line, self.span.col, self.message)
    }
}

impl std::error::Error for LexError {}

/// Tokenize a whole script.
pub fn tokenize(source: &str) -> Result<Vec<Token>, LexError> {
    Lexer::new(source).run()
}

/// A token before line joining; `None` is a newline token (Bob's `Tok::Nl`).
struct RawToken {
    kind: Option<TokenKind>,
    span: Span,
}

struct Lexer<'a> {
    src: &'a str,
    b: &'a [u8],
    i: usize,
    line: u32,
    /// Byte offset where the current line starts, for columns.
    ls: usize,
    depth: i64,
    /// Just past the last non-space character: where the script ends.
    end: Span,
    out: Vec<RawToken>,
}

impl<'a> Lexer<'a> {
    fn new(source: &'a str) -> Self {
        Self {
            src: source,
            b: source.as_bytes(),
            i: 0,
            line: 1,
            ls: 0,
            depth: 0,
            end: Span { start: 0, end: 0, line: 1, col: 1 },
            out: Vec::new(),
        }
    }

    fn col(&self) -> u32 {
        (self.i - self.ls) as u32 + 1
    }

    fn here(&self) -> Span {
        Span { start: self.i, end: self.i, line: self.line, col: self.col() }
    }

    fn push(&mut self, kind: TokenKind, start: Span) {
        self.out.push(RawToken {
            kind: Some(kind),
            span: Span { start: start.start, end: self.i, line: start.line, col: start.col },
        });
    }

    fn push_nl(&mut self) {
        let span = self.here();
        self.out.push(RawToken { kind: None, span });
    }

    fn error(&self, message: impl Into<String>, span: Span) -> LexError {
        LexError { message: message.into(), span }
    }

    fn run(mut self) -> Result<Vec<Token>, LexError> {
        loop {
            let col = self.col();
            if self.i > 0 && self.i <= self.b.len() && self.b[self.i - 1] > b' ' {
                self.end = Span { start: self.i, end: self.i, line: self.line, col };
            }
            if self.i >= self.b.len() {
                break;
            }
            let c = self.b[self.i];
            if c == b'#' {
                while self.i < self.b.len() && self.b[self.i] != b'\n' {
                    self.i += 1;
                }
                continue;
            }
            if c == b'\n' {
                if self.depth <= 0 {
                    self.push_nl();
                }
                self.line += 1;
                self.i += 1;
                self.ls = self.i;
                continue;
            }
            if c == b' ' || c == b'\t' || c == b'\r' {
                self.i += 1;
                continue;
            }
            if c == b';' {
                if self.depth <= 0 {
                    self.push_nl();
                }
                self.i += 1;
                continue;
            }
            if c.is_ascii_digit() || (c == b'.' && self.i + 1 < self.b.len() && self.b[self.i + 1].is_ascii_digit()) {
                self.number()?;
                continue;
            }
            if c.is_ascii_alphabetic() || c == b'_' {
                let start = self.here();
                let s = self.i;
                while self.i < self.b.len()
                    && (self.b[self.i].is_ascii_alphanumeric() || self.b[self.i] == b'_')
                {
                    self.i += 1;
                }
                self.push(TokenKind::Ident(self.src[s..self.i].to_string()), start);
                continue;
            }
            if c == b'"' || c == b'\'' {
                self.string(c)?;
                continue;
            }
            // Two-character symbols first: // ** == != <= >=.
            if self.i + 1 < self.b.len() && self.b[self.i].is_ascii() && self.b[self.i + 1].is_ascii() {
                let two = &self.src[self.i..self.i + 2];
                let kind = match two {
                    "//" => Some(TokenKind::FloorDiv),
                    "**" => Some(TokenKind::Pow),
                    "==" => Some(TokenKind::EqEq),
                    "!=" => Some(TokenKind::NotEq),
                    "<=" => Some(TokenKind::Le),
                    ">=" => Some(TokenKind::Ge),
                    _ => None,
                };
                if let Some(kind) = kind {
                    let start = self.here();
                    self.i += 2;
                    self.push(kind, start);
                    continue;
                }
            }
            if c == b'(' || c == b'[' || c == b'{' {
                self.depth += 1;
            }
            if c == b')' || c == b']' || c == b'}' {
                self.depth -= 1;
            }
            let start = self.here();
            let kind = match c {
                b'+' => Some(TokenKind::Plus),
                b'-' => Some(TokenKind::Minus),
                b'*' => Some(TokenKind::Star),
                b'/' => Some(TokenKind::Slash),
                b'%' => Some(TokenKind::Percent),
                b'(' => Some(TokenKind::LParen),
                b')' => Some(TokenKind::RParen),
                b'[' => Some(TokenKind::LBracket),
                b']' => Some(TokenKind::RBracket),
                b'{' => Some(TokenKind::LBrace),
                b'}' => Some(TokenKind::RBrace),
                b',' => Some(TokenKind::Comma),
                b'=' => Some(TokenKind::Equals),
                b'|' => Some(TokenKind::Pipe),
                b':' => Some(TokenKind::Colon),
                b'<' => Some(TokenKind::Lt),
                b'>' => Some(TokenKind::Gt),
                b'.' => Some(TokenKind::Dot),
                _ => None,
            };
            match kind {
                Some(kind) => {
                    self.i += 1;
                    self.push(kind, start);
                }
                None => {
                    let ch = self.src[self.i..].chars().next().expect("not at end of input");
                    return Err(self.error(
                        format!("unexpected character '{ch}'"),
                        Span { start: self.i, end: self.i + ch.len_utf8(), line: self.line, col: start.col },
                    ));
                }
            }
        }
        let end = self.end;
        self.out.push(RawToken { kind: None, span: end });
        self.out.push(RawToken { kind: Some(TokenKind::Eof), span: end });
        Ok(join(self.out))
    }

    fn number(&mut self) -> Result<(), LexError> {
        let start = self.here();
        let s = self.i;
        while self.i < self.b.len() && (self.b[self.i].is_ascii_digit() || self.b[self.i] == b'.') {
            self.i += 1;
        }
        if self.i < self.b.len() && (self.b[self.i] == b'e' || self.b[self.i] == b'E') {
            let save = self.i;
            self.i += 1;
            if self.i < self.b.len() && (self.b[self.i] == b'-' || self.b[self.i] == b'+') {
                self.i += 1;
            }
            if self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
                    self.i += 1;
                }
            } else {
                self.i = save;
            }
        }
        let text = &self.src[s..self.i];
        match text.parse::<f64>() {
            Ok(value) => {
                self.push(TokenKind::Number(value), start);
                Ok(())
            }
            Err(_) => Err(self.error(
                format!("bad number '{text}'"),
                Span { start: s, end: self.i, line: start.line, col: start.col },
            )),
        }
    }

    fn string(&mut self, quote: u8) -> Result<(), LexError> {
        let start = self.here();
        self.i += 1; // opening quote
        let mut out = String::new();
        loop {
            if self.i >= self.b.len() {
                return Err(self.error("unterminated string", start));
            }
            let c = self.b[self.i];
            if c == quote {
                self.i += 1;
                break;
            }
            if c == b'\n' {
                self.line += 1;
                self.ls = self.i + 1;
                out.push('\n');
                self.i += 1;
                continue;
            }
            // Double-quoted strings keep bobeRS's C-style escapes; single-quoted
            // strings are raw, exactly as Bob reads both.
            if quote == b'"' && c == b'\\' {
                let esc = Span { start: self.i, end: self.i + 1, line: self.line, col: self.col() };
                self.i += 1;
                if self.i >= self.b.len() {
                    return Err(self.error("unterminated string", start));
                }
                let e = self.b[self.i];
                match e {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'n' => out.push('\n'),
                    b't' => out.push('\t'),
                    b'r' => out.push('\r'),
                    b'\n' => {
                        self.line += 1;
                        self.ls = self.i + 1;
                        out.push('\n');
                    }
                    _ => {
                        return Err(self.error(
                            format!("unknown escape '\\{}'", e as char),
                            Span { end: self.i + 1, ..esc },
                        ));
                    }
                }
                self.i += 1;
                continue;
            }
            let ch = self.src[self.i..].chars().next().expect("not at end of input");
            out.push(ch);
            self.i += ch.len_utf8();
        }
        self.push(TokenKind::Str(out), start);
        Ok(())
    }
}

/// Bob's line joining: collapse runs of newlines, drop the run when the next
/// token is `|` or the last kept token is `| + - * / =`, keep one otherwise.
fn join(raw: Vec<RawToken>) -> Vec<Token> {
    let mut out: Vec<Token> = Vec::new();
    let mut pending_nl = false;
    for token in raw {
        let Some(kind) = token.kind else {
            pending_nl = true;
            continue;
        };
        let mut nl_before = false;
        if pending_nl {
            pending_nl = false;
            let next_pipe = matches!(kind, TokenKind::Pipe);
            let prev_cont = match out.last() {
                Some(prev) => prev.is_continuation(),
                None => true,
            };
            nl_before = !(next_pipe || prev_cont);
        }
        out.push(Token { kind, span: token.span, nl_before });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(tokens: &[Token]) -> Vec<TokenKind> {
        tokens.iter().map(|t| t.kind.clone()).collect()
    }

    #[test]
    fn lexes_assignments_comments_and_strings() {
        let src = "# a comment\nw = 1.25\nname = \"mug\\nhandle\"\n";
        let tokens = tokenize(src).unwrap();
        assert_eq!(
            kinds(&tokens),
            vec![
                TokenKind::Ident("w".into()),
                TokenKind::Equals,
                TokenKind::Number(1.25),
                TokenKind::Ident("name".into()),
                TokenKind::Equals,
                TokenKind::Str("mug\nhandle".into()),
                TokenKind::Eof,
            ]
        );
        assert_eq!((tokens[0].span.line, tokens[0].span.col), (2, 1));
        assert_eq!((tokens[1].span.line, tokens[1].span.col), (2, 3));
        assert_eq!((tokens[3].span.line, tokens[3].span.col), (3, 1));
    }

    #[test]
    fn lexes_numbers_with_fraction_and_exponent() {
        let tokens = tokenize("1 2.5 3e2 4.5e-1").unwrap();
        assert_eq!(
            kinds(&tokens),
            vec![
                TokenKind::Number(1.0),
                TokenKind::Number(2.5),
                TokenKind::Number(300.0),
                TokenKind::Number(0.45),
                TokenKind::Eof,
            ]
        );
    }

    #[test]
    fn reports_line_and_column() {
        let err = tokenize("box(1, @)").unwrap_err();
        assert_eq!((err.span.line, err.span.col), (1, 8));
        assert!(err.to_string().starts_with("1:8: unexpected character"), "{err}");
    }

    #[test]
    fn reports_unterminated_string() {
        let err = tokenize("a = \"oops").unwrap_err();
        assert_eq!((err.span.line, err.span.col), (1, 5));
        assert!(err.to_string().contains("unterminated string"), "{err}");
    }

    #[test]
    fn tracks_lines_across_multiline_input() {
        let tokens = tokenize("a = 1\n\nb = 2\n").unwrap();
        let b = tokens.iter().find(|t| matches!(&t.kind, TokenKind::Ident(n) if n == "b")).unwrap();
        assert_eq!((b.span.line, b.span.col), (3, 1));
    }

    #[test]
    fn marks_statement_newlines_after_joining() {
        let tokens = tokenize("a = 1\nb = 2\n").unwrap();
        let b = tokens.iter().find(|t| matches!(&t.kind, TokenKind::Ident(n) if n == "b")).unwrap();
        assert!(b.nl_before);
        let a = &tokens[0];
        assert!(!a.nl_before, "the file start is a continuation");
    }

    #[test]
    fn joins_lines_after_operators_and_before_pipes() {
        // `x =\n 5` continues, `5 +\n 2` continues, a line starting with `|` continues.
        let tokens = tokenize("x =\n 5 +\n 2\n  | move(1)\n").unwrap();
        assert_eq!(
            kinds(&tokens),
            vec![
                TokenKind::Ident("x".into()),
                TokenKind::Equals,
                TokenKind::Number(5.0),
                TokenKind::Plus,
                TokenKind::Number(2.0),
                TokenKind::Pipe,
                TokenKind::Ident("move".into()),
                TokenKind::LParen,
                TokenKind::Number(1.0),
                TokenKind::RParen,
                TokenKind::Eof,
            ]
        );
    }

    #[test]
    fn keeps_newlines_where_bob_does_not_continue() {
        let last = |src: &str| {
            let tokens = tokenize(src).unwrap();
            tokens[tokens.len() - 2].nl_before
        };
        // `and`, a comma and a comparison do not continue a line; `%` and `**` do not either.
        for src in ["a and\nb", "a,\nb", "a ==\nb", "a %\nb", "a **\nb"] {
            assert!(last(src), "expected a kept newline in {src:?}");
        }
        // The one-character symbols do continue.
        for src in ["a +\nb", "a -\nb", "a *\nb", "a /\nb", "a |\nf", "a =\nb"] {
            assert!(!last(src), "expected a joined line in {src:?}");
        }
    }

    #[test]
    fn newlines_inside_brackets_are_whitespace() {
        let tokens = tokenize("f(1,\n2)\ng = [\n1,\n2\n]\n").unwrap();
        let g = tokens.iter().find(|t| matches!(&t.kind, TokenKind::Ident(n) if n == "g")).unwrap();
        assert!(g.nl_before);
        assert!(tokens.iter().filter(|t| t.nl_before).count() == 2, "only the two statement breaks");
    }

    #[test]
    fn semicolons_separate_statements_at_depth_zero() {
        let tokens = tokenize("a = 1; b = 2").unwrap();
        let b = tokens.iter().find(|t| matches!(&t.kind, TokenKind::Ident(n) if n == "b")).unwrap();
        assert!(b.nl_before);
        // Inside brackets `;` is whitespace.
        let tokens = tokenize("f(1; 2)").unwrap();
        let body = &tokens[..tokens.len() - 1];
        assert!(body.iter().all(|t| !t.nl_before), "{body:?}");
    }

    #[test]
    fn lexes_both_quote_styles() {
        let tokens = tokenize("'raw \\n stays'\n\"escaped \\n\"\n").unwrap();
        assert_eq!(tokens[0].kind, TokenKind::Str("raw \\n stays".into()));
        assert_eq!(tokens[1].kind, TokenKind::Str("escaped \n".into()));
    }

    #[test]
    fn lexes_the_operator_set() {
        let tokens = tokenize("// ** == != <= >= < > % : . { }").unwrap();
        assert_eq!(
            kinds(&tokens),
            vec![
                TokenKind::FloorDiv,
                TokenKind::Pow,
                TokenKind::EqEq,
                TokenKind::NotEq,
                TokenKind::Le,
                TokenKind::Ge,
                TokenKind::Lt,
                TokenKind::Gt,
                TokenKind::Percent,
                TokenKind::Colon,
                TokenKind::Dot,
                TokenKind::LBrace,
                TokenKind::RBrace,
                TokenKind::Eof,
            ]
        );
    }

    #[test]
    fn rejects_a_bad_number() {
        let err = tokenize("a = 1.2.3").unwrap_err();
        assert!(err.to_string().contains("bad number '1.2.3'"), "{err}");
    }
}
