//! Recursive-descent parser for Bob `.pipe` scripts.
//!
//! A port of the parser in Bob's `src/lang.rt`, with the exact precedence
//! ladder (lowest to highest):
//!
//! ```text
//! expr    := cond ('|' IDENT [call_args])*
//! cond    := or_expr ['if' or_expr 'else' cond]
//! or_expr := and_expr ('or' and_expr)*
//! and_expr:= not_expr ('and' not_expr)*
//! not_expr:= 'not' not_expr | cmp
//! cmp     := sum [('==' | '!=' | '<' | '>' | '<=' | '>=') sum]
//! sum     := term (('+' | '-') term)*
//! term    := unary (('*' | '/' | '//' | '%') unary)*
//! unary   := ('-' | '+') unary | power
//! power   := postfix ['**' unary]
//! postfix := atom ('[' expr ']')*
//! atom    := NUMBER | STRING | IDENT [call_args]
//!          | '(' [expr (',' [expr (',' expr)* [',']])] ')'
//!          | '[' ']'
//!          | '[' expr (',' expr)* [','] ']'
//!          | '[' expr comp_clause+ ']'
//! comp_clause := 'for' vars 'in' or_expr ['if' or_expr]
//! ```
//!
//! Statements are separated by newlines (or `;`); the lexer's line joining has
//! already dropped newlines after `| + - * / =` and before `|`. A nesting depth
//! over 200 is refused with `recursion too deep` instead of overflowing the
//! stack, exactly as Bob does.

use std::fmt;

use crate::ast::*;
use crate::lexer::{Span, Token, TokenKind};

#[derive(Clone, Debug)]
pub struct ParseError {
    pub message: String,
    pub span: Span,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}: {}", self.span.line, self.span.col, self.message)
    }
}

impl std::error::Error for ParseError {}

/// Parse a token stream into a [`Program`].
///
/// The depth guard allows 200 nested expressions; a native recursive parser
/// needs more stack than a default thread has to reach it in debug builds, so
/// parsing runs on a thread with a generous stack and the guard decides when a
/// script is too deep.
pub fn parse_program(tokens: &[Token]) -> Result<Program, ParseError> {
    const PARSE_STACK: usize = 16 * 1024 * 1024;
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("bobers parse".into())
            .stack_size(PARSE_STACK)
            .spawn_scoped(scope, || parse_on_this_thread(tokens))
            .expect("spawn the parser thread")
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}

fn parse_on_this_thread(tokens: &[Token]) -> Result<Program, ParseError> {
    let toks = expand_layout(tokens);
    let mut parser = Parser { toks, pos: 0, depth: 0, prev: Span::default(), open: Vec::new() };
    parser.program()
}

/// The token stream Bob's parser sees: newline tokens (carried as
/// [`Token::nl_before`]) re-inserted in front of the tokens they precede.
#[derive(Clone, Debug)]
enum Piece {
    Nl(Span),
    Tok(TokenKind, Span),
}

fn expand_layout(tokens: &[Token]) -> Vec<Piece> {
    let mut out = Vec::with_capacity(tokens.len() + 8);
    for token in tokens {
        if token.nl_before {
            out.push(Piece::Nl(token.span));
        }
        out.push(Piece::Tok(token.kind.clone(), token.span));
    }
    if out.is_empty() {
        out.push(Piece::Tok(TokenKind::Eof, Span::default()));
    }
    out
}

impl Piece {
    fn span(&self) -> Span {
        match self {
            Piece::Nl(span) | Piece::Tok(_, span) => *span,
        }
    }

    fn describe(&self) -> String {
        match self {
            Piece::Nl(_) => "end of line".to_string(),
            Piece::Tok(kind, _) => kind.describe(),
        }
    }
}

/// Maximum expression nesting before the parser gives up, as in Bob.
const MAX_DEPTH: usize = 200;

struct Parser {
    toks: Vec<Piece>,
    pos: usize,
    depth: usize,
    /// Span of the last consumed token.
    prev: Span,
    /// Brackets consumed but not yet closed, outermost first.
    open: Vec<(char, Span)>,
}

impl Parser {
    fn peek(&self) -> &Piece {
        &self.toks[self.pos.min(self.toks.len() - 1)]
    }

    fn peek_at(&self, n: usize) -> &Piece {
        &self.toks[(self.pos + n).min(self.toks.len() - 1)]
    }

    fn at(&self) -> Span {
        self.peek().span()
    }

    fn advance(&mut self) -> Piece {
        let piece = self.peek().clone();
        if self.pos < self.toks.len() - 1 {
            self.pos += 1;
        }
        if let Piece::Tok(kind, span) = &piece {
            self.prev = *span;
            match kind {
                TokenKind::LParen => self.open.push(('(', *span)),
                TokenKind::LBracket => self.open.push(('[', *span)),
                TokenKind::LBrace => self.open.push(('{', *span)),
                TokenKind::RParen | TokenKind::RBracket | TokenKind::RBrace => {
                    self.open.pop();
                }
                _ => {}
            }
        }
        piece
    }

    fn is_tok(&self, pred: impl Fn(&TokenKind) -> bool) -> bool {
        matches!(self.peek(), Piece::Tok(kind, _) if pred(kind))
    }

    fn is_id(&self, name: &str) -> bool {
        matches!(self.peek(), Piece::Tok(TokenKind::Ident(n), _) if n == name)
    }

    fn is_kind(&self, kind: &TokenKind) -> bool {
        matches!(self.peek(), Piece::Tok(k, _) if k == kind)
    }

    /// At the end of the script: the `Eof` piece, or the final newline just
    /// before it (Bob's lexer has always appended one).
    fn at_end_of_script(&self) -> bool {
        match self.peek() {
            Piece::Tok(TokenKind::Eof, _) => true,
            Piece::Nl(_) => matches!(self.peek_at(1), Piece::Tok(TokenKind::Eof, _)),
            _ => false,
        }
    }

    /// The error Bob's lexer reports for a bracket still open at the end of
    /// the script, when we are there.
    fn missing_close(&self, close: char) -> Option<ParseError> {
        if !self.at_end_of_script() {
            return None;
        }
        let (open, open_at) = *self.open.first()?;
        Some(self.error(
            format!(
                "expected `{close}`, found end of script (missing '{close}' for the '{open}' at line {} col {})",
                open_at.line, open_at.col
            ),
            self.at(),
        ))
    }

    fn enter(&mut self) -> Result<(), ParseError> {
        if self.depth > MAX_DEPTH {
            return Err(ParseError { message: "recursion too deep".into(), span: self.at() });
        }
        self.depth += 1;
        Ok(())
    }

    fn error(&self, message: impl Into<String>, span: Span) -> ParseError {
        ParseError { message: message.into(), span }
    }

    fn unexpected(&self) -> ParseError {
        self.error(format!("unexpected {}", self.peek().describe()), self.at())
    }

    /// `expect(b')')` in Bob: the message names the missing bracket and, at end
    /// of script, the outermost bracket still open.
    fn expect(
        &mut self,
        what: &str,
        close: char,
        pred: impl Fn(&TokenKind) -> bool,
    ) -> Result<Span, ParseError> {
        if self.is_tok(&pred) {
            let span = self.at();
            self.advance();
            return Ok(span);
        }
        if let Some(err) = self.missing_close(close) {
            return Err(err);
        }
        Err(self.error(
            format!("expected {what}, found {}", self.peek().describe()),
            self.at(),
        ))
    }

    fn expect_rparen(&mut self) -> Result<Span, ParseError> {
        self.expect("`)`", ')', |k| matches!(k, TokenKind::RParen))
    }

    fn expect_rbracket(&mut self) -> Result<Span, ParseError> {
        self.expect("`]`", ']', |k| matches!(k, TokenKind::RBracket))
    }

    fn expect_equals(&mut self) -> Result<Span, ParseError> {
        self.expect("`=`", '=', |k| matches!(k, TokenKind::Equals))
    }

    // ------------------------------------------------------------ statements

    fn program(&mut self) -> Result<Program, ParseError> {
        let mut stmts = Vec::new();
        loop {
            while matches!(self.peek(), Piece::Nl(_)) {
                self.advance();
            }
            if self.is_kind(&TokenKind::Eof) {
                break;
            }
            stmts.push(self.stmt()?);
            match self.peek() {
                Piece::Nl(_) | Piece::Tok(TokenKind::Eof, _) => {}
                _ => return Err(self.unexpected()),
            }
        }
        Ok(Program { stmts })
    }

    fn stmt(&mut self) -> Result<Stmt, ParseError> {
        let start = self.at();
        if self.is_id("def") {
            self.advance();
            let name_span = self.at();
            let name = match self.advance() {
                Piece::Tok(TokenKind::Ident(name), _) => name,
                other => {
                    return Err(self.error(
                        format!("expected a name after def, found {}", other.describe()),
                        name_span,
                    ));
                }
            };
            self.expect("`(`", '(', |k| matches!(k, TokenKind::LParen))?;
            let mut params = Vec::new();
            while !self.is_kind(&TokenKind::RParen) && !self.at_end_of_script() {
                let param_span = self.at();
                let param_name = match self.advance() {
                    Piece::Tok(TokenKind::Ident(name), _) => name,
                    other => {
                        return Err(self.error(
                            format!("bad parameter {}", other.describe()),
                            param_span,
                        ));
                    }
                };
                let default = if self.is_kind(&TokenKind::Equals) {
                    self.advance();
                    Some(self.expr()?)
                } else {
                    None
                };
                params.push(Param { name: param_name, default, span: param_span });
                if self.is_kind(&TokenKind::Comma) {
                    self.advance();
                }
            }
            self.expect_rparen()?;
            if self.is_kind(&TokenKind::Colon) {
                self.advance();
            } else {
                self.expect_equals()?;
            }
            let body = self.expr()?;
            return Ok(Stmt::Def { name, params, body, span: start.to(self.prev) });
        }
        if let Piece::Tok(TokenKind::Ident(name), _) = self.peek() {
            if matches!(self.peek_at(1), Piece::Tok(TokenKind::Equals, _)) {
                let name = name.clone();
                let name_span = self.at();
                self.advance();
                self.advance();
                let value = self.expr()?;
                return Ok(Stmt::Assign { name, value, span: name_span.to(self.prev) });
            }
        }
        Ok(Stmt::Expr(self.expr()?))
    }

    // ---------------------------------------------------------- expressions

    fn expr(&mut self) -> Result<Expr, ParseError> {
        self.enter()?;
        let result = self.expr_inner();
        self.depth -= 1;
        result
    }

    fn expr_inner(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.cond()?;
        if self.is_kind(&TokenKind::Pipe) {
            let mut rest = Vec::new();
            while self.is_kind(&TokenKind::Pipe) {
                self.advance();
                let at = self.at();
                let name = match self.advance() {
                    Piece::Tok(TokenKind::Ident(name), _) => name,
                    other => {
                        return Err(self.error(
                            format!("expected an operation name after `|`, found {}", other.describe()),
                            at,
                        ));
                    }
                };
                let args = if self.is_kind(&TokenKind::LParen) {
                    self.call_args()?
                } else {
                    Vec::new()
                };
                rest.push(Call { name, args, span: at });
            }
            lhs = Expr::Pipe { first: Box::new(lhs), rest };
        }
        Ok(lhs)
    }

    fn cond(&mut self) -> Result<Expr, ParseError> {
        let start = self.at();
        let then_expr = self.or_expr()?;
        if self.is_id("if") {
            self.advance();
            let cond = self.or_expr()?;
            if !self.is_id("else") {
                return Err(self.error("expected else", self.at()));
            }
            self.advance();
            self.enter()?;
            let else_expr = self.cond();
            self.depth -= 1;
            let else_expr = else_expr?;
            return Ok(Expr::Cond {
                then_expr: Box::new(then_expr),
                cond: Box::new(cond),
                else_expr: Box::new(else_expr),
                span: start.to(self.prev),
            });
        }
        Ok(then_expr)
    }

    fn or_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.at();
        let mut lhs = self.and_expr()?;
        while self.is_id("or") {
            self.advance();
            let rhs = self.and_expr()?;
            lhs = Expr::Binary {
                op: BinOp::Or,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span: start.to(self.prev),
            };
        }
        Ok(lhs)
    }

    fn and_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.at();
        let mut lhs = self.not_expr()?;
        while self.is_id("and") {
            self.advance();
            let rhs = self.not_expr()?;
            lhs = Expr::Binary {
                op: BinOp::And,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span: start.to(self.prev),
            };
        }
        Ok(lhs)
    }

    fn not_expr(&mut self) -> Result<Expr, ParseError> {
        if self.is_id("not") {
            let span = self.at();
            self.advance();
            self.enter()?;
            let expr = self.not_expr();
            self.depth -= 1;
            return Ok(Expr::Unary { op: UnOp::Not, expr: Box::new(expr?), span });
        }
        self.cmp()
    }

    fn cmp(&mut self) -> Result<Expr, ParseError> {
        let start = self.at();
        let lhs = self.sum()?;
        let op = match self.peek() {
            Piece::Tok(TokenKind::EqEq, _) => Some(BinOp::Eq),
            Piece::Tok(TokenKind::NotEq, _) => Some(BinOp::Ne),
            Piece::Tok(TokenKind::Lt, _) => Some(BinOp::Lt),
            Piece::Tok(TokenKind::Le, _) => Some(BinOp::Le),
            Piece::Tok(TokenKind::Gt, _) => Some(BinOp::Gt),
            Piece::Tok(TokenKind::Ge, _) => Some(BinOp::Ge),
            _ => None,
        };
        if let Some(op) = op {
            self.advance();
            let rhs = self.sum()?;
            return Ok(Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span: start.to(self.prev),
            });
        }
        Ok(lhs)
    }

    fn sum(&mut self) -> Result<Expr, ParseError> {
        let start = self.at();
        let mut lhs = self.term()?;
        loop {
            let op = match self.peek() {
                Piece::Tok(TokenKind::Plus, _) => BinOp::Add,
                Piece::Tok(TokenKind::Minus, _) => BinOp::Sub,
                _ => break,
            };
            self.advance();
            let rhs = self.term()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span: start.to(self.prev),
            };
        }
        Ok(lhs)
    }

    fn term(&mut self) -> Result<Expr, ParseError> {
        let start = self.at();
        let mut lhs = self.unary()?;
        loop {
            let op = match self.peek() {
                Piece::Tok(TokenKind::Star, _) => BinOp::Mul,
                Piece::Tok(TokenKind::Slash, _) => BinOp::Div,
                Piece::Tok(TokenKind::FloorDiv, _) => BinOp::FloorDiv,
                Piece::Tok(TokenKind::Percent, _) => BinOp::Mod,
                _ => break,
            };
            self.advance();
            let rhs = self.unary()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span: start.to(self.prev),
            };
        }
        Ok(lhs)
    }

    fn unary(&mut self) -> Result<Expr, ParseError> {
        if self.is_kind(&TokenKind::Minus) {
            let span = self.at();
            self.advance();
            self.enter()?;
            let expr = self.unary();
            self.depth -= 1;
            return Ok(Expr::Unary { op: UnOp::Neg, expr: Box::new(expr?), span });
        }
        if self.is_kind(&TokenKind::Plus) {
            let span = self.at();
            self.advance();
            self.enter()?;
            let expr = self.unary();
            self.depth -= 1;
            return Ok(Expr::Unary { op: UnOp::Pos, expr: Box::new(expr?), span });
        }
        self.power()
    }

    fn power(&mut self) -> Result<Expr, ParseError> {
        let start = self.at();
        let base = self.postfix()?;
        if self.is_kind(&TokenKind::Pow) {
            self.advance();
            self.enter()?;
            let exponent = self.unary();
            self.depth -= 1;
            return Ok(Expr::Binary {
                op: BinOp::Pow,
                lhs: Box::new(base),
                rhs: Box::new(exponent?),
                span: start.to(self.prev),
            });
        }
        Ok(base)
    }

    fn postfix(&mut self) -> Result<Expr, ParseError> {
        let mut base = self.atom()?;
        while self.is_kind(&TokenKind::LBracket) {
            let start = self.at();
            self.advance();
            let index = self.expr()?;
            self.expect_rbracket()?;
            base = Expr::Index {
                base: Box::new(base),
                index: Box::new(index),
                span: start.to(self.prev),
            };
        }
        Ok(base)
    }

    fn call_args(&mut self) -> Result<Vec<Arg>, ParseError> {
        self.expect("`(`", '(', |k| matches!(k, TokenKind::LParen))?;
        let mut args = Vec::new();
        while !self.is_kind(&TokenKind::RParen) && !self.at_end_of_script() {
            if let Piece::Tok(TokenKind::Ident(name), _) = self.peek() {
                if matches!(self.peek_at(1), Piece::Tok(TokenKind::Equals, _)) {
                    let name = name.clone();
                    let span = self.at();
                    self.advance();
                    self.advance();
                    let value = self.expr()?;
                    args.push(Arg::Named { name, value, span });
                    if self.is_kind(&TokenKind::Comma) {
                        self.advance();
                    }
                    continue;
                }
            }
            args.push(Arg::Positional(self.expr()?));
            if self.is_kind(&TokenKind::Comma) {
                self.advance();
            } else if !self.is_kind(&TokenKind::RParen) {
                if self.at_end_of_script() {
                    break;
                }
                return Err(self.error(
                    format!("expected ',' or ')' in call, found {}", self.peek().describe()),
                    self.at(),
                ));
            }
        }
        self.expect_rparen()?;
        Ok(args)
    }

    fn atom(&mut self) -> Result<Expr, ParseError> {
        let at = self.at();
        match self.advance() {
            Piece::Tok(TokenKind::Number(value), _) => Ok(Expr::Number(value)),
            Piece::Tok(TokenKind::Str(text), _) => Ok(Expr::Str(text)),
            Piece::Tok(TokenKind::Ident(name), span) => {
                if self.is_kind(&TokenKind::LParen) {
                    let args = self.call_args()?;
                    Ok(Expr::Call(Call { name, args, span }))
                } else if name == "true" {
                    Ok(Expr::Bool(true))
                } else if name == "false" {
                    Ok(Expr::Bool(false))
                } else {
                    Ok(Expr::Var { name, span })
                }
            }
            Piece::Tok(TokenKind::LParen, _) => {
                if self.is_kind(&TokenKind::RParen) {
                    self.advance();
                    return Ok(Expr::List(Vec::new()));
                }
                if let Some(err) = self.missing_close(')') {
                    return Err(err);
                }
                let first = self.expr()?;
                if self.is_kind(&TokenKind::RParen) {
                    self.advance();
                    return Ok(first);
                }
                let mut items = vec![first];
                while self.is_kind(&TokenKind::Comma) {
                    self.advance();
                    if self.is_kind(&TokenKind::RParen) {
                        break;
                    }
                    items.push(self.expr()?);
                }
                self.expect_rparen()?;
                Ok(Expr::Tuple(items))
            }
            Piece::Tok(TokenKind::LBracket, _) => {
                if self.is_kind(&TokenKind::RBracket) {
                    self.advance();
                    return Ok(Expr::List(Vec::new()));
                }
                if let Some(err) = self.missing_close(']') {
                    return Err(err);
                }
                let first = self.expr()?;
                if self.is_id("for") {
                    let mut clauses = Vec::new();
                    while self.is_id("for") {
                        let clause_span = self.at();
                        self.advance();
                        let mut vars = Vec::new();
                        let paren = self.is_kind(&TokenKind::LParen);
                        if paren {
                            self.advance();
                        }
                        loop {
                            let var_span = self.at();
                            match self.advance() {
                                Piece::Tok(TokenKind::Ident(name), _) => vars.push(name),
                                other => {
                                    return Err(self.error(
                                        format!("bad loop variable {}", other.describe()),
                                        var_span,
                                    ));
                                }
                            }
                            // A trailing comma may end the list in brackets: for (x, z,) in ...
                            if !self.is_kind(&TokenKind::Comma) {
                                break;
                            }
                            self.advance();
                            if paren && self.is_kind(&TokenKind::RParen) {
                                break;
                            }
                        }
                        if paren {
                            self.expect_rparen()?;
                        }
                        if !self.is_id("in") {
                            return Err(self.error("expected 'in'", self.at()));
                        }
                        self.advance();
                        let iter = self.or_expr()?;
                        let filter = if self.is_id("if") {
                            self.advance();
                            Some(self.or_expr()?)
                        } else {
                            None
                        };
                        clauses.push(CompClause { vars, iter, filter, span: clause_span });
                    }
                    self.expect_rbracket()?;
                    return Ok(Expr::Comp { body: Box::new(first), clauses, span: at.to(self.prev) });
                }
                let mut items = vec![first];
                while self.is_kind(&TokenKind::Comma) {
                    self.advance();
                    if self.is_kind(&TokenKind::RBracket) {
                        break;
                    }
                    items.push(self.expr()?);
                }
                self.expect_rbracket()?;
                Ok(Expr::List(items))
            }
            other => Err(self.error(
                format!("expected an expression, found {}", other.describe()),
                at,
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lexer::tokenize;

    fn parse(src: &str) -> Result<Program, ParseError> {
        parse_program(&tokenize(src).unwrap())
    }

    fn value(src: &str) -> Expr {
        match parse(&format!("v = {src}")).unwrap().stmts.pop().unwrap() {
            Stmt::Assign { value, .. } => value,
            other => panic!("expected assignment, got {other:?}"),
        }
    }

    #[test]
    fn parses_assignment_and_pipe_chain() {
        let program = parse("w = 1.2\nbox(w, 2, 3) | move(0, 0, 1)").unwrap();
        assert_eq!(program.stmts.len(), 2);
        assert!(matches!(&program.stmts[0], Stmt::Assign { name, .. } if name == "w"));
        let Stmt::Expr(Expr::Pipe { rest, .. }) = &program.stmts[1] else {
            panic!("expected pipe chain, got {:?}", program.stmts[1]);
        };
        assert_eq!(rest.len(), 1);
        assert_eq!(rest[0].name, "move");
    }

    #[test]
    fn parses_named_args_lists_and_tuples() {
        let program = parse("p = [(0, 0), (0.4, 0.5)]\nm = revolve(p, segs=16)").unwrap();
        let Stmt::Assign { value, .. } = &program.stmts[0] else { panic!() };
        let Expr::List(items) = value else { panic!("expected list") };
        assert_eq!(items.len(), 2);
        assert!(matches!(&items[0], Expr::Tuple(t) if t.len() == 2));

        let Stmt::Assign { value: Expr::Call(call), .. } = &program.stmts[1] else { panic!() };
        assert_eq!(call.name, "revolve");
        assert!(matches!(&call.args[1], Arg::Named { name, .. } if name == "segs"));
    }

    #[test]
    fn parses_nested_shape_in_operation() {
        let program = parse("box(1,1,1) | add(cyl(0.2, 1, segs=8))").unwrap();
        let Stmt::Expr(Expr::Pipe { rest, .. }) = &program.stmts[0] else { panic!() };
        let Arg::Positional(Expr::Call(inner)) = &rest[0].args[0] else { panic!() };
        assert_eq!(inner.name, "cyl");
    }

    #[test]
    fn parses_arithmetic_with_precedence() {
        let program = parse("w = 1 + 2 * 3").unwrap();
        let Stmt::Assign { value, .. } = &program.stmts[0] else { panic!() };
        let Expr::Binary { op: BinOp::Add, rhs, .. } = value else { panic!() };
        assert!(matches!(**rhs, Expr::Binary { op: BinOp::Mul, .. }));
    }

    #[test]
    fn parses_bools_and_strings() {
        let program = parse("a = true\nb = false\nc = \"#ff0000\"").unwrap();
        assert_eq!(program.stmts.len(), 3);
        assert!(matches!(&program.stmts[0], Stmt::Assign { value: Expr::Bool(true), .. }));
        assert!(matches!(&program.stmts[2], Stmt::Assign { value: Expr::Str(s), .. } if s == "#ff0000"));
    }

    #[test]
    fn reports_error_with_line_and_column() {
        let err = parse("box(1,, 2)").unwrap_err();
        assert_eq!((err.span.line, err.span.col), (1, 7));
        assert!(err.to_string().starts_with("1:7: expected an expression"), "{err}");
    }

    #[test]
    fn reports_missing_paren() {
        let err = parse("box(1, 2").unwrap_err();
        assert!(err.message.contains("expected `)`"), "{err}");
        assert!(err.message.contains("missing ')' for the '(' at line 1 col 4"), "{err}");
    }

    #[test]
    fn reports_pipe_without_operation() {
        let err = parse("box(1,1,1) | 3").unwrap_err();
        assert!(err.message.contains("expected an operation name"), "{err}");
    }

    // ------------------------------------------------------------ T1 tests

    #[test]
    fn statements_are_separated_by_newlines() {
        assert_eq!(parse("a = 1\nb = 2").unwrap().stmts.len(), 2);
        // Two expressions on one line are not two statements.
        let err = parse("a = 1 2").unwrap_err();
        assert!(err.message.contains("unexpected 2"), "{err}");
        // Semicolons separate too.
        assert_eq!(parse("a = 1; b = 2").unwrap().stmts.len(), 2);
    }

    #[test]
    fn line_joining_continues_after_operators_and_before_pipes() {
        let program = parse("a = 1 +\n2\nb = box(1)\n  | move(1)").unwrap();
        assert_eq!(program.stmts.len(), 2);
        assert!(matches!(&program.stmts[0], Stmt::Assign { value: Expr::Binary { op: BinOp::Add, .. }, .. }));
        assert!(matches!(&program.stmts[1], Stmt::Assign { value: Expr::Pipe { .. }, .. }));

        // A line starting with `-` is a new statement: `a = 1` then `-2`.
        let program = parse("a = 1\n-2").unwrap();
        assert_eq!(program.stmts.len(), 2);
        assert!(matches!(&program.stmts[1], Stmt::Expr(Expr::Unary { op: UnOp::Neg, .. })));
    }

    #[test]
    fn parses_list_and_tuple_literals() {
        assert!(matches!(value("[]"), Expr::List(items) if items.is_empty()));
        assert!(matches!(value("()"), Expr::List(items) if items.is_empty()));
        assert!(matches!(value("[1, 2, 3]"), Expr::List(items) if items.len() == 3));
        assert!(matches!(value("[1, 2,]"), Expr::List(items) if items.len() == 2));
        // `(a)` is grouping: the parentheses vanish.
        assert!(matches!(value("(1)"), Expr::Number(n) if n == 1.0));
        assert!(matches!(value("(1,)"), Expr::Tuple(items) if items.len() == 1));
        assert!(matches!(value("(1, 2)"), Expr::Tuple(items) if items.len() == 2));
        // Newlines inside brackets are whitespace.
        assert!(matches!(value("[\n1,\n2\n]"), Expr::List(items) if items.len() == 2));
    }

    #[test]
    fn parses_index_postfix_chains() {
        let Expr::Index { base, index, .. } = value("a[0][1]") else { panic!() };
        assert!(matches!(*index, Expr::Number(n) if n == 1.0));
        assert!(matches!(*base, Expr::Index { .. }));
    }

    #[test]
    fn parses_unary_and_power_binding() {
        // -2**2 = -(2**2), and ** is right associative.
        let Expr::Unary { op: UnOp::Neg, expr, .. } = value("-2 ** 2") else { panic!() };
        assert!(matches!(*expr, Expr::Binary { op: BinOp::Pow, .. }));
        let Expr::Binary { op: BinOp::Pow, rhs, .. } = value("2 ** 3 ** 2") else { panic!() };
        assert!(matches!(*rhs, Expr::Binary { op: BinOp::Pow, .. }));
        // 2**-2 is legal.
        assert!(matches!(value("2 ** -2"), Expr::Binary { op: BinOp::Pow, .. }));
        assert!(matches!(value("+3"), Expr::Unary { op: UnOp::Pos, .. }));
    }

    #[test]
    fn parses_all_binary_operators() {
        for (src, op) in [
            ("1 + 2", BinOp::Add),
            ("1 - 2", BinOp::Sub),
            ("1 * 2", BinOp::Mul),
            ("1 / 2", BinOp::Div),
            ("1 // 2", BinOp::FloorDiv),
            ("1 % 2", BinOp::Mod),
            ("1 ** 2", BinOp::Pow),
            ("1 == 2", BinOp::Eq),
            ("1 != 2", BinOp::Ne),
            ("1 < 2", BinOp::Lt),
            ("1 <= 2", BinOp::Le),
            ("1 > 2", BinOp::Gt),
            ("1 >= 2", BinOp::Ge),
            ("1 and 2", BinOp::And),
            ("1 or 2", BinOp::Or),
        ] {
            assert!(matches!(value(src), Expr::Binary { op: got, .. } if got == op), "{src}");
        }
    }

    #[test]
    fn comparisons_do_not_chain() {
        let err = parse("a = 1 < 2 < 3").unwrap_err();
        assert!(err.message.contains("unexpected '<'"), "{err}");
    }

    #[test]
    fn not_binds_looser_than_comparison() {
        let Expr::Unary { op: UnOp::Not, expr, .. } = value("not a == b") else { panic!() };
        assert!(matches!(*expr, Expr::Binary { op: BinOp::Eq, .. }));
        // and/or are looser than not.
        let Expr::Binary { op: BinOp::And, lhs, .. } = value("not a and b") else { panic!() };
        assert!(matches!(*lhs, Expr::Unary { op: UnOp::Not, .. }));
    }

    #[test]
    fn parses_ternary_right_associatively() {
        let Expr::Cond { cond, else_expr, .. } = value("1 if a else 2 if b else 3") else { panic!() };
        assert!(matches!(*cond, Expr::Var { .. }));
        assert!(matches!(*else_expr, Expr::Cond { .. }));
        let err = parse("a = 1 if 2").unwrap_err();
        assert!(err.message.contains("expected else"), "{err}");
    }

    #[test]
    fn pipe_is_lowest_precedence_and_desugars() {
        // a + b | f() is f(a + b): the pipe takes the whole sum.
        let Expr::Pipe { first, rest } = value("a + b | f(1)") else { panic!() };
        assert!(matches!(*first, Expr::Binary { op: BinOp::Add, .. }));
        assert_eq!(rest.len(), 1);
        // Nothing may follow a pipe at a tighter precedence.
        let err = parse("a = b | f() + 1").unwrap_err();
        assert!(err.message.contains("unexpected '+'"), "{err}");
        // A pipe op may omit its parentheses.
        let Expr::Pipe { rest, .. } = value("m | move") else { panic!() };
        assert_eq!(rest[0].name, "move");
        assert!(rest[0].args.is_empty());
    }

    #[test]
    fn pipe_takes_the_ternary_too() {
        let Expr::Pipe { first, .. } = value("a if c else b | f()") else { panic!() };
        assert!(matches!(*first, Expr::Cond { .. }));
    }

    // ------------------------------------------------------------ T2 tests

    #[test]
    fn parses_defs_with_defaults_and_both_body_forms() {
        let program = parse("def f(a, b=1) = a + b\ndef g(x): x * 2\ndef h(a b) = a").unwrap();
        assert_eq!(program.stmts.len(), 3);
        let Stmt::Def { name, params, .. } = &program.stmts[0] else { panic!() };
        assert_eq!(name, "f");
        assert_eq!(params.len(), 2);
        assert!(params[1].default.is_some());
        let Stmt::Def { name, params, .. } = &program.stmts[2] else { panic!() };
        assert_eq!(name, "h");
        assert_eq!(params.len(), 2, "commas between def params are optional");
    }

    #[test]
    fn def_defaults_can_use_earlier_params_at_parse_time() {
        let program = parse("def post(r, h=r * 4) = r * h").unwrap();
        let Stmt::Def { params, .. } = &program.stmts[0] else { panic!() };
        assert!(matches!(&params[1].default, Some(Expr::Binary { .. })));
    }

    #[test]
    fn reports_bad_defs() {
        let err = parse("def (x) = 1").unwrap_err();
        assert!(err.message.contains("expected a name after def"), "{err}");
        let err = parse("def f(1) = 1").unwrap_err();
        assert!(err.message.contains("bad parameter"), "{err}");
    }

    #[test]
    fn parses_comprehensions() {
        let Expr::Comp { clauses, .. } = value("[x for x in xs]") else { panic!() };
        assert_eq!(clauses.len(), 1);
        assert_eq!(clauses[0].vars, vec!["x"]);
        assert!(clauses[0].filter.is_none());

        let Expr::Comp { clauses, .. } = value("[x for x in xs if x > 0]") else { panic!() };
        assert!(clauses[0].filter.is_some());

        let Expr::Comp { clauses, .. } = value("[e for x in A for y in B]") else { panic!() };
        assert_eq!(clauses.len(), 2);

        // Tuple variables, parenthesized or not.
        for src in ["[a + b for a, b in ps]", "[a + b for (a, b) in ps]", "[a + b for (a, b,) in ps]"] {
            let Expr::Comp { clauses, .. } = value(src) else { panic!("{src}") };
            assert_eq!(clauses[0].vars, vec!["a", "b"], "{src}");
        }
    }

    #[test]
    fn reports_bad_comprehensions() {
        let err = parse("a = [x for 1 in y]").unwrap_err();
        assert!(err.message.contains("bad loop variable"), "{err}");
        let err = parse("a = [x for x y]").unwrap_err();
        assert!(err.message.contains("expected 'in'"), "{err}");
    }

    #[test]
    fn comprehension_iterable_stops_at_or_expr() {
        // `for x in a if c` is a filter, never a ternary: the iterable is or_expr.
        let Expr::Comp { clauses, .. } = value("[x for x in a if c]") else { panic!() };
        assert!(clauses[0].filter.is_some());
        // A ternary iterable needs parentheses.
        let Expr::Comp { clauses, .. } = value("[x for x in (a if c else b)]") else { panic!() };
        assert!(clauses[0].filter.is_none());
    }

    #[test]
    fn depth_guard_refuses_deep_nesting() {
        let src = format!("a = {}1{}", "(".repeat(300), ")".repeat(300));
        let err = parse(&src).unwrap_err();
        assert!(err.message.contains("recursion too deep"), "{err}");
        // A long flat chain is fine.
        let src = format!("a = {}", vec!["1"; 1000].join(" + "));
        assert!(parse(&src).is_ok());
    }

    #[test]
    fn rejects_reserved_symbols_the_parser_never_uses() {
        for src in ["a = {1}", "a = b.c", "a = b: c"] {
            assert!(parse(src).is_err(), "{src} should not parse");
        }
    }

    #[test]
    fn def_and_comprehension_errors_name_the_line() {
        let err = parse("x = 1\ndef f(1) = 2").unwrap_err();
        assert_eq!(err.span.line, 2, "{err}");
    }
}
