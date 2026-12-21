//! Abstract syntax tree for the Bob subset.
//!
//! The shape follows Bob's own `Expr`/`Stmt` (see `bobe-rs-research/language.md`):
//! statements are assignments, `def`s and expressions; parentheses are
//! overloaded (`()` empty list, `(a)` grouping, `(a, b)` list) and a pipe is a
//! chain of calls with the left-hand side as argument 0.

use crate::lexer::Span;

#[derive(Clone, Debug)]
pub struct Program {
    pub stmts: Vec<Stmt>,
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Assign { name: String, value: Expr, span: Span },
    Def { name: String, params: Vec<Param>, body: Expr, span: Span },
    Expr(Expr),
}

#[derive(Clone, Debug)]
pub struct Param {
    pub name: String,
    pub default: Option<Expr>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub enum Expr {
    Number(f64),
    Str(String),
    Bool(bool),
    /// `[a, b]` (also `()` and `(a, b)`: Bob has one list type).
    List(Vec<Expr>),
    /// `(a, b)` - kept apart from [`Expr::List`] because bobeRS values do.
    Tuple(Vec<Expr>),
    Var { name: String, span: Span },
    Call(Call),
    /// `first | op(...) | op(...)`
    Pipe { first: Box<Expr>, rest: Vec<Call> },
    Unary { op: UnOp, expr: Box<Expr>, span: Span },
    Binary { op: BinOp, lhs: Box<Expr>, rhs: Box<Expr>, span: Span },
    /// `a[i]`
    Index { base: Box<Expr>, index: Box<Expr>, span: Span },
    /// `then if cond else other`
    Cond { then_expr: Box<Expr>, cond: Box<Expr>, else_expr: Box<Expr>, span: Span },
    /// `[body for x in xs if cond for y in ys]`
    Comp { body: Box<Expr>, clauses: Vec<CompClause>, span: Span },
}

impl Expr {
    /// Best-effort source span, for error attribution.
    pub fn span(&self) -> Span {
        match self {
            Expr::Var { span, .. }
            | Expr::Unary { span, .. }
            | Expr::Binary { span, .. }
            | Expr::Index { span, .. }
            | Expr::Cond { span, .. }
            | Expr::Comp { span, .. } => *span,
            Expr::Call(Call { span, .. }) => *span,
            Expr::Pipe { rest, .. } => rest.last().map(|call| call.span).unwrap_or_default(),
            Expr::Number(_) | Expr::Str(_) | Expr::Bool(_) | Expr::List(_) | Expr::Tuple(_) => {
                Span::default()
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct CompClause {
    pub vars: Vec<String>,
    pub iter: Expr,
    pub filter: Option<Expr>,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Pos,
    Not,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

impl BinOp {
    pub fn name(self) -> &'static str {
        match self {
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::FloorDiv => "//",
            BinOp::Mod => "%",
            BinOp::Pow => "**",
            BinOp::Eq => "==",
            BinOp::Ne => "!=",
            BinOp::Lt => "<",
            BinOp::Le => "<=",
            BinOp::Gt => ">",
            BinOp::Ge => ">=",
            BinOp::And => "and",
            BinOp::Or => "or",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Call {
    pub name: String,
    pub args: Vec<Arg>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub enum Arg {
    Positional(Expr),
    Named { name: String, value: Expr, span: Span },
}
