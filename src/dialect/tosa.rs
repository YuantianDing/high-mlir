//! `tosa` dialect: the Tensor Operator Set Architecture, whole-tensor
//! operators for neural networks.
//!
//! Each operation is built by the function of its name (`tosa::add`,
//! `tosa::conv2d`, `tosa::reduce_sum`, ...), with a `try_` variant returning
//! a [`TypeError`], operands first and attributes last. `const` is
//! [`const_`]. Operands are ranked tensors (unranked tensors are not
//! supported) and shapes are values of type `!tosa.shape<N>`
//! ([`ShapeType`]).
//!
//! - Result types are inferred as TOSA infers them: elementwise operations
//!   broadcast dimensions of size 1, and the shapes computed from
//!   `tosa.const_shape` operands are static. Where TOSA allows several
//!   element types (`matmul`, convolutions), the default is the one of the
//!   TOSA specification (`i8` gives `i32`, `i16` gives `i48`, `f8` gives
//!   `f16`, others are kept), which an option overrides.
//! - Literals are accepted where a tensor of one element is expected
//!   ([`TensorOperand`]): zero points, `mul`'s shift, `pad`'s value, or the
//!   other operand of an elementwise operation. A literal becomes a
//!   `tosa.const` of the element type the operation expects, of shape `1x..x1`.
//! - Shape operands ([`ShapeOperand`]) are `Val<ShapeType>`s or arrays of
//!   `i64`, which become `tosa.const_shape`.
//! - [`cond_if`] and [`while_loop`] take Rust closures for their regions,
//!   which receive the region arguments as tensors and end with
//!   `tosa.yield`.
//!
//! ```
//! use high_mlir::{F32, builtin, sig, tensor, tosa};
//!
//! let module = builtin::module(|| {
//!     sig!(fn f(tensor![F32; 2, 3], tensor![F32; 1, 3]) -> tensor![F32; 3, 2]).define(|x, bias| {
//!         let y = tosa::add(&x, &bias);              // broadcasts to 2x3
//!         let y = tosa::clamp(&y, 0.0, 6.0, ());     // relu6
//!         tosa::transpose(&y, [1, 0]).into()
//!     });
//! });
//! assert!(module.to_string().contains("tosa.add %arg0, %arg1 : (tensor<2x3xf32>, tensor<1x3xf32>) -> tensor<2x3xf32>"));
//! ```

use std::fmt::{self, Write};

use crate::{
    Attr, BuiltRegion, Closure, ClosureBuilder, Edges, FloatType, HighMlir, IntType, MlirType, OpPrinter, TensorType,
    Ty, TypeError, Val,
    dialect::util::{expect, tensor_ty, types, value_ty},
    types::{F16, F32, I1, I8, I32, INDEX, ResultTypes, TypeList},
    val::{AsVal, OrPanic, Tuple, retype},
};

// ---------------------------------------------------------------------------
// Types and attributes
// ---------------------------------------------------------------------------

/// `!tosa.shape<rank>`: a list of `rank` dimensions, the shape operands of
/// `reshape`, `slice`, `pad`, ...
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ShapeType {
    pub rank: u32,
}

impl ShapeType {
    /// `!tosa.shape<rank>`
    pub fn new(rank: u32) -> ShapeType {
        ShapeType { rank }
    }
}

impl MlirType for ShapeType {}

impl fmt::Display for ShapeType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "!tosa.shape<{}>", self.rank)
    }
}

/// `i48`, the accumulator of `i16` operations.
const I48: IntType = IntType(48);

macro_rules! enum_attr {
    ($(#[$doc:meta])* $name:ident($mnemonic:literal) { $($(#[$vdoc:meta])* $variant:ident = $kw:literal,)* } $(default $default:ident)?) => {
        $(#[$doc])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
        pub enum $name {
            $($(#[$vdoc])* $variant,)*
        }

        impl $name {
            /// The keyword, e.g. `PROPAGATE`.
            pub fn keyword(self) -> &'static str {
                match self {
                    $($name::$variant => $kw,)*
                }
            }

            fn attr(self) -> Attr {
                Attr::Raw(format!(concat!("#tosa.", $mnemonic, "<{}>"), self.keyword()))
            }
        }

        $(
            impl Default for $name {
                fn default() -> $name {
                    $name::$default
                }
            }

            impl From<()> for $name {
                fn from(_: ()) -> $name {
                    $name::$default
                }
            }
        )?
    };
}

enum_attr! {
    /// `#tosa.nan_mode<..>`: whether a NaN operand gives NaN (the default)
    /// or is ignored, in `maximum`, `minimum`, `clamp`, `argmax`, `max_pool2d`, ...
    NanMode("nan_mode") {
        /// `PROPAGATE` (the default)
        Propagate = "PROPAGATE",
        /// `IGNORE`
        Ignore = "IGNORE",
    } default Propagate
}

enum_attr! {
    /// `#tosa.rounding_mode<..>` of `rescale` and `apply_scale`.
    RoundingMode("rounding_mode") {
        /// `SINGLE_ROUND` (the default)
        SingleRound = "SINGLE_ROUND",
        /// `INEXACT_ROUND`
        InexactRound = "INEXACT_ROUND",
        /// `DOUBLE_ROUND`
        DoubleRound = "DOUBLE_ROUND",
    } default SingleRound
}

enum_attr! {
    /// `#tosa.resize_mode<..>` of `resize`.
    ResizeMode("resize_mode") {
        /// `NEAREST_NEIGHBOR`
        NearestNeighbor = "NEAREST_NEIGHBOR",
        /// `BILINEAR`
        Bilinear = "BILINEAR",
    }
}

enum_attr! {
    /// `#tosa.block_size<..>` of the block-scaled operations.
    BlockSize("block_size") {
        /// `BLOCK_SIZE_1`
        Size1 = "BLOCK_SIZE_1",
        /// `BLOCK_SIZE_32`
        Size32 = "BLOCK_SIZE_32",
    }
}

impl BlockSize {
    /// The number of elements of a block.
    pub fn value(self) -> u64 {
        match self {
            BlockSize::Size1 => 1,
            BlockSize::Size32 => 32,
        }
    }
}

/// An element type chosen by an option, or `()` for the default.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct Element(pub Option<Ty>);

impl From<()> for Element {
    fn from(_: ()) -> Element {
        Element(None)
    }
}

impl From<Ty> for Element {
    fn from(ty: Ty) -> Element {
        Element(Some(ty))
    }
}

impl From<FloatType> for Element {
    fn from(ty: FloatType) -> Element {
        Element(Some(ty.into()))
    }
}

impl From<IntType> for Element {
    fn from(ty: IntType) -> Element {
        Element(Some(ty.into()))
    }
}

/// Options of convolutions: the accumulator type (by default `i32` for
/// `i8`, `i48` for `i16`, `f32` for floats), the element type of the result
/// (by default as the TOSA specification gives it) and `local_bound`.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct ConvOpts {
    pub acc_type: Option<Ty>,
    pub output: Option<Ty>,
    pub local_bound: bool,
}

impl From<()> for ConvOpts {
    fn from(_: ()) -> ConvOpts {
        ConvOpts::default()
    }
}

/// An accumulator type.
impl From<FloatType> for ConvOpts {
    fn from(acc: FloatType) -> ConvOpts {
        ConvOpts { acc_type: Some(acc.into()), ..ConvOpts::default() }
    }
}

/// An accumulator type.
impl From<IntType> for ConvOpts {
    fn from(acc: IntType) -> ConvOpts {
        ConvOpts { acc_type: Some(acc.into()), ..ConvOpts::default() }
    }
}

/// Options of `rescale`: the rounding mode and whether the input and output
/// are unsigned. `scale32` and `per_channel` follow from the multiplier.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct RescaleOpts {
    pub rounding_mode: RoundingMode,
    pub input_unsigned: bool,
    pub output_unsigned: bool,
}

impl From<()> for RescaleOpts {
    fn from(_: ()) -> RescaleOpts {
        RescaleOpts::default()
    }
}

impl From<RoundingMode> for RescaleOpts {
    fn from(rounding_mode: RoundingMode) -> RescaleOpts {
        RescaleOpts { rounding_mode, ..RescaleOpts::default() }
    }
}

// ---------------------------------------------------------------------------
// Operands
// ---------------------------------------------------------------------------

/// A Rust number, as an element of a tensor literal or an attribute.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Number {
    Int(i64),
    Float(f64),
}

impl Number {
    /// The attribute of this number, of element type `element`.
    fn attr(self, op: &str, element: &Ty) -> Result<Attr, TypeError> {
        match self {
            _ if element.float_kind().is_some() => {
                let v = match self {
                    Number::Int(v) => v as f64,
                    Number::Float(v) => v,
                };
                Ok(Attr::float(v, element.clone()))
            }
            Number::Int(v) if element.int_width().is_some() => Ok(Attr::int(v, element.clone())),
            _ => Err(TypeError::new(op, format!("`{self:?}` is not a `{element}`"))),
        }
    }
}

macro_rules! numbers {
    ($($t:ty => $variant:ident;)*) => {$(
        impl From<$t> for Number {
            fn from(v: $t) -> Number {
                Number::$variant(v as _)
            }
        }

        impl TensorOperand for $t {
            fn ty_hint(&self) -> Option<Ty> {
                None
            }

            #[track_caller]
            fn into_tensor(self, element: &Ty, rank: usize) -> Result<Val, TypeError> {
                literal(Number::from(self), element, rank)
            }
        }
    )*};
}

numbers! {
    i8 => Int; i16 => Int; i32 => Int; i64 => Int; u8 => Int; u16 => Int; u32 => Int; isize => Int; usize => Int;
    f32 => Float; f64 => Float;
}

impl From<bool> for Number {
    fn from(v: bool) -> Number {
        Number::Int(v as i64)
    }
}

impl TensorOperand for bool {
    fn ty_hint(&self) -> Option<Ty> {
        None
    }

    #[track_caller]
    fn into_tensor(self, element: &Ty, rank: usize) -> Result<Val, TypeError> {
        literal(Number::from(self), element, rank)
    }
}

/// A tensor operand: a value, or a Rust literal that becomes a `tosa.const`
/// of shape `1x..x1` and of the element type the operation expects.
pub trait TensorOperand {
    /// The type of this operand if it is already a value.
    fn ty_hint(&self) -> Option<Ty>;

    /// This operand as a value; a literal becomes a tensor of `element`s
    /// of rank `rank`.
    #[track_caller]
    fn into_tensor(self, element: &Ty, rank: usize) -> Result<Val, TypeError>;
}

impl<T: ?Sized> TensorOperand for Val<T>
where
    Val<T>: AsVal,
{
    fn ty_hint(&self) -> Option<Ty> {
        self.as_val().try_ty()
    }

    fn into_tensor(self, _: &Ty, _: usize) -> Result<Val, TypeError> {
        Ok(self.as_val())
    }
}

impl<T: ?Sized> TensorOperand for &Val<T>
where
    Val<T>: AsVal,
{
    fn ty_hint(&self) -> Option<Ty> {
        self.as_val().try_ty()
    }

    fn into_tensor(self, _: &Ty, _: usize) -> Result<Val, TypeError> {
        Ok(self.as_val())
    }
}

/// `tosa.const` of one element.
#[track_caller]
fn literal(n: Number, element: &Ty, rank: usize) -> Result<Val, TypeError> {
    let ty: Ty = TensorType { shape: vec![Some(1); rank], element: element.clone() }.into();
    let attr = Attr::Splat(Box::new(n.attr("tosa.const", element)?), ty);
    Ok(try_const_(attr)?.erase())
}

/// A shape operand: a `Val<ShapeType>`, or `i64`s that become a `tosa.const_shape`.
pub trait ShapeOperand {
    /// This operand as a value of type `!tosa.shape<N>`.
    #[track_caller]
    fn into_shape(self) -> Result<Val, TypeError>;
}

impl<T: ?Sized> ShapeOperand for Val<T>
where
    Val<T>: AsVal,
{
    fn into_shape(self) -> Result<Val, TypeError> {
        let v = self.as_val();
        shape_rank("tosa.shape", &v)?;
        Ok(v)
    }
}

impl<T: ?Sized> ShapeOperand for &Val<T>
where
    Val<T>: AsVal,
{
    fn into_shape(self) -> Result<Val, TypeError> {
        let v = self.as_val();
        shape_rank("tosa.shape", &v)?;
        Ok(v)
    }
}

impl<const N: usize> ShapeOperand for [i64; N] {
    #[track_caller]
    fn into_shape(self) -> Result<Val, TypeError> {
        Ok(try_const_shape(self)?.erase())
    }
}

impl ShapeOperand for Vec<i64> {
    #[track_caller]
    fn into_shape(self) -> Result<Val, TypeError> {
        Ok(try_const_shape(self)?.erase())
    }
}

impl ShapeOperand for &[i64] {
    #[track_caller]
    fn into_shape(self) -> Result<Val, TypeError> {
        Ok(try_const_shape(self.iter().copied())?.erase())
    }
}

fn shape_rank(op: &str, v: &Val) -> Result<u32, TypeError> {
    let ty = value_ty(op, v)?;
    ty.downcast_ref::<ShapeType>().map(|s| s.rank).ok_or_else(|| TypeError::new(op, format!("expected a `!tosa.shape`, not `{ty}`")))
}

/// The integers of a `dense<..>` attribute.
fn dense_ints(attr: &Attr) -> Option<Vec<i64>> {
    let int = |a: &Attr| match a {
        Attr::Int(v, _) => Some(*v),
        _ => None,
    };
    match attr {
        Attr::Dense(vs, _) => vs.iter().map(int).collect(),
        Attr::Splat(v, ty) => {
            let n: u64 = ty.shape()?.iter().map(|d| d.unwrap_or(0)).product();
            Some(vec![int(v)?; n as usize])
        }
        _ => None,
    }
}

/// The values of a shape built by `tosa.const_shape`.
fn shape_values(v: &Val) -> Option<Vec<i64>> {
    let op = v.op_as::<Op>()?;
    if op.name != "tosa.const_shape" {
        return None;
    }
    dense_ints(&op.attrs.iter().find(|(n, _)| n == "values")?.1)
}

/// The integer of a one-element tensor built by `tosa.const`.
fn const_int(v: &Val) -> Option<i64> {
    let op = v.op_as::<Op>()?;
    if op.name != "tosa.const" {
        return None;
    }
    match dense_ints(&op.attrs.iter().find(|(n, _)| n == "values")?.1)?[..] {
        [x] => Some(x),
        _ => None,
    }
}

/// The dimensions of a shape operand of rank `rank`: static where the
/// shape is constant and the value is not negative.
fn shape_dims(v: &Val, rank: usize) -> Vec<Option<i64>> {
    match shape_values(v) {
        Some(vs) => vs.into_iter().map(|x| (x >= 0).then_some(x)).collect(),
        None => vec![None; rank],
    }
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// A TOSA operation without regions. All print as
/// `tosa.name operands {attributes} : (operand types) -> result types`,
/// except `tosa.const` (in the generic form) and the variable operations.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Op {
    pub name: String,
    pub operands: Vec<Val>,
    pub attrs: Vec<(String, Attr)>,
    pub results: Vec<Ty>,
}

impl HighMlir for Op {
    fn name(&self) -> &str {
        &self.name
    }

    fn inputs(&self) -> Edges<'_> {
        Box::new(self.operands.iter().cloned())
    }

    fn result_types(&self) -> Vec<Ty> {
        self.results.clone()
    }

    fn attributes(&self) -> Vec<(String, Attr)> {
        self.attrs.clone()
    }

    fn print(&self, p: &mut OpPrinter<'_>) -> fmt::Result {
        let attr = |name: &str| self.attrs.iter().find(|(n, _)| n == name).map(|(_, a)| a);
        let symbol = |name: &str| match attr(name) {
            Some(Attr::Str(s)) => crate::attr::Symbol(s).to_string(),
            _ => String::new(),
        };
        match self.name.as_str() {
            "tosa.const" => return p.generic(),
            "tosa.variable" => {
                write!(p, "tosa.variable {}", symbol("sym_name"))?;
                let Some(Attr::Type(ty)) = attr("type") else { return Ok(()) };
                return match attr("initial_value") {
                    Some(init) => write!(p, " = {init}"),
                    None => {
                        let shape: Vec<Option<u64>> = dense_ints(attr("var_shape").unwrap())
                            .unwrap_or_default()
                            .into_iter()
                            .map(|d| (d >= 0).then_some(d as u64))
                            .collect();
                        write!(p, " : {}", Ty::tensor(shape, ty.clone()))
                    }
                };
            }
            "tosa.variable_read" => {
                p.results_lhs()?;
                return write!(p, "tosa.variable_read {} : {}", symbol("name"), self.results[0]);
            }
            "tosa.variable_write" => {
                return write!(p, "tosa.variable_write {}, {} : {}", symbol("name"), p.operand(0), p.operand_type(0));
            }
            _ => {}
        }
        p.results_lhs()?;
        let n = self.operands.len();
        write!(p, "{}", self.name)?;
        if n > 0 {
            write!(p, " {}", p.operands(0..n))?;
        }
        p.attr_dict(&self.attrs)?;
        write!(p, " : ({}) -> {}", TypeList(&p.operand_types(0..n)), ResultTypes(&self.results))
    }
}

/// Builds `tosa.<name>` with one result, known to be of type `T`.
#[track_caller]
fn one<T: MlirType>(name: &str, operands: Vec<Val>, attrs: Vec<(String, Attr)>, result: Ty) -> Result<Val<T>, TypeError> {
    Val::new_typed(Op { name: name.into(), operands, attrs, results: vec![result] })
}

/// Builds `tosa.<name>` with a tensor result.
#[track_caller]
fn tensor_op(name: &str, operands: Vec<Val>, attrs: Vec<(String, Attr)>, result: TensorType) -> Result<Val<TensorType>, TypeError> {
    one(name, operands, attrs, result.into())
}

/// Builds `tosa.<name>` with several tensor results.
#[track_caller]
fn tensors_op(name: &str, operands: Vec<Val>, attrs: Vec<(String, Attr)>, results: Vec<TensorType>) -> Result<Tuple, TypeError> {
    let results = results.into_iter().map(Ty::from).collect();
    Val::all_results(Op { name: name.into(), operands, attrs, results })
}

/// Builds `tosa.<name>` with two tensor results.
#[track_caller]
fn pair_op(
    name: &str,
    operands: Vec<Val>,
    attrs: Vec<(String, Attr)>,
    a: TensorType,
    b: TensorType,
) -> Result<(Val<TensorType>, Val<TensorType>), TypeError> {
    let t = tensors_op(name, operands, attrs, vec![a, b])?;
    Ok((t[0].downcast().unwrap(), t[1].downcast().unwrap()))
}

fn attr(name: &str, value: Attr) -> (String, Attr) {
    (name.into(), value)
}

fn i32_attr(name: &str, v: i64) -> (String, Attr) {
    attr(name, Attr::int(v, I32.into()))
}

fn nan_attr(attrs: &mut Vec<(String, Attr)>, nan: NanMode) {
    if nan != NanMode::Propagate {
        attrs.push(attr("nan_mode", nan.attr()));
    }
}

fn local_bound_attr(attrs: &mut Vec<(String, Attr)>, local_bound: bool) {
    if local_bound {
        attrs.push(attr("local_bound", Attr::Bool(true)));
    }
}

// ---------------------------------------------------------------------------
// Type checking
// ---------------------------------------------------------------------------

fn tensor(op: &str, v: &Val) -> Result<TensorType, TypeError> {
    tensor_ty(op, v).map(|(_, t)| t)
}

fn ranked(op: &str, what: &str, v: &Val, rank: usize) -> Result<TensorType, TypeError> {
    let t = tensor(op, v)?;
    expect(op, t.shape.len() == rank, || format!("{what} must have rank {rank}, not `{}`", v.ty()))?;
    Ok(t)
}

fn at_least_1d(op: &str, v: &Val) -> Result<TensorType, TypeError> {
    let t = tensor(op, v)?;
    expect(op, !t.shape.is_empty(), || format!("expected a tensor of rank 1 or more, not `{}`", v.ty()))?;
    Ok(t)
}

fn check_axis(op: &str, t: &TensorType, axis: i32) -> Result<usize, TypeError> {
    let rank = t.shape.len();
    expect(op, axis >= 0 && (axis as usize) < rank, || format!("no axis {axis} in a tensor of rank {rank}"))?;
    Ok(axis as usize)
}

fn tensor_of(shape: Vec<Option<u64>>, element: impl Into<Ty>) -> TensorType {
    TensorType { shape, element: element.into() }
}

fn to_dim(d: Option<i64>) -> Option<u64> {
    d.filter(|&d| d >= 0).map(|d| d as u64)
}

fn idim(d: Option<u64>) -> Option<i64> {
    d.map(|d| d as i64)
}

/// The broadcast of two shapes of the same rank: dimensions of size 1
/// stretch to the other.
fn broadcast(op: &str, a: &TensorType, b: &TensorType) -> Result<Vec<Option<u64>>, TypeError> {
    let ty = |t: &TensorType| Ty::from(t.clone());
    expect(op, a.shape.len() == b.shape.len(), || format!("operands `{}` and `{}` have different ranks", ty(a), ty(b)))?;
    a.shape
        .iter()
        .zip(&b.shape)
        .map(|(&x, &y)| match (x, y) {
            (Some(1), d) | (d, Some(1)) => Ok(d),
            (Some(x), Some(y)) if x != y => {
                Err(TypeError::new(op, format!("cannot broadcast `{}` with `{}`", ty(a), ty(b))))
            }
            (Some(x), _) | (_, Some(x)) => Ok(Some(x)),
            (None, None) => Ok(None),
        })
        .collect()
}

/// Two operands of an elementwise operation; a literal takes the type of the other.
#[track_caller]
fn operand_pair(op: &str, a: impl TensorOperand, b: impl TensorOperand) -> Result<(Val, Val), TypeError> {
    let hint = a.ty_hint().or_else(|| b.ty_hint());
    let Some(hint) = hint.and_then(|h| h.downcast_ref::<TensorType>().cloned()) else {
        return Err(TypeError::new(op, "needs at least one tensor operand"));
    };
    let rank = hint.shape.len();
    Ok((a.into_tensor(&hint.element, rank)?, b.into_tensor(&hint.element, rank)?))
}

/// A one-element operand (zero point, shift, ...) of element type `element`.
#[track_caller]
fn scalar(op: &str, what: &str, v: impl TensorOperand, element: &Ty) -> Result<Val, TypeError> {
    let v = v.into_tensor(element, 1)?;
    let t = tensor(op, &v)?;
    expect(op, t.shape.len() == 1 && t.shape[0].is_none_or(|d| d == 1), || {
        format!("{what} must be a tensor of one element, not `{}`", v.ty())
    })?;
    Ok(v)
}

/// The result element of convolutions and matrix products.
fn product_element(input: &Ty) -> Ty {
    match (input.int_width(), input.float_kind()) {
        (Some(8 | 4), _) => I32.into(),
        (Some(16), _) => I48.into(),
        (_, Some(FloatType::F8E4M3FN | FloatType::F8E5M2)) => F16.into(),
        _ => input.clone(),
    }
}

/// The default accumulator of convolutions and poolings.
fn default_acc(input: &Ty) -> Ty {
    match input.int_width() {
        Some(16) => I48.into(),
        Some(_) => I32.into(),
        None => F32.into(),
    }
}

/// `(in + pad_before + pad_after - (k - 1) * dilation - 1) / stride + 1`,
/// where TOSA requires the division to be exact; `None` if not static.
fn conv_dim(
    op: &str,
    input: Option<u64>,
    kernel: Option<u64>,
    pad: [Option<i64>; 2],
    stride: Option<i64>,
    dilation: Option<i64>,
) -> Result<Option<u64>, TypeError> {
    let (Some(i), Some(k), [Some(before), Some(after)], Some(stride), Some(dilation)) = (input, kernel, pad, stride, dilation)
    else {
        return Ok(None);
    };
    let span = i as i64 + before + after - (k as i64 - 1) * dilation - 1;
    expect(op, span >= 0, || format!("a window of {k} (dilation {dilation}) does not fit in {i} padded by {before}, {after}"))?;
    expect(op, stride > 0 && span % stride == 0, || {
        format!("{i} padded by {before}, {after}, minus the window of {k} (dilation {dilation}), is not divisible by the stride {stride}")
    })?;
    Ok(Some((span / stride + 1) as u64))
}

fn positive(op: &str, what: &str, vs: &[i64]) -> Result<(), TypeError> {
    expect(op, vs.iter().all(|&v| v >= 1), || format!("{what} must be at least 1, not {vs:?}"))
}

fn non_negative(op: &str, what: &str, vs: &[i64]) -> Result<(), TypeError> {
    expect(op, vs.iter().all(|&v| v >= 0), || format!("{what} must not be negative, not {vs:?}"))
}

/// Defines `try_f` and `f`, which panics on type errors.
macro_rules! ops {
    ($($(#[$doc:meta])* pub fn $f:ident / $try_f:ident ($($arg:ident : $t:ty),* $(,)?) -> $ret:ty $body:block)*) => {$(
        $(#[$doc])*
        #[track_caller]
        #[allow(clippy::too_many_arguments)]
        pub fn $try_f($($arg: $t),*) -> Result<$ret, TypeError> $body

        $(#[$doc])*
        #[track_caller]
        #[allow(clippy::too_many_arguments)]
        pub fn $f($($arg: $t),*) -> $ret {
            $try_f($($arg),*).or_panic()
        }
    )*};
}

// ---------------------------------------------------------------------------
// Elementwise operations
// ---------------------------------------------------------------------------

macro_rules! unary_ops {
    ($($(#[$doc:meta])* $f:ident / $try_f:ident;)*) => {$(
        ops! {
            $(#[$doc])*
            pub fn $f / $try_f(input: impl Into<Val>) -> Val<TensorType> {
                let name = concat!("tosa.", stringify!($f));
                let input = input.into();
                let t = tensor(name, &input)?;
                tensor_op(name, vec![input], vec![], t)
            }
        }
    )*};
}

unary_ops! {
    /// `tosa.abs`
    abs / try_abs;
    /// `tosa.bitwise_not`
    bitwise_not / try_bitwise_not;
    /// `tosa.ceil`
    ceil / try_ceil;
    /// `tosa.clz`: count of leading zeros.
    clz / try_clz;
    /// `tosa.cos`
    cos / try_cos;
    /// `tosa.erf`: the Gauss error function.
    erf / try_erf;
    /// `tosa.exp`
    exp / try_exp;
    /// `tosa.floor`
    floor / try_floor;
    /// `tosa.identity`
    identity / try_identity;
    /// `tosa.log`
    log / try_log;
    /// `tosa.logical_not` of an `i1` tensor.
    logical_not / try_logical_not;
    /// `tosa.reciprocal`
    reciprocal / try_reciprocal;
    /// `tosa.rsqrt`
    rsqrt / try_rsqrt;
    /// `tosa.sigmoid`
    sigmoid / try_sigmoid;
    /// `tosa.sin`
    sin / try_sin;
    /// `tosa.tanh`
    tanh / try_tanh;
}

/// An elementwise operation of two operands of the same element type.
#[track_caller]
fn binary(
    name: &str,
    a: impl TensorOperand,
    b: impl TensorOperand,
    attrs: Vec<(String, Attr)>,
    result_element: impl FnOnce(&Ty) -> Ty,
) -> Result<Val<TensorType>, TypeError> {
    let (a, b) = operand_pair(name, a, b)?;
    let (ta, tb) = (tensor(name, &a)?, tensor(name, &b)?);
    expect(name, ta.element == tb.element, || format!("operands `{}` and `{}` have different element types", a.ty(), b.ty()))?;
    let shape = broadcast(name, &ta, &tb)?;
    let element = result_element(&ta.element);
    tensor_op(name, vec![a, b], attrs, tensor_of(shape, element))
}

macro_rules! binary_ops {
    ($($(#[$doc:meta])* $f:ident / $try_f:ident $(, $result:expr)?;)*) => {$(
        ops! {
            $(#[$doc])*
            /// A literal operand takes the type of the other.
            pub fn $f / $try_f(input1: impl TensorOperand, input2: impl TensorOperand) -> Val<TensorType> {
                #[allow(unused_variables)]
                let result: fn(&Ty) -> Ty = |e| e.clone();
                $(let result: fn(&Ty) -> Ty = $result;)?
                binary(concat!("tosa.", stringify!($f)), input1, input2, vec![], result)
            }
        }
    )*};
}

binary_ops! {
    /// `tosa.add`, broadcasting dimensions of size 1.
    add / try_add;
    /// `tosa.sub`, broadcasting dimensions of size 1.
    sub / try_sub;
    /// `tosa.pow`, broadcasting dimensions of size 1.
    pow / try_pow;
    /// `tosa.intdiv` of `i32` or `i64` tensors, broadcasting dimensions of size 1.
    intdiv / try_intdiv;
    /// `tosa.bitwise_and`, broadcasting dimensions of size 1.
    bitwise_and / try_bitwise_and;
    /// `tosa.bitwise_or`, broadcasting dimensions of size 1.
    bitwise_or / try_bitwise_or;
    /// `tosa.bitwise_xor`, broadcasting dimensions of size 1.
    bitwise_xor / try_bitwise_xor;
    /// `tosa.logical_and` of `i1` tensors, broadcasting dimensions of size 1.
    logical_and / try_logical_and;
    /// `tosa.logical_or` of `i1` tensors, broadcasting dimensions of size 1.
    logical_or / try_logical_or;
    /// `tosa.logical_xor` of `i1` tensors, broadcasting dimensions of size 1.
    logical_xor / try_logical_xor;
    /// `tosa.logical_left_shift`, broadcasting dimensions of size 1.
    logical_left_shift / try_logical_left_shift;
    /// `tosa.logical_right_shift`, broadcasting dimensions of size 1.
    logical_right_shift / try_logical_right_shift;
    /// `tosa.equal`: an `i1` tensor, broadcasting dimensions of size 1.
    equal / try_equal, |_| I1.into();
    /// `tosa.greater`: an `i1` tensor, broadcasting dimensions of size 1.
    greater / try_greater, |_| I1.into();
    /// `tosa.greater_equal`: an `i1` tensor, broadcasting dimensions of size 1.
    greater_equal / try_greater_equal, |_| I1.into();
}

ops! {
    /// `tosa.arithmetic_right_shift`, rounding with `round`; a literal
    /// operand takes the type of the other.
    pub fn arithmetic_right_shift / try_arithmetic_right_shift(
        input1: impl TensorOperand,
        input2: impl TensorOperand,
        round: bool,
    ) -> Val<TensorType> {
        let attrs = vec![attr("round", Attr::Bool(round))];
        binary("tosa.arithmetic_right_shift", input1, input2, attrs, |e| e.clone())
    }

    /// `tosa.maximum`; `nan` is a [`NanMode`] or `()`. A literal operand
    /// takes the type of the other.
    pub fn maximum / try_maximum(input1: impl TensorOperand, input2: impl TensorOperand, nan: impl Into<NanMode>) -> Val<TensorType> {
        let mut attrs = vec![];
        nan_attr(&mut attrs, nan.into());
        binary("tosa.maximum", input1, input2, attrs, |e| e.clone())
    }

    /// `tosa.minimum`; `nan` is a [`NanMode`] or `()`. A literal operand
    /// takes the type of the other.
    pub fn minimum / try_minimum(input1: impl TensorOperand, input2: impl TensorOperand, nan: impl Into<NanMode>) -> Val<TensorType> {
        let mut attrs = vec![];
        nan_attr(&mut attrs, nan.into());
        binary("tosa.minimum", input1, input2, attrs, |e| e.clone())
    }

    /// `tosa.mul`: `i8` and `i16` products are `i32`, shifted right by
    /// `shift` (an `i8` tensor of one element, 0 for other types). A
    /// literal operand takes the type of the other.
    pub fn mul / try_mul(input1: impl TensorOperand, input2: impl TensorOperand, shift: impl TensorOperand) -> Val<TensorType> {
        let name = "tosa.mul";
        let (a, b) = operand_pair(name, input1, input2)?;
        let (ta, tb) = (tensor(name, &a)?, tensor(name, &b)?);
        expect(name, ta.element == tb.element, || format!("operands `{}` and `{}` have different element types", a.ty(), b.ty()))?;
        let shape = broadcast(name, &ta, &tb)?;
        let shift = scalar(name, "the shift", shift, &I8.into())?;
        let element: Ty = if matches!(ta.element.int_width(), Some(8 | 16)) { I32.into() } else { ta.element.clone() };
        tensor_op(name, vec![a, b, shift], vec![], tensor_of(shape, element))
    }

    /// `tosa.select`: `on_true` where `pred` (an `i1` tensor) holds, else
    /// `on_false`, broadcasting dimensions of size 1. A literal takes the
    /// type of the other branch.
    pub fn select / try_select(pred: impl Into<Val>, on_true: impl TensorOperand, on_false: impl TensorOperand) -> Val<TensorType> {
        let name = "tosa.select";
        let pred = pred.into();
        let tp = tensor(name, &pred)?;
        expect(name, tp.element == I1, || format!("the predicate must be an `i1` tensor, not `{}`", pred.ty()))?;
        let (a, b) = operand_pair(name, on_true, on_false)?;
        let (ta, tb) = (tensor(name, &a)?, tensor(name, &b)?);
        expect(name, ta.element == tb.element, || format!("branches `{}` and `{}` have different element types", a.ty(), b.ty()))?;
        let ab = tensor_of(broadcast(name, &ta, &tb)?, ta.element.clone());
        let shape = broadcast(name, &tp, &ab)?;
        tensor_op(name, vec![pred, a, b], vec![], tensor_of(shape, ta.element))
    }

    /// `tosa.clamp` to `[min, max]`, numbers of the element type; `nan` is
    /// a [`NanMode`] or `()`.
    pub fn clamp / try_clamp(input: impl Into<Val>, min: impl Into<Number>, max: impl Into<Number>, nan: impl Into<NanMode>) -> Val<TensorType> {
        let name = "tosa.clamp";
        let input = input.into();
        let t = tensor(name, &input)?;
        let mut attrs = vec![
            attr("min_val", min.into().attr(name, &t.element)?),
            attr("max_val", max.into().attr(name, &t.element)?),
        ];
        nan_attr(&mut attrs, nan.into());
        tensor_op(name, vec![input], attrs, t)
    }

    /// `tosa.negate`, with the zero points of the input and output (literals
    /// of the element type).
    pub fn negate / try_negate(input: impl Into<Val>, input_zp: impl TensorOperand, output_zp: impl TensorOperand) -> Val<TensorType> {
        let name = "tosa.negate";
        let input = input.into();
        let t = tensor(name, &input)?;
        let input_zp = scalar(name, "the input zero point", input_zp, &t.element)?;
        let output_zp = scalar(name, "the output zero point", output_zp, &t.element)?;
        tensor_op(name, vec![input, input_zp, output_zp], vec![], t)
    }

    /// `tosa.table`: a lookup of `i8` elements in a table of 256 `i8`s, or
    /// of `i16` elements in a table of 513 `i16`s (giving `i32`s).
    pub fn table / try_table(input: impl Into<Val>, table: impl Into<Val>) -> Val<TensorType> {
        let name = "tosa.table";
        let (input, table) = (input.into(), table.into());
        let t = tensor(name, &input)?;
        ranked(name, "the table", &table, 1)?;
        let element: Ty = if t.element.int_width() == Some(16) { I32.into() } else { t.element.clone() };
        tensor_op(name, vec![input, table], vec![], tensor_of(t.shape, element))
    }

    /// `tosa.cast` to tensors of `element`s.
    pub fn cast / try_cast(input: impl Into<Val>, element: impl Into<Ty>) -> Val<TensorType> {
        let name = "tosa.cast";
        let input = input.into();
        let t = tensor(name, &input)?;
        tensor_op(name, vec![input], vec![], tensor_of(t.shape, element))
    }

    /// `tosa.rescale` to tensors of `element`s: `(input - input_zp) *
    /// multiplier >> shift + output_zp`. `multiplier` is an `i32` (or `i16`)
    /// tensor and `shift` an `i8` tensor, of one element or one per channel
    /// (`per_channel`); `scale32` is set for an `i32` multiplier. Literal zero
    /// points take the element types of the input and output.
    pub fn rescale / try_rescale(
        input: impl Into<Val>,
        multiplier: impl TensorOperand,
        shift: impl TensorOperand,
        input_zp: impl TensorOperand,
        output_zp: impl TensorOperand,
        element: impl Into<Ty>,
        opts: impl Into<RescaleOpts>,
    ) -> Val<TensorType> {
        let name = "tosa.rescale";
        let (input, element, opts) = (input.into(), element.into(), opts.into());
        let t = tensor(name, &input)?;
        let multiplier = multiplier.into_tensor(&I32.into(), 1)?;
        let shift = shift.into_tensor(&I8.into(), 1)?;
        let tm = ranked(name, "the multiplier", &multiplier, 1)?;
        ranked(name, "the shift", &shift, 1)?;
        let input_zp = scalar(name, "the input zero point", input_zp, &t.element)?;
        let output_zp = scalar(name, "the output zero point", output_zp, &element)?;
        let attrs = vec![
            attr("scale32", Attr::Bool(tm.element == I32)),
            attr("rounding_mode", opts.rounding_mode.attr()),
            attr("per_channel", Attr::Bool(tm.shape[0] != Some(1))),
            attr("input_unsigned", Attr::Bool(opts.input_unsigned)),
            attr("output_unsigned", Attr::Bool(opts.output_unsigned)),
        ];
        tensor_op(name, vec![input, multiplier, shift, input_zp, output_zp], attrs, tensor_of(t.shape, element))
    }
}

/// `tosa.apply_scale` of an integer (or a vector or tensor of integers)
/// `value`: `value * multiplier >> shift`, rounded, where `shift` has `i8`
/// elements; the result has the type of `value`.
#[track_caller]
pub fn try_apply_scale<T: ?Sized>(
    value: &Val<T>,
    multiplier: impl Into<Val>,
    shift: impl Into<Val>,
    rounding_mode: RoundingMode,
) -> Result<Val<T>, TypeError>
where
    Val<T>: AsVal,
{
    let name = "tosa.apply_scale";
    let value = value.as_val();
    let (multiplier, shift) = (multiplier.into(), shift.into());
    let ty = value_ty(name, &value)?;
    expect(name, ty.element().int_width().is_some(), || format!("expected integers, not `{ty}`"))?;
    let attrs = vec![attr("rounding_mode", rounding_mode.attr())];
    let op = Op { name: name.into(), operands: vec![value, multiplier, shift], attrs, results: vec![ty] };
    retype(name, Val::single(op)?)
}

/// `tosa.apply_scale` of an integer (or a vector or tensor of integers).
#[track_caller]
pub fn apply_scale<T: ?Sized>(value: &Val<T>, multiplier: impl Into<Val>, shift: impl Into<Val>, rounding_mode: RoundingMode) -> Val<T>
where
    Val<T>: AsVal,
{
    try_apply_scale(value, multiplier, shift, rounding_mode).or_panic()
}

// ---------------------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------------------

#[track_caller]
fn reduce(name: &str, input: Val, axis: i32, attrs: Vec<(String, Attr)>) -> Result<Val<TensorType>, TypeError> {
    let mut t = at_least_1d(name, &input)?;
    let a = check_axis(name, &t, axis)?;
    t.shape[a] = Some(1);
    let mut all = vec![i32_attr("axis", axis as i64)];
    all.extend(attrs);
    tensor_op(name, vec![input], all, t)
}

macro_rules! reduce_ops {
    ($($(#[$doc:meta])* $f:ident / $try_f:ident;)*) => {$(
        ops! {
            $(#[$doc])*
            /// The reduced dimension becomes 1.
            pub fn $f / $try_f(input: impl Into<Val>, axis: i32) -> Val<TensorType> {
                reduce(concat!("tosa.", stringify!($f)), input.into(), axis, vec![])
            }
        }
    )*};
}

reduce_ops! {
    /// `tosa.reduce_all` of an `i1` tensor along `axis`.
    reduce_all / try_reduce_all;
    /// `tosa.reduce_any` of an `i1` tensor along `axis`.
    reduce_any / try_reduce_any;
    /// `tosa.reduce_product` along `axis`.
    reduce_product / try_reduce_product;
    /// `tosa.reduce_sum` along `axis`.
    reduce_sum / try_reduce_sum;
}

ops! {
    /// `tosa.reduce_max` along `axis`; `nan` is a [`NanMode`] or `()`.
    /// The reduced dimension becomes 1.
    pub fn reduce_max / try_reduce_max(input: impl Into<Val>, axis: i32, nan: impl Into<NanMode>) -> Val<TensorType> {
        let mut attrs = vec![];
        nan_attr(&mut attrs, nan.into());
        reduce("tosa.reduce_max", input.into(), axis, attrs)
    }

    /// `tosa.reduce_min` along `axis`; `nan` is a [`NanMode`] or `()`.
    /// The reduced dimension becomes 1.
    pub fn reduce_min / try_reduce_min(input: impl Into<Val>, axis: i32, nan: impl Into<NanMode>) -> Val<TensorType> {
        let mut attrs = vec![];
        nan_attr(&mut attrs, nan.into());
        reduce("tosa.reduce_min", input.into(), axis, attrs)
    }

    /// `tosa.argmax` along `axis`: an `i32` tensor without that dimension;
    /// `nan` is a [`NanMode`] or `()`.
    pub fn argmax / try_argmax(input: impl Into<Val>, axis: i32, nan: impl Into<NanMode>) -> Val<TensorType> {
        let name = "tosa.argmax";
        let input = input.into();
        let mut t = at_least_1d(name, &input)?;
        let a = check_axis(name, &t, axis)?;
        t.shape.remove(a);
        let mut attrs = vec![i32_attr("axis", axis as i64)];
        nan_attr(&mut attrs, nan.into());
        tensor_op(name, vec![input], attrs, tensor_of(t.shape, I32))
    }
}

// ---------------------------------------------------------------------------
// Data layout
// ---------------------------------------------------------------------------

ops! {
    /// `tosa.concat` of tensors of the same rank and element type along `axis`.
    pub fn concat / try_concat(inputs: impl IntoIterator<Item = impl Into<Val>>, axis: i32) -> Val<TensorType> {
        let name = "tosa.concat";
        let inputs: Vec<Val> = inputs.into_iter().map(Into::into).collect();
        expect(name, !inputs.is_empty(), || "needs at least one input".into())?;
        let tensors = inputs.iter().map(|v| at_least_1d(name, v)).collect::<Result<Vec<_>, _>>()?;
        let mut shape = tensors[0].shape.clone();
        let a = check_axis(name, &tensors[0], axis)?;
        for t in &tensors[1..] {
            expect(name, t.element == tensors[0].element && t.shape.len() == shape.len(), || {
                "inputs of different ranks or element types".into()
            })?;
            for (d, (x, y)) in shape.iter_mut().zip(&t.shape).enumerate() {
                if d == a {
                    *x = x.zip(*y).map(|(x, y)| x + y);
                } else {
                    expect(name, x.is_none() || y.is_none() || x == y, || format!("inputs differ in dimension {d}"))?;
                    *x = x.or(*y);
                }
            }
        }
        tensor_op(name, inputs, vec![i32_attr("axis", axis as i64)], tensor_of(shape, tensors[0].element.clone()))
    }

    /// `tosa.pad` with `pad_const` (a literal takes the element type);
    /// `padding` holds the padding before and after each dimension, `[before0,
    /// after0, before1, ...]`.
    pub fn pad / try_pad(input: impl Into<Val>, padding: impl ShapeOperand, pad_const: impl TensorOperand) -> Val<TensorType> {
        let name = "tosa.pad";
        let input = input.into();
        let t = at_least_1d(name, &input)?;
        let padding = padding.into_shape()?;
        let rank = t.shape.len();
        let n = shape_rank(name, &padding)? as usize;
        expect(name, n == 2 * rank, || format!("needs {} paddings for rank {rank}, got {n}", 2 * rank))?;
        let pad_const = scalar(name, "the pad value", pad_const, &t.element)?;
        let pads = shape_dims(&padding, n);
        let shape = t.shape.iter().enumerate().map(|(i, &d)| to_dim(Some(idim(d)? + pads[2 * i]? + pads[2 * i + 1]?))).collect();
        tensor_op(name, vec![input, padding, pad_const], vec![], tensor_of(shape, t.element))
    }

    /// `tosa.reshape` to `shape`, where -1 stands for the dimension that
    /// keeps the number of elements.
    pub fn reshape / try_reshape(input: impl Into<Val>, shape: impl ShapeOperand) -> Val<TensorType> {
        let name = "tosa.reshape";
        let input = input.into();
        let t = tensor(name, &input)?;
        let shape_val = shape.into_shape()?;
        let rank = shape_rank(name, &shape_val)? as usize;
        let mut dims: Vec<Option<u64>> = shape_dims(&shape_val, rank).into_iter().map(to_dim).collect();
        let size: Option<u64> = t.shape.iter().copied().product();
        if let Some(values) = shape_values(&shape_val) {
            let inferred: Vec<usize> = values.iter().enumerate().filter(|(_, v)| **v == -1).map(|(i, _)| i).collect();
            let known: u64 = dims.iter().flatten().product();
            if let ([i], Some(size)) = (&inferred[..], size) {
                expect(name, known > 0 && size % known == 0, || format!("cannot reshape `{}` to {values:?}", input.ty()))?;
                dims[*i] = Some(size / known);
            }
            if let (true, Some(size)) = (inferred.is_empty(), size) {
                expect(name, known == size, || format!("cannot reshape `{}` to {values:?}", input.ty()))?;
            }
        }
        tensor_op(name, vec![input, shape_val], vec![], tensor_of(dims, t.element))
    }

    /// `tosa.reverse` along `axis`.
    pub fn reverse / try_reverse(input: impl Into<Val>, axis: i32) -> Val<TensorType> {
        let name = "tosa.reverse";
        let input = input.into();
        let t = at_least_1d(name, &input)?;
        check_axis(name, &t, axis)?;
        tensor_op(name, vec![input], vec![i32_attr("axis", axis as i64)], t)
    }

    /// `tosa.slice` of `size` elements from `start`, in each dimension; a
    /// size of -1 extends to the end.
    pub fn slice / try_slice(input: impl Into<Val>, start: impl ShapeOperand, size: impl ShapeOperand) -> Val<TensorType> {
        let name = "tosa.slice";
        let input = input.into();
        let t = at_least_1d(name, &input)?;
        let (start, size) = (start.into_shape()?, size.into_shape()?);
        let rank = t.shape.len();
        for s in [&start, &size] {
            let n = shape_rank(name, s)? as usize;
            expect(name, n == rank, || format!("needs {rank} starts and sizes, got {n}"))?;
        }
        let starts = shape_dims(&start, rank);
        let sizes = shape_values(&size);
        let shape = (0..rank)
            .map(|i| match sizes.as_ref().map(|s| s[i]) {
                Some(-1) => to_dim(Some(idim(t.shape[i])? - starts[i]?)),
                Some(s) => to_dim(Some(s)),
                None => None,
            })
            .collect();
        tensor_op(name, vec![input, start, size], vec![], tensor_of(shape, t.element))
    }

    /// `tosa.tile`: `multiples` copies along each dimension.
    pub fn tile / try_tile(input: impl Into<Val>, multiples: impl ShapeOperand) -> Val<TensorType> {
        let name = "tosa.tile";
        let input = input.into();
        let t = at_least_1d(name, &input)?;
        let multiples = multiples.into_shape()?;
        let rank = t.shape.len();
        let n = shape_rank(name, &multiples)? as usize;
        expect(name, n == rank, || format!("needs {rank} multiples, got {n}"))?;
        let m = shape_dims(&multiples, rank);
        let shape = t.shape.iter().zip(m).map(|(&d, m)| to_dim(Some(idim(d)? * m?))).collect();
        tensor_op(name, vec![input, multiples], vec![], tensor_of(shape, t.element))
    }

    /// `tosa.transpose`: dimension `i` of the result is dimension `perms[i]`
    /// of the input.
    pub fn transpose / try_transpose(input: impl Into<Val>, perms: impl IntoIterator<Item = i32>) -> Val<TensorType> {
        let name = "tosa.transpose";
        let input = input.into();
        let t = at_least_1d(name, &input)?;
        let perms: Vec<i32> = perms.into_iter().collect();
        let mut sorted = perms.clone();
        sorted.sort();
        expect(name, sorted.iter().copied().eq(0..t.shape.len() as i32), || {
            format!("{perms:?} is not a permutation of the {} dimensions", t.shape.len())
        })?;
        let shape = perms.iter().map(|&p| t.shape[p as usize]).collect();
        let attrs = vec![attr("perms", Attr::Array(I32.into(), perms.iter().map(|&p| p as i64).collect()))];
        tensor_op(name, vec![input], attrs, tensor_of(shape, t.element))
    }
}

// ---------------------------------------------------------------------------
// Scatter and gather
// ---------------------------------------------------------------------------

/// `[N, K, C]` values and `[N, W]` indices.
fn gather_operands(name: &str, values: &Val, indices: &Val) -> Result<(TensorType, TensorType), TypeError> {
    let tv = ranked(name, "the values", values, 3)?;
    let ti = ranked(name, "the indices", indices, 2)?;
    expect(name, ti.element.int_width().is_some(), || format!("the indices must be integers, not `{}`", indices.ty()))?;
    Ok((tv, ti))
}

ops! {
    /// `tosa.gather` of `[N, K, C]` values at `[N, W]` indices: `[N, W, C]`.
    pub fn gather / try_gather(values: impl Into<Val>, indices: impl Into<Val>) -> Val<TensorType> {
        let name = "tosa.gather";
        let (values, indices) = (values.into(), indices.into());
        let (tv, ti) = gather_operands(name, &values, &indices)?;
        let shape = vec![tv.shape[0].or(ti.shape[0]), ti.shape[1], tv.shape[2]];
        tensor_op(name, vec![values, indices], vec![], tensor_of(shape, tv.element))
    }

    /// `tosa.row_gather` of `row_count` (an `i32` tensor of one element)
    /// consecutive rows of `[N, K, C]` values at each of `[N, W]` indices:
    /// `[N, W * row_count, C]`.
    pub fn row_gather / try_row_gather(values: impl Into<Val>, indices: impl Into<Val>, row_count: impl TensorOperand) -> Val<TensorType> {
        let name = "tosa.row_gather";
        let (values, indices) = (values.into(), indices.into());
        let (tv, ti) = gather_operands(name, &values, &indices)?;
        let row_count = scalar(name, "the row count", row_count, &I32.into())?;
        let rows = const_int(&row_count);
        let w = (|| to_dim(Some(idim(ti.shape[1])? * rows?)))();
        let shape = vec![tv.shape[0].or(ti.shape[0]), w, tv.shape[2]];
        tensor_op(name, vec![values, indices, row_count], vec![], tensor_of(shape, tv.element))
    }

    /// `tosa.scatter` of `[N, W, C]` `input` into `[N, K, C]` `values_in` at
    /// `[N, W]` indices.
    pub fn scatter / try_scatter(values_in: impl Into<Val>, indices: impl Into<Val>, input: impl Into<Val>) -> Val<TensorType> {
        let name = "tosa.scatter";
        let (values_in, indices, input) = (values_in.into(), indices.into(), input.into());
        let (tv, _) = gather_operands(name, &values_in, &indices)?;
        let tin = ranked(name, "the input", &input, 3)?;
        expect(name, tin.element == tv.element, || format!("cannot scatter `{}` into `{}`", input.ty(), values_in.ty()))?;
        tensor_op(name, vec![values_in, indices, input], vec![], tv)
    }
}

// ---------------------------------------------------------------------------
// Image operations
// ---------------------------------------------------------------------------

ops! {
    /// `tosa.resize` of an `NHWC` image: `scale` is `[y_n, y_d, x_n, x_d]`,
    /// `offset` and `border` are `[y, x]`. Bilinear resizing gives `i32`s
    /// from `i8`s and `i48`s from `i16`s.
    pub fn resize / try_resize(
        input: impl Into<Val>,
        scale: impl ShapeOperand,
        offset: impl ShapeOperand,
        border: impl ShapeOperand,
        mode: ResizeMode,
    ) -> Val<TensorType> {
        let name = "tosa.resize";
        let input = input.into();
        let t = ranked(name, "the input", &input, 4)?;
        let (scale, offset, border) = (scale.into_shape()?, offset.into_shape()?, border.into_shape()?);
        for (s, n) in [(&scale, 4), (&offset, 2), (&border, 2)] {
            let r = shape_rank(name, s)?;
            expect(name, r == n, || format!("expected a `!tosa.shape<{n}>`, not `{}`", s.ty()))?;
        }
        let (s, o, b) = (shape_dims(&scale, 4), shape_dims(&offset, 2), shape_dims(&border, 2));
        let out = |i: usize, k: usize| -> Option<u64> {
            let (n, d) = (s[2 * k]?, s[2 * k + 1]?);
            let v = (idim(t.shape[i])? - 1) * n - o[k]? + b[k]?;
            (d > 0 && v >= 0).then(|| (v / d + 1) as u64)
        };
        let shape = vec![t.shape[0], out(1, 0), out(2, 1), t.shape[3]];
        let element: Ty = match (mode, t.element.int_width()) {
            (ResizeMode::Bilinear, Some(8)) => I32.into(),
            (ResizeMode::Bilinear, Some(16)) => I48.into(),
            _ => t.element.clone(),
        };
        tensor_op(name, vec![input, scale, offset, border], vec![attr("mode", mode.attr())], tensor_of(shape, element))
    }
}

/// Pooling attributes, checked.
fn pool_attrs(name: &str, kernel: [i64; 2], stride: [i64; 2], pad: [i64; 4]) -> Result<Vec<(String, Attr)>, TypeError> {
    positive(name, "the kernel", &kernel)?;
    positive(name, "the stride", &stride)?;
    non_negative(name, "the padding", &pad)?;
    Ok(vec![
        attr("kernel", Attr::i64_array(kernel)),
        attr("stride", Attr::i64_array(stride)),
        attr("pad", Attr::i64_array(pad)),
    ])
}

/// The output shape of a 2-d pooling of `[N, H, W, C]`.
fn pool_shape(
    op: &str,
    t: &TensorType,
    kernel: [Option<i64>; 2],
    stride: [Option<i64>; 2],
    pad: [Option<i64>; 4],
) -> Result<Vec<Option<u64>>, TypeError> {
    let out = |k: usize| conv_dim(op, t.shape[1 + k], to_dim(kernel[k]), [pad[2 * k], pad[2 * k + 1]], stride[k], Some(1));
    Ok(vec![t.shape[0], out(0)?, out(1)?, t.shape[3]])
}

fn shape_array<const N: usize>(name: &str, what: &str, v: &Val) -> Result<[Option<i64>; N], TypeError> {
    let r = shape_rank(name, v)? as usize;
    expect(name, r == N, || format!("{what} must be a `!tosa.shape<{N}>`, not `{}`", v.ty()))?;
    Ok(shape_dims(v, N).try_into().unwrap())
}

ops! {
    /// `tosa.avg_pool2d` of an `NHWC` image, with the zero points of the
    /// input and output (literals of the element type); `pad` is `[top,
    /// bottom, left, right]` and `acc_type` an element type or `()` (`i32`
    /// for `i8`, `i48` for `i16`, `f32` for floats).
    pub fn avg_pool2d / try_avg_pool2d(
        input: impl Into<Val>,
        input_zp: impl TensorOperand,
        output_zp: impl TensorOperand,
        kernel: [i64; 2],
        stride: [i64; 2],
        pad: [i64; 4],
        acc_type: impl Into<Element>,
    ) -> Val<TensorType> {
        let name = "tosa.avg_pool2d";
        let input = input.into();
        let t = ranked(name, "the input", &input, 4)?;
        let input_zp = scalar(name, "the input zero point", input_zp, &t.element)?;
        let output_zp = scalar(name, "the output zero point", output_zp, &t.element)?;
        let mut attrs = pool_attrs(name, kernel, stride, pad)?;
        attrs.push(attr("acc_type", Attr::Type(acc_type.into().0.unwrap_or_else(|| default_acc(&t.element)))));
        let shape = pool_shape(name, &t, kernel.map(Some), stride.map(Some), pad.map(Some))?;
        tensor_op(name, vec![input, input_zp, output_zp], attrs, tensor_of(shape, t.element))
    }

    /// `tosa.avg_pool2d_adaptive`: [`avg_pool2d`] with the kernel, stride
    /// and padding as shapes.
    pub fn avg_pool2d_adaptive / try_avg_pool2d_adaptive(
        input: impl Into<Val>,
        input_zp: impl TensorOperand,
        output_zp: impl TensorOperand,
        kernel: impl ShapeOperand,
        stride: impl ShapeOperand,
        pad: impl ShapeOperand,
        acc_type: impl Into<Element>,
    ) -> Val<TensorType> {
        let name = "tosa.avg_pool2d_adaptive";
        let input = input.into();
        let t = ranked(name, "the input", &input, 4)?;
        let input_zp = scalar(name, "the input zero point", input_zp, &t.element)?;
        let output_zp = scalar(name, "the output zero point", output_zp, &t.element)?;
        let (kernel, stride, pad) = (kernel.into_shape()?, stride.into_shape()?, pad.into_shape()?);
        let shape = pool_shape(
            name,
            &t,
            shape_array(name, "the kernel", &kernel)?,
            shape_array(name, "the stride", &stride)?,
            shape_array(name, "the padding", &pad)?,
        )?;
        let attrs = vec![attr("acc_type", Attr::Type(acc_type.into().0.unwrap_or_else(|| default_acc(&t.element))))];
        tensor_op(name, vec![input, input_zp, output_zp, kernel, stride, pad], attrs, tensor_of(shape, t.element))
    }

    /// `tosa.max_pool2d` of an `NHWC` image; `pad` is `[top, bottom, left,
    /// right]` and `nan` a [`NanMode`] or `()`.
    pub fn max_pool2d / try_max_pool2d(input: impl Into<Val>, kernel: [i64; 2], stride: [i64; 2], pad: [i64; 4], nan: impl Into<NanMode>) -> Val<TensorType> {
        let name = "tosa.max_pool2d";
        let input = input.into();
        let t = ranked(name, "the input", &input, 4)?;
        let mut attrs = pool_attrs(name, kernel, stride, pad)?;
        nan_attr(&mut attrs, nan.into());
        let shape = pool_shape(name, &t, kernel.map(Some), stride.map(Some), pad.map(Some))?;
        tensor_op(name, vec![input], attrs, tensor_of(shape, t.element))
    }

    /// `tosa.max_pool2d_adaptive`: [`max_pool2d`] with the kernel, stride
    /// and padding as shapes.
    pub fn max_pool2d_adaptive / try_max_pool2d_adaptive(
        input: impl Into<Val>,
        kernel: impl ShapeOperand,
        stride: impl ShapeOperand,
        pad: impl ShapeOperand,
        nan: impl Into<NanMode>,
    ) -> Val<TensorType> {
        let name = "tosa.max_pool2d_adaptive";
        let input = input.into();
        let t = ranked(name, "the input", &input, 4)?;
        let (kernel, stride, pad) = (kernel.into_shape()?, stride.into_shape()?, pad.into_shape()?);
        let shape = pool_shape(
            name,
            &t,
            shape_array(name, "the kernel", &kernel)?,
            shape_array(name, "the stride", &stride)?,
            shape_array(name, "the padding", &pad)?,
        )?;
        let mut attrs = vec![];
        nan_attr(&mut attrs, nan.into());
        tensor_op(name, vec![input, kernel, stride, pad], attrs, tensor_of(shape, t.element))
    }
}

// ---------------------------------------------------------------------------
// Convolutions and matrix products
// ---------------------------------------------------------------------------

/// The operands of a convolution with literals resolved: input, weight,
/// bias, zero points, and the result element type.
struct ConvOperands {
    operands: Vec<Val>,
    input: TensorType,
    weight: TensorType,
    bias: TensorType,
    output: Ty,
    acc: Ty,
}

#[track_caller]
#[allow(clippy::too_many_arguments)]
fn conv_operands(
    name: &str,
    rank: usize,
    input: Val,
    weight: Val,
    bias: impl TensorOperand,
    input_zp: impl TensorOperand,
    weight_zp: impl TensorOperand,
    opts: &ConvOpts,
) -> Result<ConvOperands, TypeError> {
    let ti = ranked(name, "the input", &input, rank)?;
    let tw = ranked(name, "the weight", &weight, rank)?;
    let output = opts.output.clone().unwrap_or_else(|| product_element(&ti.element));
    let acc = opts.acc_type.clone().unwrap_or_else(|| default_acc(&ti.element));
    let bias = bias.into_tensor(&output, 1)?;
    let tb = ranked(name, "the bias", &bias, 1)?;
    let input_zp = scalar(name, "the input zero point", input_zp, &ti.element)?;
    let weight_zp = scalar(name, "the weight zero point", weight_zp, &tw.element)?;
    Ok(ConvOperands { operands: vec![input, weight, bias, input_zp, weight_zp], input: ti, weight: tw, bias: tb, output, acc })
}

/// The output channels from the weight's and the bias's.
fn channels(weight: Option<u64>, bias: &TensorType) -> Option<u64> {
    weight.or(bias.shape[0].filter(|&d| d != 1))
}

/// A convolution's spatial dimensions.
fn conv_spatial<const S: usize>(
    name: &str,
    c: &ConvOperands,
    kernel: [Option<u64>; S],
    pad: &[i64],
    stride: [i64; S],
    dilation: [i64; S],
) -> Result<Vec<Option<u64>>, TypeError> {
    positive(name, "the stride", &stride)?;
    positive(name, "the dilation", &dilation)?;
    non_negative(name, "the padding", pad)?;
    (0..S)
        .map(|k| conv_dim(name, c.input.shape[1 + k], kernel[k], [Some(pad[2 * k]), Some(pad[2 * k + 1])], Some(stride[k]), Some(dilation[k])))
        .collect()
}

fn conv_attrs(c: &ConvOperands, pads: (&str, &[i64]), stride: &[i64], dilation: Option<&[i64]>, local_bound: bool) -> Vec<(String, Attr)> {
    let mut attrs = vec![attr(pads.0, Attr::i64_array(pads.1.iter().copied())), attr("stride", Attr::i64_array(stride.iter().copied()))];
    if let Some(d) = dilation {
        attrs.push(attr("dilation", Attr::i64_array(d.iter().copied())));
    }
    attrs.push(attr("acc_type", Attr::Type(c.acc.clone())));
    local_bound_attr(&mut attrs, local_bound);
    attrs
}

ops! {
    /// `tosa.conv2d` of an `NHWC` input with an `[OC, KH, KW, IC]` weight and
    /// an `[OC]` bias; `pad` is `[top, bottom, left, right]`, `opts` a
    /// [`ConvOpts`], an accumulator type or `()`. Literal zero points take
    /// the element types of the input and weight, a literal bias the
    /// result's.
    pub fn conv2d / try_conv2d(
        input: impl Into<Val>,
        weight: impl Into<Val>,
        bias: impl TensorOperand,
        input_zp: impl TensorOperand,
        weight_zp: impl TensorOperand,
        pad: [i64; 4],
        stride: [i64; 2],
        dilation: [i64; 2],
        opts: impl Into<ConvOpts>,
    ) -> Val<TensorType> {
        let name = "tosa.conv2d";
        let opts = opts.into();
        let c = conv_operands(name, 4, input.into(), weight.into(), bias, input_zp, weight_zp, &opts)?;
        let w = &c.weight.shape;
        let mut shape = vec![c.input.shape[0]];
        shape.extend(conv_spatial(name, &c, [w[1], w[2]], &pad, stride, dilation)?);
        shape.push(channels(w[0], &c.bias));
        let attrs = conv_attrs(&c, ("pad", &pad), &stride, Some(&dilation), opts.local_bound);
        tensor_op(name, c.operands, attrs, tensor_of(shape, c.output))
    }

    /// `tosa.conv3d` of an `NDHWC` input with an `[OC, KD, KH, KW, IC]`
    /// weight; `pad` is `[front, back, top, bottom, left, right]`. See [`conv2d`].
    pub fn conv3d / try_conv3d(
        input: impl Into<Val>,
        weight: impl Into<Val>,
        bias: impl TensorOperand,
        input_zp: impl TensorOperand,
        weight_zp: impl TensorOperand,
        pad: [i64; 6],
        stride: [i64; 3],
        dilation: [i64; 3],
        opts: impl Into<ConvOpts>,
    ) -> Val<TensorType> {
        let name = "tosa.conv3d";
        let opts = opts.into();
        let c = conv_operands(name, 5, input.into(), weight.into(), bias, input_zp, weight_zp, &opts)?;
        let w = &c.weight.shape;
        let mut shape = vec![c.input.shape[0]];
        shape.extend(conv_spatial(name, &c, [w[1], w[2], w[3]], &pad, stride, dilation)?);
        shape.push(channels(w[0], &c.bias));
        let attrs = conv_attrs(&c, ("pad", &pad), &stride, Some(&dilation), opts.local_bound);
        tensor_op(name, c.operands, attrs, tensor_of(shape, c.output))
    }

    /// `tosa.depthwise_conv2d` of an `NHWC` input with a `[KH, KW, C, M]`
    /// weight: `C * M` output channels. See [`conv2d`].
    pub fn depthwise_conv2d / try_depthwise_conv2d(
        input: impl Into<Val>,
        weight: impl Into<Val>,
        bias: impl TensorOperand,
        input_zp: impl TensorOperand,
        weight_zp: impl TensorOperand,
        pad: [i64; 4],
        stride: [i64; 2],
        dilation: [i64; 2],
        opts: impl Into<ConvOpts>,
    ) -> Val<TensorType> {
        let name = "tosa.depthwise_conv2d";
        let opts = opts.into();
        let c = conv_operands(name, 4, input.into(), weight.into(), bias, input_zp, weight_zp, &opts)?;
        let w = &c.weight.shape;
        let mut shape = vec![c.input.shape[0]];
        shape.extend(conv_spatial(name, &c, [w[0], w[1]], &pad, stride, dilation)?);
        let oc = c.input.shape[3].or(w[2]).zip(w[3]).map(|(c, m)| c * m);
        shape.push(channels(oc, &c.bias));
        let attrs = conv_attrs(&c, ("pad", &pad), &stride, Some(&dilation), opts.local_bound);
        tensor_op(name, c.operands, attrs, tensor_of(shape, c.output))
    }

    /// `tosa.transpose_conv2d` of an `NHWC` input with an `[OC, KH, KW, IC]`
    /// weight: each output dimension is `(in - 1) * stride + pad_before +
    /// pad_after + kernel`; `out_pad` is `[top, bottom, left, right]`. See [`conv2d`].
    pub fn transpose_conv2d / try_transpose_conv2d(
        input: impl Into<Val>,
        weight: impl Into<Val>,
        bias: impl TensorOperand,
        input_zp: impl TensorOperand,
        weight_zp: impl TensorOperand,
        out_pad: [i64; 4],
        stride: [i64; 2],
        opts: impl Into<ConvOpts>,
    ) -> Val<TensorType> {
        let name = "tosa.transpose_conv2d";
        let opts = opts.into();
        let c = conv_operands(name, 4, input.into(), weight.into(), bias, input_zp, weight_zp, &opts)?;
        positive(name, "the stride", &stride)?;
        let w = &c.weight.shape;
        let out = |k: usize| {
            let v = (idim(c.input.shape[1 + k])? - 1) * stride[k] + out_pad[2 * k] + out_pad[2 * k + 1] + idim(w[1 + k])?;
            to_dim(Some(v))
        };
        let shape = vec![c.input.shape[0], out(0), out(1), channels(w[0], &c.bias)];
        let attrs = conv_attrs(&c, ("out_pad", &out_pad), &stride, None, opts.local_bound);
        tensor_op(name, c.operands, attrs, tensor_of(shape, c.output))
    }

    /// `tosa.conv2d_block_scaled`: [`conv2d`] of block-scaled data (each
    /// with its scale), with the padding, stride and dilation as shapes.
    /// The result has the bias's element type (`f32` for a literal bias).
    pub fn conv2d_block_scaled / try_conv2d_block_scaled(
        input_data: impl Into<Val>,
        input_scale: impl Into<Val>,
        weight_data: impl Into<Val>,
        weight_scale: impl Into<Val>,
        bias: impl TensorOperand,
        pad: impl ShapeOperand,
        stride: impl ShapeOperand,
        dilation: impl ShapeOperand,
        block_size: BlockSize,
    ) -> Val<TensorType> {
        let name = "tosa.conv2d_block_scaled";
        let (input_data, input_scale) = (input_data.into(), input_scale.into());
        let (weight_data, weight_scale) = (weight_data.into(), weight_scale.into());
        let ti = ranked(name, "the input data", &input_data, 4)?;
        ranked(name, "the input scale", &input_scale, 4)?;
        let tw = ranked(name, "the weight data", &weight_data, 4)?;
        ranked(name, "the weight scale", &weight_scale, 4)?;
        let bias = bias.into_tensor(&F32.into(), 1)?;
        let tb = ranked(name, "the bias", &bias, 1)?;
        let (pad, stride, dilation) = (pad.into_shape()?, stride.into_shape()?, dilation.into_shape()?);
        let p: [Option<i64>; 4] = shape_array(name, "the padding", &pad)?;
        let s: [Option<i64>; 2] = shape_array(name, "the stride", &stride)?;
        let d: [Option<i64>; 2] = shape_array(name, "the dilation", &dilation)?;
        let out = |k: usize| conv_dim(name, ti.shape[1 + k], tw.shape[1 + k], [p[2 * k], p[2 * k + 1]], s[k], d[k]);
        let shape = vec![ti.shape[0], out(0)?, out(1)?, channels(tw.shape[0], &tb)];
        let operands = vec![input_data, input_scale, weight_data, weight_scale, bias, pad, stride, dilation];
        tensor_op(name, operands, vec![attr("block_size", block_size.attr())], tensor_of(shape, tb.element))
    }

    /// `tosa.matmul` of `[N, H, C]` by `[N, C, W]`: `[N, H, W]`, with the zero
    /// points of the operands (literals of their element types); `output` is
    /// the result element type or `()` (`i32` for `i8`, `i48` for `i16`,
    /// `f16` for `f8` types, else the element type of the operands).
    pub fn matmul / try_matmul(
        a: impl Into<Val>,
        b: impl Into<Val>,
        a_zp: impl TensorOperand,
        b_zp: impl TensorOperand,
        output: impl Into<Element>,
    ) -> Val<TensorType> {
        matmul_op("tosa.matmul", a.into(), b.into(), a_zp, b_zp, output.into(), false)
    }

    /// `tosa.matmul_t` of `[N, H, C]` by the transposed `[N, W, C]`: `[N, H,
    /// W]`. See [`matmul`].
    pub fn matmul_t / try_matmul_t(
        a: impl Into<Val>,
        b: impl Into<Val>,
        a_zp: impl TensorOperand,
        b_zp: impl TensorOperand,
        output: impl Into<Element>,
    ) -> Val<TensorType> {
        matmul_op("tosa.matmul_t", a.into(), b.into(), a_zp, b_zp, output.into(), true)
    }

    /// `tosa.matmul_t_block_scaled` of block-scaled `[N, H, C]` by the
    /// transposed block-scaled `[N, W, C]` (each data with its scale):
    /// `[N, H, W]` of `f32`s.
    pub fn matmul_t_block_scaled / try_matmul_t_block_scaled(
        a_data: impl Into<Val>,
        a_scale: impl Into<Val>,
        b_data: impl Into<Val>,
        b_scale: impl Into<Val>,
        block_size: BlockSize,
    ) -> Val<TensorType> {
        let name = "tosa.matmul_t_block_scaled";
        let operands: Vec<Val> = vec![a_data.into(), a_scale.into(), b_data.into(), b_scale.into()];
        let ts = operands.iter().map(|v| ranked(name, "an operand", v, 3)).collect::<Result<Vec<_>, _>>()?;
        let shape = vec![ts[0].shape[0].or(ts[2].shape[0]), ts[0].shape[1], ts[2].shape[1]];
        tensor_op(name, operands, vec![attr("block_size", block_size.attr())], tensor_of(shape, F32))
    }

    /// `tosa.fft2d` of `[N, H, W]` real and imaginary parts: the real and
    /// imaginary parts of the result.
    pub fn fft2d / try_fft2d(input_real: impl Into<Val>, input_imag: impl Into<Val>, inverse: bool, local_bound: bool) -> (Val<TensorType>, Val<TensorType>) {
        let name = "tosa.fft2d";
        let (re, im) = (input_real.into(), input_imag.into());
        let tr = ranked(name, "the real part", &re, 3)?;
        let ti = ranked(name, "the imaginary part", &im, 3)?;
        expect(name, tr == ti, || format!("parts `{}` and `{}` of different types", re.ty(), im.ty()))?;
        let mut attrs = vec![attr("inverse", Attr::Bool(inverse))];
        local_bound_attr(&mut attrs, local_bound);
        pair_op(name, vec![re, im], attrs, tr.clone(), tr)
    }

    /// `tosa.rfft2d` of a real `[N, H, W]` input: the real and imaginary
    /// parts, `[N, H, W / 2 + 1]`.
    pub fn rfft2d / try_rfft2d(input_real: impl Into<Val>, local_bound: bool) -> (Val<TensorType>, Val<TensorType>) {
        let name = "tosa.rfft2d";
        let re = input_real.into();
        let mut t = ranked(name, "the input", &re, 3)?;
        t.shape[2] = t.shape[2].map(|w| w / 2 + 1);
        let mut attrs = vec![];
        local_bound_attr(&mut attrs, local_bound);
        pair_op(name, vec![re], attrs, t.clone(), t)
    }
}

#[track_caller]
fn matmul_op(
    name: &str,
    a: Val,
    b: Val,
    a_zp: impl TensorOperand,
    b_zp: impl TensorOperand,
    output: Element,
    transposed: bool,
) -> Result<Val<TensorType>, TypeError> {
    let ta = ranked(name, "the lhs", &a, 3)?;
    let tb = ranked(name, "the rhs", &b, 3)?;
    let (c, w) = if transposed { (tb.shape[2], tb.shape[1]) } else { (tb.shape[1], tb.shape[2]) };
    expect(name, ta.shape[2].is_none() || c.is_none() || ta.shape[2] == c, || {
        format!("cannot multiply `{}` by `{}`", a.ty(), b.ty())
    })?;
    let a_zp = scalar(name, "the lhs zero point", a_zp, &ta.element)?;
    let b_zp = scalar(name, "the rhs zero point", b_zp, &tb.element)?;
    let element = output.0.unwrap_or_else(|| product_element(&ta.element));
    let shape = vec![ta.shape[0].or(tb.shape[0]), ta.shape[1], w];
    tensor_op(name, vec![a, b, a_zp, b_zp], vec![], tensor_of(shape, element))
}

// ---------------------------------------------------------------------------
// Block-scaled formats
// ---------------------------------------------------------------------------

/// The shape of the scales of `shape`: the last dimension divided by the block size.
fn scale_shape(shape: &[Option<u64>], block_size: BlockSize) -> Vec<Option<u64>> {
    let mut s = shape.to_vec();
    if let Some(last) = s.last_mut() {
        *last = last.map(|d| d / block_size.value());
    }
    s
}

ops! {
    /// `tosa.cast_to_block_scaled` to data of `element`s and `f8E8M0FNU`
    /// scales, one per block of the last dimension.
    pub fn cast_to_block_scaled / try_cast_to_block_scaled(
        input: impl Into<Val>,
        element: impl Into<Ty>,
        block_size: BlockSize,
    ) -> (Val<TensorType>, Val<TensorType>) {
        let name = "tosa.cast_to_block_scaled";
        let input = input.into();
        let t = at_least_1d(name, &input)?;
        let scale = tensor_of(scale_shape(&t.shape, block_size), FloatType::F8E8M0FNU);
        pair_op(name, vec![input], vec![attr("block_size", block_size.attr())], tensor_of(t.shape, element), scale)
    }

    /// `tosa.cast_from_block_scaled` of data and their scales to tensors of `element`s.
    pub fn cast_from_block_scaled / try_cast_from_block_scaled(
        input_data: impl Into<Val>,
        input_scale: impl Into<Val>,
        element: impl Into<Ty>,
        block_size: BlockSize,
    ) -> Val<TensorType> {
        let name = "tosa.cast_from_block_scaled";
        let (data, scale) = (input_data.into(), input_scale.into());
        let t = at_least_1d(name, &data)?;
        let ts = at_least_1d(name, &scale)?;
        expect(name, ts.shape.len() == t.shape.len(), || format!("scales `{}` for data `{}`", scale.ty(), data.ty()))?;
        let attrs = vec![attr("block_size", block_size.attr())];
        tensor_op(name, vec![data, scale], attrs, tensor_of(t.shape, element))
    }

    /// `tosa.reshape_block_scaled` of one tensor, or of block-scaled data
    /// and their scales, to `new_value_shape` (the scales keep one element
    /// per block of the last dimension).
    pub fn reshape_block_scaled / try_reshape_block_scaled(
        inputs: impl IntoIterator<Item = impl Into<Val>>,
        new_value_shape: impl ShapeOperand,
        block_size: BlockSize,
    ) -> Tuple {
        let name = "tosa.reshape_block_scaled";
        let inputs: Vec<Val> = inputs.into_iter().map(Into::into).collect();
        expect(name, matches!(inputs.len(), 1 | 2), || format!("needs one or two inputs, got {}", inputs.len()))?;
        let ts = inputs.iter().map(|v| tensor(name, v)).collect::<Result<Vec<_>, _>>()?;
        let shape = new_value_shape.into_shape()?;
        let rank = shape_rank(name, &shape)? as usize;
        let dims: Vec<Option<u64>> = shape_dims(&shape, rank).into_iter().map(to_dim).collect();
        let mut results = vec![tensor_of(dims.clone(), ts[0].element.clone())];
        if let Some(scale) = ts.get(1) {
            results.push(tensor_of(scale_shape(&dims, block_size), scale.element.clone()));
        }
        let mut operands = inputs;
        operands.push(shape);
        tensors_op(name, operands, vec![attr("block_size", block_size.attr())], results)
    }

    /// `tosa.row_gather_block_scaled` of one `[N, K, C]` tensor, or of
    /// block-scaled data and their scales: see [`row_gather`].
    pub fn row_gather_block_scaled / try_row_gather_block_scaled(
        values: impl IntoIterator<Item = impl Into<Val>>,
        indices: impl Into<Val>,
        row_count: impl TensorOperand,
        block_size: BlockSize,
    ) -> Tuple {
        let name = "tosa.row_gather_block_scaled";
        let values: Vec<Val> = values.into_iter().map(Into::into).collect();
        expect(name, matches!(values.len(), 1 | 2), || format!("needs one or two value tensors, got {}", values.len()))?;
        let indices = indices.into();
        let ti = ranked(name, "the indices", &indices, 2)?;
        let row_count = scalar(name, "the row count", row_count, &I32.into())?;
        let rows = const_int(&row_count);
        let w = (|| to_dim(Some(idim(ti.shape[1])? * rows?)))();
        let results = values
            .iter()
            .map(|v| ranked(name, "the values", v, 3).map(|t| tensor_of(vec![t.shape[0].or(ti.shape[0]), w, t.shape[2]], t.element)))
            .collect::<Result<Vec<_>, _>>()?;
        let mut operands = values;
        operands.extend([indices, row_count]);
        tensors_op(name, operands, vec![attr("block_size", block_size.attr())], results)
    }
}

// ---------------------------------------------------------------------------
// Constants, custom operators and variables
// ---------------------------------------------------------------------------

ops! {
    /// `tosa.const` of a `dense<..>` attribute ([`Attr::Dense`] or
    /// [`Attr::Splat`]) of a ranked tensor type.
    pub fn const_ / try_const_(values: Attr) -> Val<TensorType> {
        let name = "tosa.const";
        let (Attr::Dense(_, ty) | Attr::Splat(_, ty)) = &values else {
            return Err(TypeError::new(name, format!("expected a `dense<..>` attribute, not `{values}`")));
        };
        let ty = ty.clone();
        expect(name, ty.is::<TensorType>(), || format!("expected a ranked tensor type, not `{ty}`"))?;
        one(name, vec![], vec![attr("values", values)], ty)
    }

    /// `tosa.const` of the tensor type `ty` with every element `value`.
    pub fn const_splat / try_const_splat(value: impl Into<Number>, ty: impl Into<Ty>) -> Val<TensorType> {
        let ty = ty.into();
        let element = ty.element().clone();
        try_const_(Attr::Splat(Box::new(value.into().attr("tosa.const", &element)?), ty))
    }

    /// `tosa.custom` operator `operator_name` of `domain_name`, with results
    /// of `result_types`.
    pub fn custom / try_custom(
        operator_name: &str,
        domain_name: &str,
        implementation_attrs: &str,
        inputs: impl IntoIterator<Item = impl Into<Val>>,
        result_types: impl IntoIterator<Item = impl Into<Ty>>,
    ) -> Tuple {
        let name = "tosa.custom";
        let inputs: Vec<Val> = inputs.into_iter().map(Into::into).collect();
        for v in &inputs {
            tensor(name, v)?;
        }
        let results: Vec<Ty> = result_types.into_iter().map(Into::into).collect();
        for t in &results {
            expect(name, t.is::<TensorType>(), || format!("results must be ranked tensors, not `{t}`"))?;
        }
        let attrs = vec![
            attr("operator_name", Attr::str(operator_name)),
            attr("domain_name", Attr::str(domain_name)),
            attr("implementation_attrs", Attr::str(implementation_attrs)),
        ];
        Val::all_results(Op { name: name.into(), operands: inputs, attrs, results })
    }

    /// `tosa.variable @name` of the tensor type `ty`, uninitialized; build it
    /// in a module.
    pub fn variable / try_variable(name: &str, ty: impl Into<Ty>) -> () {
        let op = "tosa.variable";
        let ty = ty.into();
        let Some(t) = ty.downcast_ref::<TensorType>() else {
            return Err(TypeError::new(op, format!("expected a ranked tensor type, not `{ty}`")));
        };
        let shape = Attr::Dense(
            t.shape.iter().map(|d| Attr::Int(d.map_or(-1, |d| d as i64), INDEX.into())).collect(),
            Ty::tensor([Some(t.shape.len() as u64)], INDEX),
        );
        let attrs = vec![attr("sym_name", Attr::str(name)), attr("var_shape", shape), attr("type", Attr::Type(t.element.clone()))];
        Val::unit(Op { name: op.into(), operands: vec![], attrs, results: vec![] })
    }

    /// `tosa.variable @name` initialized with `initial_value`, a `dense<..>`
    /// attribute; build it in a module.
    pub fn variable_with_value / try_variable_with_value(name: &str, initial_value: Attr) -> () {
        let op = "tosa.variable";
        let (Attr::Dense(_, ty) | Attr::Splat(_, ty)) = &initial_value else {
            return Err(TypeError::new(op, format!("expected a `dense<..>` attribute, not `{initial_value}`")));
        };
        let Some(t) = ty.downcast_ref::<TensorType>() else {
            return Err(TypeError::new(op, format!("expected a ranked tensor type, not `{ty}`")));
        };
        let shape = Attr::Dense(
            t.shape.iter().map(|d| Attr::Int(d.map_or(-1, |d| d as i64), INDEX.into())).collect(),
            Ty::tensor([Some(t.shape.len() as u64)], INDEX),
        );
        let attrs = vec![
            attr("sym_name", Attr::str(name)),
            attr("var_shape", shape),
            attr("type", Attr::Type(t.element.clone())),
            attr("initial_value", initial_value.clone()),
        ];
        Val::unit(Op { name: op.into(), operands: vec![], attrs, results: vec![] })
    }

    /// `tosa.variable_read` of the variable `@name`, of tensor type `ty`.
    pub fn variable_read / try_variable_read(name: &str, ty: impl Into<Ty>) -> Val<TensorType> {
        let op = "tosa.variable_read";
        let ty = ty.into();
        expect(op, ty.is::<TensorType>(), || format!("expected a ranked tensor type, not `{ty}`"))?;
        one(op, vec![], vec![attr("name", Attr::str(name))], ty)
    }

    /// `tosa.variable_write` of `value` to the variable `@name`.
    pub fn variable_write / try_variable_write(name: &str, value: impl Into<Val>) -> () {
        let op = "tosa.variable_write";
        let value = value.into();
        tensor(op, &value)?;
        Val::unit(Op { name: op.into(), operands: vec![value], attrs: vec![attr("name", Attr::str(name))], results: vec![] })
    }
}

// ---------------------------------------------------------------------------
// Control flow
// ---------------------------------------------------------------------------

/// `tosa.cond_if` and `tosa.while_loop`: an operation with two regions
/// ending with `tosa.yield`, printed in the generic form.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct ControlFlow {
    pub name: String,
    pub operands: Vec<Val>,
    pub regions: [BuiltRegion; 2],
    pub results: Vec<Ty>,
}

impl HighMlir for ControlFlow {
    fn name(&self) -> &str {
        &self.name
    }

    fn inputs(&self) -> Edges<'_> {
        Box::new(self.operands.iter().cloned())
    }

    fn result_types(&self) -> Vec<Ty> {
        self.results.clone()
    }

    fn as_closure(&self) -> Option<&dyn Closure> {
        Some(self)
    }
}

impl Closure for ControlFlow {
    fn num_regions(&self) -> usize {
        2
    }

    fn region(&self, r: usize) -> &BuiltRegion {
        &self.regions[r]
    }

    fn terminator(&self, _: usize) -> Option<&str> {
        Some("tosa.yield")
    }
}

/// The region arguments, as tensors.
fn tensor_args(args: &[Val]) -> Vec<Val<TensorType>> {
    args.iter().map(|a| a.downcast().expect("region arguments are tensors")).collect()
}

fn tensor_list(name: &str, vals: impl IntoIterator<Item = impl Into<Val>>) -> Result<(Vec<Val>, Vec<Ty>), TypeError> {
    let vals: Vec<Val> = vals.into_iter().map(Into::into).collect();
    for v in &vals {
        tensor(name, v)?;
    }
    let tys = types(name, &vals)?;
    Ok((vals, tys))
}

/// `tosa.cond_if`: the values `then_graph` yields if `condition` (an `i1`
/// tensor of one element) holds, else those `else_graph` yields. Both
/// regions take `inputs` as arguments and may use the enclosing values.
#[track_caller]
pub fn try_cond_if(
    condition: impl Into<Val>,
    inputs: impl IntoIterator<Item = impl Into<Val>>,
    then_graph: impl FnOnce(&[Val<TensorType>]) -> Tuple,
    else_graph: impl FnOnce(&[Val<TensorType>]) -> Tuple,
) -> Result<Tuple, TypeError> {
    let name = "tosa.cond_if";
    let condition = condition.into();
    let tc = tensor(name, &condition)?;
    expect(name, tc.element == I1 && tc.shape.iter().all(|d| d.is_none_or(|d| d == 1)), || {
        format!("the condition must be an `i1` tensor of one element, not `{}`", condition.ty())
    })?;
    let (inputs, input_types) = tensor_list(name, inputs)?;
    let mut builder = ClosureBuilder::new(false);
    let then_region = builder.region(&input_types, |args| then_graph(&tensor_args(args)));
    let else_region = builder.region(&input_types, |args| else_graph(&tensor_args(args)));
    builder.try_finish()?;
    let (_, results) = tensor_list(name, then_region.exprs.clone())?;
    let (_, others) = tensor_list(name, else_region.exprs.clone())?;
    expect(name, results == others, || {
        format!("the branches yield ({}) and ({})", TypeList(&results), TypeList(&others))
    })?;
    let mut operands = vec![condition];
    operands.extend(inputs);
    Val::all_results(ControlFlow { name: name.into(), operands, regions: [then_region, else_region], results })
}

/// `tosa.cond_if`; see [`try_cond_if`].
#[track_caller]
pub fn cond_if(
    condition: impl Into<Val>,
    inputs: impl IntoIterator<Item = impl Into<Val>>,
    then_graph: impl FnOnce(&[Val<TensorType>]) -> Tuple,
    else_graph: impl FnOnce(&[Val<TensorType>]) -> Tuple,
) -> Tuple {
    try_cond_if(condition, inputs, then_graph, else_graph).or_panic()
}

/// `tosa.while_loop`: while `cond_graph` gives true (an `i1` tensor of one
/// element), `body_graph` computes the next values of the loop-carried
/// values, which start at `inputs`; the final values are the results.
#[track_caller]
pub fn try_while_loop(
    inputs: impl IntoIterator<Item = impl Into<Val>>,
    cond_graph: impl FnOnce(&[Val<TensorType>]) -> Val<TensorType>,
    body_graph: impl FnOnce(&[Val<TensorType>]) -> Tuple,
) -> Result<Tuple, TypeError> {
    let name = "tosa.while_loop";
    let (inputs, types) = tensor_list(name, inputs)?;
    let mut builder = ClosureBuilder::new(false);
    let cond_region = builder.region(&types, |args| cond_graph(&tensor_args(args)).into());
    let body_region = builder.region(&types, |args| body_graph(&tensor_args(args)));
    builder.try_finish()?;
    let tc = tensor(name, &cond_region.exprs[0])?;
    expect(name, tc.element == I1 && tc.shape.iter().all(|d| d.is_none_or(|d| d == 1)), || {
        format!("the condition must be an `i1` tensor of one element, not `{}`", cond_region.exprs[0].ty())
    })?;
    let (_, yielded) = tensor_list(name, body_region.exprs.clone())?;
    expect(name, yielded == types, || format!("the body yields ({}) but the loop carries ({})", TypeList(&yielded), TypeList(&types)))?;
    Val::all_results(ControlFlow { name: name.into(), operands: inputs, regions: [cond_region, body_region], results: types })
}

/// `tosa.while_loop`; see [`try_while_loop`].
#[track_caller]
pub fn while_loop(
    inputs: impl IntoIterator<Item = impl Into<Val>>,
    cond_graph: impl FnOnce(&[Val<TensorType>]) -> Val<TensorType>,
    body_graph: impl FnOnce(&[Val<TensorType>]) -> Tuple,
) -> Tuple {
    try_while_loop(inputs, cond_graph, body_graph).or_panic()
}

// ---------------------------------------------------------------------------
// Shape operations
// ---------------------------------------------------------------------------

#[track_caller]
fn shape_op(name: &str, operands: Vec<Val>, attrs: Vec<(String, Attr)>, rank: u32) -> Result<Val<ShapeType>, TypeError> {
    one(name, operands, attrs, ShapeType::new(rank).into())
}

macro_rules! shape_binary_ops {
    ($($(#[$doc:meta])* $f:ident / $try_f:ident;)*) => {$(
        ops! {
            $(#[$doc])*
            pub fn $f / $try_f(input1: impl ShapeOperand, input2: impl ShapeOperand) -> Val<ShapeType> {
                let name = concat!("tosa.", stringify!($f));
                let (a, b) = (input1.into_shape()?, input2.into_shape()?);
                let (ra, rb) = (shape_rank(name, &a)?, shape_rank(name, &b)?);
                expect(name, ra == rb, || format!("shapes `{}` and `{}` of different ranks", a.ty(), b.ty()))?;
                shape_op(name, vec![a, b], vec![], ra)
            }
        }
    )*};
}

shape_binary_ops! {
    /// `tosa.add_shape`, dimension by dimension.
    add_shape / try_add_shape;
    /// `tosa.sub_shape`, dimension by dimension.
    sub_shape / try_sub_shape;
    /// `tosa.mul_shape`, dimension by dimension.
    mul_shape / try_mul_shape;
    /// `tosa.div_ceil_shape`, dimension by dimension.
    div_ceil_shape / try_div_ceil_shape;
    /// `tosa.div_floor_shape`, dimension by dimension.
    div_floor_shape / try_div_floor_shape;
    /// `tosa.max_shape`, dimension by dimension.
    max_shape / try_max_shape;
    /// `tosa.min_shape`, dimension by dimension.
    min_shape / try_min_shape;
    /// `tosa.mod_shape`, dimension by dimension.
    mod_shape / try_mod_shape;
}

macro_rules! shape_unary_ops {
    ($($(#[$doc:meta])* $f:ident / $try_f:ident;)*) => {$(
        ops! {
            $(#[$doc])*
            pub fn $f / $try_f(input: impl ShapeOperand) -> Val<ShapeType> {
                let name = concat!("tosa.", stringify!($f));
                let a = input.into_shape()?;
                let rank = shape_rank(name, &a)?;
                shape_op(name, vec![a], vec![], rank)
            }
        }
    )*};
}

shape_unary_ops! {
    /// `tosa.exp2_shape`, dimension by dimension.
    exp2_shape / try_exp2_shape;
    /// `tosa.log2_ceil_shape`, dimension by dimension.
    log2_ceil_shape / try_log2_ceil_shape;
    /// `tosa.log2_floor_shape`, dimension by dimension.
    log2_floor_shape / try_log2_floor_shape;
}

ops! {
    /// `tosa.const_shape` of the dimensions `values`.
    pub fn const_shape / try_const_shape(values: impl IntoIterator<Item = i64>) -> Val<ShapeType> {
        let values: Vec<i64> = values.into_iter().collect();
        let n = values.len();
        let attr = Attr::Dense(values.into_iter().map(|v| Attr::Int(v, INDEX.into())).collect(), Ty::tensor([Some(n as u64)], INDEX));
        shape_op("tosa.const_shape", vec![], vec![self::attr("values", attr)], n as u32)
    }

    /// `tosa.concat_shape` of shapes: a shape of the sum of their ranks.
    pub fn concat_shape / try_concat_shape(inputs: impl IntoIterator<Item = impl ShapeOperand>) -> Val<ShapeType> {
        let name = "tosa.concat_shape";
        let mut operands = vec![];
        let mut rank = 0;
        for s in inputs {
            let s = s.into_shape()?;
            rank += shape_rank(name, &s)?;
            operands.push(s);
        }
        shape_op(name, operands, vec![], rank)
    }

    /// `tosa.dim`: dimension `axis` of `input`, as a `!tosa.shape<1>`.
    pub fn dim / try_dim(input: impl Into<Val>, axis: i32) -> Val<ShapeType> {
        let name = "tosa.dim";
        let input = input.into();
        let t = at_least_1d(name, &input)?;
        check_axis(name, &t, axis)?;
        shape_op(name, vec![input], vec![i32_attr("axis", axis as i64)], 1)
    }

    /// `tosa.slice_shape`: `size` dimensions of `input` from `start`, `i32`
    /// tensors of one element; the size must be a literal or a `tosa.const`.
    pub fn slice_shape / try_slice_shape(input: impl ShapeOperand, start: impl TensorOperand, size: impl TensorOperand) -> Val<ShapeType> {
        let name = "tosa.slice_shape";
        let input = input.into_shape()?;
        let rank = shape_rank(name, &input)?;
        let start = scalar(name, "the start", start, &I32.into())?;
        let size = scalar(name, "the size", size, &I32.into())?;
        let Some(n) = const_int(&size) else {
            return Err(TypeError::new(name, "the size must be a constant"));
        };
        let first = const_int(&start).unwrap_or(0);
        expect(name, n >= 0 && first >= 0 && first + n <= rank as i64, || {
            format!("cannot slice {n} dimensions from {first} of `{}`", input.ty())
        })?;
        shape_op(name, vec![input, start, size], vec![], n as u32)
    }

    /// `tosa.assert_equal_shape`: the two shapes are equal, or broadcast to
    /// each other with `allow_broadcast`.
    pub fn assert_equal_shape / try_assert_equal_shape(input1: impl ShapeOperand, input2: impl ShapeOperand, allow_broadcast: bool) -> () {
        let name = "tosa.assert_equal_shape";
        let (a, b) = (input1.into_shape()?, input2.into_shape()?);
        let (ra, rb) = (shape_rank(name, &a)?, shape_rank(name, &b)?);
        expect(name, ra == rb, || format!("shapes `{}` and `{}` of different ranks", a.ty(), b.ty()))?;
        let attrs = vec![attr("allow_broadcast", Attr::Bool(allow_broadcast))];
        Val::unit(Op { name: name.into(), operands: vec![a, b], attrs, results: vec![] })
    }
}

/// Methods of shape values.
impl Val<ShapeType> {
    /// The rank of the shape.
    pub fn rank(&self) -> u32 {
        self.static_ty().rank
    }
}
