mod common;

use common::{check, check_fn, op_names};
use high_mlir::{
    Attr, BF16, F16, F32, FloatType, I1, I8, I16, I32, I64, IntType, TensorType, Ty, Val, builtin, sig, tensor, tosa,
    tosa::{BlockSize, ConvOpts, NanMode, ResizeMode, RoundingMode, ShapeType},
};

#[test]
fn elementwise() {
    let text = check_fn(|| {
        sig!(fn f(tensor![F32; 2, 3], tensor![F32; 1, 3], tensor![I32; 2, 3], tensor![I1; 2, 1]) -> tensor![F32; 2, 3])
            .define(|x, b, i, p| {
                let y = tosa::add(&x, &b);
                assert_eq!(y.ty().to_string(), "tensor<2x3xf32>");
                let y = tosa::sub(&y, 1.0);
                let y = tosa::mul(&y, &b, 0);
                let y = tosa::pow(&y, 2.0);
                let y = tosa::maximum(&y, 0.0, NanMode::Ignore);
                let y = tosa::minimum(&y, &x, ());
                for f in [tosa::abs, tosa::ceil, tosa::floor, tosa::exp, tosa::log, tosa::erf] {
                    let _ = f(y.clone().erase());
                }
                for f in [tosa::sigmoid, tosa::tanh, tosa::reciprocal, tosa::rsqrt, tosa::sin, tosa::cos, tosa::identity] {
                    let _ = f(y.clone().erase());
                }
                let _ = tosa::negate(&y, 0.0, 0.0);
                let y = tosa::clamp(&y, 0.0, 6.0, ());
                let c = tosa::greater(&y, &x);
                assert_eq!(c.ty().to_string(), "tensor<2x3xi1>");
                let c = tosa::logical_and(&c, &p);
                let c = tosa::logical_or(&c, tosa::equal(&x, &y));
                let c = tosa::logical_xor(&c, tosa::greater_equal(&x, 1.0));
                let c = tosa::logical_not(&c);
                let _ = (tosa::reduce_all(&c, 0), tosa::reduce_any(&c, 1));
                let j = tosa::intdiv(&i, 3);
                let j = tosa::bitwise_and(&j, tosa::bitwise_or(&i, tosa::bitwise_xor(&i, 5)));
                let j = tosa::bitwise_not(&j);
                let j = tosa::logical_left_shift(&j, 1);
                let j = tosa::logical_right_shift(&j, 1);
                let j = tosa::arithmetic_right_shift(&j, 2, true);
                let _ = tosa::clz(&j);
                let _ = tosa::clamp(&j, -3, 3, ());
                let ij = tosa::mul(&j, &i, 0);
                assert_eq!(ij.ty().to_string(), "tensor<2x3xi32>");
                tosa::select(&p, &y, &x).into()
            });
    });
    assert!(text.contains("tosa.add %arg0, %arg1 : (tensor<2x3xf32>, tensor<1x3xf32>) -> tensor<2x3xf32>"), "{text}");
    assert!(text.contains("\"tosa.const\"() {values = dense<1.0> : tensor<1x1xf32>}"), "{text}");
    assert!(text.contains("nan_mode = #tosa.nan_mode<IGNORE>"), "{text}");
    assert!(text.contains("min_val = 0.0 : f32, max_val = 6.0 : f32"), "{text}");
    assert!(text.contains("round = true"), "{text}");
    for op in ["tosa.select", "tosa.logical_not", "tosa.clz", "tosa.negate", "tosa.reduce_any"] {
        assert!(op_names(&text).contains(&op), "{op}: {text}");
    }
}

#[test]
fn integer_mul_table_rescale() {
    let text = check_fn(|| {
        sig!(fn f(tensor![I8; 4, 8], tensor![I16; 4, 8], tensor![I8; 256], tensor![I16; 513]) -> tensor![I32; 4, 8])
            .define(|a, b, t8, t16| {
                let p = tosa::mul(&a, &a, 0);
                assert_eq!(p.ty().to_string(), "tensor<4x8xi32>");
                let _ = tosa::table(&a, &t8);
                let wide = tosa::table(&b, &t16);
                assert_eq!(wide.ty().to_string(), "tensor<4x8xi32>");
                let r = tosa::rescale(&a, 1 << 30, 30, 0, 0, I32, ());
                let _ = tosa::rescale(&p, 1 << 30, 30, 0, -128, I8, RoundingMode::DoubleRound);
                let pc = tosa::const_(Attr::Dense(
                    (0..8).map(|v| Attr::Int(1 << 20 | v, I32.into())).collect(),
                    Ty::tensor([Some(8)], I32),
                ));
                let shifts = tosa::const_splat(20, Ty::tensor([Some(8)], I8));
                let _ = tosa::rescale(&a, &pc, &shifts, 0, 0, I16, ());
                tosa::add(&r, &p).into()
            });
    });
    assert!(text.contains("rounding_mode = #tosa.rounding_mode<SINGLE_ROUND>"), "{text}");
    assert!(text.contains("per_channel = true"), "{text}");
    assert!(text.contains("scale32 = true"), "{text}");
}

#[test]
fn reductions_and_layout() {
    let text = check_fn(|| {
        sig!(fn f(tensor![F32; 2, 3, 4]) -> tensor![F32; 4, 2, 3]).define(|x| {
            let s = tosa::reduce_sum(&x, 2);
            assert_eq!(s.ty().to_string(), "tensor<2x3x1xf32>");
            let _ = tosa::reduce_product(&x, 0);
            let _ = tosa::reduce_max(&x, 1, NanMode::Ignore);
            let _ = tosa::reduce_min(&x, 1, ());
            let am = tosa::argmax(&x, 1, ());
            assert_eq!(am.ty().to_string(), "tensor<2x4xi32>");
            let c = tosa::concat([&x, &x], 1);
            assert_eq!(c.ty().to_string(), "tensor<2x6x4xf32>");
            let r = tosa::reshape(&c, [4, -1]);
            assert_eq!(r.ty().to_string(), "tensor<4x12xf32>");
            let shape = tosa::const_shape([6, 8]);
            let _ = tosa::reshape(&r, &shape);
            let p = tosa::pad(&x, [0, 0, 1, 1, 2, 0], 0.0);
            assert_eq!(p.ty().to_string(), "tensor<2x5x6xf32>");
            let s = tosa::slice(&p, [0, 1, 0], [2, 3, -1]);
            assert_eq!(s.ty().to_string(), "tensor<2x3x6xf32>");
            let t = tosa::tile(&x, [1, 2, 1]);
            assert_eq!(t.ty().to_string(), "tensor<2x6x4xf32>");
            let _ = tosa::reverse(&x, 2);
            tosa::transpose(&x, [2, 0, 1]).into()
        });
    });
    assert!(text.contains("tosa.const_shape {values = dense<[4, -1]> : tensor<2xindex>} : () -> !tosa.shape<2>"), "{text}");
    assert!(text.contains("perms = array<i32: 2, 0, 1>"), "{text}");
    assert!(text.contains("tosa.concat %arg0, %arg0 {axis = 1 : i32}"), "{text}");
}

#[test]
fn dynamic_shapes() {
    let text = check_fn(|| {
        sig!(fn f(tensor![F32; ?, 3], tensor![F32; 1, 3]) -> tensor![F32; ?, 3]).define(|x, b| {
            let y = tosa::add(&x, &b);
            assert_eq!(y.ty().to_string(), "tensor<?x3xf32>");
            let d = tosa::dim(&x, 0);
            let shape = tosa::concat_shape([d.erase(), tosa::const_shape([3]).erase()]);
            assert_eq!(shape.rank(), 2);
            let r = tosa::reshape(&y, &shape);
            assert_eq!(r.ty().to_string(), "tensor<?x?xf32>");
            y.into()
        });
    });
    assert!(text.contains("tosa.dim %arg0 {axis = 0 : i32} : (tensor<?x3xf32>) -> !tosa.shape<1>"), "{text}");
}

type ShapeFn = fn(&Val<ShapeType>, &Val<ShapeType>) -> Val<ShapeType>;

#[test]
fn shape_operations() {
    let text = check_fn(|| {
        sig!(fn f(tensor![F32; 2, 3, 4]) -> tensor![F32; 2, 3, 4]).define(|x| {
            let a = tosa::const_shape([2, 3, 4]);
            let b = tosa::const_shape([1, 1, 2]);
            let binary: [ShapeFn; 8] = [
                |a, b| tosa::add_shape(a, b),
                |a, b| tosa::sub_shape(a, b),
                |a, b| tosa::mul_shape(a, b),
                |a, b| tosa::div_ceil_shape(a, b),
                |a, b| tosa::div_floor_shape(a, b),
                |a, b| tosa::max_shape(a, b),
                |a, b| tosa::min_shape(a, b),
                |a, b| tosa::mod_shape(a, b),
            ];
            for f in binary {
                assert_eq!(f(&a, &b).ty().to_string(), "!tosa.shape<3>");
            }
            let _ = (tosa::exp2_shape(&b), tosa::log2_ceil_shape(&b), tosa::log2_floor_shape(&b));
            let s = tosa::slice_shape(&a, 1, 2);
            assert_eq!(s.rank(), 2);
            assert!(tosa::try_slice_shape(&a, 2, 2).is_err());
            tosa::assert_equal_shape(&a, [2, 3, 4], false);
            tosa::reshape(&x, &a).into()
        });
    });
    assert!(text.contains("tosa.assert_equal_shape %"), "{text}");
    assert!(text.contains("tosa.slice_shape %"), "{text}");
}

#[test]
fn convolutions_and_pooling() {
    let text = check_fn(|| {
        sig!(fn f(tensor![F32; 1, 8, 8, 3], tensor![F32; 4, 3, 3, 3], tensor![F32; 1, 4, 8, 8, 3]) -> tensor![F32; 1, 4, 4, 4])
            .define(|x, w, x3| {
                let c = tosa::conv2d(&x, &w, 0.0, 0.0, 0.0, [1, 0, 1, 0], [2, 2], [1, 1], ());
                assert!(tosa::try_conv2d(&x, &w, 0.0, 0.0, 0.0, [1, 1, 1, 1], [2, 2], [1, 1], ()).is_err());
                assert_eq!(c.ty().to_string(), "tensor<1x4x4x4xf32>");
                let bias = tosa::const_splat(0.5, Ty::tensor([Some(4)], F32));
                let _ = tosa::conv2d(&x, &w, &bias, 0.0, 0.0, [0, 0, 0, 0], [1, 1], [2, 2], ConvOpts { local_bound: true, ..().into() });
                let dw = tosa::const_splat(1.0, Ty::tensor([Some(3), Some(3), Some(3), Some(2)], F32));
                let d = tosa::depthwise_conv2d(&x, &dw, 0.0, 0.0, 0.0, [1, 1, 1, 1], [1, 1], [1, 1], ());
                assert_eq!(d.ty().to_string(), "tensor<1x8x8x6xf32>");
                let tw = tosa::const_splat(1.0, Ty::tensor([Some(2), Some(3), Some(3), Some(3)], F32));
                let t = tosa::transpose_conv2d(&x, &tw, 0.0, 0.0, 0.0, [0, 0, 0, 0], [2, 2], ());
                assert_eq!(t.ty().to_string(), "tensor<1x17x17x2xf32>");
                let w3 = tosa::const_splat(1.0, Ty::tensor([Some(2), Some(1), Some(3), Some(3), Some(3)], F32));
                let c3 = tosa::conv3d(&x3, &w3, 0.0, 0.0, 0.0, [0, 0, 1, 1, 1, 1], [1, 1, 1], [1, 1, 1], F32);
                assert_eq!(c3.ty().to_string(), "tensor<1x4x8x8x2xf32>");
                let a = tosa::avg_pool2d(&x, 0.0, 0.0, [2, 2], [2, 2], [0, 0, 0, 0], ());
                assert_eq!(a.ty().to_string(), "tensor<1x4x4x3xf32>");
                let m = tosa::max_pool2d(&x, [3, 3], [1, 1], [1, 1, 1, 1], NanMode::Ignore);
                assert_eq!(m.ty().to_string(), "tensor<1x8x8x3xf32>");
                let ma = tosa::max_pool2d_adaptive(&x, [2, 2], [2, 2], [0, 0, 0, 0], ());
                assert_eq!(ma.ty().to_string(), "tensor<1x4x4x3xf32>");
                let aa = tosa::avg_pool2d_adaptive(&x, 0.0, 0.0, [2, 2], [2, 2], [0, 0, 0, 0], F32);
                assert_eq!(aa.ty().to_string(), "tensor<1x4x4x3xf32>");
                c.into()
            });
    });
    assert!(text.contains("acc_type = f32"), "{text}");
    assert!(text.contains("local_bound = true"), "{text}");
    assert!(text.contains("dilation = array<i64: 2, 2>"), "{text}");
    assert!(text.contains("out_pad = array<i64: 0, 0, 0, 0>"), "{text}");
}

#[test]
fn quantized_convolution() {
    let text = check_fn(|| {
        sig!(fn f(tensor![I8; 1, 8, 8, 3], tensor![I8; 4, 1, 1, 3], tensor![I32; 4]) -> tensor![I32; 1, 8, 8, 4]).define(|x, w, b| {
            let c = tosa::conv2d(&x, &w, &b, -128, 0, [0, 0, 0, 0], [1, 1], [1, 1], ());
            assert_eq!(c.ty().to_string(), "tensor<1x8x8x4xi32>");
            let _ = tosa::avg_pool2d(&x, -128, -128, [2, 2], [2, 2], [0, 0, 0, 0], ());
            c.into()
        });
    });
    assert!(text.contains("acc_type = i32"), "{text}");
    assert!(text.contains("dense<-128> : tensor<1xi8>"), "{text}");
}

#[test]
fn matmul_fft_gather() {
    let text = check_fn(|| {
        sig!(fn f(tensor![F16; 2, 4, 8], tensor![F16; 2, 8, 5], tensor![I32; 2, 3], tensor![F32; 1, 4, 8])
            -> tensor![F16; 2, 4, 5])
        .define(|a, b, idx, re| {
            let m = tosa::matmul(&a, &b, 0.0, 0.0, ());
            assert_eq!(m.ty().to_string(), "tensor<2x4x5xf16>");
            let wide = tosa::matmul(&a, &b, 0.0, 0.0, F32);
            assert_eq!(wide.ty().to_string(), "tensor<2x4x5xf32>");
            let bt = tosa::transpose(&b, [0, 2, 1]);
            let _ = tosa::matmul_t(&a, &bt, 0.0, 0.0, ());
            let g = tosa::gather(&b, &idx);
            assert_eq!(g.ty().to_string(), "tensor<2x3x5xf16>");
            let s = tosa::scatter(&b, &idx, &g);
            let _ = s;
            let rg = tosa::row_gather(&b, &idx, 1);
            assert_eq!(rg.ty().to_string(), "tensor<2x3x5xf16>");
            let (r, i) = tosa::rfft2d(&re, false);
            assert_eq!(r.ty().to_string(), "tensor<1x4x5xf32>");
            let _ = (i,);
            let (fr, fi) = tosa::fft2d(&re, &re, true, true);
            let _ = (fr, fi);
            m.into()
        });
    });
    assert!(text.contains("tosa.matmul %arg0, %arg1, %"), "{text}");
    assert!(text.contains("inverse = true"), "{text}");
}

#[test]
fn resize_and_cast() {
    let text = check_fn(|| {
        sig!(fn f(tensor![F32; 1, 4, 4, 2], tensor![I8; 1, 4, 4, 2]) -> tensor![F32; 1, 7, 7, 2]).define(|x, q| {
            let r = tosa::resize(&x, [2, 1, 2, 1], [0, 0], [0, 0], ResizeMode::Bilinear);
            assert_eq!(r.ty().to_string(), "tensor<1x7x7x2xf32>");
            let rq = tosa::resize(&q, [2, 1, 2, 1], [0, 0], [0, 0], ResizeMode::Bilinear);
            assert_eq!(rq.ty().to_string(), "tensor<1x7x7x2xi32>");
            let _ = tosa::resize(&q, [2, 1, 2, 1], [0, 0], [0, 0], ResizeMode::NearestNeighbor);
            let i = tosa::cast(&x, I32);
            let _ = tosa::cast(&i, BF16);
            r.into()
        });
    });
    assert!(text.contains("mode = #tosa.resize_mode<BILINEAR>"), "{text}");
    assert!(text.contains("tosa.cast %arg0 : (tensor<1x4x4x2xf32>) -> tensor<1x4x4x2xi32>"), "{text}");
}

#[test]
fn block_scaled() {
    let fp8 = FloatType::F8E4M3FN;
    let e8 = FloatType::F8E8M0FNU;
    let text = check_fn(|| {
        sig!(fn f(tensor![F32; 4, 64], tensor![fp8; 2, 4, 64], tensor![e8; 2, 4, 2], tensor![I32; 2, 3],
                  tensor![fp8; 1, 4, 4, 64], tensor![e8; 1, 4, 4, 2], tensor![fp8; 8, 1, 1, 64], tensor![e8; 8, 1, 1, 2]))
        .define(|x, d, s, idx, xd, xs, wd, ws| {
            let (data, scale) = tosa::cast_to_block_scaled(&x, fp8, BlockSize::Size32);
            assert_eq!(scale.ty().to_string(), "tensor<4x2xf8E8M0FNU>");
            let back = tosa::cast_from_block_scaled(&data, &scale, F32, BlockSize::Size32);
            let _ = back;
            let m = tosa::matmul_t_block_scaled(&d, &s, &d, &s, BlockSize::Size32);
            assert_eq!(m.ty().to_string(), "tensor<2x4x4xf32>");
            let r = tosa::reshape_block_scaled([&data, &scale], [8, 32], BlockSize::Size32);
            assert_eq!(r[1].ty().to_string(), "tensor<8x1xf8E8M0FNU>");
            let g = tosa::row_gather_block_scaled([&d, &s], &idx, 1, BlockSize::Size32);
            assert_eq!(g.len(), 2);
            let c = tosa::conv2d_block_scaled(&xd, &xs, &wd, &ws, 0.0, [0, 0, 0, 0], [1, 1], [1, 1], BlockSize::Size32);
            assert_eq!(c.ty().to_string(), "tensor<1x4x4x8xf32>");
            ().into()
        });
    });
    assert!(text.contains("block_size = #tosa.block_size<BLOCK_SIZE_32>"), "{text}");
    assert!(text.contains("tosa.row_gather_block_scaled %"), "{text}");
}

#[test]
fn control_flow() {
    let text = check_fn(|| {
        sig!(fn f(tensor![I1], tensor![F32; 2, 3]) -> tensor![F32; 2, 3]).define(|c, x| {
            let r = tosa::cond_if(&c, [&x], |a| tosa::add(&a[0], &a[0]).into(), |a| a[0].clone().into());
            let w = tosa::while_loop(
                [tosa::const_splat(0, Ty::tensor([], I32)).erase(), r[0].clone()],
                |a| tosa::greater(10, &a[0]),
                |a| (tosa::add(&a[0], 1), tosa::mul(&a[1], 2.0, 0)).into(),
            );
            assert_eq!(w.len(), 2);
            let outer = tosa::cond_if(&c, Vec::<Val>::new(), |_| x.clone().into(), |_| tosa::exp(&x).into());
            outer[0].clone().into()
        });
    });
    assert!(text.contains("\"tosa.cond_if\"(%arg0, %arg1) ({"), "{text}");
    assert!(text.contains("\"tosa.while_loop\"("), "{text}");
    assert!(text.contains("tosa.yield %"), "{text}");
}

#[test]
fn variables_custom_apply_scale() {
    let module = builtin::module(|| {
        tosa::variable("state", Ty::tensor([Some(2), Some(3)], F32));
        tosa::variable_with_value("counter", Attr::Dense(vec![Attr::Int(1, I32.into()), Attr::Int(2, I32.into())], Ty::tensor([Some(2)], I32)));
        sig!(fn f(tensor![F32; 2, 3], tensor![I32; 4], tensor![I8; 4], I32, I32, I8) -> I32).define(|x, v, sh, a, m, s| {
            let old = tosa::variable_read("state", Ty::tensor([Some(2), Some(3)], F32));
            tosa::variable_write("state", tosa::add(&old, &x));
            let out = tosa::custom("my_op", "my_domain", "", [&x], [Ty::tensor([Some(2), Some(3)], F32)]);
            assert_eq!(out.len(), 1);
            let vt: Val<TensorType> = tosa::apply_scale(&v, &v, &sh, RoundingMode::SingleRound);
            let _ = vt;
            let r: Val<IntType> = tosa::apply_scale(&a, &m, &s, RoundingMode::DoubleRound);
            r.into()
        });
    });
    let text = check(&module);
    assert!(text.contains("tosa.variable @state : tensor<2x3xf32>"), "{text}");
    assert!(text.contains("tosa.variable @counter = dense<[1, 2]> : tensor<2xi32>"), "{text}");
    assert!(text.contains("tosa.variable_read @state : tensor<2x3xf32>"), "{text}");
    assert!(text.contains("tosa.variable_write @state, %"), "{text}");
    assert!(text.contains("operator_name = \"my_op\""), "{text}");
    assert!(text.contains("tosa.apply_scale %arg3, %arg4, %arg5 {rounding_mode = #tosa.rounding_mode<DOUBLE_ROUND>} : (i32, i32, i8) -> i32"), "{text}");
}

#[test]
fn type_errors() {
    builtin::module(|| {
        sig!(fn f(tensor![F32; 2, 3], tensor![F32; 3, 2], tensor![I32; 2, 3], tensor![F32; 2, 3, 4], I64)).define(|x, y, i, x3, n| {
            assert!(tosa::try_add(&x, &y).is_err()); // incompatible shapes
            assert!(tosa::try_add(&x, &i).is_err()); // element types
            assert!(tosa::try_add(&x, &x3).is_err()); // ranks
            assert!(tosa::try_add(1.0, 2.0).is_err()); // no tensor
            assert!(tosa::try_abs(&n).is_err());
            assert!(tosa::try_reduce_sum(&x, 2).is_err());
            assert!(tosa::try_transpose(&x, [0, 0]).is_err());
            assert!(tosa::try_reshape(&x, [4, 2]).is_err());
            assert!(tosa::try_pad(&x, [1, 1], 0.0).is_err());
            assert!(tosa::try_matmul(&x3, &x3, 0.0, 0.0, ()).is_err());
            assert!(tosa::try_conv2d(&x, &x, 0.0, 0.0, 0.0, [0; 4], [1, 1], [1, 1], ()).is_err());
            assert!(tosa::try_max_pool2d(&x, [2, 2], [0, 1], [0; 4], ()).is_err());
            assert!(tosa::try_select(&x, &x, &x).is_err());
            assert!(tosa::try_clamp(&i, 0.5, 1, ()).is_err());
            assert!(tosa::try_const_(Attr::str("x")).is_err());
            assert!(tosa::try_cond_if(&x, [&x], |a| a[0].clone().into(), |a| a[0].clone().into()).is_err());
            ().into()
        });
    });
}
