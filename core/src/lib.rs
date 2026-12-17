use ndarray::{ArrayD, ArrayViewD, IxDyn, Zip};
use numpy::{
    IntoPyArray, PyArrayDescrMethods, PyArrayDyn, PyArrayMethods, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rayon::prelude::*;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Method {
    Mean,
    Max,
    Min,
    Sum,
    Nearest,
    Mode,
}

impl Method {
    /// The one place a coarsening method is named. Drives `parse`, the error
    /// message, and the `METHODS` tuple the Python layer validates against, so
    /// a new variant cannot be half-added.
    const ALL: &'static [(&'static str, Method)] = &[
        ("mean", Method::Mean),
        ("max", Method::Max),
        ("min", Method::Min),
        ("sum", Method::Sum),
        ("nearest", Method::Nearest),
        ("mode", Method::Mode),
    ];

    fn names() -> Vec<&'static str> {
        Self::ALL.iter().map(|(name, _)| *name).collect()
    }

    /// `'mean', 'max', ...` -- the method list as it appears in errors.
    fn names_display() -> String {
        Self::names()
            .iter()
            .map(|n| format!("'{n}'"))
            .collect::<Vec<_>>()
            .join(", ")
    }

    fn parse(s: &str) -> PyResult<Self> {
        Self::ALL
            .iter()
            .find(|(name, _)| *name == s)
            .map(|(_, method)| *method)
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "method must be one of {}; got {s:?}",
                    Self::names_display()
                ))
            })
    }
}

/// numpy names of the dtypes `block_reduce` dispatches over, exported as
/// `DTYPES` so the Python layer can refuse anything else before it writes.
const DTYPES: &[&str] = &[
    "uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32", "int64", "float32", "float64",
];

/// Element types the kernel dispatches over. `nan()` is `None` for integers.
trait Element: Copy + Send + Sync + PartialOrd + 'static {
    const ZERO: Self;
    /// `sum`/`mean` accumulator: an exact wider integer for integers, f64 for
    /// floats.
    type Acc: Copy + Default + std::ops::AddAssign;
    fn widen(self) -> Self::Acc;
    fn from_sum(acc: Self::Acc) -> Self;
    fn from_mean(acc: Self::Acc, count: usize) -> Self;
    fn is_nan(self) -> bool;
    fn nan() -> Option<Self>;
    /// A Python fill value as this type; an error if it cannot be one.
    fn fill_from(obj: &Bound<'_, PyAny>) -> PyResult<Self>;
}

macro_rules! impl_element_int {
    ($acc:ty: $($t:ty),*) => {$(
        impl Element for $t {
            const ZERO: Self = 0;
            type Acc = $acc;
            fn widen(self) -> $acc { self as $acc }
            // an out-of-range sum saturates rather than wraps
            fn from_sum(acc: $acc) -> Self {
                acc.clamp(<$t>::MIN as $acc, <$t>::MAX as $acc) as $t
            }
            // integer `mean` rounds half to even (numpy's rint) instead of
            // promoting to float like xarray.coarsen
            fn from_mean(acc: $acc, count: usize) -> Self {
                let n = count as $acc;
                let (q, twice_rem) = (acc.div_euclid(n), 2 * acc.rem_euclid(n));
                let up = twice_rem > n || (twice_rem == n && q & 1 == 1);
                (q + up as $acc) as $t
            }
            fn is_nan(self) -> bool { false }
            fn nan() -> Option<Self> { None }
            fn fill_from(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
                if let Ok(v) = obj.extract::<$t>() {
                    return Ok(v);
                }
                // some files declare a float _FillValue on an integer variable
                let v: f64 = obj.extract()?;
                if v.fract() == 0.0 && v >= <$t>::MIN as f64 && v <= <$t>::MAX as f64 {
                    return Ok(v as $t);
                }
                Err(PyValueError::new_err(format!(
                    "fill_value {v} is not representable as {}",
                    stringify!($t)
                )))
            }
        }
    )*};
}

macro_rules! impl_element_float {
    ($($t:ty),*) => {$(
        impl Element for $t {
            const ZERO: Self = 0.0;
            type Acc = f64;
            fn widen(self) -> f64 { self as f64 }
            fn from_sum(acc: f64) -> Self { acc as $t }
            fn from_mean(acc: f64, count: usize) -> Self { (acc / count as f64) as $t }
            fn is_nan(self) -> bool { self.is_nan() }
            fn nan() -> Option<Self> { Some(<$t>::NAN) }
            fn fill_from(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
                Ok(obj.extract::<f64>()? as $t)
            }
        }
    )*};
}

// i64 holds any realistic window of <= 32-bit values and is about twice as
// fast as i128, which only the 64-bit types need
impl_element_int!(i64: u8, u16, u32, i8, i16, i32);
impl_element_int!(i128: u64, i64);
impl_element_float!(f32, f64);

#[inline]
fn is_missing<T: Element>(v: T, fill: Option<T>) -> bool {
    v.is_nan() || fill.is_some_and(|f| v == f)
}

/// Value emitted for a window with zero valid elements.
/// Unreachable for integer dtypes without a fill value (nothing can be missing).
#[inline]
fn all_missing_result<T: Element>(fill: Option<T>) -> T {
    fill.or_else(T::nan).unwrap_or(T::ZERO)
}

/// Reduce one window, given its elements in row-major order. `counts` is
/// scratch for `Mode`, reused across windows to avoid an allocation each.
fn reduce_window<T: Element>(
    mut w: impl Iterator<Item = T>,
    method: Method,
    fill: Option<T>,
    skipna: bool,
    counts: &mut Vec<(T, usize)>,
) -> T {
    match method {
        // corner-pick decimation: fill/skipna do not apply, which keeps the
        // op exactly composable (corner-of-corners == corner-of-native)
        Method::Nearest => w.next().expect("windows are never empty"),
        Method::Mean | Method::Sum => {
            let mut acc = T::Acc::default();
            let mut count = 0usize;
            for v in w {
                if skipna && is_missing(v, fill) {
                    continue;
                }
                acc += v.widen();
                count += 1;
            }
            if count == 0 {
                // sum over an all-missing window is 0, matching numpy nansum
                // and xarray's skipna sum; mean is fill/NaN
                return match method {
                    Method::Sum => T::ZERO,
                    _ => all_missing_result(fill),
                };
            }
            match method {
                Method::Sum => T::from_sum(acc),
                _ => T::from_mean(acc, count),
            }
        }
        Method::Max | Method::Min => {
            let mut best: Option<T> = None;
            for v in w {
                if skipna {
                    if is_missing(v, fill) {
                        continue;
                    }
                } else if v.is_nan() {
                    return v;
                }
                best = Some(match best {
                    None => v,
                    Some(b) => {
                        let take = if method == Method::Max { v > b } else { v < b };
                        if take {
                            v
                        } else {
                            b
                        }
                    }
                });
            }
            best.unwrap_or_else(|| all_missing_result(fill))
        }
        Method::Mode => {
            counts.clear();
            // shortcut: linear scan, O(cells x distinct values) per window;
            // hash or sort if continuous data in large windows matters
            for v in w {
                if skipna {
                    if is_missing(v, fill) {
                        continue;
                    }
                } else if v.is_nan() {
                    return v;
                }
                match counts.iter_mut().find(|(seen, _)| *seen == v) {
                    Some((_, n)) => *n += 1,
                    None => counts.push((v, 1)),
                }
            }
            // ties go to the lowest value, so results do not depend on position
            counts
                .iter()
                .copied()
                .reduce(|best, c| {
                    if c.1 > best.1 || (c.1 == best.1 && c.0 < best.0) {
                        c
                    } else {
                        best
                    }
                })
                .map_or_else(|| all_missing_result(fill), |(v, _)| v)
        }
    }
}

fn reduce<T: Element>(
    a: ArrayViewD<T>,
    stride: &[usize],
    method: Method,
    fill: Option<T>,
    skipna: bool,
) -> ArrayD<T> {
    // Output: max(n // s, 1) per axis. Windows are min(s, n) wide so an axis
    // smaller than its stride still yields one window; exact_chunks drops
    // trailing partial windows, reproducing coarsen(boundary="trim").
    let out_shape: Vec<usize> = a
        .shape()
        .iter()
        .zip(stride)
        .map(|(&n, &s)| (n / s).max(1))
        .collect();
    let window: Vec<usize> = a
        .shape()
        .iter()
        .zip(stride)
        .map(|(&n, &s)| s.min(n).max(1))
        .collect();

    let nd = a.ndim();
    if nd >= 2 && stride[..nd - 2].iter().all(|&s| s == 1) {
        // a strided view (e.g. a clamped edge tile) is copied once rather
        // than sent down the slower generic path
        let a = a.as_standard_layout();
        let src = a.as_slice().expect("standard layout is contiguous");
        return reduce_rows(src, a.shape(), &window, &out_shape, method, fill, skipna);
    }
    reduce_generic(a, &window, &out_shape, method, fill, skipna)
}

fn reduce_generic<T: Element>(
    a: ArrayViewD<T>,
    window: &[usize],
    out_shape: &[usize],
    method: Method,
    fill: Option<T>,
    skipna: bool,
) -> ArrayD<T> {
    let mut out = ArrayD::<T>::from_elem(IxDyn(out_shape), T::ZERO);
    Zip::from(&mut out)
        .and(a.exact_chunks(IxDyn(window)))
        .par_for_each(|o, w| {
            *o = reduce_window(w.iter().copied(), method, fill, skipna, &mut Vec::new())
        });
    out
}

/// Fast path for C-contiguous input reduced over the last two axes only:
/// windows are read as row slices, and rayon splits by output row.
fn reduce_rows<T: Element>(
    src: &[T],
    shape: &[usize],
    window: &[usize],
    out_shape: &[usize],
    method: Method,
    fill: Option<T>,
    skipna: bool,
) -> ArrayD<T> {
    let nd = shape.len();
    let (h, w) = (shape[nd - 2], shape[nd - 1]);
    let (sy, sx) = (window[nd - 2], window[nd - 1]);
    let (oh, ow) = (out_shape[nd - 2], out_shape[nd - 1]);
    let mut out = vec![T::ZERO; out_shape.iter().product()];
    out.par_chunks_mut(ow).enumerate().for_each(|(r, row)| {
        let top = (r / oh) * h + (r % oh) * sy;
        let mut counts = Vec::new();
        for (ox, o) in row.iter_mut().enumerate() {
            let x0 = ox * sx;
            let win =
                (top..top + sy).flat_map(|y| src[y * w + x0..y * w + x0 + sx].iter().copied());
            *o = reduce_window(win, method, fill, skipna, &mut counts);
        }
    });
    ArrayD::from_shape_vec(IxDyn(out_shape), out).expect("out_shape matches buffer")
}

#[pyfunction]
#[pyo3(signature = (a, stride, method, fill_value=None, skipna=true))]
fn block_reduce<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyUntypedArray>,
    stride: Vec<usize>,
    method: &str,
    fill_value: Option<Bound<'py, PyAny>>,
    skipna: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let method = Method::parse(method)?;
    let ndim = a.ndim();
    if ndim == 0 {
        return Err(PyValueError::new_err(
            "array must have at least 1 dimension",
        ));
    }
    if stride.len() != ndim {
        return Err(PyValueError::new_err(format!(
            "stride length {} does not match array ndim {ndim}",
            stride.len()
        )));
    }
    if stride.contains(&0) {
        return Err(PyValueError::new_err("stride entries must be >= 1"));
    }
    if a.shape().contains(&0) {
        return Err(PyValueError::new_err(format!(
            "array must not have a zero-length axis; got shape {:?}",
            a.shape()
        )));
    }

    macro_rules! dispatch {
        ($t:ty) => {{
            let arr = a.cast::<PyArrayDyn<$t>>()?;
            let ro = arr.readonly();
            let view = ro.as_array();
            // extracted as the array's own type: via f64 a NaN fill on an
            // integer array became 0 and large i64 fills lost precision
            let fill = fill_value
                .as_ref()
                .map(<$t as Element>::fill_from)
                .transpose()?;
            let out = py.detach(|| reduce(view, &stride, method, fill, skipna));
            Ok(out.into_pyarray(py).into_any())
        }};
    }

    let dtype = a.dtype();
    if dtype.is_equiv_to(&numpy::dtype::<f32>(py)) {
        dispatch!(f32)
    } else if dtype.is_equiv_to(&numpy::dtype::<f64>(py)) {
        dispatch!(f64)
    } else if dtype.is_equiv_to(&numpy::dtype::<u8>(py)) {
        dispatch!(u8)
    } else if dtype.is_equiv_to(&numpy::dtype::<u16>(py)) {
        dispatch!(u16)
    } else if dtype.is_equiv_to(&numpy::dtype::<u32>(py)) {
        dispatch!(u32)
    } else if dtype.is_equiv_to(&numpy::dtype::<u64>(py)) {
        dispatch!(u64)
    } else if dtype.is_equiv_to(&numpy::dtype::<i8>(py)) {
        dispatch!(i8)
    } else if dtype.is_equiv_to(&numpy::dtype::<i16>(py)) {
        dispatch!(i16)
    } else if dtype.is_equiv_to(&numpy::dtype::<i32>(py)) {
        dispatch!(i32)
    } else if dtype.is_equiv_to(&numpy::dtype::<i64>(py)) {
        dispatch!(i64)
    } else {
        Err(PyTypeError::new_err(format!(
            "unsupported dtype {dtype}; expected one of {}",
            DTYPES.join(", ")
        )))
    }
}

/// CF-pack one float to a stored integer: `round((v - offset) / scale)`,
/// NaN to `fill`, out-of-range saturating. Arithmetic stays in the input
/// precision, matching numpy.
trait Pack<T>: Copy {
    fn pack_one(self, scale: Self, offset: Self, fill: T) -> T;
}

macro_rules! impl_pack {
    ($f:ty => $($t:ty),*) => {$(
        impl Pack<$t> for $f {
            #[inline]
            fn pack_one(self, scale: $f, offset: $f, fill: $t) -> $t {
                let q = (self - offset) / scale;
                // `as` casts NaN to 0, so NaN needs its own branch; it
                // saturates everything else, including the infinities
                if q.is_nan() { fill } else { q.round_ties_even() as $t }
            }
        }
    )*};
}
impl_pack!(f32 => i8, i16, i32, i64, u8, u16, u32, u64);
impl_pack!(f64 => i8, i16, i32, i64, u8, u16, u32, u64);

/// One parallel pass, no float temporary: peak memory is the input plus the
/// output.
fn pack_array<F, T>(view: ArrayViewD<F>, scale: F, offset: F, fill: T) -> ArrayD<T>
where
    F: Pack<T> + Send + Sync,
    T: Copy + Send + Sync,
{
    Zip::from(view).par_map_collect(|&v| v.pack_one(scale, offset, fill))
}

#[pyfunction]
fn pack<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyUntypedArray>,
    scale: f64,
    offset: f64,
    fill: &Bound<'py, PyAny>,
    dtype: &str,
) -> PyResult<Bound<'py, PyAny>> {
    macro_rules! to {
        ($f:ty, $t:ty) => {{
            let arr = x.cast::<PyArrayDyn<$f>>()?;
            let ro = arr.readonly();
            let view = ro.as_array();
            // extracted as the target type so large u64 fills stay exact
            let fill: $t = fill.extract()?;
            let out = py.detach(|| pack_array(view, scale as $f, offset as $f, fill));
            Ok(out.into_pyarray(py).into_any())
        }};
    }
    macro_rules! from {
        ($f:ty) => {
            match dtype {
                "int8" => to!($f, i8),
                "int16" => to!($f, i16),
                "int32" => to!($f, i32),
                "int64" => to!($f, i64),
                "uint8" => to!($f, u8),
                "uint16" => to!($f, u16),
                "uint32" => to!($f, u32),
                "uint64" => to!($f, u64),
                other => Err(PyTypeError::new_err(format!(
                    "unsupported output dtype {other}; expected an 8 to 64 bit integer"
                ))),
            }
        };
    }

    let in_dtype = x.dtype();
    if in_dtype.is_equiv_to(&numpy::dtype::<f32>(py)) {
        from!(f32)
    } else if in_dtype.is_equiv_to(&numpy::dtype::<f64>(py)) {
        from!(f64)
    } else {
        Err(PyTypeError::new_err(format!(
            "unsupported input dtype {in_dtype}; expected f32 or f64"
        )))
    }
}

#[pymodule]
fn topozarr_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(block_reduce, m)?)?;
    m.add_function(wrap_pyfunction!(pack, m)?)?;
    m.add("METHODS", PyTuple::new(m.py(), Method::names())?)?;
    m.add("DTYPES", PyTuple::new(m.py(), DTYPES)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use proptest::prelude::*;

    /// One window by definition: no streaming, no early exits.
    fn window_oracle(cells: &[f64], method: Method, fill: Option<f64>, skipna: bool) -> f64 {
        if method == Method::Nearest {
            return cells[0];
        }
        let mut valid = cells.to_vec();
        if skipna {
            valid.retain(|v| !v.is_nan() && Some(*v) != fill);
        }
        if valid.is_empty() {
            let empty = fill.unwrap_or(f64::NAN);
            return if method == Method::Sum { 0.0 } else { empty };
        }
        if valid.iter().any(|v| v.is_nan()) {
            return f64::NAN;
        }
        valid.sort_by(f64::total_cmp);
        let sum: f64 = valid.iter().sum();
        let count = |v: f64| valid.iter().filter(|&&o| o == v).count();
        let most = valid.iter().map(|&v| count(v)).max();
        match method {
            Method::Mean => sum / valid.len() as f64,
            Method::Sum => sum,
            Method::Max => valid[valid.len() - 1],
            Method::Min | Method::Nearest => valid[0],
            // sorted, so the first with the top count is the lowest
            Method::Mode => valid
                .iter()
                .copied()
                .find(|&v| Some(count(v)) == most)
                .unwrap(),
        }
    }

    /// Whole-array oracle: slices every output cell's window out of `a`.
    fn oracle(
        a: ArrayViewD<f64>,
        stride: &[usize],
        method: Method,
        fill: Option<f64>,
        skipna: bool,
    ) -> ArrayD<f64> {
        let out: Vec<usize> = a
            .shape()
            .iter()
            .zip(stride)
            .map(|(n, s)| (n / s).max(1))
            .collect();
        ArrayD::from_shape_fn(IxDyn(&out), |cell| {
            let window = a.slice_each_axis(|ax| {
                let (start, s) = (cell[ax.axis.index()], stride[ax.axis.index()]);
                ndarray::Slice::from(start * s..((start + 1) * s).min(ax.len))
            });
            let cells: Vec<f64> = window.iter().copied().collect();
            window_oracle(&cells, method, fill, skipna)
        })
    }

    /// Debug output compares NaN equal to NaN.
    fn text(a: &ArrayD<f64>) -> String {
        format!("{:?} {:?}", a.shape(), a.iter().collect::<Vec<_>>())
    }

    fn any_method() -> impl Strategy<Value = Method> {
        (0..Method::ALL.len()).prop_map(|i| Method::ALL[i].1)
    }

    // few distinct values, all multiples of 1/4: ties and missing cells are
    // common, and sums are exact in any order
    fn cell() -> impl Strategy<Value = f64> {
        prop::sample::select(vec![f64::NAN, 0.0, -3.0, 1.25, 2.5, 4.0])
    }

    /// An array of 1 to 5 axes and a stride for each, some longer than the axis.
    fn array_and_stride() -> impl Strategy<Value = (ArrayD<f64>, Vec<usize>)> {
        prop::collection::vec((1usize..=5, 1usize..=3), 1..=5).prop_flat_map(|axes| {
            let (shape, stride): (Vec<usize>, Vec<usize>) = axes.into_iter().unzip();
            prop::collection::vec(cell(), shape.iter().product::<usize>()).prop_map(move |v| {
                let a = ArrayD::from_shape_vec(IxDyn(&shape), v).unwrap();
                (a, stride.clone())
            })
        })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(2000))]

        #[test]
        fn reduce_matches_oracle(
            (a, stride) in array_and_stride(),
            method in any_method(),
            fill in prop::option::of(prop::sample::select(vec![0.0, 4.0, -9999.0])),
            skipna: bool,
            contiguous: bool,
        ) {
            // flipped views are tested from Python: ndarray's debug build
            // panics on exact_chunks over a negative stride
            let view = if contiguous { a.view() } else { a.view().reversed_axes() };
            let got = reduce(view.view(), &stride, method, fill, skipna);
            let want = oracle(view, &stride, method, fill, skipna);
            prop_assert_eq!(text(&got), text(&want));
        }

        #[test]
        fn integer_mean_and_sum_are_exact(v in prop::collection::vec(any::<i64>(), 1..9)) {
            let a = ArrayD::from_shape_vec(IxDyn(&[v.len()]), v.clone()).unwrap();
            let run = |method| reduce(a.view(), &[v.len()], method, None, true)[[0]];
            let (sum, n) = (v.iter().map(|&x| x as i128).sum::<i128>(), v.len() as i128);
            let bounds = (i64::MIN as i128, i64::MAX as i128);
            prop_assert_eq!(run(Method::Sum) as i128, sum.clamp(bounds.0, bounds.1));
            // nearest integer, and the even one when two are equally near
            let mean = run(Method::Mean) as i128;
            let off = 2 * (sum - mean * n).abs();
            prop_assert!(off < n || (off == n && mean % 2 == 0), "{sum}/{n} gave {mean}");
        }

        #[test]
        fn small_integers_agree_with_exact_floats(
            v in prop::collection::vec(any::<i8>(), 1..9),
            fill: Option<i8>,
            method in any_method(),
        ) {
            let n = v.len();
            let a = ArrayD::from_shape_vec(IxDyn(&[n]), v).unwrap();
            let got = reduce(a.view(), &[n], method, fill, true)[[0]];
            let cells: Vec<f64> = a.iter().map(|&x| x as f64).collect();
            let want = window_oracle(&cells, method, fill.map(f64::from), true);
            prop_assert_eq!(got, want.round_ties_even() as i8);
        }

        #[test]
        fn nearest_composes_across_steps(v in prop::collection::vec(any::<u8>(), 144)) {
            // corner of corners is the corner of the native window
            let a = ArrayD::from_shape_vec(IxDyn(&[12, 12]), v).unwrap();
            let step = |a: ArrayViewD<u8>, s| reduce(a, &[s, s], Method::Nearest, None, true);
            prop_assert_eq!(step(step(a.view(), 2).view(), 3), step(a.view(), 6));
        }

        #[test]
        fn pack_matches_definition(
            v in prop::collection::vec(prop_oneof![cell(), any::<f64>()], 1..20),
            scale in prop::sample::select(vec![0.5, 1.0, -2.0, 1e-4]),
            offset in prop::sample::select(vec![0.0, 10.25]),
        ) {
            let x = ArrayD::from_shape_vec(IxDyn(&[v.len()]), v).unwrap();
            let out: ArrayD<i16> = pack_array(x.view(), scale, offset, -9999);
            for (&x, &got) in x.iter().zip(&out) {
                let q = (x - offset) / scale;
                let want = if q.is_nan() {
                    -9999.0
                } else {
                    q.round_ties_even().clamp(i16::MIN as f64, i16::MAX as f64)
                };
                prop_assert_eq!(got as f64, want);
            }
        }
    }

    #[test]
    fn unknown_method_lists_the_known_ones() {
        assert_eq!(
            Method::names_display(),
            "'mean', 'max', 'min', 'sum', 'nearest', 'mode'"
        );
        for &(name, method) in Method::ALL {
            assert_eq!(Method::parse(name).unwrap(), method);
        }
        assert!(Method::parse("median").is_err());
    }

    #[test]
    fn first_of_equal_zeros_wins() {
        // -0.0 == 0.0: the stored sign must not depend on the comparison used
        for method in [Method::Max, Method::Min] {
            for (pair, negative) in [([0.0f32, -0.0], false), ([-0.0, 0.0], true)] {
                let a = ArrayD::from_shape_vec(vec![2], pair.to_vec()).unwrap();
                let out = reduce(a.view(), &[2], method, None, true);
                assert_eq!(out[[0]].is_sign_negative(), negative);
            }
        }
    }

    #[test]
    fn mode_does_not_compose() {
        // 10 wins three quadrants 2-1-1, but 80 has more cells overall. This
        // is the limitation documented for chained levels.
        let a = array![
            [10u8, 10, 10, 10],
            [80, 20, 80, 20],
            [10, 10, 80, 80],
            [80, 20, 80, 80]
        ]
        .into_dyn();
        let step = |a: ArrayViewD<u8>, s| reduce(a, &[s, s], Method::Mode, None, true);
        let chained = step(step(a.view(), 2).view(), 2);
        assert_eq!((chained[[0, 0]], step(a.view(), 4)[[0, 0]]), (10, 80));
    }

    #[test]
    fn pack_saturates_64_bit_integers() {
        let x = array![1e30, -1e30, f64::INFINITY, f64::NEG_INFINITY, f64::NAN].into_dyn();
        let signed: ArrayD<i64> = pack_array(x.view(), 1.0, 0.0, 7);
        let want = array![i64::MAX, i64::MIN, i64::MAX, i64::MIN, 7];
        assert_eq!(signed, want.into_dyn());
        let unsigned: ArrayD<u64> = pack_array(x.view(), 1.0, 0.0, u64::MAX - 1);
        let want = array![u64::MAX, 0, u64::MAX, 0, u64::MAX - 1];
        assert_eq!(unsigned, want.into_dyn());
    }

    #[test]
    fn pack_f32_stays_in_f32() {
        // 0.35f32 / 0.1f32 is the tie 3.5 in f32 (packs to 4); widened to
        // f64 the same inputs give 3.4999999 (packs to 3)
        let (v, scale) = (0.35f32, 0.1f32);
        assert_eq!(((v as f64) / (scale as f64)).round_ties_even() as i16, 3);
        let out: ArrayD<i16> = pack_array(array![v].into_dyn().view(), scale, 0.0, 0);
        assert_eq!(out[[0]], 4);
    }
}
