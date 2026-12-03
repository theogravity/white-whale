pub(crate) struct DenseDispatch {
    pub(crate) outputs: usize,
    pub(crate) inputs: usize,
    pub(crate) tokens: usize,
    pub(crate) groups: usize,
    pub(crate) mode: i32,
    pub(crate) prefill: bool,
    pub(crate) wide_blas: bool,
    pub(crate) wide_lt: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Gemm {
    pub(crate) api: &'static str,
    pub(crate) m: usize,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pub(crate) lda: usize,
    pub(crate) ldb: usize,
    pub(crate) ldc: usize,
    pub(crate) a_b: &'static str,
    pub(crate) scale: Option<&'static str>,
}

impl DenseDispatch {
    /// Mirror the dispatch in native/dense.cu and the cuBLASLt layouts in
    /// native/prefill_dense.cuh. GEMM geometry may differ from ds_project's.
    pub(crate) fn gemm(&self) -> Option<Gemm> {
        let wide_prefill = self.prefill && self.tokens > 128;
        let group_outputs = self.outputs / self.groups;
        if wide_prefill && self.wide_lt && self.mode == 4 {
            return Some(Gemm {
                api: "cublasLtMatmul",
                m: group_outputs,
                n: self.tokens.next_multiple_of(16),
                k: self.inputs,
                lda: self.inputs,
                ldb: self.inputs,
                ldc: group_outputs,
                a_b: "e4m3",
                scale: Some("vec32_ue8m0"),
            });
        }

        let mode = match self.mode {
            5 | 6 if wide_prefill && self.wide_blas => self.mode - 5,
            mode => mode,
        };
        let a_b = match mode {
            0 => "f32",
            1 | 2 => "bf16",
            _ => return None,
        };
        Some(Gemm {
            api: "cublasGemmEx",
            m: group_outputs,
            n: self.tokens,
            k: self.inputs,
            lda: self.inputs,
            ldb: self.groups * self.inputs,
            ldc: self.outputs,
            a_b,
            scale: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packed_prefill(mode: i32, tokens: usize) -> DenseDispatch {
        DenseDispatch {
            outputs: 512,
            inputs: 5120,
            tokens,
            groups: 1,
            mode,
            prefill: true,
            wide_blas: true,
            wide_lt: true,
        }
    }

    #[test]
    fn layer1_window_lt_uses_rounded_token_count_and_mxfp8_operands() {
        assert_eq!(
            packed_prefill(4, 1777).gemm(),
            Some(Gemm {
                api: "cublasLtMatmul",
                m: 512,
                n: 1792,
                k: 5120,
                lda: 5120,
                ldb: 5120,
                ldc: 512,
                a_b: "e4m3",
                scale: Some("vec32_ue8m0"),
            })
        );
        assert_eq!(packed_prefill(4, 1792).gemm().unwrap().n, 1792);
        assert_eq!(packed_prefill(4, 129).gemm().unwrap().n, 144);
    }

    #[test]
    fn layer2_compressors_use_exact_dispatch_rows_and_bf16_operands() {
        for tokens in [1600, 1792, 192, 193] {
            assert_eq!(
                packed_prefill(6, tokens).gemm(),
                Some(Gemm {
                    api: "cublasGemmEx",
                    m: 512,
                    n: tokens,
                    k: 5120,
                    lda: 5120,
                    ldb: 5120,
                    ldc: 512,
                    a_b: "bf16",
                    scale: None,
                })
            );
        }
    }

    #[test]
    fn small_or_disabled_packed_calls_use_custom_dispatch() {
        for mode in [4, 6] {
            assert_eq!(packed_prefill(mode, 47).gemm(), None);
            assert_eq!(packed_prefill(mode, 128).gemm(), None);
            let mut dispatch = packed_prefill(mode, 1792);
            dispatch.prefill = false;
            assert_eq!(dispatch.gemm(), None);
            dispatch.prefill = true;
            dispatch.wide_blas = false;
            dispatch.wide_lt = false;
            assert_eq!(dispatch.gemm(), None);
        }
    }
}
