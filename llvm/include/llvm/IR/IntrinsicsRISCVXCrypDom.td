//===- IntrinsicsRISCVXCrypDom.td - CrypDom intrinsics -----*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// CrypDom (xcrypdom0p1) IR intrinsics with precise memory attributes so
// mid-end optimizations (GVN/CSE/LICM/DSE/Inliner) continue to work cleanly.
//
//===----------------------------------------------------------------------===//

let TargetPrefix = "riscv" in {
  // Field-domain encrypted loads:
  //   lf.d(ptr base, i64 fid) -> i64
  //   lf.c(ptr base, i64 fid) -> ptr
  def int_riscv_crypdom_lf_d
      : DefaultAttrsIntrinsic<[llvm_i64_ty], [llvm_ptr_ty, llvm_i64_ty],
                  [IntrArgMemOnly, IntrReadMem, NoCapture<ArgIndex<0>>,
                   ReadOnly<ArgIndex<0>>, ImmArg<ArgIndex<1>>],
                  "", [SDNPMemOperand]>;
  def int_riscv_crypdom_lf_c
      : DefaultAttrsIntrinsic<[llvm_ptr_ty], [llvm_ptr_ty, llvm_i64_ty],
                  [IntrArgMemOnly, IntrReadMem, NoCapture<ArgIndex<0>>,
                   ReadOnly<ArgIndex<0>>, ImmArg<ArgIndex<1>>],
                  "", [SDNPMemOperand]>;

  // Field-domain encrypted stores:
  //   sf.d(i64 val, ptr base, i64 fid)
  //   sf.c(ptr val, ptr base, i64 fid)
  // Note: ArgIndex<0> on sf.c is the pointer value being stored (may escape),
  // while ArgIndex<1> is the destination address (nocapture, writeonly).
  def int_riscv_crypdom_sf_d
      : DefaultAttrsIntrinsic<[], [llvm_i64_ty, llvm_ptr_ty, llvm_i64_ty],
                  [IntrArgMemOnly, IntrWriteMem, NoCapture<ArgIndex<1>>,
                   WriteOnly<ArgIndex<1>>, ImmArg<ArgIndex<2>>],
                  "", [SDNPMemOperand]>;
  def int_riscv_crypdom_sf_c
      : DefaultAttrsIntrinsic<[], [llvm_ptr_ty, llvm_ptr_ty, llvm_i64_ty],
                  [IntrArgMemOnly, IntrWriteMem, ReadNone<ArgIndex<0>>,
                   NoCapture<ArgIndex<1>>, WriteOnly<ArgIndex<1>>,
                   ImmArg<ArgIndex<2>>],
                  "", [SDNPMemOperand]>;

  // Domain allocation / revocation:
  //   setoid(ptr) -> ptr : IntrNoMem + IntrHasSideEffects prevents CSE/GVN
  //                        from merging two setoid calls into the same OID
  //                        while not aliasing normal program memory.
  //   rstoid(ptr) -> ptr : pure value-preserving ShadowReg clear.
  def int_riscv_crypdom_setoid
      : DefaultAttrsIntrinsic<[llvm_ptr_ty], [llvm_ptr_ty],
                  [IntrNoMem, IntrHasSideEffects]>;
  def int_riscv_crypdom_rstoid
      : DefaultAttrsIntrinsic<[llvm_ptr_ty], [llvm_ptr_ty],
                  [IntrNoMem, IntrSpeculatable]>;
}
