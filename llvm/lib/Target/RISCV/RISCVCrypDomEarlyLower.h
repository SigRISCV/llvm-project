//===-- RISCVCrypDomEarlyLower.h - CrypDom Early IR Lowering ----*- C++ -*-===//
//
// Part of the CrypDom compiler (RISC-V cryptographic data ownership).
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_RISCV_RISCVCRYPDOMEARLYLOWER_H
#define LLVM_LIB_TARGET_RISCV_RISCVCRYPDOMEARLYLOWER_H

#include "llvm/IR/PassManager.h"

namespace llvm {

class ModulePass;
class FunctionPass;

/// Early pass (PipelineStart): lowers !crypdom load/store metadata into
/// first-class ArgMemOnly intrinsics so mid-end optimizations preserve exact
/// field encryption semantics while keeping globals/allocas/libcalls clean
/// for SROA, Inline, SimplifyLibCalls, GVN, and LICM.
class RISCVCrypDomEarlyLowerPass
    : public PassInfoMixin<RISCVCrypDomEarlyLowerPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM);
  static bool isRequired() { return true; }
};

class RISCVCrypDomLateLowerPass
    : public PassInfoMixin<RISCVCrypDomLateLowerPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM);
  static bool isRequired() { return true; }
};

/// Legacy wrapper (CodeGen addIRPasses) used at -O0 / direct llc when
/// OptimizerLastEPCallback did not run.
ModulePass *createRISCVCrypDomLateLowerPass();
FunctionPass *createRISCVCrypDomSinkGEPPass();

} // namespace llvm

#endif // LLVM_LIB_TARGET_RISCV_RISCVCRYPDOMEARLYLOWER_H
