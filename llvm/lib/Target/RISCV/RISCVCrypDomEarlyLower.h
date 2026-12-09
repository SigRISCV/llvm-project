//===-- RISCVCrypDomEarlyLower.h - CrypDom Early IR Lowering ----*- C++ -*-===//
//
// Part of the CrypDom compiler (RISC-V cryptographic data ownership).
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_RISCV_RISCVCRYPDOMEARLYLOWER_H
#define LLVM_LIB_TARGET_RISCV_RISCVCRYPDOMEARLYLOWER_H

#include "llvm/IR/PassManager.h"

namespace llvm {

class RISCVCrypDomEarlyLowerPass
    : public PassInfoMixin<RISCVCrypDomEarlyLowerPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &AM);
  static bool isRequired() { return true; }
};

} // namespace llvm

#endif // LLVM_LIB_TARGET_RISCV_RISCVCRYPDOMEARLYLOWER_H
