//===-- RISCVCrypDomVRegClassifier.cpp - CrypDom SSA VReg Lattice & MIR Verifier ===//
//
// Part of the CrypDom compiler (RISC-V cryptographic data ownership).
//
// 1. Pre-RA SSA MachineIR Pass (RISCVCrypDomVRegClassifier):
//    Computes the 3-state lattice {PlainData, RandData, DomPtr} for every GPR
//    virtual register before Register Allocation so storeRegToStackSlot /
//    loadRegFromStackSlot emit exact CD_SF_C/CD_LF_C (DomPtr), CD_SF_D/CD_LF_D
//    (RandData, or PlainData under -mcrypdom-spill=all), or SD/LD (PlainData
//    under -mcrypdom-spill=ptr-only).
//
// 2. On-demand helper (classifyCrypDomVRegOnDemand):
//    Handles newly created child virtual registers from SplitKit / InlineSpiller
//    during Register Allocation by walking their def/COPY chain back to the
//    pre-RA classified register or defining CrypDom instruction.
//
// 3. Post-PEI MIR Verifier (RISCVCrypDomMIRVerifier):
//    Verifies zero CrypDom instructions inside __raw functions, valid 3-bit
//    FIDs, 8-byte aligned offsets on LF/SF, and consistent spill slot classes.
//
//===----------------------------------------------------------------------===//

#include "RISCV.h"
#include "RISCVInstrInfo.h"
#include "RISCVMachineFunctionInfo.h"
#include "RISCVSubtarget.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineMemOperand.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/PseudoSourceValue.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Instructions.h"
#include "llvm/Support/ErrorHandling.h"

using namespace llvm;
using RegClass = RISCVMachineFunctionInfo::CrypDomRegClass;

namespace {

static RegClass joinRegClass(RegClass A, RegClass B) {
  if (A == RegClass::Unknown)
    return B;
  if (B == RegClass::Unknown)
    return A;
  if (A == B)
    return A;
  // DomPtr joined with PlainData (e.g. `cond ? ptr : NULL`) -> DomPtr, because
  // hardware SF.C/LF.C accept BOTH V=1 tagged pointers AND V=0 canonical NULL!
  if (A == RegClass::DomPtr || B == RegClass::DomPtr)
    return RegClass::DomPtr;
  if (A == RegClass::RandData || B == RegClass::RandData)
    return RegClass::RandData;
  return RegClass::PlainData;
}

static bool isPhysArgReg(Register R, unsigned &ArgIdx) {
  if (R >= RISCV::X10 && R <= RISCV::X17) {
    ArgIdx = R - RISCV::X10;
    return true;
  }
  if (R >= RISCV::X28 && R <= RISCV::X31) {
    ArgIdx = 8 + (R - RISCV::X28);
    return true;
  }
  return false;
}

/// Inspect the IR function parameters to determine which GPR argument registers
/// (a0..a7, and t3..t6 for FastCC) carry pointer-typed values on entry to MF.
static void collectPointerArgRegs(const MachineFunction &MF,
                                  SmallVectorImpl<bool> &IsPtrArgReg) {
  const Function &F = MF.getFunction();
  bool IsFastCC = (F.getCallingConv() == CallingConv::Fast);
  unsigned MaxGPRs = IsFastCC ? 12 : 8;
  IsPtrArgReg.assign(12, false);
  // main(argc, argv, envp) receives raw kernel stack pointers (V==0) before
  // __crypdom_wrap_argv/__crypdom_wrap_envp wrap them.
  if (F.getName() == "main")
    return;
  unsigned GPRIdx = 0;
  // Account for sret pointer in a0 if present (LLVM puts sret as arg 0 with ptr type).
  for (const Argument &Arg : F.args()) {
    Type *Ty = Arg.getType();
    if (Ty->isFloatingPointTy())
      continue; // passed in fa0..fa7 on lp64d
    if (GPRIdx >= MaxGPRs)
      break;
    if (Ty->isPointerTy()) {
      if (!Arg.hasAttribute("crypdom-raw-param"))
        IsPtrArgReg[GPRIdx] = true;
      ++GPRIdx;
    } else if (Ty->isIntegerTy()) {
      unsigned Bits = Ty->getIntegerBitWidth();
      unsigned Regs = (Bits > 64) ? 2 : 1;
      GPRIdx += Regs;
    } else {
      // Aggregate passed in GPRs: conservatively count 1-2 regs
      uint64_t Sz = F.getDataLayout().getTypeAllocSize(Ty);
      unsigned Regs = (Sz > 8) ? 2 : 1;
      GPRIdx += Regs;
    }
  }
}

/// Determine whether a call immediately preceding `COPY %v, a0` returns a
/// CrypDom pointer (DomPtr).
static bool isCallReturnDomPtr(const MachineInstr &CopyMI) {
  const MachineBasicBlock *MBB = CopyMI.getParent();
  const TargetRegisterInfo *TRI =
      MBB->getParent()->getSubtarget().getRegisterInfo();
  auto It = CopyMI.getIterator();
  while (It != MBB->begin()) {
    --It;
    if (It->isCall()) {
      unsigned Opc = It->getOpcode();
      // Raw SWITCHS calls return raw V=0 pointers (EarlyLower wraps any
      // CrypDom-used raw return with SETOID or delta-retag explicitly!).
      if (Opc == RISCV::PseudoCD_SWITCHS_DIR ||
          Opc == RISCV::PseudoCD_SWITCHS_IND ||
          Opc == RISCV::CD_SWITCHS)
        return false;
      // Direct CrypDom call: check IR callee return type.
      for (const MachineOperand &MO : It->operands()) {
        if (MO.isGlobal()) {
          if (const auto *Fn = dyn_cast<Function>(MO.getGlobal()))
            return Fn->getReturnType()->isPointerTy();
        }
      }
      // Indirect CrypDom call: handled via use-site demand promotion.
      return false;
    }
    // Walk backward across any unrelated instructions scheduled between the
    // call and `COPY %v, $x10` (e.g. `auipc`/`lf.c` for other registers).
    if (It->modifiesRegister(RISCV::X10, TRI))
      return false;
  }
  return false;
}

/// True if CopyMI is `COPY %v, $x10` immediately consuming the return value of
/// an indirect CrypDom (non-SWITCHS) call whose return type is not statically
/// attached to the MachineInstr.
static bool isIndirectCrypDomCallReturn(const MachineInstr &CopyMI) {
  if (CopyMI.getOpcode() != RISCV::COPY || CopyMI.getNumOperands() < 2 ||
      !CopyMI.getOperand(1).isReg() || CopyMI.getOperand(1).getReg() != RISCV::X10)
    return false;
  const MachineBasicBlock *MBB = CopyMI.getParent();
  const TargetRegisterInfo *TRI =
      MBB->getParent()->getSubtarget().getRegisterInfo();
  auto It = CopyMI.getIterator();
  while (It != MBB->begin()) {
    --It;
    if (It->isCall()) {
      unsigned Opc = It->getOpcode();
      if (Opc == RISCV::PseudoCD_SWITCHS_DIR ||
          Opc == RISCV::PseudoCD_SWITCHS_IND ||
          Opc == RISCV::CD_SWITCHS)
        return false;
      for (const MachineOperand &MO : It->operands()) {
        if (MO.isGlobal())
          return false; // direct call handled by isCallReturnDomPtr
      }
      return true;
    }
    if (It->modifiesRegister(RISCV::X10, TRI))
      return false;
  }
  return false;
}

/// Evaluate the CrypDomRegClass produced by a single MachineInstr given the
/// current lattice map.
static RegClass evalInstruction(
    const MachineInstr &MI, const MachineRegisterInfo &MRI,
    const DenseMap<Register, RegClass> &Map,
    ArrayRef<bool> IsPtrArgReg) {
  auto Lookup = [&](Register R) -> RegClass {
    if (!R.isValid())
      return RegClass::PlainData;
    if (R == RISCV::X0)
      return RegClass::PlainData;
    if (R == RISCV::X2 || R == RISCV::X4 || R == RISCV::X8 || R == RISCV::X9)
      return RegClass::DomPtr;
    if (R.isPhysical())
      return RegClass::PlainData;
    auto It = Map.find(R);
    return It == Map.end() ? RegClass::Unknown : It->second;
  };

  unsigned Opc = MI.getOpcode();
  switch (Opc) {
  // Explicit CrypDom pointer producers:
  case RISCV::CD_LF_C:
  case RISCV::CD_SETOID:
  case RISCV::AUIPC:
  case RISCV::PseudoLLA:
  case RISCV::PseudoLA:
  case RISCV::PseudoLGA:
    return RegClass::DomPtr;

  // Explicit CrypDom __rand data producer:
  case RISCV::CD_LF_D:
    return RegClass::RandData;

  // Explicit ShadowReg clear:
  case RISCV::CD_RSTOID:
    return RegClass::PlainData;

  case RISCV::COPY: {
    Register Src = MI.getOperand(1).getReg();
    if (Src == RISCV::X2 || Src == RISCV::X4)
      return RegClass::DomPtr;
    unsigned ArgIdx = 0;
    if (isPhysArgReg(Src, ArgIdx)) {
      // Return value copy from a0 after a call (must be checked BEFORE
      // entry-block live-in, since entry blocks with >=1 arg have a0 live-in!).
      if (Src == RISCV::X10 && isCallReturnDomPtr(MI))
        return RegClass::DomPtr;
      // Entry block live-in copy from a0..a7 (only valid before any call!).
      if (MI.getParent() == &MI.getParent()->getParent()->front() &&
          MI.getParent()->isLiveIn(Src)) {
        bool PrecededByCall = false;
        for (auto It = MI.getIterator(); It != MI.getParent()->begin();) {
          --It;
          if (It->isCall()) {
            PrecededByCall = true;
            break;
          }
        }
        if (!PrecededByCall)
          return IsPtrArgReg[ArgIdx] ? RegClass::DomPtr : RegClass::PlainData;
      }
      return RegClass::PlainData;
    }
    return Lookup(Src);
  }

  case RISCV::PHI: {
    RegClass Acc = RegClass::Unknown;
    for (unsigned I = 1, E = MI.getNumOperands(); I < E; I += 2) {
      if (MI.getOperand(I).isReg())
        Acc = joinRegClass(Acc, Lookup(MI.getOperand(I).getReg()));
    }
    return Acc;
  }

  // Pointer arithmetic preserving ShadowReg in hardware (ADDI / ANDI / ADD / SUB):
  case RISCV::ADDI:
  case RISCV::ANDI: {
    const MachineOperand &Op1 = MI.getOperand(1);
    if (Op1.isFI())
      return RegClass::DomPtr; // FrameIndex address derives from sp!
    if (Op1.isReg()) {
      RegClass C = Lookup(Op1.getReg());
      // `addi rd, x0, imm` is plain integer constant.
      return (C == RegClass::DomPtr) ? RegClass::DomPtr : RegClass::PlainData;
    }
    return RegClass::PlainData;
  }

  case RISCV::ADD: {
    RegClass C1 = MI.getOperand(1).isReg() ? Lookup(MI.getOperand(1).getReg())
                                           : RegClass::PlainData;
    RegClass C2 = MI.getOperand(2).isReg() ? Lookup(MI.getOperand(2).getReg())
                                           : RegClass::PlainData;
    // Hardware ADD propagates OID when exactly one operand is DomPtr (V=1).
    if (C1 == RegClass::DomPtr && C2 != RegClass::DomPtr)
      return RegClass::DomPtr;
    if (C2 == RegClass::DomPtr && C1 != RegClass::DomPtr)
      return RegClass::DomPtr;
    return RegClass::PlainData;
  }

  case RISCV::SUB: {
    RegClass C1 = MI.getOperand(1).isReg() ? Lookup(MI.getOperand(1).getReg())
                                           : RegClass::PlainData;
    RegClass C2 = MI.getOperand(2).isReg() ? Lookup(MI.getOperand(2).getReg())
                                           : RegClass::PlainData;
    // ptr - int -> DomPtr; ptr - ptr -> PlainData (ptrdiff_t, V=0 in hardware!)
    if (C1 == RegClass::DomPtr && C2 != RegClass::DomPtr)
      return RegClass::DomPtr;
    return RegClass::PlainData;
  }

  // Conditional moves / selects (if pseudo select exists pre-RA):
  case RISCV::Select_GPR_Using_CC_GPR:
  {
    unsigned NumOps = MI.getNumOperands();
    if (NumOps >= 5 && MI.getOperand(NumOps - 2).isReg() &&
        MI.getOperand(NumOps - 1).isReg()) {
      return joinRegClass(Lookup(MI.getOperand(NumOps - 2).getReg()),
                          Lookup(MI.getOperand(NumOps - 1).getReg()));
    }
    return RegClass::PlainData;
  }

  case RISCV::IMPLICIT_DEF:
    return RegClass::Unknown;

  default:
    // All other instructions (LUI, LD, LW, LH, LB, bitwise, shifts, mul, div,
    // slt, etc.) clear ShadowReg in hardware (V=0 -> PlainData).
    return RegClass::PlainData;
  }
}

class RISCVCrypDomVRegClassifier : public MachineFunctionPass {
public:
  static char ID;
  RISCVCrypDomVRegClassifier() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override {
    if (!RISCVMachineFunctionInfo::isCrypDomFunction(MF))
      return false;

    const MachineRegisterInfo &MRI = MF.getRegInfo();
    auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();

    SmallVector<bool, 8> IsPtrArgReg;
    collectPointerArgRegs(MF, IsPtrArgReg);

    // Collect all GPR virtual registers and initialize map.
    DenseMap<Register, RegClass> Map;
    SmallVector<MachineInstr *, 64> DefInsts;
    for (MachineBasicBlock &MBB : MF) {
      for (MachineInstr &MI : MBB) {
        if (MI.getNumOperands() > 0 && MI.getOperand(0).isReg() &&
            MI.getOperand(0).isDef()) {
          Register DefReg = MI.getOperand(0).getReg();
          if (DefReg.isVirtual() &&
              RISCV::GPRRegClass.hasSubClassEq(MRI.getRegClass(DefReg))) {
            DefInsts.push_back(&MI);
          }
        }
      }
    }

    // Forward fixed-point propagation over SSA MachineIR.
    bool Changed = true;
    unsigned Iter = 0;
    while (Changed && Iter++ < 32) {
      Changed = false;
      for (MachineInstr *MI : DefInsts) {
        Register DefReg = MI->getOperand(0).getReg();
        RegClass NewC = evalInstruction(*MI, MRI, Map, IsPtrArgReg);
        RegClass OldC = Map.lookup(DefReg);
        RegClass Joined = joinRegClass(OldC, NewC);
        if (Joined != OldC) {
          Map[DefReg] = Joined;
          Changed = true;
        }
      }
    }

    // Transitive backward demand inference for indirect CrypDom call returns
    // (e.g. `xmlMalloc()` / `fn_ptr()` flowing through PHI / COPY / ADDI /
    // Select into CD_LF/CD_SF, a memory base, a pointer-taking call argument,
    // or a pointer-returning function RET).
    DenseSet<Register> DemandDomPtr;
    SmallVector<Register, 32> Worklist;
    auto MarkDemand = [&](Register R) {
      if (R.isVirtual() && DemandDomPtr.insert(R).second)
        Worklist.push_back(R);
    };

    bool FnReturnsPtr = MF.getFunction().getReturnType()->isPointerTy();
    for (const MachineBasicBlock &MBB : MF) {
      for (const MachineInstr &MI : MBB) {
        unsigned Opc = MI.getOpcode();
        if (Opc == RISCV::CD_LF_C || Opc == RISCV::CD_LF_D) {
          if (MI.getNumOperands() >= 2 && MI.getOperand(1).isReg())
            MarkDemand(MI.getOperand(1).getReg());
        } else if (Opc == RISCV::CD_SF_C) {
          if (MI.getNumOperands() >= 1 && MI.getOperand(0).isReg())
            MarkDemand(MI.getOperand(0).getReg());
          if (MI.getNumOperands() >= 2 && MI.getOperand(1).isReg())
            MarkDemand(MI.getOperand(1).getReg());
        } else if (Opc == RISCV::CD_SF_D) {
          if (MI.getNumOperands() >= 2 && MI.getOperand(1).isReg())
            MarkDemand(MI.getOperand(1).getReg());
        } else if (Opc == RISCV::CD_CRYPDEBUG || MI.isInlineAsm() ||
                   MI.isIndirectBranch()) {
          for (const MachineOperand &MO : MI.operands()) {
            if (MO.isReg() && MO.isUse())
              MarkDemand(MO.getReg());
          }
        } else if (Opc == RISCV::COPY && MI.getNumOperands() >= 2 &&
                   MI.getOperand(0).isReg() && MI.getOperand(1).isReg() &&
                   MI.getOperand(0).getReg() == RISCV::X10 && FnReturnsPtr) {
          // Check if this feeds a PseudoRET in the same block.
          for (auto It = std::next(MI.getIterator()); It != MBB.end(); ++It) {
            if (It->isReturn()) {
              MarkDemand(MI.getOperand(1).getReg());
              break;
            }
            if (It->isCall())
              break;
          }
        }
      }
    }

    // Also seed arguments copied into a0..a7/t3..t6 for direct CrypDom calls
    // whose corresponding IR parameter is pointer-typed.
    for (const MachineBasicBlock &MBB : MF) {
      for (const MachineInstr &MI : MBB) {
        if (!MI.isCall())
          continue;
        unsigned Opc = MI.getOpcode();
        if (Opc == RISCV::PseudoCD_SWITCHS_DIR ||
            Opc == RISCV::PseudoCD_SWITCHS_IND || Opc == RISCV::CD_SWITCHS)
          continue;
        const Function *Callee = nullptr;
        for (const MachineOperand &MO : MI.operands()) {
          if (MO.isGlobal()) {
            Callee = dyn_cast<Function>(MO.getGlobal());
            break;
          }
        }
        if (!Callee) {
          // Indirect CrypDom call: protect the function pointer target itself
          // and any VReg copied into argument registers a0..a7.
          for (const MachineOperand &MO : MI.operands()) {
            if (MO.isReg() && MO.isUse())
              MarkDemand(MO.getReg());
          }
          for (auto It = MI.getIterator(); It != MBB.begin();) {
            --It;
            if (It->isCall())
              break;
            if (It->getOpcode() == RISCV::COPY && It->getNumOperands() >= 2 &&
                It->getOperand(0).isReg() && It->getOperand(1).isReg()) {
              unsigned AIdx = 0;
              if (isPhysArgReg(It->getOperand(0).getReg(), AIdx) && AIdx < 8)
                MarkDemand(It->getOperand(1).getReg());
            }
          }
          continue;
        }
        bool CalleeFast = (Callee->getCallingConv() == CallingConv::Fast);
        unsigned MaxG = CalleeFast ? 12 : 8;
        SmallVector<bool, 12> PtrArgs(12, false);
        unsigned GIdx = 0;
        for (const Argument &Arg : Callee->args()) {
          Type *Ty = Arg.getType();
          if (Ty->isFloatingPointTy())
            continue;
          if (GIdx >= MaxG)
            break;
          if (Ty->isPointerTy()) {
            if (!Arg.hasAttribute("crypdom-raw-param"))
              PtrArgs[GIdx] = true;
            ++GIdx;
          } else if (Ty->isIntegerTy()) {
            GIdx += (Ty->getIntegerBitWidth() > 64) ? 2 : 1;
          } else {
            uint64_t Sz = Callee->getDataLayout().getTypeAllocSize(Ty);
            GIdx += (Sz > 8) ? 2 : 1;
          }
        }
        if (Callee->isVarArg()) {
          for (unsigned I = GIdx; I < MaxG; ++I)
            PtrArgs[I] = true;
        }
        for (auto It = MI.getIterator(); It != MBB.begin();) {
          --It;
          if (It->isCall())
            break;
          if (It->getOpcode() == RISCV::COPY && It->getNumOperands() >= 2 &&
              It->getOperand(0).isReg() && It->getOperand(1).isReg()) {
            unsigned AIdx = 0;
            if (isPhysArgReg(It->getOperand(0).getReg(), AIdx) &&
                AIdx < MaxG && PtrArgs[AIdx]) {
              MarkDemand(It->getOperand(1).getReg());
            }
          }
        }
      }
    }

    // Propagate pointer demand backward through pointer-preserving SSA ops.
    while (!Worklist.empty()) {
      Register R = Worklist.pop_back_val();
      MachineInstr *Def = MRI.getUniqueVRegDef(R);
      if (!Def)
        continue;
      unsigned DOpc = Def->getOpcode();
      if (DOpc == RISCV::COPY) {
        if (Def->getNumOperands() >= 2 && Def->getOperand(1).isReg())
          MarkDemand(Def->getOperand(1).getReg());
      } else if (DOpc == RISCV::PHI) {
        for (unsigned I = 1, E = Def->getNumOperands(); I < E; I += 2) {
          if (Def->getOperand(I).isReg())
            MarkDemand(Def->getOperand(I).getReg());
        }
      } else if (DOpc == RISCV::ADDI || DOpc == RISCV::ANDI ||
                 DOpc == RISCV::ORI || DOpc == RISCV::SUB) {
        if (Def->getNumOperands() >= 2 && Def->getOperand(1).isReg())
          MarkDemand(Def->getOperand(1).getReg());
      } else if (DOpc == RISCV::ADD || DOpc == RISCV::AND ||
                 DOpc == RISCV::OR) {
        if (Def->getNumOperands() >= 3) {
          if (Def->getOperand(1).isReg())
            MarkDemand(Def->getOperand(1).getReg());
          if (Def->getOperand(2).isReg())
            MarkDemand(Def->getOperand(2).getReg());
        }
      } else if (DOpc == RISCV::Select_GPR_Using_CC_GPR) {
        unsigned N = Def->getNumOperands();
        if (N >= 5) {
          if (Def->getOperand(N - 2).isReg())
            MarkDemand(Def->getOperand(N - 2).getReg());
          if (Def->getOperand(N - 1).isReg())
            MarkDemand(Def->getOperand(N - 1).getReg());
        }
      }
    }

    bool Promoted = false;
    for (MachineInstr *MI : DefInsts) {
      Register VReg = MI->getOperand(0).getReg();
      if (Map.lookup(VReg) == RegClass::DomPtr)
        continue;
      if (DemandDomPtr.contains(VReg) && isIndirectCrypDomCallReturn(*MI)) {
        Map[VReg] = RegClass::DomPtr;
        Promoted = true;
      }
    }
    if (Promoted) {
      Changed = true;
      Iter = 0;
      while (Changed && Iter++ < 16) {
        Changed = false;
        for (MachineInstr *MI : DefInsts) {
          Register DefReg = MI->getOperand(0).getReg();
          RegClass NewC = evalInstruction(*MI, MRI, Map, IsPtrArgReg);
          RegClass OldC = Map.lookup(DefReg);
          RegClass Joined = joinRegClass(OldC, NewC);
          if (Joined != OldC) {
            Map[DefReg] = Joined;
            Changed = true;
          }
        }
      }
    }

    // Fail-safe forward closure check: returns true ONLY if it is proven that
    // VReg and every SSA value transitively derived from it ONLY feed plain
    // non-CrypDom loads/stores (base addr), integer comparisons/branches, or
    // virtual-register arithmetic — NEVER touching any physical register, call,
    // return, indirect jump, inline asm, or CrypDom instruction. Such a VReg's
    // ShadowReg (V, OID) is dead everywhere and must not be spilled with sf.c
    // (which would fault on LSR pointer IVs like `NULL + 4` with V==0).
    auto shadowRegProvablyDead = [&](Register StartVReg) -> bool {
      DenseSet<Register> Visited;
      SmallVector<Register, 16> WL;
      Visited.insert(StartVReg);
      WL.push_back(StartVReg);
      while (!WL.empty()) {
        Register Cur = WL.pop_back_val();
        for (const MachineOperand &UseMO : MRI.use_nodbg_operands(Cur)) {
          const MachineInstr *UI = UseMO.getParent();
          unsigned UIdx = UI->getOperandNo(&UseMO);
          unsigned UOpc = UI->getOpcode();
          // Any CrypDom instruction, call, return, indirect branch, or inline
          // asm may consume ShadowReg.
          if (UOpc == RISCV::CD_LF_C || UOpc == RISCV::CD_LF_D ||
              UOpc == RISCV::CD_SF_C || UOpc == RISCV::CD_SF_D ||
              UOpc == RISCV::CD_SETOID || UOpc == RISCV::CD_RSTOID ||
              UOpc == RISCV::CD_SWITCHS || UOpc == RISCV::CD_CRYPDEBUG ||
              UOpc == RISCV::CD_CALLEESAVE || UOpc == RISCV::CD_CALLEERESTORE ||
              UI->isCall() || UI->isReturn() || UI->isIndirectBranch() ||
              UI->isInlineAsm())
            return false;
          // Pure conditional branches comparing registers never read ShadowReg.
          if (UI->isConditionalBranch())
            continue;
          // Plain (non-CrypDom) scalar load/store using Cur as BASE (op 1):
          // hardware only uses the GPR VA, never SR[base].
          if (UI->mayLoadOrStore()) {
            if (UIdx == 1 && !UI->hasOrderedMemoryRef())
              continue;
            // Storing Cur as data or atomic op -> keep conservative.
            return false;
          }
          // Otherwise, UI defines a register. If it writes a physical register
          // (e.g. COPY to a0..a7 for a call/return), ShadowReg may escape!
          if (UI->getNumOperands() == 0 || !UI->getOperand(0).isReg() ||
              !UI->getOperand(0).isDef())
            return false;
          Register OutReg = UI->getOperand(0).getReg();
          if (!OutReg.isVirtual())
            return false;
          // Pure comparison producing 0/1 boolean does not propagate ShadowReg.
          if (UOpc == RISCV::SLT || UOpc == RISCV::SLTU ||
              UOpc == RISCV::SLTI || UOpc == RISCV::SLTIU ||
              UOpc == RISCV::XOR || UOpc == RISCV::XORI)
            continue;
          // Any other virtual-reg op (ADDI, ADD, SUB, PHI, COPY, Select, etc.):
          // continue checking its transitive uses.
          if (Visited.insert(OutReg).second)
            WL.push_back(OutReg);
        }
      }
      return true;
    };

    // Commit final classifications into RISCVMachineFunctionInfo.
    for (auto [VReg, C] : Map) {
      if (C == RegClass::Unknown ||
          (C == RegClass::DomPtr && shadowRegProvablyDead(VReg)))
        C = RegClass::PlainData;
      RVFI->setCrypDomVRegClass(VReg, C);
    }

    // CrypDom FID >= 8: small LF/SF immediate offsets cause ISel to split
    // (base + off) into ADDI(base, adj) + lf/sf rem(tmp). EarlyMachineLICM /
    // MachineCSE can hoist ADDI(base, adj) above a NULL check on base; if RA
    // then spills tmp with sf.c when base == NULL, tmp = adj != 0 with V == 0
    // triggers a CrypDom fault! Sink cross-BB / cross-call DomPtr ADDIs to
    // their uses right before RA so derived offsets are never spilled on a
    // NULL-base path.
    bool SinkChanged = false;
    MachineRegisterInfo &MutMRI = MF.getRegInfo();
    if (getCrypDomFidBits() >= 8 && MutMRI.isSSA()) {
      const RISCVInstrInfo *TII =
          MF.getSubtarget<RISCVSubtarget>().getInstrInfo();
      for (unsigned Iter = 0; Iter < 4; ++Iter) {
        SmallVector<MachineInstr *, 32> Cands;
        for (MachineBasicBlock &MBB : MF) {
          for (MachineInstr &MI : MBB) {
            if (MI.getOpcode() != RISCV::ADDI)
              continue;
            if (!MI.getOperand(0).isReg() || !MI.getOperand(1).isReg() ||
                !MI.getOperand(2).isImm())
              continue;
            Register VReg = MI.getOperand(0).getReg();
            Register BaseReg = MI.getOperand(1).getReg();
            int64_t Imm = MI.getOperand(2).getImm();
            if (!VReg.isVirtual() || !BaseReg.isVirtual() || Imm == 0)
              continue;
            if (RVFI->getCrypDomVRegClass(VReg) != RegClass::DomPtr)
              continue;
            if (MRI.getRegClass(VReg) != &RISCV::GPRRegClass ||
                MRI.getRegClass(BaseReg) != &RISCV::GPRRegClass)
              continue;
            Cands.push_back(&MI);
          }
        }
        bool IterChanged = false;
        for (MachineInstr *MI : Cands) {
          Register VReg = MI->getOperand(0).getReg();
          Register BaseReg = MI->getOperand(1).getReg();
          int64_t Imm = MI->getOperand(2).getImm();
          MachineBasicBlock *DefMBB = MI->getParent();

          bool NeedsSink = false;
          SmallVector<MachineInstr *, 8> UseMIs;
          SmallPtrSet<MachineInstr *, 8> SeenUseMI;
          for (MachineInstr &UseMI : MRI.use_nodbg_instructions(VReg)) {
            if (SeenUseMI.insert(&UseMI).second)
              UseMIs.push_back(&UseMI);
            if (UseMI.isPHI()) {
              for (unsigned OpIdx = 1, E = UseMI.getNumOperands(); OpIdx < E;
                   OpIdx += 2) {
                if (UseMI.getOperand(OpIdx).isReg() &&
                    UseMI.getOperand(OpIdx).getReg() == VReg &&
                    UseMI.getOperand(OpIdx + 1).getMBB() != DefMBB)
                  NeedsSink = true;
              }
            } else if (UseMI.getParent() != DefMBB) {
              NeedsSink = true;
            }
          }
          if (UseMIs.empty()) {
            for (MachineOperand &MO : llvm::make_early_inc_range(MutMRI.use_operands(VReg)))
              if (MO.isDebug())
                MO.setReg(Register());
            MI->eraseFromParent();
            IterChanged = true;
            continue;
          }
          if (!NeedsSink) {
            // Check if any CALL intervenes between MI and its last use in DefMBB.
            bool SawCall = false;
            for (MachineBasicBlock::iterator It = std::next(MI->getIterator()),
                                             E = DefMBB->end();
                 It != E; ++It) {
              if (SeenUseMI.count(&*It) && SawCall) {
                NeedsSink = true;
                break;
              }
              if (It->isCall())
                SawCall = true;
            }
          }
          if (!NeedsSink)
            continue;

          for (MachineInstr *UseMI : UseMIs) {
            if (UseMI->isPHI()) {
              for (unsigned OpIdx = 1, E = UseMI->getNumOperands(); OpIdx < E;
                   OpIdx += 2) {
                MachineOperand &MO = UseMI->getOperand(OpIdx);
                if (!MO.isReg() || MO.getReg() != VReg)
                  continue;
                MachineBasicBlock *PredMBB = UseMI->getOperand(OpIdx + 1).getMBB();
                Register Clone = MutMRI.createVirtualRegister(&RISCV::GPRRegClass);
                BuildMI(*PredMBB, PredMBB->getFirstTerminator(),
                        MI->getDebugLoc(), TII->get(RISCV::ADDI), Clone)
                    .addReg(BaseReg)
                    .addImm(Imm);
                RVFI->setCrypDomVRegClass(Clone, RegClass::DomPtr);
                MO.setReg(Clone);
              }
            } else {
              Register Clone = MutMRI.createVirtualRegister(&RISCV::GPRRegClass);
              BuildMI(*UseMI->getParent(), UseMI->getIterator(),
                      UseMI->getDebugLoc(), TII->get(RISCV::ADDI), Clone)
                  .addReg(BaseReg)
                  .addImm(Imm);
              RVFI->setCrypDomVRegClass(Clone, RegClass::DomPtr);
              for (MachineOperand &MO : UseMI->operands()) {
                if (MO.isReg() && MO.isUse() && MO.getReg() == VReg)
                  MO.setReg(Clone);
              }
            }
          }
          for (MachineOperand &MO : llvm::make_early_inc_range(MutMRI.use_operands(VReg)))
            if (MO.isDebug())
              MO.setReg(Register());
          MutMRI.clearKillFlags(BaseReg);
          MI->eraseFromParent();
          IterChanged = true;
        }
        if (!IterChanged)
          break;
        SinkChanged = true;
      }
    }
    return SinkChanged;
  }

  StringRef getPassName() const override {
    return "RISC-V CrypDom Pre-RA SSA VReg Classifier";
  }
};

class RISCVCrypDomMIRVerifier : public MachineFunctionPass {
public:
  static char ID;
  RISCVCrypDomMIRVerifier() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override {
    const auto &STI = MF.getSubtarget<RISCVSubtarget>();
    if (!STI.hasVendorXCrypDom() || !STI.is64Bit())
      return false;
    const Function &F = MF.getFunction();
    const Module *M = F.getParent();
    bool ModCrypDom = false;
    if (M) {
      if (auto *MD = M->getModuleFlag("crypdom-enabled"))
        if (auto *CI = mdconst::dyn_extract<ConstantInt>(MD))
          ModCrypDom = !CI->isZero();
    }
    if (!ModCrypDom)
      return false;

    bool IsRawFn = F.hasFnAttribute("crypdom-raw");
    const MachineFrameInfo &MFI = MF.getFrameInfo();
    // Track per-spill-slot store/load kind bitmasks:
    //   bit 0 (1): DomPtr (CD_SF_C / CD_LF_C)
    //   bit 1 (2): EncData (CD_SF_D / CD_LF_D)
    //   bit 2 (4): PlainData (SD / LD)
    // Note: StackSlotColoring may validly reuse a spill FI across disjoint live
    // ranges of different classes, so the invariant is LoadMask ⊆ StoreMask.
    DenseMap<int, std::pair<uint8_t, uint8_t>> SpillSlotMasks; // FI -> {StoreMask, LoadMask}
    for (const MachineBasicBlock &MBB : MF) {
      for (const MachineInstr &MI : MBB) {
        unsigned Opc = MI.getOpcode();
        bool IsCD = (Opc == RISCV::CD_LF_C || Opc == RISCV::CD_LF_D ||
                     Opc == RISCV::CD_SF_C || Opc == RISCV::CD_SF_D ||
                     Opc == RISCV::CD_SETOID || Opc == RISCV::CD_RSTOID ||
                     Opc == RISCV::CD_CALLEESAVE ||
                     Opc == RISCV::CD_CALLEERESTORE ||
                     Opc == RISCV::CD_SWITCHS ||
                     Opc == RISCV::PseudoCD_SWITCHS_DIR ||
                     Opc == RISCV::PseudoCD_SWITCHS_IND);
        if (IsRawFn && IsCD) {
          report_fatal_error(
              Twine("CrypDomMIRVerifier: CrypDom instruction in __raw fn ") +
              F.getName());
        }
        if (Opc == RISCV::CD_LF_C || Opc == RISCV::CD_LF_D ||
            Opc == RISCV::CD_SF_C || Opc == RISCV::CD_SF_D) {
          if (MI.getOperand(2).isImm()) {
            int64_t Off = MI.getOperand(2).getImm();
            if (!isValidCrypDomMemOffset(Off)) {
              report_fatal_error(
                  Twine("CrypDomMIRVerifier: invalid LF/SF offset ") +
                  Twine(Off) + " in " + F.getName());
            }
          }
          if (MI.getOperand(3).isImm()) {
            int64_t Fid = MI.getOperand(3).getImm();
            if (Fid < 0 || Fid > 7) {
              report_fatal_error("CrypDomMIRVerifier: invalid LF/SF FID");
            }
          }
        }
        // Check spill-slot cryptographic consistency in CrypDom functions.
        if (!IsRawFn && !MI.getFlag(MachineInstr::FrameSetup) &&
            !MI.getFlag(MachineInstr::FrameDestroy)) {
          uint8_t StoreBit = 0, LoadBit = 0;
          if (Opc == RISCV::CD_SF_C)
            StoreBit = 1;
          else if (Opc == RISCV::CD_LF_C)
            LoadBit = 1;
          else if (Opc == RISCV::CD_SF_D)
            StoreBit = 2;
          else if (Opc == RISCV::CD_LF_D)
            LoadBit = 2;
          else if (Opc == RISCV::SD)
            StoreBit = 4;
          else if (Opc == RISCV::LD)
            LoadBit = 4;
          if (StoreBit != 0 || LoadBit != 0) {
            for (const MachineMemOperand *MMO : MI.memoperands()) {
              if (const auto *FSV = dyn_cast_or_null<FixedStackPseudoSourceValue>(
                      MMO->getPseudoValue())) {
                int FI = FSV->getFrameIndex();
                if (FI >= 0 && MFI.isSpillSlotObjectIndex(FI)) {
                  auto &Masks = SpillSlotMasks[FI];
                  Masks.first |= StoreBit;
                  Masks.second |= LoadBit;
                }
              }
            }
          }
        }
      }
    }
    for (auto [FI, Masks] : SpillSlotMasks) {
      if ((Masks.second & ~Masks.first) != 0) {
        report_fatal_error(
            Twine("CrypDomMIRVerifier: mismatched spill reload/store kinds on FI#") +
            Twine(FI) + " in " + F.getName());
      }
    }
    return false;
  }

  StringRef getPassName() const override {
    return "RISC-V CrypDom Post-PEI MIR Verifier";
  }
};

} // namespace

char RISCVCrypDomVRegClassifier::ID = 0;
char RISCVCrypDomMIRVerifier::ID = 0;

namespace llvm {

FunctionPass *createRISCVCrypDomVRegClassifierPass() {
  return new RISCVCrypDomVRegClassifier();
}

FunctionPass *createRISCVCrypDomMIRVerifierPass() {
  return new RISCVCrypDomMIRVerifier();
}

/// On-demand VReg classification during Register Allocation (handles child
/// virtual registers created by SplitKit / InlineSpiller).
RISCVMachineFunctionInfo::CrypDomRegClass
classifyCrypDomVRegOnDemand(const MachineFunction &MF, Register VReg) {
  auto *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();
  if (!VReg.isValid() || !VReg.isVirtual())
    return RegClass::PlainData;

  RegClass Cached = RVFI->getCrypDomVRegClass(VReg);
  if (Cached != RegClass::Unknown)
    return Cached;

  // Walk defining instructions (at most 32 hops) to find a pre-RA classified
  // ancestor or direct CrypDom producer.
  const MachineRegisterInfo &MRI = MF.getRegInfo();
  SmallVector<bool, 8> IsPtrArgReg;
  collectPointerArgRegs(MF, IsPtrArgReg);

  SmallVector<Register, 8> Worklist;
  DenseSet<Register> Visited;
  Worklist.push_back(VReg);
  Visited.insert(VReg);

  RegClass Result = RegClass::Unknown;
  unsigned Steps = 0;
  while (!Worklist.empty() && Steps++ < 32) {
    Register R = Worklist.pop_back_val();
    RegClass C = RVFI->getCrypDomVRegClass(R);
    if (C != RegClass::Unknown) {
      Result = joinRegClass(Result, C);
      continue;
    }
    for (const MachineInstr &DefMI : MRI.def_instructions(R)) {
      unsigned Opc = DefMI.getOpcode();
      if (Opc == RISCV::CD_LF_C || Opc == RISCV::CD_SETOID ||
          Opc == RISCV::AUIPC || Opc == RISCV::PseudoLLA ||
          Opc == RISCV::PseudoLA || Opc == RISCV::PseudoLGA) {
        Result = joinRegClass(Result, RegClass::DomPtr);
      } else if (Opc == RISCV::CD_LF_D) {
        Result = joinRegClass(Result, RegClass::RandData);
      } else if (Opc == RISCV::COPY && DefMI.getOperand(1).isReg()) {
        Register Src = DefMI.getOperand(1).getReg();
        unsigned ArgIdx = 0;
        if (Src == RISCV::X2 || Src == RISCV::X4 || Src == RISCV::X8 ||
            Src == RISCV::X9) {
          Result = joinRegClass(Result, RegClass::DomPtr);
        } else if (isPhysArgReg(Src, ArgIdx)) {
          if (Src == RISCV::X10 && isCallReturnDomPtr(DefMI)) {
            Result = joinRegClass(Result, RegClass::DomPtr);
          } else if (DefMI.getParent() == &MF.front() &&
                     DefMI.getParent()->isLiveIn(Src)) {
            bool PrecededByCall = false;
            for (auto It = DefMI.getIterator();
                 It != DefMI.getParent()->begin();) {
              --It;
              if (It->isCall()) {
                PrecededByCall = true;
                break;
              }
            }
            if (!PrecededByCall && IsPtrArgReg[ArgIdx])
              Result = joinRegClass(Result, RegClass::DomPtr);
          }
        } else if (Src.isVirtual() && Visited.insert(Src).second) {
          Worklist.push_back(Src);
        }
      } else if ((Opc == RISCV::ADDI || Opc == RISCV::ANDI) &&
                 DefMI.getOperand(1).isFI()) {
        Result = joinRegClass(Result, RegClass::DomPtr);
      } else if ((Opc == RISCV::ADDI || Opc == RISCV::ANDI ||
                  Opc == RISCV::SUB) &&
                 DefMI.getOperand(1).isReg()) {
        Register Src = DefMI.getOperand(1).getReg();
        if (Src == RISCV::X2 || Src == RISCV::X4 || Src == RISCV::X8 ||
            Src == RISCV::X9)
          Result = joinRegClass(Result, RegClass::DomPtr);
        else if (Src.isVirtual() && Visited.insert(Src).second)
          Worklist.push_back(Src);
      } else if (Opc == RISCV::ADD) {
        for (unsigned OpI : {1U, 2U}) {
          if (DefMI.getOperand(OpI).isReg()) {
            Register Src = DefMI.getOperand(OpI).getReg();
            if (Src == RISCV::X2 || Src == RISCV::X4 || Src == RISCV::X8 ||
                Src == RISCV::X9)
              Result = joinRegClass(Result, RegClass::DomPtr);
            else if (Src.isVirtual() && Visited.insert(Src).second)
              Worklist.push_back(Src);
          }
        }
      } else if (Opc == RISCV::PHI) {
        for (unsigned I = 1, E = DefMI.getNumOperands(); I < E; I += 2) {
          if (DefMI.getOperand(I).isReg()) {
            Register Src = DefMI.getOperand(I).getReg();
            if (Src.isVirtual() && Visited.insert(Src).second)
              Worklist.push_back(Src);
          }
        }
      }
    }
  }
  // Use-site fallback for indirect CrypDom call returns or split VRegs used
  // directly as CrypDom base/pointer operand.
  if (Result != RegClass::DomPtr) {
    for (const MachineInstr &UseMI : MRI.use_instructions(VReg)) {
      unsigned UOpc = UseMI.getOpcode();
      if (UOpc == RISCV::CD_LF_C || UOpc == RISCV::CD_LF_D ||
          UOpc == RISCV::CD_SF_C || UOpc == RISCV::CD_SF_D) {
        if ((UOpc == RISCV::CD_SF_C && UseMI.getOperand(0).isReg() &&
             UseMI.getOperand(0).getReg() == VReg) ||
            (UseMI.getOperand(1).isReg() &&
             UseMI.getOperand(1).getReg() == VReg)) {
          Result = RegClass::DomPtr;
          break;
        }
      }
    }
  }

  if (Result == RegClass::Unknown)
    Result = RegClass::PlainData;
  const_cast<RISCVMachineFunctionInfo *>(RVFI)->setCrypDomVRegClass(VReg, Result);
  return Result;
}

} // namespace llvm
