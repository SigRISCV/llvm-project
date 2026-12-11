//===-- RISCVCrypDomPostRASched.cpp - CrypDom Post-RA Latency Hiding ------===//
//
// Targeted Post-RA local scheduler for CrypDom encrypted loads (CD_LF_C /
// CD_LF_D). Operates strictly inside basic blocks that contain CD_LF_*
// instructions and leaves non-CrypDom code and raw baselines completely
// untouched.
//
// For each CD_LF_C / CD_LF_D instruction L with gap < TargetGap to its first
// consumer U in the same MBB:
//   Phase A: Hoist L upward past independent instructions (ALU, loads, and
//            provably non-aliasing stores such as disjoint same-base or
//            RA spill-slot accesses).
//   Phase B: If gap < TargetGap still holds (e.g., L depends on the previous
//            address-computation instruction), pull independent non-memory
//            ALU instructions from after U into (L, U).
//
//===----------------------------------------------------------------------===//

#include "RISCV.h"
#include "RISCVInstrInfo.h"
#include "RISCVSubtarget.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachineMemOperand.h"
#include "llvm/CodeGen/PseudoSourceValue.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "riscv-crypdom-postra-sched"

using namespace llvm;

static cl::opt<bool> EnableCrypDomPostRASched(
    "crypdom-postra-sched", cl::init(true), cl::Hidden,
    cl::desc("Enable CrypDom Post-RA local latency-hiding pass for lf.c/lf.d"));

static cl::opt<unsigned> CrypDomPostRASchedDist(
    "crypdom-postra-sched-dist", cl::init(4), cl::Hidden,
    cl::desc("Target instruction distance between CrypDom lf and first use"));

namespace {

class RISCVCrypDomPostRASched : public MachineFunctionPass {
public:
  static char ID;
  RISCVCrypDomPostRASched() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override {
    return "RISC-V CrypDom Post-RA Latency Hiding";
  }

  bool runOnMachineFunction(MachineFunction &MF) override;
};

char RISCVCrypDomPostRASched::ID = 0;

static bool isCrypDomLoadOpc(unsigned Opc) {
  return Opc == RISCV::CD_LF_C || Opc == RISCV::CD_LF_D;
}

static bool isHardBarrier(const MachineInstr &MI) {
  if (MI.isCall() || MI.isReturn() || MI.isTerminator() || MI.isBranch() ||
      MI.isBarrier() || MI.isInlineAsm() || MI.isPosition() ||
      MI.isCFIInstruction() || MI.hasUnmodeledSideEffects() ||
      MI.hasOrderedMemoryRef() || MI.getFlag(MachineInstr::FrameSetup) ||
      MI.getFlag(MachineInstr::FrameDestroy))
    return true;
  switch (MI.getOpcode()) {
  case RISCV::CD_CALLEESAVE:
  case RISCV::CD_CALLEERESTORE:
  case RISCV::CD_SWITCHS:
  case RISCV::CD_SETOID:
  case RISCV::CD_CRYPDEBUG:
    return true;
  default:
    return false;
  }
}

static bool isNonMetaRealInst(const MachineInstr &MI) {
  return !MI.isDebugInstr() && !MI.isMetaInstruction() && !MI.isTransient();
}

// Conservative physical-register RAW/WAR/WAW hazard check between A and B.
static bool hasRegHazard(const MachineInstr &A, const MachineInstr &B,
                         const TargetRegisterInfo *TRI) {
  for (const MachineOperand &MOA : A.operands()) {
    if (MOA.isRegMask())
      return true;
    if (!MOA.isReg() || !MOA.getReg().isPhysical())
      continue;
    MCRegister RegA = MOA.getReg().asMCReg();
    if (RegA == RISCV::X0)
      continue;
    bool DefA = MOA.isDef();
    for (const MachineOperand &MOB : B.operands()) {
      if (MOB.isRegMask())
        return true;
      if (!MOB.isReg() || !MOB.getReg().isPhysical())
        continue;
      MCRegister RegB = MOB.getReg().asMCReg();
      if (RegB == RISCV::X0)
        continue;
      if ((DefA || MOB.isDef()) && TRI->regsOverlap(RegA, RegB))
        return true;
    }
  }
  return false;
}

// Extract (BaseReg, ImmOffset, AccessSize) for common scalar RISC-V & CrypDom
// load/store instructions to prove same-base non-overlapping disjointness.
static bool getMemBaseOffsetSize(const MachineInstr &MI, Register &Base,
                                 int64_t &Off, int64_t &Size) {
  switch (MI.getOpcode()) {
  case RISCV::LB:
  case RISCV::LBU:
  case RISCV::SB:
    Size = 1;
    break;
  case RISCV::LH:
  case RISCV::LHU:
  case RISCV::FLH:
  case RISCV::SH:
  case RISCV::FSH:
    Size = 2;
    break;
  case RISCV::LW:
  case RISCV::LWU:
  case RISCV::FLW:
  case RISCV::SW:
  case RISCV::FSW:
    Size = 4;
    break;
  case RISCV::LD:
  case RISCV::FLD:
  case RISCV::SD:
  case RISCV::FSD:
  case RISCV::CD_LF_C:
  case RISCV::CD_LF_D:
  case RISCV::CD_SF_C:
  case RISCV::CD_SF_D:
    Size = 8;
    break;
  default:
    return false;
  }
  if (MI.getNumOperands() < 3 || !MI.getOperand(1).isReg() ||
      !MI.getOperand(2).isImm())
    return false;
  Base = MI.getOperand(1).getReg();
  if (!Base.isPhysical() || Base == RISCV::X0)
    return false;
  Off = MI.getOperand(2).getImm();
  return true;
}

static bool getSpillSlotFI(const MachineInstr &MI, const MachineFrameInfo &MFI,
                           int &FIOut) {
  if (!MI.hasOneMemOperand())
    return false;
  const MachineMemOperand *MMO = *MI.memoperands_begin();
  const PseudoSourceValue *PSV = MMO->getPseudoValue();
  if (!PSV)
    return false;
  if (const auto *FS = dyn_cast<FixedStackPseudoSourceValue>(PSV)) {
    int FI = FS->getFrameIndex();
    if (MFI.isSpillSlotObjectIndex(FI)) {
      FIOut = FI;
      return true;
    }
  }
  return false;
}

// Conservative memory hazard check when hoisting LoadMI above StoreMI.
// Returns true if StoreMI may alias LoadMI.
static bool hasLoadStoreHazard(const MachineInstr &LoadMI,
                               const MachineInstr &StoreMI,
                               const MachineFrameInfo &MFI) {
  if (!StoreMI.mayStore())
    return false;

  // 1. Disjoint constant offsets from the exact same physical base register.
  //    (Base register invariance between LoadMI and StoreMI is already
  //    guaranteed by hasRegHazard.)
  Register B1, B2;
  int64_t O1 = 0, O2 = 0, S1 = 0, S2 = 0;
  if (getMemBaseOffsetSize(LoadMI, B1, O1, S1) &&
      getMemBaseOffsetSize(StoreMI, B2, O2, S2) && B1 == B2) {
    if (O1 + S1 <= O2 || O2 + S2 <= O1)
      return false;
    return true;
  }

  // 2. Compiler-generated RA spill slots cannot alias any non-spill-slot memory
  //    reference, nor a different spill slot FI.
  int LoadFI = 0, StoreFI = 0;
  bool LoadIsSpill = getSpillSlotFI(LoadMI, MFI, LoadFI);
  bool StoreIsSpill = getSpillSlotFI(StoreMI, MFI, StoreFI);
  if (LoadIsSpill && StoreIsSpill)
    return LoadFI == StoreFI;
  if (LoadIsSpill && StoreMI.hasOneMemOperand()) {
    const MachineMemOperand *SMMO = *StoreMI.memoperands_begin();
    if (SMMO->getValue() && !SMMO->getPseudoValue())
      return false;
  }
  if (StoreIsSpill && LoadMI.hasOneMemOperand()) {
    const MachineMemOperand *LMMO = *LoadMI.memoperands_begin();
    if (LMMO->getValue() && !LMMO->getPseudoValue())
      return false;
  }

  return true;
}

static void clearKillFlagsOnInst(MachineInstr &MI) {
  for (MachineOperand &MO : MI.operands()) {
    if (MO.isReg() && MO.isUse() && MO.isKill())
      MO.setIsKill(false);
  }
}

// Find the first real instruction in (L, end) that uses or clobbers L's dest
// register (or hits a hard barrier). Returns {ConsumerIter, GapCount}.
static std::pair<MachineBasicBlock::iterator, unsigned>
findFirstConsumer(MachineBasicBlock &MBB, MachineBasicBlock::iterator LIt,
                  const TargetRegisterInfo *TRI) {
  MCRegister DestReg = LIt->getOperand(0).getReg().asMCReg();
  unsigned Gap = 0;
  auto It = std::next(LIt);
  for (; It != MBB.end(); ++It) {
    if (!isNonMetaRealInst(*It))
      continue;
    if (DestReg != RISCV::X0 && It->readsRegister(DestReg, TRI))
      return {It, Gap};
    if (DestReg != RISCV::X0 && It->modifiesRegister(DestReg, TRI))
      return {It, Gap};
    if (isHardBarrier(*It))
      return {It, Gap};
    ++Gap;
  }
  return {MBB.end(), Gap};
}

bool RISCVCrypDomPostRASched::runOnMachineFunction(MachineFunction &MF) {
  if (!EnableCrypDomPostRASched || skipFunction(MF.getFunction()))
    return false;

  const RISCVSubtarget &ST = MF.getSubtarget<RISCVSubtarget>();
  if (!ST.hasVendorXCrypDom())
    return false;

  const TargetRegisterInfo *TRI = ST.getRegisterInfo();
  const MachineFrameInfo &MFI = MF.getFrameInfo();
  const unsigned TargetGap = CrypDomPostRASchedDist;
  if (TargetGap == 0)
    return false;

  bool Changed = false;

  for (MachineBasicBlock &MBB : MF) {
    // Snapshot all CD_LF_C / CD_LF_D instructions in this MBB in program order.
    SmallVector<MachineInstr *, 16> Loads;
    for (MachineInstr &MI : MBB) {
      if (isCrypDomLoadOpc(MI.getOpcode()) && MI.getNumOperands() >= 2 &&
          MI.getOperand(0).isReg() && MI.getOperand(0).isDef() &&
          MI.getOperand(0).getReg().isPhysical() &&
          MI.getOperand(0).getReg() != RISCV::X0) {
        Loads.push_back(&MI);
      }
    }
    if (Loads.empty())
      continue;

    for (MachineInstr *L : Loads) {
      auto LIt = L->getIterator();
      auto [UIt, Gap] = findFirstConsumer(MBB, LIt, TRI);
      if (Gap >= TargetGap)
        continue;

      unsigned Need = TargetGap - Gap;

      // ------------------------------------------------------------------
      // Phase A: Hoist L upward past up to `Need` independent real insts.
      // ------------------------------------------------------------------
      auto InsertPos = LIt;
      unsigned Hoisted = 0;
      SmallVector<MachineInstr *, 8> Crossed;
      auto Scan = LIt;
      while (Hoisted < Need && Scan != MBB.begin()) {
        --Scan;
        MachineInstr &Prev = *Scan;
        if (Prev.isDebugInstr())
          continue;
        if (Prev.isMetaInstruction() || isHardBarrier(Prev))
          break;
        // Do not hoist one CD_LF past another CD_LF to avoid thrashing order.
        if (isCrypDomLoadOpc(Prev.getOpcode()))
          break;
        if (hasRegHazard(*L, Prev, TRI))
          break;
        if (hasLoadStoreHazard(*L, Prev, MFI))
          break;
        InsertPos = Scan;
        Crossed.push_back(&Prev);
        ++Hoisted;
      }

      if (Hoisted > 0 && InsertPos != LIt) {
        clearKillFlagsOnInst(*L);
        for (MachineInstr *C : Crossed)
          clearKillFlagsOnInst(*C);
        MBB.splice(InsertPos, &MBB, LIt);
        Changed = true;
        Gap += Hoisted;
      }

      if (Gap >= TargetGap || UIt == MBB.end())
        continue;

      // ------------------------------------------------------------------
      // Phase B: Pull independent non-memory ALU instructions from after U
      // into the slot right before U (i.e., between L and U).
      // Strictly non-memory (!mayLoadOrStore) so exception precision is 100%
      // preserved even if U can fault.
      // ------------------------------------------------------------------
      if (isHardBarrier(*UIt))
        continue;

      unsigned StillNeed = TargetGap - Gap;
      unsigned Window = 8;
      auto CandIt = std::next(UIt);
      while (StillNeed > 0 && Window > 0 && CandIt != MBB.end()) {
        auto NextCand = std::next(CandIt);
        MachineInstr &Cand = *CandIt;
        if (Cand.isDebugInstr()) {
          CandIt = NextCand;
          continue;
        }
        if (Cand.isMetaInstruction() || isHardBarrier(Cand))
          break;
        --Window;

        if (Cand.mayLoadOrStore() || isCrypDomLoadOpc(Cand.getOpcode())) {
          CandIt = NextCand;
          continue;
        }

        // Check that Cand has no register hazard with ANY instruction in
        // [UIt .. CandIt) (so moving Cand right before UIt is 100% legal).
        bool Safe = true;
        for (auto CheckIt = UIt; CheckIt != CandIt; ++CheckIt) {
          if (CheckIt->isDebugInstr())
            continue;
          if (CheckIt->isMetaInstruction() || isHardBarrier(*CheckIt) ||
              hasRegHazard(Cand, *CheckIt, TRI)) {
            Safe = false;
            break;
          }
        }

        if (Safe) {
          clearKillFlagsOnInst(Cand);
          for (auto CheckIt = UIt; CheckIt != CandIt; ++CheckIt)
            clearKillFlagsOnInst(*CheckIt);
          MBB.splice(UIt, &MBB, CandIt);
          Changed = true;
          --StillNeed;
          ++Gap;
        }
        CandIt = NextCand;
      }
    }
  }

  return Changed;
}

} // end anonymous namespace

INITIALIZE_PASS(RISCVCrypDomPostRASched, DEBUG_TYPE,
                "RISC-V CrypDom Post-RA Latency Hiding", false, false)

namespace llvm {
FunctionPass *createRISCVCrypDomPostRASchedPass() {
  return new RISCVCrypDomPostRASched();
}
} // end namespace llvm
