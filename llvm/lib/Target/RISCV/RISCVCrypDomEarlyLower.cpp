//===-- RISCVCrypDomEarlyLower.cpp - CrypDom Early IR Lowering ------------===//
//
// Part of the CrypDom compiler (RISC-V cryptographic data ownership).
//
// Runs at PipelineStart (immediately after mem2reg at -O1..-O3, or directly
// at -O0) to lower CrypDom frontend annotations into first-class ArgMemOnly
// IR intrinsics before GVN/LICM/InstCombine/Inliner run:
//   1. Global object .crypdom_got indirection (lf.c(@__crypdom_got.G, F_GP=5))
//      + .crypdom_meta records for LLD CrypDomSection.
//   2. Escaping stack alloca SETOID domain tagging.
//   3. Heap allocator (malloc/calloc/realloc/strdup/...) non-null SETOID
//      wrapping (preserving old OID on in-place realloc).
//   4. Lower !crypdom !{formR, fid} loads/stores to lf.{c,d} / sf.{c,d}.
//   5. CrypDomIRVerifier invariants check.
//
//===----------------------------------------------------------------------===//

#include "RISCVCrypDomEarlyLower.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsRISCV.h"
#include "llvm/IR/Module.h"
#include "llvm/Pass.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/ModuleUtils.h"

using namespace llvm;

namespace {

constexpr uint64_t kFID_GP = 5;

bool isCrypDomEnabled(const Module &M) {
  if (auto *MD = M.getModuleFlag("crypdom-enabled")) {
    if (auto *CI = mdconst::dyn_extract<ConstantInt>(MD))
      return !CI->isZero();
  }
  return false;
}

StringRef getCrypDomFidMode(const Module &M) {
  if (auto *MD = M.getModuleFlag("crypdom-fid-mode")) {
    if (auto *S = dyn_cast<MDString>(MD))
      return S->getString();
  }
  return "role";
}

StringRef getCrypDomProtectData(const Module &M) {
  if (auto *MD = M.getModuleFlag("crypdom-protect-data")) {
    if (auto *S = dyn_cast<MDString>(MD))
      return S->getString();
  }
  return "rand-only";
}

bool isRawFunction(const Function &F) {
  return F.hasFnAttribute("crypdom-raw");
}

bool shouldIndirectGlobal(const GlobalVariable *GV) {
  if (!GV)
    return false;
  if (GV->isThreadLocal())
    return false;
  if (GV->hasAttribute("crypdom-raw"))
    return false;
  if (GV->hasAppendingLinkage())
    return false;
  StringRef Name = GV->getName();
  if (Name.starts_with("__crypdom_") || Name.starts_with("llvm."))
    return false;
  StringRef Sec = GV->getSection();
  if (Sec.starts_with(".crypdom") || Sec.starts_with(".debug") ||
      Sec == "llvm.metadata")
    return false;
  return true;
}

bool isLibCrypDomName(StringRef Name) {
  return Name == "qsort" || Name == "bsearch" || Name == "getopt" ||
         Name == "getopt_long" || Name == "pthread_create" ||
         Name == "pthread_join" || Name == "__crypdom_wrap_argv" ||
         Name == "__crypdom_wrap_envp";
}

bool isHeapAllocatorName(StringRef Name) {
  return Name == "malloc" || Name == "calloc" || Name == "realloc" ||
         Name == "reallocf" || Name == "reallocarray" ||
         Name == "aligned_alloc" || Name == "valloc" || Name == "strdup" ||
         Name == "strndup";
}

bool returnsPointerIntoArg0(StringRef Name) {
  return Name == "strchr" || Name == "strrchr" || Name == "strstr" ||
         Name == "strpbrk" || Name == "memchr" || Name == "memrchr" ||
         Name == "fgets" || Name == "strcpy" || Name == "strncpy" ||
         Name == "strcat" || Name == "strncat" || Name == "stpcpy" ||
         Name == "stpncpy" || Name == "memcpy" || Name == "memmove" ||
         Name == "memset" || Name == "index" || Name == "rindex";
}

/// Recursively check whether a Constant references any CrypDom global variable.
bool constUsesCrypDomGlobal(const Constant *C,
                            SmallPtrSetImpl<const Constant *> &Visited) {
  if (!C || !Visited.insert(C).second)
    return false;
  if (const auto *GV = dyn_cast<GlobalVariable>(C))
    return shouldIndirectGlobal(GV);
  if (const auto *CE = dyn_cast<ConstantExpr>(C)) {
    for (const Use &U : CE->operands()) {
      if (const auto *OpC = dyn_cast<Constant>(U.get()))
        if (constUsesCrypDomGlobal(OpC, Visited))
          return true;
    }
  }
  return false;
}

/// Expand a ConstantExpr referencing a CrypDom global into Instructions
/// inserted right before InsertPt.
Value *expandConstantExpr(ConstantExpr *CE, Instruction *InsertPt) {
  Instruction *NewI = CE->getAsInstruction();
  NewI->insertBefore(InsertPt->getIterator());
  for (unsigned I = 0, E = NewI->getNumOperands(); I < E; ++I) {
    if (auto *SubCE = dyn_cast<ConstantExpr>(NewI->getOperand(I))) {
      SmallPtrSet<const Constant *, 8> Vis;
      if (constUsesCrypDomGlobal(SubCE, Vis)) {
        Value *Expanded = expandConstantExpr(SubCE, NewI);
        NewI->setOperand(I, Expanded);
      }
    }
  }
  return NewI;
}

/// Expand all ConstantExpr uses of CrypDom globals inside Function F so every
/// reference to a CrypDom GlobalVariable is a direct Instruction operand.
void expandCrypDomConstExprsInFunction(Function &F) {
  SmallVector<std::pair<Instruction *, unsigned>, 16> Work;
  for (BasicBlock &BB : F) {
    for (Instruction &I : BB) {
      if (isa<DbgInfoIntrinsic>(&I))
        continue;
      for (unsigned OpIdx = 0, E = I.getNumOperands(); OpIdx < E; ++OpIdx) {
        if (auto *CE = dyn_cast<ConstantExpr>(I.getOperand(OpIdx))) {
          SmallPtrSet<const Constant *, 8> Vis;
          if (constUsesCrypDomGlobal(CE, Vis))
            Work.emplace_back(&I, OpIdx);
        }
      }
    }
  }

  for (auto [I, OpIdx] : Work) {
    auto *CE = dyn_cast<ConstantExpr>(I->getOperand(OpIdx));
    if (!CE)
      continue;
    Instruction *InsertPt = I;
    if (auto *PN = dyn_cast<PHINode>(I)) {
      BasicBlock *PredBB = PN->getIncomingBlock(OpIdx);
      InsertPt = PredBB->getTerminator();
    }
    Value *Expanded = expandConstantExpr(CE, InsertPt);
    I->setOperand(OpIdx, Expanded);
  }
}

/// Return true if AllocaInst AI escapes direct load/store/intrinsic uses and
/// therefore requires its own isolated CrypDom OID via SETOID.
bool doesAllocaEscape(AllocaInst *AI) {
  SmallVector<Value *, 16> Worklist;
  SmallPtrSet<Value *, 16> Visited;
  Worklist.push_back(AI);
  Visited.insert(AI);

  while (!Worklist.empty()) {
    Value *V = Worklist.pop_back_val();
    for (const Use &U : V->uses()) {
      User *Usr = U.getUser();
      if (auto *GEP = dyn_cast<GetElementPtrInst>(Usr)) {
        if (Visited.insert(GEP).second)
          Worklist.push_back(GEP);
        continue;
      }
      if (auto *BC = dyn_cast<BitCastInst>(Usr)) {
        if (Visited.insert(BC).second)
          Worklist.push_back(BC);
        continue;
      }
      if (auto *LI = dyn_cast<LoadInst>(Usr)) {
        (void)LI;
        continue;
      }
      if (isa<StoreInst>(Usr)) {
        // Storing INTO the alloca is fine; storing the alloca's ADDRESS as
        // a pointer value means it escapes!
        if (U.getOperandNo() == StoreInst::getPointerOperandIndex())
          continue;
        return true;
      }
      if (isa<ICmpInst>(Usr))
        continue;
      if (auto *II = dyn_cast<IntrinsicInst>(Usr)) {
        Intrinsic::ID IID = II->getIntrinsicID();
        if (IID == Intrinsic::lifetime_start ||
            IID == Intrinsic::lifetime_end ||
            IID == Intrinsic::vastart || IID == Intrinsic::vaend ||
            IID == Intrinsic::vacopy || IID == Intrinsic::memcpy ||
            IID == Intrinsic::memmove || IID == Intrinsic::memset ||
            IID == Intrinsic::memcpy_inline ||
            IID == Intrinsic::memset_inline ||
            IID == Intrinsic::riscv_crypdom_lf_c ||
            IID == Intrinsic::riscv_crypdom_lf_d ||
            IID == Intrinsic::riscv_crypdom_setoid ||
            IID == Intrinsic::riscv_crypdom_rstoid) {
          continue;
        }
        if (IID == Intrinsic::riscv_crypdom_sf_c ||
            IID == Intrinsic::riscv_crypdom_sf_d) {
          // Operand 1 is base pointer; operand 0 is stored value (escapes!).
          if (U.getOperandNo() == 1)
            continue;
          return true;
        }
      }
      // Any other use (call argument, return, phi, select, ptrtoint, etc.)
      return true;
    }
  }
  return false;
}

/// True if Type Ty is or recursively contains a pointer type.
bool typeContainsPointer(const Type *Ty) {
  if (!Ty)
    return false;
  if (Ty->isPointerTy())
    return true;
  if (const auto *AT = dyn_cast<ArrayType>(Ty))
    return typeContainsPointer(AT->getElementType());
  if (const auto *ST = dyn_cast<StructType>(Ty)) {
    for (Type *ET : ST->elements())
      if (typeContainsPointer(ET))
        return true;
    return false;
  }
  if (const auto *VT = dyn_cast<VectorType>(Ty))
    return typeContainsPointer(VT->getElementType());
  return false;
}

/// True if AllocaInst AI (or derived GEP/bitcast/PHI/select) is directly
/// accessed via a CrypDom lf.{c,d}/sf.{c,d} intrinsic (e.g. __rand local or
/// type-punned pointer slot).
bool allocaUsedByCrypDomMemOp(const AllocaInst *AI) {
  SmallVector<const Value *, 16> Worklist;
  SmallPtrSet<const Value *, 16> Visited;
  Worklist.push_back(AI);
  Visited.insert(AI);
  while (!Worklist.empty()) {
    const Value *V = Worklist.pop_back_val();
    for (const Use &U : V->uses()) {
      const User *Usr = U.getUser();
      if (isa<GetElementPtrInst>(Usr) || isa<BitCastInst>(Usr) ||
          isa<AddrSpaceCastInst>(Usr) || isa<PHINode>(Usr) ||
          isa<SelectInst>(Usr)) {
        if (Visited.insert(Usr).second)
          Worklist.push_back(Usr);
        continue;
      }
      if (const auto *II = dyn_cast<IntrinsicInst>(Usr)) {
        Intrinsic::ID IID = II->getIntrinsicID();
        if (IID == Intrinsic::riscv_crypdom_lf_c ||
            IID == Intrinsic::riscv_crypdom_lf_d ||
            IID == Intrinsic::riscv_crypdom_sf_c ||
            IID == Intrinsic::riscv_crypdom_sf_d)
          return true;
      }
    }
  }
  return false;
}

/// Find the insertion point right after all static entry-block allocas.
Instruction *getPostAllocaInsertPoint(Function &F) {
  BasicBlock &Entry = F.getEntryBlock();
  Instruction *Pt = &*Entry.getFirstInsertionPt();
  for (Instruction &I : Entry) {
    if (isa<AllocaInst>(&I))
      Pt = I.getNextNode();
  }
  return Pt;
}

/// Verify CrypDom IR invariants across the module.
void verifyCrypDomIR(Module &M) {
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    bool RawFn = isRawFunction(F);
    for (BasicBlock &BB : F) {
      for (Instruction &I : BB) {
        if (I.getMetadata("crypdom")) {
          report_fatal_error(
              Twine("CrypDomIRVerifier: unlowered !crypdom metadata in ") +
              F.getName());
        }
        if (auto *II = dyn_cast<IntrinsicInst>(&I)) {
          Intrinsic::ID IID = II->getIntrinsicID();
          bool IsCD = (IID == Intrinsic::riscv_crypdom_lf_c ||
                       IID == Intrinsic::riscv_crypdom_lf_d ||
                       IID == Intrinsic::riscv_crypdom_sf_c ||
                       IID == Intrinsic::riscv_crypdom_sf_d ||
                       IID == Intrinsic::riscv_crypdom_setoid ||
                       IID == Intrinsic::riscv_crypdom_rstoid);
          if (IsCD && RawFn) {
            report_fatal_error(
                Twine("CrypDomIRVerifier: CrypDom intrinsic inside __raw fn ") +
                F.getName());
          }
          if (IID == Intrinsic::riscv_crypdom_lf_c ||
              IID == Intrinsic::riscv_crypdom_lf_d) {
            auto *FidCI = dyn_cast<ConstantInt>(II->getArgOperand(1));
            if (!FidCI || FidCI->getZExtValue() > 7)
              report_fatal_error("CrypDomIRVerifier: invalid lf FID");
          } else if (IID == Intrinsic::riscv_crypdom_sf_c ||
                     IID == Intrinsic::riscv_crypdom_sf_d) {
            auto *FidCI = dyn_cast<ConstantInt>(II->getArgOperand(2));
            if (!FidCI || FidCI->getZExtValue() > 7)
              report_fatal_error("CrypDomIRVerifier: invalid sf FID");
          }
        }
      }
    }
  }
}

/// Lower all !crypdom !{formR, fid} LoadInst/StoreInst to lf.{c,d}/sf.{c,d}.
/// Runs early (PipelineStart) so mid-end passes cannot drop !crypdom metadata,
/// and is also called defensively at LateLower entry if invoked directly.
bool lowerCrypDomMemOps(Module &M) {
  LLVMContext &Ctx = M.getContext();
  Type *PtrTy = PointerType::getUnqual(Ctx);
  Type *I64Ty = Type::getInt64Ty(Ctx);

  Function *LfCFn =
      Intrinsic::getOrInsertDeclaration(&M, Intrinsic::riscv_crypdom_lf_c);
  Function *LfDFn =
      Intrinsic::getOrInsertDeclaration(&M, Intrinsic::riscv_crypdom_lf_d);
  Function *SfCFn =
      Intrinsic::getOrInsertDeclaration(&M, Intrinsic::riscv_crypdom_sf_c);
  Function *SfDFn =
      Intrinsic::getOrInsertDeclaration(&M, Intrinsic::riscv_crypdom_sf_d);

  bool Changed = false;
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    if (isRawFunction(F)) {
      for (BasicBlock &BB : F)
        for (Instruction &I : BB)
          if (I.getMetadata("crypdom")) {
            I.setMetadata("crypdom", nullptr);
            Changed = true;
          }
      continue;
    }

    SmallVector<Instruction *, 32> ToLower;
    for (BasicBlock &BB : F) {
      for (Instruction &I : BB) {
        if ((isa<LoadInst>(&I) || isa<StoreInst>(&I)) &&
            I.getMetadata("crypdom")) {
          ToLower.push_back(&I);
        }
      }
    }
    for (Instruction *I : ToLower) {
      MDNode *MD = I->getMetadata("crypdom");
      uint64_t FormR =
          mdconst::extract<ConstantInt>(MD->getOperand(0))->getZExtValue();
      uint64_t FID =
          mdconst::extract<ConstantInt>(MD->getOperand(1))->getZExtValue() & 7U;
      IRBuilder<> B(I);
      Value *FidVal = ConstantInt::get(I64Ty, FID);

      if (auto *LI = dyn_cast<LoadInst>(I)) {
        Value *Ptr = LI->getPointerOperand();
        Type *ValTy = LI->getType();
        Value *Res = nullptr;
        if (FormR != 0) {
          CallInst *CI = B.CreateCall(LfCFn, {Ptr, FidVal}, LI->getName());
          CI->setAAMetadata(LI->getAAMetadata());
          Res = CI;
          if (ValTy != PtrTy) {
            if (ValTy->isIntegerTy(64))
              Res = B.CreatePtrToInt(Res, ValTy);
            else
              Res = B.CreateBitCast(Res, ValTy);
          }
        } else {
          CallInst *CI = B.CreateCall(LfDFn, {Ptr, FidVal}, LI->getName());
          CI->setAAMetadata(LI->getAAMetadata());
          Res = CI;
          if (ValTy != I64Ty) {
            if (ValTy->isPointerTy())
              Res = B.CreateIntToPtr(Res, ValTy);
            else
              Res = B.CreateBitCast(Res, ValTy);
          }
        }
        LI->replaceAllUsesWith(Res);
        LI->eraseFromParent();
      } else if (auto *SI = dyn_cast<StoreInst>(I)) {
        Value *Val = SI->getValueOperand();
        Value *Ptr = SI->getPointerOperand();
        if (FormR != 0) {
          if (Val->getType() != PtrTy) {
            if (Val->getType()->isIntegerTy(64))
              Val = B.CreateIntToPtr(Val, PtrTy);
            else
              Val = B.CreateBitCast(Val, PtrTy);
          }
          CallInst *CI = B.CreateCall(SfCFn, {Val, Ptr, FidVal});
          CI->setAAMetadata(SI->getAAMetadata());
        } else {
          if (Val->getType() != I64Ty) {
            if (Val->getType()->isPointerTy())
              Val = B.CreatePtrToInt(Val, I64Ty);
            else
              Val = B.CreateBitCast(Val, I64Ty);
          }
          CallInst *CI = B.CreateCall(SfDFn, {Val, Ptr, FidVal});
          CI->setAAMetadata(SI->getAAMetadata());
        }
        SI->eraseFromParent();
      }
      Changed = true;
    }
  }
  return Changed;
}

/// Return true if formal argument Arg of a defined Function only has plain
/// non-CrypDom data uses (plain load/store/GEP/ICmp/memop/__raw call) and
/// never feeds lf/sf, pointer-value stores, returns, or other CrypDom calls.
bool argOnlyPlainDataUses(const Argument *Arg) {
  SmallVector<const Value *, 16> WL;
  SmallPtrSet<const Value *, 16> Vis;
  WL.push_back(Arg);
  Vis.insert(Arg);
  while (!WL.empty()) {
    const Value *V = WL.pop_back_val();
    for (const Use &U : V->uses()) {
      const auto *I = dyn_cast<Instruction>(U.getUser());
      if (!I || isa<DbgInfoIntrinsic>(I))
        continue;
      if (isa<GetElementPtrInst>(I) || isa<BitCastInst>(I) ||
          isa<AddrSpaceCastInst>(I)) {
        if (Vis.insert(I).second)
          WL.push_back(I);
      } else if (isa<LoadInst>(I) || isa<ICmpInst>(I)) {
        continue;
      } else if (isa<StoreInst>(I)) {
        if (U.getOperandNo() != StoreInst::getPointerOperandIndex())
          return false;
      } else if (const auto *II = dyn_cast<IntrinsicInst>(I)) {
        Intrinsic::ID IID = II->getIntrinsicID();
        if (IID == Intrinsic::memcpy || IID == Intrinsic::memmove ||
            IID == Intrinsic::memset || IID == Intrinsic::memcpy_inline ||
            IID == Intrinsic::memset_inline ||
            IID == Intrinsic::lifetime_start ||
            IID == Intrinsic::lifetime_end)
          continue;
        return false;
      } else if (const auto *CB = dyn_cast<CallBase>(I)) {
        const Function *Callee = CB->getCalledFunction();
        if (CB->hasFnAttr("crypdom-raw-call") ||
            (Callee && Callee->hasFnAttribute("crypdom-raw")))
          continue;
        return false;
      } else {
        return false;
      }
    }
  }
  return true;
}

/// Return true if GlobalVariable GV requires a CrypDom OID (.crypdom_got)
/// inside Function F. Ordinary non-pointer data globals and read-only string
/// literals that are only accessed via plain loads/stores/memops or passed to
/// external __raw/libc functions (or defined same-TU helpers with plain uses)
/// do NOT need .crypdom_got indirection.
bool globalNeedsGotInFunction(GlobalVariable *GV, Function &F,
                              const DominatorTree &DT) {
  SmallVector<Value *, 16> Worklist;
  SmallPtrSet<Value *, 16> Visited;
  for (BasicBlock &BB : F) {
    if (!DT.isReachableFromEntry(&BB))
      continue;
    for (Instruction &I : BB) {
      if (isa<DbgInfoIntrinsic>(&I))
        continue;
      for (const Use &U : I.operands()) {
        if (U.get() != GV)
          continue;
        if (auto *GEP = dyn_cast<GetElementPtrInst>(&I)) {
          if (Visited.insert(GEP).second)
            Worklist.push_back(GEP);
        } else if (auto *BC = dyn_cast<BitCastInst>(&I)) {
          if (Visited.insert(BC).second)
            Worklist.push_back(BC);
        } else if (isa<LoadInst>(&I) || isa<ICmpInst>(&I)) {
          // Plain data load or pointer comparison.
        } else if (isa<StoreInst>(&I)) {
          if (U.getOperandNo() != StoreInst::getPointerOperandIndex())
            return true;
        } else if (auto *II = dyn_cast<IntrinsicInst>(&I)) {
          Intrinsic::ID IID = II->getIntrinsicID();
          if (IID == Intrinsic::memcpy || IID == Intrinsic::memmove ||
              IID == Intrinsic::memset || IID == Intrinsic::memcpy_inline ||
              IID == Intrinsic::memset_inline ||
              IID == Intrinsic::lifetime_start ||
              IID == Intrinsic::lifetime_end) {
            continue;
          }
          return true;
        } else if (auto *CB = dyn_cast<CallBase>(&I)) {
          Function *Callee = CB->getCalledFunction();
          if (CB->hasFnAttr("crypdom-raw-call") ||
              (Callee && Callee->hasFnAttribute("crypdom-raw"))) {
            continue;
          }
          if (Callee && !Callee->isDeclaration() &&
              !typeContainsPointer(GV->getValueType()) &&
              U.getOperandNo() < CB->arg_size() &&
              U.getOperandNo() < Callee->arg_size() &&
              argOnlyPlainDataUses(Callee->getArg(U.getOperandNo()))) {
            continue;
          }
          return true;
        } else {
          return true;
        }
      }
    }
  }

  while (!Worklist.empty()) {
    Value *V = Worklist.pop_back_val();
    for (const Use &U : V->uses()) {
      auto *I = dyn_cast<Instruction>(U.getUser());
      if (!I || isa<DbgInfoIntrinsic>(I))
        continue;
      if (auto *GEP = dyn_cast<GetElementPtrInst>(I)) {
        if (Visited.insert(GEP).second)
          Worklist.push_back(GEP);
      } else if (auto *BC = dyn_cast<BitCastInst>(I)) {
        if (Visited.insert(BC).second)
          Worklist.push_back(BC);
      } else if (isa<LoadInst>(I) || isa<ICmpInst>(I)) {
        continue;
      } else if (isa<StoreInst>(I)) {
        if (U.getOperandNo() != StoreInst::getPointerOperandIndex())
          return true;
      } else if (auto *II = dyn_cast<IntrinsicInst>(I)) {
        Intrinsic::ID IID = II->getIntrinsicID();
        if (IID == Intrinsic::memcpy || IID == Intrinsic::memmove ||
            IID == Intrinsic::memset || IID == Intrinsic::memcpy_inline ||
            IID == Intrinsic::memset_inline ||
            IID == Intrinsic::lifetime_start ||
            IID == Intrinsic::lifetime_end) {
          continue;
        }
        return true;
      } else if (auto *CB = dyn_cast<CallBase>(I)) {
        Function *Callee = CB->getCalledFunction();
        if (CB->hasFnAttr("crypdom-raw-call") ||
            (Callee && Callee->hasFnAttribute("crypdom-raw"))) {
          continue;
        }
        if (Callee && !Callee->isDeclaration() &&
            !typeContainsPointer(GV->getValueType()) &&
            U.getOperandNo() < CB->arg_size() &&
            U.getOperandNo() < Callee->arg_size() &&
            argOnlyPlainDataUses(Callee->getArg(U.getOperandNo()))) {
          continue;
        }
        return true;
      } else {
        return true;
      }
    }
  }
  return false;
}

/// Find the optimal dominating insertion point for loading @__crypdom_got.GV
/// inside Function F: placed in the nearest common dominator of all reachable
/// uses, hoisted out of enclosing loops to their preheader when possible, and
/// sunk to the earliest use in DomBB so cold paths (e.g. error strings) do not
/// increase register pressure in the hot path.
Instruction *findGotInsertPoint(Function &F, GlobalVariable *GV,
                                const DominatorTree &DT,
                                const LoopInfo &LI,
                                Instruction *PostAllocaPt) {
  BasicBlock *DomBB = nullptr;
  SmallPtrSet<Instruction *, 8> DirectUsersInAnyBB;
  for (BasicBlock &BB : F) {
    if (!DT.isReachableFromEntry(&BB))
      continue;
    for (Instruction &I : BB) {
      if (isa<DbgInfoIntrinsic>(&I))
        continue;
      if (auto *PN = dyn_cast<PHINode>(&I)) {
        for (unsigned k = 0, E = PN->getNumIncomingValues(); k < E; ++k) {
          if (PN->getIncomingValue(k) == GV) {
            BasicBlock *Pred = PN->getIncomingBlock(k);
            if (DT.isReachableFromEntry(Pred))
              DomBB = DomBB ? DT.findNearestCommonDominator(DomBB, Pred) : Pred;
          }
        }
      } else {
        bool UsesGV = false;
        for (const Use &U : I.operands()) {
          if (U.get() == GV) {
            UsesGV = true;
            break;
          }
        }
        if (UsesGV) {
          DirectUsersInAnyBB.insert(&I);
          DomBB = DomBB ? DT.findNearestCommonDominator(DomBB, &BB) : &BB;
        }
      }
    }
  }
  if (!DomBB)
    return PostAllocaPt;

  // Hoist out of any enclosing loop into its preheader / dominating block.
  while (Loop *L = LI.getLoopFor(DomBB)) {
    if (BasicBlock *Pre = L->getLoopPreheader()) {
      DomBB = Pre;
    } else if (DomTreeNode *N = DT.getNode(L->getHeader());
               N && N->getIDom() && N->getIDom()->getBlock()) {
      DomBB = N->getIDom()->getBlock();
    } else {
      break;
    }
  }

  // Within DomBB, insert right before the earliest direct use (respecting
  // entry-block allocas), or right before the terminator if no direct use is
  // in DomBB.
  if (DomBB == &F.getEntryBlock()) {
    bool PastAllocas = false;
    for (Instruction &I : *DomBB) {
      if (&I == PostAllocaPt)
        PastAllocas = true;
      if (PastAllocas && DirectUsersInAnyBB.count(&I))
        return &I;
    }
    return DomBB->getTerminator();
  }
  for (Instruction &I : *DomBB) {
    if (isa<PHINode>(&I))
      continue;
    if (DirectUsersInAnyBB.count(&I))
      return &I;
  }
  return DomBB->getTerminator();
}

} // namespace

PreservedAnalyses RISCVCrypDomEarlyLowerPass::run(Module &M,
                                                  ModuleAnalysisManager &AM) {
  if (!isCrypDomEnabled(M))
    return PreservedAnalyses::all();

  if (lowerCrypDomMemOps(M))
    return PreservedAnalyses::none();
  return PreservedAnalyses::all();
}

static bool runCrypDomLateLower(Module &M) {
  if (!isCrypDomEnabled(M))
    return false;

  // Defensive: ensure any !crypdom metadata (e.g. direct llc input) is lowered.
  lowerCrypDomMemOps(M);

  if (M.getModuleFlag("crypdom-early-lowered")) {
    verifyCrypDomIR(M);
    return false;
  }

  LLVMContext &Ctx = M.getContext();
  Type *PtrTy = PointerType::getUnqual(Ctx);
  Type *I8Ty = Type::getInt8Ty(Ctx);
  Type *I32Ty = Type::getInt32Ty(Ctx);
  Type *I64Ty = Type::getInt64Ty(Ctx);

  Function *LfCFn =
      Intrinsic::getOrInsertDeclaration(&M, Intrinsic::riscv_crypdom_lf_c);
  Function *SetOidFn =
      Intrinsic::getOrInsertDeclaration(&M, Intrinsic::riscv_crypdom_setoid);
  Function *RstOidFn =
      Intrinsic::getOrInsertDeclaration(&M, Intrinsic::riscv_crypdom_rstoid);

  uint64_t GotFID = (getCrypDomFidMode(M) == "off") ? 0ULL : kFID_GP;

  // Step -1: Mark any mid-end synthesized libc/libm declarations (e.g. bcmp,
  // puts, fwrite, memcmp, memcpy, memset created by SimplifyLibCalls or
  // LoopIdiomRecognize) as crypdom-raw so they always lower through SWITCHS.
  TargetLibraryInfoImpl TLII(Triple(M.getTargetTriple()));
  TargetLibraryInfo TLI(TLII);
  for (Function &F : M) {
    if (!F.isDeclaration() || F.isIntrinsic() || F.hasFnAttribute("crypdom-raw"))
      continue;
    if (isLibCrypDomName(F.getName()))
      continue;
    LibFunc LF;
    if (TLI.getLibFunc(F, LF))
      F.addFnAttr("crypdom-raw");
  }

  // Step 0: Promote defined globals (mutable data and >= 8B constant strings /
  // arrays) to at least 8-byte alignment so kernel copyin/copyout & inline
  // memcpy expansion after SETOID tagging never fall off an alignment cliff.
  const DataLayout &DL = M.getDataLayout();
  for (GlobalVariable &GV : M.globals()) {
    if (!GV.isDeclaration() && !GV.hasSection() && shouldIndirectGlobal(&GV)) {
      Type *ValTy = GV.getValueType();
      if (ValTy->isSized()) {
        TypeSize Sz = DL.getTypeAllocSize(ValTy);
        if (!Sz.isScalable() && Sz.getFixedValue() >= 8 &&
            GV.getAlign().valueOrOne() < Align(8)) {
          GV.setAlignment(Align(8));
        }
      }
    }
  }

  // Map GlobalVariable -> @__crypdom_got.<GV> constant pointer slot.
  DenseMap<GlobalVariable *, GlobalVariable *> GotSlotMap;
  SmallVector<std::pair<GlobalVariable *, GlobalVariable *>, 32> NewGotEntries;

  auto GetOrCreateGotSlot = [&](GlobalVariable *GV) -> GlobalVariable * {
    auto It = GotSlotMap.find(GV);
    if (It != GotSlotMap.end())
      return It->second;
    std::string SlotName = ("__crypdom_got." + GV->getName()).str();
    auto *Slot = new GlobalVariable(
        M, PtrTy, /*isConstant=*/true, GlobalValue::InternalLinkage, GV,
        SlotName);
    Slot->setSection(".crypdom_got");
    Slot->setAlignment(Align(8));
    GotSlotMap[GV] = Slot;
    NewGotEntries.emplace_back(Slot, GV);
    return Slot;
  };

  for (Function &F : M) {
    if (F.isDeclaration() || isRawFunction(F))
      continue;

    // ------------------------------------------------------------------
    // Step 1: Dominator & Loop-Aware Global .crypdom_got Indirection
    // ------------------------------------------------------------------
    expandCrypDomConstExprsInFunction(F);

    DominatorTree DT(F);
    LoopInfo LI(DT);

    SmallVector<GlobalVariable *, 16> UsedGlobals;
    SmallPtrSet<GlobalVariable *, 16> UsedGlobalSet;
    for (BasicBlock &BB : F) {
      if (!DT.isReachableFromEntry(&BB))
        continue;
      for (Instruction &I : BB) {
        if (isa<DbgInfoIntrinsic>(&I))
          continue;
        for (Use &U : I.operands()) {
          if (auto *GV = dyn_cast<GlobalVariable>(U.get())) {
            if (shouldIndirectGlobal(GV) && UsedGlobalSet.insert(GV).second &&
                globalNeedsGotInFunction(GV, F, DT))
              UsedGlobals.push_back(GV);
          }
        }
      }
    }

    if (!UsedGlobals.empty()) {
      Instruction *PostAllocaPt = getPostAllocaInsertPoint(F);
      DenseMap<GlobalVariable *, Value *> LocalGotPtr;
      for (GlobalVariable *GV : UsedGlobals) {
        GlobalVariable *Slot = GetOrCreateGotSlot(GV);
        Instruction *InsertPt =
            findGotInsertPoint(F, GV, DT, LI, PostAllocaPt);
        IRBuilder<> B(InsertPt);
        Value *GotPtr = B.CreateCall(
            LfCFn, {Slot, ConstantInt::get(I64Ty, GotFID)},
            GV->getName() + ".cd");
        LocalGotPtr[GV] = GotPtr;
      }
      for (BasicBlock &BB : F) {
        if (!DT.isReachableFromEntry(&BB))
          continue;
        for (Instruction &I : BB) {
          if (isa<DbgInfoIntrinsic>(&I))
            continue;
          // Do not rewrite the lf.c(@__crypdom_got.G) call itself!
          if (auto *CI = dyn_cast<CallInst>(&I);
              CI && CI->getCalledFunction() == LfCFn &&
              CI->getArgOperand(0)->getName().starts_with("__crypdom_got."))
            continue;
          for (unsigned Op = 0, E = I.getNumOperands(); Op < E; ++Op) {
            if (auto *GV = dyn_cast<GlobalVariable>(I.getOperand(Op))) {
              auto It = LocalGotPtr.find(GV);
              if (It != LocalGotPtr.end())
                I.setOperand(Op, It->second);
            }
          }
        }
      }
    }

    // ------------------------------------------------------------------
    // Step 2: Escaping Stack Alloca SETOID Tagging
    // ------------------------------------------------------------------
    // Under default protect-data=rand-only, pure non-pointer, non-__rand
    // allocas (e.g. local int, char[31], double[]) already inherit the
    // function's per-frame OID via `sp` (which protects against cross-frame
    // UAF and keeps `calleesave` FID=4 / spill FID=3 cryptographically
    // isolated), while allocas containing pointers or __rand fields still
    // receive distinct per-alloca OIDs via `setoid`.
    bool AllDataProtected = (getCrypDomProtectData(M) != "rand-only");
    SmallVector<AllocaInst *, 8> EscapingAllocas;
    for (BasicBlock &BB : F) {
      for (Instruction &I : BB) {
        if (auto *AI = dyn_cast<AllocaInst>(&I)) {
          if (doesAllocaEscape(AI) &&
              (AllDataProtected ||
               typeContainsPointer(AI->getAllocatedType()) ||
               allocaUsedByCrypDomMemOp(AI)))
            EscapingAllocas.push_back(AI);
        }
      }
    }

    if (!EscapingAllocas.empty()) {
      Instruction *EntryInsertPt = getPostAllocaInsertPoint(F);
      for (AllocaInst *AI : EscapingAllocas) {
        // Promote >= 8B escaping allocas to 8-byte alignment and propagate
        // alignment onto the SETOID result & MemIntrinsic uses so SelectionDAG
        // can still expand small constant memcpy/memset inline (without seeing
        // the underlying FrameIndex).
        if (auto AllocSz = AI->getAllocationSize(DL)) {
          if (!AllocSz->isScalable() && AllocSz->getFixedValue() >= 8 &&
              AI->getAlign() < Align(8)) {
            AI->setAlignment(Align(8));
          }
        }
        Instruction *Pt =
            (AI->getParent() == &F.getEntryBlock()) ? EntryInsertPt
                                                    : AI->getNextNode();
        IRBuilder<> B(Pt);
        CallInst *Tagged =
            B.CreateCall(SetOidFn, {AI}, AI->getName() + ".oid");
        Tagged->addRetAttr(Attribute::getWithAlignment(Ctx, AI->getAlign()));
        SmallVector<Use *, 16> UsesToReplace;
        for (Use &U : AI->uses()) {
          User *Usr = U.getUser();
          if (Usr == Tagged)
            continue;
          if (auto *II = dyn_cast<IntrinsicInst>(Usr)) {
            Intrinsic::ID IID = II->getIntrinsicID();
            if (IID == Intrinsic::lifetime_start ||
                IID == Intrinsic::lifetime_end ||
                isa<DbgInfoIntrinsic>(II))
              continue;
          }
          UsesToReplace.push_back(&U);
        }
        for (Use *U : UsesToReplace) {
          if (auto *MI = dyn_cast<MemIntrinsic>(U->getUser())) {
            if (U->getOperandNo() == 0) {
              Align Cur = MI->getDestAlign().valueOrOne();
              if (AI->getAlign() > Cur)
                MI->setDestAlignment(AI->getAlign());
            } else if (auto *MTI = dyn_cast<MemTransferInst>(MI);
                       MTI && U->getOperandNo() == 1) {
              Align Cur = MTI->getSourceAlign().valueOrOne();
              if (AI->getAlign() > Cur)
                MTI->setSourceAlignment(AI->getAlign());
            }
            if (auto *MTI = dyn_cast<MemTransferInst>(MI)) {
              if (auto *SrcGV = dyn_cast<GlobalVariable>(MTI->getRawSource())) {
                Align SrcA = SrcGV->getAlign().valueOrOne();
                if (SrcA > MTI->getSourceAlign().valueOrOne())
                  MTI->setSourceAlignment(SrcA);
              }
            }
          }
          U->set(Tagged);
        }
      }
    }

    // ------------------------------------------------------------------
    // Step 2.5: Wrap main(argc, argv, envp) raw kernel stack pointers
    // ------------------------------------------------------------------
    if (F.getName() == "main") {
      Instruction *Pt = getPostAllocaInsertPoint(F);
      IRBuilder<> B(Pt);
      if (F.arg_size() >= 2 && F.getArg(1)->getType()->isPointerTy() &&
          !F.getArg(1)->use_empty() &&
          !F.hasParamAttribute(1, "crypdom-raw-param")) {
        FunctionCallee WrapArgv = M.getOrInsertFunction(
            "__crypdom_wrap_argv", PtrTy, I32Ty, PtrTy);
        Argument *Argv = F.getArg(1);
        Value *Argc = F.getArg(0)->getType()->isIntegerTy(32)
                          ? static_cast<Value *>(F.getArg(0))
                          : B.CreateTruncOrBitCast(F.getArg(0), I32Ty);
        SmallVector<Use *, 8> ArgvUses;
        for (Use &U : Argv->uses())
          ArgvUses.push_back(&U);
        Value *CdArgv = B.CreateCall(WrapArgv, {Argc, Argv}, "cd.argv");
        for (Use *U : ArgvUses)
          U->set(CdArgv);
      }
      if (F.arg_size() >= 3 && F.getArg(2)->getType()->isPointerTy() &&
          !F.getArg(2)->use_empty() &&
          !F.hasParamAttribute(2, "crypdom-raw-param")) {
        FunctionCallee WrapEnvp = M.getOrInsertFunction(
            "__crypdom_wrap_envp", PtrTy, PtrTy);
        Argument *Envp = F.getArg(2);
        SmallVector<Use *, 8> EnvpUses;
        for (Use &U : Envp->uses())
          EnvpUses.push_back(&U);
        Value *CdEnvp = B.CreateCall(WrapEnvp, {Envp}, "cd.envp");
        for (Use *U : EnvpUses)
          U->set(CdEnvp);
      }
    }

    // ------------------------------------------------------------------
    // Step 3: Heap Allocator & External Raw Return Pointer OID Tagging
    // ------------------------------------------------------------------
    SmallVector<CallInst *, 8> RawPtrCalls;
    for (BasicBlock &BB : F) {
      for (Instruction &I : BB) {
        auto *CI = dyn_cast<CallInst>(&I);
        if (!CI || !CI->getType()->isPointerTy() || CI->use_empty())
          continue;
        if (isa<IntrinsicInst>(CI))
          continue;
        Function *Callee = CI->getCalledFunction();
        bool IsRawRet = false;
        if (Callee) {
          StringRef Name = Callee->getName();
          if (isHeapAllocatorName(Name) || Callee->hasFnAttribute("crypdom-raw"))
            IsRawRet = true;
        } else if (CI->hasFnAttr("crypdom-raw-call")) {
          IsRawRet = true;
        }
        if (IsRawRet)
          RawPtrCalls.push_back(CI);
      }
    }

    for (CallInst *CI : RawPtrCalls) {
      Function *Callee = CI->getCalledFunction();
      StringRef CName = Callee ? Callee->getName() : StringRef();
      bool IsRealloc = (CName == "realloc" || CName == "reallocf" ||
                        CName == "reallocarray");
      bool IsIntoArg0 = returnsPointerIntoArg0(CName) && CI->arg_size() >= 1 &&
                        CI->getArgOperand(0)->getType()->isPointerTy();

      SmallVector<Use *, 16> OrigUses;
      for (Use &U : CI->uses())
        OrigUses.push_back(&U);

      BasicBlock *OrigBB = CI->getParent();
      BasicBlock *MergeBB =
          OrigBB->splitBasicBlock(CI->getNextNode()->getIterator(), "cd.ret.done");
      OrigBB->getTerminator()->eraseFromParent();

      BasicBlock *TagBB = BasicBlock::Create(Ctx, "cd.ret.tag", &F, MergeBB);
      IRBuilder<> BOrig(OrigBB);
      Value *NullP = ConstantPointerNull::get(cast<PointerType>(PtrTy));
      Value *IsNotNull = BOrig.CreateICmpNE(CI, NullP, "cd.ret.nn");

      if (IsIntoArg0) {
        // Re-attach arg0's exact OID in 2 ALU ops: arg0 + (res - rstoid(arg0))
        BOrig.CreateCondBr(IsNotNull, TagBB, MergeBB);
        IRBuilder<> BTag(TagBB);
        Value *Base = CI->getArgOperand(0);
        Value *BaseRaw = BTag.CreateCall(RstOidFn, {Base}, "cd.base.raw");
        Value *ResInt = BTag.CreatePtrToInt(CI, I64Ty);
        Value *BaseInt = BTag.CreatePtrToInt(BaseRaw, I64Ty);
        Value *Delta = BTag.CreateSub(ResInt, BaseInt, "cd.delta");
        Value *Tagged = BTag.CreateGEP(I8Ty, Base, Delta, "cd.ret.oid");
        BTag.CreateBr(MergeBB);

        IRBuilder<> BMerge(&*MergeBB->getFirstInsertionPt());
        PHINode *Res = BMerge.CreatePHI(PtrTy, 2, "cd.ret.ptr");
        Res->addIncoming(NullP, OrigBB);
        Res->addIncoming(Tagged, TagBB);
        for (Use *U : OrigUses)
          U->set(Res);
      } else if (IsRealloc && CI->arg_size() >= 1 &&
                 CI->getArgOperand(0)->getType()->isPointerTy()) {
        Value *OldPtr = CI->getArgOperand(0);
        BasicBlock *CmpOldBB =
            BasicBlock::Create(Ctx, "cd.realloc.chk", &F, TagBB);
        BOrig.CreateCondBr(IsNotNull, CmpOldBB, MergeBB);

        IRBuilder<> BCmp(CmpOldBB);
        Value *SameAddr = BCmp.CreateICmpEQ(CI, OldPtr, "cd.realloc.same");
        BCmp.CreateCondBr(SameAddr, MergeBB, TagBB);

        IRBuilder<> BSet(TagBB);
        Value *Tagged = BSet.CreateCall(SetOidFn, {CI}, "cd.heap.oid");
        BSet.CreateBr(MergeBB);

        IRBuilder<> BMerge(&*MergeBB->getFirstInsertionPt());
        PHINode *Res = BMerge.CreatePHI(PtrTy, 3, "cd.heap.ptr");
        Res->addIncoming(NullP, OrigBB);
        Res->addIncoming(OldPtr, CmpOldBB);
        Res->addIncoming(Tagged, TagBB);
        for (Use *U : OrigUses)
          U->set(Res);
      } else {
        BOrig.CreateCondBr(IsNotNull, TagBB, MergeBB);
        IRBuilder<> BSet(TagBB);
        Value *Tagged = BSet.CreateCall(SetOidFn, {CI}, "cd.ret.oid");
        BSet.CreateBr(MergeBB);

        IRBuilder<> BMerge(&*MergeBB->getFirstInsertionPt());
        PHINode *Res = BMerge.CreatePHI(PtrTy, 2, "cd.ret.ptr");
        Res->addIncoming(NullP, OrigBB);
        Res->addIncoming(Tagged, TagBB);
        for (Use *U : OrigUses)
          U->set(Res);
      }
    }

    // ------------------------------------------------------------------
    // Step 3.5: Non-Null SETOID Tagging for Loads from Raw External Globals
    // (e.g. stdout/__stdoutp, stderr/__stderrp, optarg, environ) so values
    // like `FILE *out = stdout; s->fp = out;` carry V==1 for SF.C/spills.
    // ------------------------------------------------------------------
    SmallVector<LoadInst *, 8> RawGlobalPtrLoads;
    for (BasicBlock &BB : F) {
      for (Instruction &I : BB) {
        auto *LI = dyn_cast<LoadInst>(&I);
        if (!LI || !LI->getType()->isPointerTy() || LI->use_empty() ||
            LI->getMetadata("crypdom"))
          continue;
        if (auto *GV = dyn_cast<GlobalVariable>(LI->getPointerOperand())) {
          if (GV->hasAttribute("crypdom-raw"))
            RawGlobalPtrLoads.push_back(LI);
        }
      }
    }
    for (LoadInst *LI : RawGlobalPtrLoads) {
      SmallVector<Use *, 8> OrigUses;
      for (Use &U : LI->uses())
        OrigUses.push_back(&U);
      BasicBlock *OrigBB = LI->getParent();
      BasicBlock *MergeBB =
          OrigBB->splitBasicBlock(LI->getNextNode()->getIterator(), "cd.rg.done");
      OrigBB->getTerminator()->eraseFromParent();
      BasicBlock *TagBB = BasicBlock::Create(Ctx, "cd.rg.tag", &F, MergeBB);
      IRBuilder<> BOrig(OrigBB);
      Value *NullP = ConstantPointerNull::get(cast<PointerType>(PtrTy));
      BOrig.CreateCondBr(BOrig.CreateICmpNE(LI, NullP), TagBB, MergeBB);
      IRBuilder<> BTag(TagBB);
      Value *Tagged = BTag.CreateCall(SetOidFn, {LI}, "cd.rg.oid");
      BTag.CreateBr(MergeBB);
      IRBuilder<> BMerge(&*MergeBB->getFirstInsertionPt());
      PHINode *Res = BMerge.CreatePHI(PtrTy, 2, "cd.rg.ptr");
      Res->addIncoming(NullP, OrigBB);
      Res->addIncoming(Tagged, TagBB);
      for (Use *U : OrigUses)
        U->set(Res);
    }

  }

  // Emit .crypdom_meta entries for all generated @__crypdom_got.<GV> slots!
  if (!NewGotEntries.empty()) {
    StructType *RecTy = StructType::get(
        Ctx, {PtrTy, PtrTy, PtrTy, I8Ty, I8Ty, I8Ty, I8Ty, I32Ty},
        /*isPacked=*/true);
    Constant *NullP = ConstantPointerNull::get(cast<PointerType>(PtrTy));
    SmallVector<Constant *, 32> Records;
    for (auto [Slot, TargetGV] : NewGotEntries) {
      Constant *Fields[] = {
          Slot,
          NullP, // owner_kind == 0 (PC_GOT)
          TargetGV,
          ConstantInt::get(I8Ty, GotFID & 7U),
          ConstantInt::get(I8Ty, 1U), // form_r = 1 (pointer)
          ConstantInt::get(I8Ty, 0U), // owner_kind = 0 (PC_GOT)
          ConstantInt::get(I8Ty, 1U), // target_kind = 1 (OBJ)
          ConstantInt::get(I32Ty, 1U),
      };
      Records.push_back(ConstantStruct::get(RecTy, Fields));
    }
    ArrayType *ArrTy = ArrayType::get(RecTy, Records.size());
    auto *MetaGV = new GlobalVariable(
        M, ArrTy, /*isConstant=*/true, GlobalValue::InternalLinkage,
        ConstantArray::get(ArrTy, Records), "__crypdom_meta_got");
    MetaGV->setSection(".crypdom_meta");
    MetaGV->setAlignment(Align(8));
    appendToCompilerUsed(M, {MetaGV});
  }

  M.addModuleFlag(Module::Override, "crypdom-early-lowered", 1U);

  // Step 5: CrypDomIRVerifier
  verifyCrypDomIR(M);

  return true;
}

namespace {
class RISCVCrypDomLateLowerLegacyPass : public ModulePass {
public:
  static char ID;
  RISCVCrypDomLateLowerLegacyPass() : ModulePass(ID) {}
  bool runOnModule(Module &M) override { return runCrypDomLateLower(M); }
  StringRef getPassName() const override { return "RISCV CrypDom Late Lower"; }
};
char RISCVCrypDomLateLowerLegacyPass::ID = 0;
} // namespace

PreservedAnalyses RISCVCrypDomLateLowerPass::run(Module &M,
                                                 ModuleAnalysisManager &AM) {
  if (runCrypDomLateLower(M))
    return PreservedAnalyses::none();
  return PreservedAnalyses::all();
}

ModulePass *llvm::createRISCVCrypDomLateLowerPass() {
  return new RISCVCrypDomLateLowerLegacyPass();
}
