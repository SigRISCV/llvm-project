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
  if (Name == "__crypdom_environ")
    return true;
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
         Name == "pthread_join" || Name == "pthread_once" ||
         Name == "pthread_key_create" || Name == "pthread_key_delete" ||
         Name == "pthread_getspecific" || Name == "pthread_setspecific" ||
         Name == "atexit" || Name == "exit" ||
         Name == "__crypdom_execve" || Name == "__crypdom_execv" ||
         Name == "__crypdom_execvp" ||
         Name == "__crypdom_posix_memalign" || Name == "__crypdom_wrap_argv" ||
         Name == "__crypdom_wrap_envp" || Name == "__crypdom_vfprintf" ||
         Name == "__crypdom_vprintf" || Name == "__crypdom_vsprintf" ||
         Name == "__crypdom_vsnprintf" || Name == "__crypdom_strtol" ||
         Name == "__crypdom_strtoul" || Name == "__crypdom_strtoll" ||
         Name == "__crypdom_strtoull" || Name == "__crypdom_strtod" ||
         Name == "__crypdom_strtof" || Name == "__crypdom_strtoimax" ||
         Name == "__crypdom_strtoumax" || Name == "__crypdom_setjmp" ||
         Name == "__crypdom_longjmp" || Name == "__crypdom__setjmp" ||
         Name == "__crypdom__longjmp" || Name == "__crypdom_sigsetjmp" ||
         Name == "__crypdom_siglongjmp";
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
/// Return true if GV (a pure-data global with no pointer fields in its IR type)
/// is actually accessed via a CrypDom lf/sf intrinsic or !crypdom load/store
/// anywhere in F (e.g. type-punned byte buffer holding encrypted pointers).
bool globalHasCrypDomSlotAccessInFunction(GlobalVariable *GV, Function &F,
                                          const DominatorTree &DT) {
  SmallVector<Value *, 16> WL;
  SmallPtrSet<Value *, 16> Vis;
  WL.push_back(GV);
  Vis.insert(GV);
  while (!WL.empty()) {
    Value *V = WL.pop_back_val();
    for (const Use &U : V->uses()) {
      const Instruction *I = dyn_cast<Instruction>(U.getUser());
      if (!I || I->getFunction() != &F || !DT.isReachableFromEntry(I->getParent()))
        continue;
      if (isa<GetElementPtrInst>(I) || isa<BitCastInst>(I) ||
          isa<AddrSpaceCastInst>(I)) {
        if (Vis.insert(const_cast<Instruction *>(I)).second)
          WL.push_back(const_cast<Instruction *>(I));
        continue;
      }
      if (I->getMetadata("crypdom")) {
        if (isa<StoreInst>(I)) {
          // Only if GV is the base pointer being stored INTO (not the stored value).
          if (U.getOperandNo() == StoreInst::getPointerOperandIndex())
            return true;
        } else {
          return true;
        }
      }
      if (const auto *II = dyn_cast<IntrinsicInst>(I)) {
        Intrinsic::ID IID = II->getIntrinsicID();
        if (IID == Intrinsic::riscv_crypdom_lf_c ||
            IID == Intrinsic::riscv_crypdom_lf_d)
          return true;
        if ((IID == Intrinsic::riscv_crypdom_sf_c ||
             IID == Intrinsic::riscv_crypdom_sf_d) &&
            U.getOperandNo() == 1)
          return true;
      }
    }
  }
  return false;
}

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
              U.getOperandNo() < Callee->arg_size()) {
            unsigned ArgIdx = U.getOperandNo();
            unsigned GPRsBefore = 0;
            for (unsigned K = 0; K < ArgIdx; ++K) {
              Type *ATy = Callee->getArg(K)->getType();
              if (ATy->isFloatingPointTy())
                continue;
              if (ATy->isIntegerTy() && ATy->getIntegerBitWidth() > 64)
                GPRsBefore += 2;
              else
                GPRsBefore += 1;
            }
            if (GPRsBefore < 8 && argOnlyPlainDataUses(Callee->getArg(ArgIdx))) {
              Callee->addParamAttr(ArgIdx, Attribute::get(Callee->getContext(), "crypdom-raw-param"));
              continue;
            }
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
            U.getOperandNo() < Callee->arg_size()) {
          // Only bypass .crypdom_got for register-passed args (<= 8 GPRs) so
          // stack-passed pointer args keep uniform CD_SF_C/CD_LF_C ABI.
          unsigned ArgIdx = U.getOperandNo();
          unsigned GPRsBefore = 0;
          for (unsigned K = 0; K < ArgIdx; ++K) {
            Type *ATy = Callee->getArg(K)->getType();
            if (ATy->isFloatingPointTy())
              continue;
            if (ATy->isIntegerTy() && ATy->getIntegerBitWidth() > 64)
              GPRsBefore += 2;
            else
              GPRsBefore += 1;
          }
          if (GPRsBefore < 8 && argOnlyPlainDataUses(Callee->getArg(ArgIdx))) {
            Callee->addParamAttr(ArgIdx, Attribute::get(Callee->getContext(), "crypdom-raw-param"));
            continue;
          }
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

  // Within DomBB, insert right before the earliest direct use (never skipping
  // a use before PostAllocaPt in EntryBlock, which would break dominance), or
  // right before the terminator if no direct use is in DomBB.
  for (Instruction &I : *DomBB) {
    if (isa<PHINode>(&I) || isa<AllocaInst>(&I))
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

static bool isCrypDomScalarPtrGlobal(const GlobalVariable *GV,
                                     bool ProtectAllData) {
  if (ProtectAllData || !GV || GV->isThreadLocal() ||
      GV->hasAttribute("crypdom-raw") ||
      GV->getName() == "__crypdom_environ")
    return false;
  StringRef Sec = GV->getSection();
  if (Sec == ".crypdom_got" || Sec == ".crypdom_meta" ||
      Sec == ".crypdom_header")
    return false;
  Type *VTy = GV->getValueType();
  return VTy && VTy->isPointerTy();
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
  Function *SfCFn =
      Intrinsic::getOrInsertDeclaration(&M, Intrinsic::riscv_crypdom_sf_c);
  Function *SetOidFn =
      Intrinsic::getOrInsertDeclaration(&M, Intrinsic::riscv_crypdom_setoid);
  Function *RstOidFn =
      Intrinsic::getOrInsertDeclaration(&M, Intrinsic::riscv_crypdom_rstoid);

  uint64_t GotFID = (getCrypDomFidMode(M) == "off") ? 0ULL : kFID_GP;
  uint64_t DataPtrFID = (getCrypDomFidMode(M) == "off") ? 0ULL : 2ULL;

  // Mark all @llvm.global_ctors and @llvm.global_dtors entry functions with
  // "crypdom-raw-entry" so they always mint per-frame `setoid sp, sp` when
  // invoked by raw CRT startup/shutdown code (where SR[sp].V == 0).
  for (const char *ArrName : {"llvm.global_ctors", "llvm.global_dtors"}) {
    if (GlobalVariable *Arr = M.getGlobalVariable(ArrName)) {
      if (auto *CA = dyn_cast_or_null<ConstantArray>(Arr->getInitializer())) {
        for (unsigned I = 0, E = CA->getNumOperands(); I < E; ++I) {
          if (auto *CS = dyn_cast<ConstantStruct>(CA->getOperand(I))) {
            if (CS->getNumOperands() >= 2) {
              if (auto *Fn = dyn_cast<Function>(
                      CS->getOperand(1)->stripPointerCasts())) {
                if (!Fn->isDeclaration() && !isRawFunction(*Fn))
                  Fn->addFnAttr("crypdom-raw-entry");
              }
            }
          }
        }
      }
    }
  }

  // Step -2: Redirect undefined `extern char **environ` uses inside CrypDom
  // functions to libcrypdom's CrypDom-wrapped `__crypdom_environ` global so
  // POSIX apps (e.g. 400.perlbench) can read/write `environ` via lf.c/sf.c
  // without corrupting libc's plaintext `environ`.
  if (GlobalVariable *EnvGV = M.getGlobalVariable("environ");
      EnvGV && EnvGV->isDeclaration() && !EnvGV->hasAttribute("crypdom-raw")) {
    GlobalVariable *CdEnvGV = M.getGlobalVariable("__crypdom_environ");
    if (!CdEnvGV) {
      CdEnvGV = new GlobalVariable(M, PtrTy, /*isConstant=*/false,
                                   GlobalValue::ExternalLinkage, nullptr,
                                   "__crypdom_environ");
      CdEnvGV->setAlignment(Align(8));
    }
    SmallVector<Use *, 16> EnvUses;
    for (Use &U : EnvGV->uses()) {
      if (auto *I = dyn_cast<Instruction>(U.getUser())) {
        if (!isRawFunction(*I->getFunction()))
          EnvUses.push_back(&U);
      }
    }
    for (Use *U : EnvUses)
      U->set(CdEnvGV);
  }

  // Step -1.5: Redirect direct calls from CrypDom functions to vfprintf /
  // vprintf / vsprintf / vsnprintf to libcrypdom __crypdom_v*printf wrappers
  // so libc internal calls (made with CDCSR.EN==0) never hit CrypDom code.
  for (const char *VName : {"vfprintf", "vprintf", "vsprintf", "vsnprintf"}) {
    if (Function *OrigFn = M.getFunction(VName); OrigFn && OrigFn->isDeclaration()) {
      std::string WrapName = std::string("__crypdom_") + VName;
      FunctionCallee WrapCallee = M.getOrInsertFunction(WrapName, OrigFn->getFunctionType());
      SmallVector<CallBase *, 8> ToRedir;
      for (User *U : OrigFn->users()) {
        if (auto *CB = dyn_cast<CallBase>(U)) {
          if (CB->getCalledFunction() == OrigFn &&
              !isRawFunction(*CB->getFunction()) &&
              CB->getFunction()->getName() != WrapName)
            ToRedir.push_back(CB);
        }
      }
      for (CallBase *CB : ToRedir) {
        CB->setCalledFunction(WrapCallee);
        CB->removeFnAttr("crypdom-raw-call");
      }
    }
  }

  // Also redirect CrypDom calls to strtol/strtoul/strtoll/strtoull/strtod/strtof
  // (when endptr != NULL) to libcrypdom __crypdom_strto* wrappers so *endptr
  // is stored via sf.c with nptr's OID instead of raw libc plaintext.
  for (const char *SName :
       {"strtol", "strtoul", "strtoll", "strtoull", "strtod", "strtof",
        "strtoimax", "strtoumax"}) {
    if (Function *OrigFn = M.getFunction(SName); OrigFn && OrigFn->isDeclaration()) {
      std::string WrapName = std::string("__crypdom_") + SName;
      SmallVector<CallBase *, 8> ToRedir;
      for (User *U : OrigFn->users()) {
        if (auto *CB = dyn_cast<CallBase>(U)) {
          if (CB->getCalledFunction() != OrigFn)
            continue;
          Function *Caller = CB->getFunction();
          if (isRawFunction(*Caller) || Caller->getName().starts_with("__crypdom_strto"))
            continue;
          if (CB->arg_size() >= 2 && !isa<ConstantPointerNull>(CB->getArgOperand(1)))
            ToRedir.push_back(CB);
        }
      }
      if (!ToRedir.empty()) {
        FunctionType *WrapTy = OrigFn->getFunctionType();
        if (WrapTy->isVarArg()) {
          SmallVector<Type *, 3> PTys;
          for (Value *Arg : ToRedir[0]->args())
            PTys.push_back(Arg->getType());
          WrapTy = FunctionType::get(WrapTy->getReturnType(), PTys, false);
        }
        FunctionCallee WrapCallee = M.getOrInsertFunction(WrapName, WrapTy);
        for (CallBase *CB : ToRedir) {
          CB->setCalledFunction(WrapCallee);
          CB->removeFnAttr("crypdom-raw-call");
        }
      }
    }
  }

  // Also redirect CrypDom calls to posix_memalign -> __crypdom_posix_memalign
  if (Function *OrigPM = M.getFunction("posix_memalign");
      OrigPM && OrigPM->isDeclaration()) {
    SmallVector<CallBase *, 8> ToRedir;
    for (User *U : OrigPM->users()) {
      if (auto *CB = dyn_cast<CallBase>(U)) {
        if (CB->getCalledFunction() != OrigPM)
          continue;
        Function *Caller = CB->getFunction();
        if (isRawFunction(*Caller) ||
            Caller->getName() == "__crypdom_posix_memalign")
          continue;
        ToRedir.push_back(CB);
      }
    }
    if (!ToRedir.empty()) {
      FunctionCallee WrapCallee = M.getOrInsertFunction(
          "__crypdom_posix_memalign", OrigPM->getFunctionType());
      for (CallBase *CB : ToRedir) {
        CB->setCalledFunction(WrapCallee);
        CB->removeFnAttr("crypdom-raw-call");
      }
    }
  }

  // Also redirect CrypDom calls to setjmp/longjmp/sigsetjmp/siglongjmp
  // to CrypDom-native libcrypdom wrappers (preserving ShadowRegs and CDCSR.EN).
  for (const char *JName : {"setjmp", "longjmp", "_setjmp", "_longjmp",
                            "sigsetjmp", "siglongjmp",
                            "execve", "execv", "execvp"}) {
    if (Function *OrigFn = M.getFunction(JName); OrigFn && OrigFn->isDeclaration()) {
      std::string WrapName = std::string("__crypdom_") + JName;
      SmallVector<CallBase *, 8> ToRedir;
      for (User *U : OrigFn->users()) {
        if (auto *CB = dyn_cast<CallBase>(U)) {
          if (CB->getCalledFunction() == OrigFn &&
              !isRawFunction(*CB->getFunction()) &&
              CB->getFunction()->getName() != WrapName)
            ToRedir.push_back(CB);
        }
      }
      if (!ToRedir.empty()) {
        FunctionCallee WrapCallee =
            M.getOrInsertFunction(WrapName, OrigFn->getFunctionType());
        if (auto *WF = dyn_cast<Function>(WrapCallee.getCallee())) {
          if (OrigFn->hasFnAttribute(Attribute::ReturnsTwice))
            WF->addFnAttr(Attribute::ReturnsTwice);
          if (OrigFn->hasFnAttribute(Attribute::NoReturn))
            WF->addFnAttr(Attribute::NoReturn);
        }
        for (CallBase *CB : ToRedir) {
          CB->setCalledFunction(WrapCallee);
          CB->removeFnAttr("crypdom-raw-call");
        }
      }
    }
  }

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

  // Step -0.5: Synthesize CrypDom-to-Raw thunks for address-taken external
  // `crypdom-raw` functions (e.g., `free`, `malloc`, `strcmp` passed as
  // callbacks to `obstack_init` or `htab_create`, or stored in function tables).
  // Calling a raw libc function indirectly via `jalr` without `switchs` leaves
  // CDCSR.EN==1 inside raw code, causing libc callee-saved `ld s0..s11` to wipe
  // the caller's ShadowRegs (and raw pointer returns to lack V=1). Replacing
  // non-callee uses with a CrypDom thunk routes indirect calls through `switchs`
  // + Step 3 return-pointer OID tagging while keeping direct calls untouched.
  {
    SmallVector<Function *, 16> RawDecls;
    for (Function &F : M) {
      if (!F.isDeclaration() || F.isIntrinsic() || !F.hasFnAttribute("crypdom-raw"))
        continue;
      if (F.isVarArg())
        continue;
      StringRef N = F.getName();
      if (isLibCrypDomName(N) || N == "setjmp" || N == "_setjmp" ||
          N == "sigsetjmp" || N == "longjmp" || N == "_longjmp" ||
          N == "siglongjmp" || N == "vfork")
        continue;
      RawDecls.push_back(&F);
    }

    auto replaceInConst = [](auto &Self, Constant *C, Function *OldF,
                             Function *NewF) -> Constant * {
      if (C == OldF)
        return NewF;
      if (isa<ConstantData>(C) || isa<GlobalValue>(C) || isa<BlockAddress>(C))
        return C;
      bool Changed = false;
      SmallVector<Constant *, 8> NewOps;
      NewOps.reserve(C->getNumOperands());
      for (unsigned i = 0, e = C->getNumOperands(); i < e; ++i) {
        Constant *Op = cast<Constant>(C->getOperand(i));
        Constant *NOp = Self(Self, Op, OldF, NewF);
        if (NOp != Op)
          Changed = true;
        NewOps.push_back(NOp);
      }
      if (!Changed)
        return C;
      if (auto *CA = dyn_cast<ConstantArray>(C))
        return ConstantArray::get(CA->getType(), NewOps);
      if (auto *CS = dyn_cast<ConstantStruct>(C))
        return ConstantStruct::get(CS->getType(), NewOps);
      if (auto *CV = dyn_cast<ConstantVector>(C))
        return ConstantVector::get(NewOps);
      if (auto *CE = dyn_cast<ConstantExpr>(C))
        return CE->getWithOperands(NewOps);
      return C;
    };

    auto constContainsFn = [](auto &Self, Constant *C, Function *Target) -> bool {
      if (C == Target)
        return true;
      if (isa<ConstantData>(C) || isa<GlobalValue>(C) || isa<BlockAddress>(C))
        return false;
      for (unsigned i = 0, e = C->getNumOperands(); i < e; ++i) {
        if (Self(Self, cast<Constant>(C->getOperand(i)), Target))
          return true;
      }
      return false;
    };

    for (Function *RawF : RawDecls) {
      SmallVector<Use *, 8> InstUses;
      SmallVector<GlobalVariable *, 4> InitGVs;

      for (Use &U : RawF->uses()) {
        User *Usr = U.getUser();
        if (auto *I = dyn_cast<Instruction>(Usr)) {
          if (isRawFunction(*I->getFunction()))
            continue;
          if (auto *CB = dyn_cast<CallBase>(I)) {
            if (&U == &CB->getCalledOperandUse())
              continue;
          }
          InstUses.push_back(&U);
        }
      }

      for (GlobalVariable &GV : M.globals()) {
        if (!GV.hasInitializer() || GV.hasAttribute("crypdom-raw") ||
            GV.getName().starts_with("llvm.") ||
            GV.getName().starts_with("__crypdom_"))
          continue;
        if (constContainsFn(constContainsFn, GV.getInitializer(), RawF))
          InitGVs.push_back(&GV);
      }

      if (InstUses.empty() && InitGVs.empty())
        continue;

      // Mangle return/arg kind into thunk name so linkonce_odr merges only
      // matching prototypes across TUs while preserving cross-TU fnptr equality.
      FunctionType *FTy = RawF->getFunctionType();
      std::string Suffix = "." + std::to_string(FTy->getNumParams());
      Suffix += FTy->getReturnType()->isVoidTy()
                    ? "v"
                    : (FTy->getReturnType()->isPointerTy() ? "p" : "i");
      std::string ThunkName =
          ("__crypdom_raw_thunk." + RawF->getName() + Suffix).str();

      Function *Thunk = M.getFunction(ThunkName);
      if (!Thunk) {
        Thunk = Function::Create(FTy, GlobalValue::LinkOnceODRLinkage,
                                 ThunkName, &M);
        Thunk->setVisibility(GlobalValue::HiddenVisibility);
        Thunk->setCallingConv(RawF->getCallingConv());
        Thunk->addFnAttr(Attribute::NoInline);
        // Copy target-features / target-cpu from a defined CrypDom function so
        // the thunk inherits +xcrypdom0p1 and identical ABI settings.
        for (Function &RefF : M) {
          if (!RefF.isDeclaration() && !isRawFunction(RefF) && &RefF != Thunk) {
            if (RefF.hasFnAttribute("target-features"))
              Thunk->addFnAttr(RefF.getFnAttribute("target-features"));
            if (RefF.hasFnAttribute("target-cpu"))
              Thunk->addFnAttr(RefF.getFnAttribute("target-cpu"));
            break;
          }
        }

        BasicBlock *Entry = BasicBlock::Create(Ctx, "entry", Thunk);
        IRBuilder<> B(Entry);
        SmallVector<Value *, 8> Args;
        for (Argument &A : Thunk->args())
          Args.push_back(&A);
        CallInst *CI = B.CreateCall(FTy, RawF, Args);
        CI->setCallingConv(RawF->getCallingConv());
        CI->addFnAttr(Attribute::get(Ctx, "crypdom-raw-call"));
        if (FTy->getReturnType()->isVoidTy())
          B.CreateRetVoid();
        else
          B.CreateRet(CI);
      }

      for (Use *U : InstUses)
        U->set(Thunk);
      for (GlobalVariable *GV : InitGVs)
        GV->setInitializer(
            replaceInConst(replaceInConst, GV->getInitializer(), RawF, Thunk));
    }
  }

  // Step -0.25: Protect mid-end synthesized pointer lookup tables (e.g.
  // SimplifyCFG SwitchToLookupTable `@switch.table.*` constant `[N x ptr]`).
  // Because these tables are synthesized after Clang CodeGen, neither their
  // pointer elements have `.crypdom_meta` entries nor their loads carry
  // `!crypdom` metadata. Encrypt them via `.crypdom_meta` and lower their
  // pointer loads to `lf.c` so loaded pointers preserve valid V=1 + target OID.
  SmallVector<Constant *, 32> SynthMetaRecords;
  {
    DenseSet<GlobalVariable *> MetaCoveredGVs;
    for (GlobalVariable &MGV : M.globals()) {
      if (MGV.getSection() != ".crypdom_meta" || !MGV.hasInitializer())
        continue;
      if (auto *CA = dyn_cast<ConstantArray>(MGV.getInitializer())) {
        for (unsigned I = 0, E = CA->getNumOperands(); I < E; ++I) {
          if (auto *CS = dyn_cast<ConstantStruct>(CA->getOperand(I))) {
            if (CS->getNumOperands() >= 2) {
              if (auto *Owner = dyn_cast<GlobalVariable>(
                      CS->getOperand(1)->stripPointerCastsAndAliases()))
                MetaCoveredGVs.insert(Owner);
            }
          }
        }
      }
    }

    auto getUnderlyingGV = [](const Constant *C) -> const GlobalValue * {
      const Value *V = C->stripPointerCastsAndAliases();
      while (auto *CE = dyn_cast<ConstantExpr>(V)) {
        if (CE->getOpcode() == Instruction::GetElementPtr ||
            CE->getOpcode() == Instruction::BitCast ||
            CE->getOpcode() == Instruction::AddrSpaceCast)
          V = CE->getOperand(0)->stripPointerCastsAndAliases();
        else
          break;
      }
      return dyn_cast<GlobalValue>(V);
    };

    StructType *RecTy = StructType::get(
        Ctx, {PtrTy, PtrTy, PtrTy, I8Ty, I8Ty, I8Ty, I8Ty, I32Ty},
        /*isPacked=*/true);
    Constant *NullP = ConstantPointerNull::get(cast<PointerType>(PtrTy));
    Function *LfCFn =
        Intrinsic::getOrInsertDeclaration(&M, Intrinsic::riscv_crypdom_lf_c);
    uint64_t FnPtrFID = (getCrypDomFidMode(M) == "off") ? 0ULL : 1ULL;

    for (GlobalVariable &GV : M.globals()) {
      if (!GV.hasInitializer() || GV.hasSection() ||
          GV.hasAttribute("crypdom-raw") || GV.getName().starts_with("llvm.") ||
          GV.getName().starts_with("__crypdom_") || MetaCoveredGVs.count(&GV))
        continue;
      if (!GV.hasPrivateLinkage() && !GV.hasInternalLinkage())
        continue;
      auto *ATy = dyn_cast<ArrayType>(GV.getValueType());
      if (!ATy || !ATy->getElementType()->isPointerTy() ||
          ATy->getNumElements() == 0)
        continue;

      // Only handle mid-end synthesized tables whose users are untagged loads.
      SmallVector<LoadInst *, 8> PtrLoads;
      bool HasUntaggedPtrLoad = false;
      bool HasNonLoadUse = false;
      auto scanUsers = [&](auto &Self, Value *V) -> void {
        for (User *U : V->users()) {
          if (auto *GEP = dyn_cast<GetElementPtrInst>(U)) {
            Self(Self, GEP);
          } else if (auto *CE = dyn_cast<ConstantExpr>(U)) {
            if (CE->getOpcode() == Instruction::GetElementPtr ||
                CE->getOpcode() == Instruction::BitCast)
              Self(Self, CE);
            else
              HasNonLoadUse = true;
          } else if (auto *LI = dyn_cast<LoadInst>(U)) {
            if (LI->getType()->isPointerTy() && !isRawFunction(*LI->getFunction())) {
              PtrLoads.push_back(LI);
              HasUntaggedPtrLoad = true;
            }
          } else {
            HasNonLoadUse = true;
          }
        }
      };
      scanUsers(scanUsers, &GV);
      if (!HasUntaggedPtrLoad || HasNonLoadUse)
        continue;

      // Check element target kinds (all Function => FID_CP, else FID_DP).
      Constant *Init = GV.getInitializer();
      bool AnyNonNull = false;
      bool AllFunc = true;
      SmallVector<std::pair<Constant *, uint8_t>, 16> Targets;
      uint64_t N = ATy->getNumElements();
      Targets.reserve(N);
      for (uint64_t I = 0; I < N; ++I) {
        Constant *Elt = Init->getAggregateElement(I);
        Constant *TargetSym = NullP;
        uint8_t TargetKind = 0;
        if (Elt && !Elt->isNullValue()) {
          AnyNonNull = true;
          if (const GlobalValue *TGV = getUnderlyingGV(Elt)) {
            if (isa<Function>(TGV)) {
              TargetSym = const_cast<GlobalValue *>(TGV);
              TargetKind = 2; // FUNC
            } else if (const auto *TGVar = dyn_cast<GlobalVariable>(TGV)) {
              AllFunc = false;
              if (TGVar->hasAttribute("crypdom-raw")) {
                TargetSym = NullP;
                TargetKind = 3; // RAW
              } else if (isCrypDomScalarPtrGlobal(
                             TGVar, getCrypDomProtectData(M) == "all-64bit")) {
                TargetSym = const_cast<GlobalVariable *>(TGVar);
                TargetKind = 2; // PC (CD_PC_SR)
              } else {
                TargetSym = const_cast<GlobalVariable *>(TGVar);
                TargetKind = 1; // OBJ
              }
            }
          } else {
            AllFunc = false;
            TargetSym = NullP;
            TargetKind = 3; // RAW
          }
        }
        Targets.emplace_back(TargetSym, TargetKind);
      }

      uint64_t SlotFID = (AnyNonNull && AllFunc) ? FnPtrFID : DataPtrFID;
      if (GV.getAlign().valueOrOne() < Align(8))
        GV.setAlignment(Align(8));

      for (uint64_t I = 0; I < N; ++I) {
        uint64_t Off = I * 8ULL;
        Constant *FieldAddr =
            Off ? ConstantExpr::getGetElementPtr(
                      I8Ty, &GV, ConstantInt::get(I64Ty, Off))
                : static_cast<Constant *>(&GV);
        Constant *Fields[] = {
            FieldAddr,
            static_cast<Constant *>(&GV),
            Targets[I].first,
            ConstantInt::get(I8Ty, SlotFID & 7U),
            ConstantInt::get(I8Ty, 1U), // form_r = 1
            ConstantInt::get(I8Ty, 1U), // owner_kind = OBJ
            ConstantInt::get(I8Ty, Targets[I].second),
            ConstantInt::get(I32Ty, 1U),
        };
        SynthMetaRecords.push_back(ConstantStruct::get(RecTy, Fields));
      }

      for (LoadInst *LI : PtrLoads) {
        IRBuilder<> B(LI);
        CallInst *LfC = B.CreateCall(
            LfCFn, {LI->getPointerOperand(), ConstantInt::get(I64Ty, SlotFID)},
            "cd.swtbl.ptr");
        LI->replaceAllUsesWith(LfC);
        LI->eraseFromParent();
      }
    }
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
    bool UseComdat = !GV->hasLocalLinkage();
    auto *Slot = new GlobalVariable(
        M, PtrTy, /*isConstant=*/true,
        UseComdat ? GlobalValue::LinkOnceODRLinkage
                  : GlobalValue::InternalLinkage,
        GV, SlotName);
    if (UseComdat) {
      Slot->setVisibility(GlobalValue::HiddenVisibility);
      Comdat *C = M.getOrInsertComdat(SlotName);
      C->setSelectionKind(Comdat::Any);
      Slot->setComdat(C);
    }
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

    bool ProtectAllData = (getCrypDomProtectData(M) == "all-64bit");
    SmallVector<GlobalVariable *, 16> UsedGlobals;
    SmallPtrSet<GlobalVariable *, 16> UsedGlobalSet;
    for (BasicBlock &BB : F) {
      if (!DT.isReachableFromEntry(&BB))
        continue;
      for (Instruction &I : BB) {
        if (isa<DbgInfoIntrinsic>(&I))
          continue;
        // Mark any defined CrypDom function passed to a raw call as raw-entry
        // so it preserves per-frame `setoid sp, sp` (e.g. signal/atexit).
        if (auto *CB = dyn_cast<CallBase>(&I)) {
          Function *Callee = CB->getCalledFunction();
          if (CB->hasFnAttr("crypdom-raw-call") ||
              (Callee && Callee->hasFnAttribute("crypdom-raw"))) {
            for (Value *Arg : CB->args()) {
              if (auto *ArgFn = dyn_cast<Function>(Arg->stripPointerCasts())) {
                if (!ArgFn->isDeclaration() && !isRawFunction(*ArgFn))
                  ArgFn->addFnAttr("crypdom-raw-entry");
              }
            }
          }
        }
        for (Use &U : I.operands()) {
          if (auto *GV = dyn_cast<GlobalVariable>(U.get())) {
            if (shouldIndirectGlobal(GV) && UsedGlobalSet.insert(GV).second &&
                globalNeedsGotInFunction(GV, F, DT)) {
              Type *VTy = GV->getValueType();
              bool PureData =
                  !ProtectAllData && VTy && VTy->isSized() &&
                  !typeContainsPointer(VTy) &&
                  GV->getName() != "__crypdom_environ" &&
                  !globalHasCrypDomSlotAccessInFunction(GV, F, DT);
              bool ScalarPtrPc = isCrypDomScalarPtrGlobal(GV, ProtectAllData);
              if (PureData || ScalarPtrPc) {
                // Pure-data globals and 8-byte scalar global pointers
                // materialize via PC-relative auipc+addi (V=1, OID=CD_PC_SR),
                // eliminating redundant .crypdom_got indirection while keeping
                // unique per-object OIDs for all pointer-bearing arrays/structs.
                GV->addAttribute("crypdom-pcrel");
              } else {
                UsedGlobals.push_back(GV);
              }
            }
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

    // ------------------------------------------------------------------
    // Step 4: Lower @llvm.va_copy to CrypDom LF.C + SF.C so va_list keeps
    // caller stack OID across va_copy().
    // ------------------------------------------------------------------
    SmallVector<IntrinsicInst *, 4> VaCopies;
    for (BasicBlock &BB : F) {
      for (Instruction &I : BB) {
        if (auto *II = dyn_cast<IntrinsicInst>(&I)) {
          if (II->getIntrinsicID() == Intrinsic::vacopy)
            VaCopies.push_back(II);
        }
      }
    }
    for (IntrinsicInst *II : VaCopies) {
      IRBuilder<> B(II);
      Value *FidVal = ConstantInt::get(I64Ty, DataPtrFID);
      Value *Cur = B.CreateCall(LfCFn, {II->getArgOperand(1), FidVal}, "cd.vacopy");
      B.CreateCall(SfCFn, {Cur, II->getArgOperand(0), FidVal});
      II->eraseFromParent();
    }

    // ------------------------------------------------------------------
    // Step 5: Derived-Pointer Provenance Preservation for @llvm.ptrmask and
    // inttoptr(arith(ptrtoint(base))) (e.g. aligned allocators like GCC
    // ggc-page.c `(allocation + pagesize - 1) & -pagesize`).
    // Rebase via rstoid(base) + sub + GEP(base, diff) so hardware AND/OR/XOR
    // remains strict while legitimate aligned pointers keep base OID.
    // ------------------------------------------------------------------
    SmallVector<IntrinsicInst *, 4> PtrMasks;
    for (BasicBlock &BB : F) {
      for (Instruction &I : BB) {
        if (auto *II = dyn_cast<IntrinsicInst>(&I)) {
          if (II->getIntrinsicID() == Intrinsic::ptrmask)
            PtrMasks.push_back(II);
        }
      }
    }
    for (IntrinsicInst *II : PtrMasks) {
      IRBuilder<> B(II);
      Value *Base = II->getArgOperand(0);
      Value *Mask = II->getArgOperand(1);
      if (!Mask->getType()->isIntegerTy(64))
        Mask = B.CreateZExtOrTrunc(Mask, I64Ty);
      Value *BaseRaw = B.CreateCall(RstOidFn, {Base}, "cd.pm.raw");
      Value *BaseInt = B.CreatePtrToInt(BaseRaw, I64Ty);
      Value *Masked = B.CreateAnd(BaseInt, Mask, "cd.pm.and");
      Value *Diff = B.CreateSub(Masked, BaseInt, "cd.pm.diff");
      Value *Rebased = B.CreateGEP(I8Ty, Base, Diff, "cd.pm.ptr");
      II->replaceAllUsesWith(Rebased);
      II->eraseFromParent();
    }

    DominatorTree DT2(F);
    SmallVector<IntToPtrInst *, 8> DerivedITPs;
    for (BasicBlock &BB : F) {
      if (!DT2.isReachableFromEntry(&BB))
        continue;
      for (Instruction &I : BB) {
        if (auto *ITP = dyn_cast<IntToPtrInst>(&I)) {
          if (ITP->getOperand(0)->getType()->isIntegerTy(64))
            DerivedITPs.push_back(ITP);
        }
      }
    }
    for (IntToPtrInst *ITP : DerivedITPs) {
      SmallVector<Value *, 16> WL;
      SmallPtrSet<Value *, 16> Vis;
      WL.push_back(ITP->getOperand(0));
      Vis.insert(ITP->getOperand(0));
      Value *UniqueBase = nullptr;
      bool Ambiguous = false;
      unsigned Steps = 0;
      while (!WL.empty() && Steps++ < 24 && !Ambiguous) {
        Value *V = WL.pop_back_val();
        if (auto *PTI = dyn_cast<PtrToIntInst>(V)) {
          Value *B = PTI->getPointerOperand();
          if (isa<ConstantPointerNull>(B))
            continue;
          if (!UniqueBase)
            UniqueBase = B;
          else if (UniqueBase != B)
            Ambiguous = true;
        } else if (auto *BO = dyn_cast<BinaryOperator>(V)) {
          unsigned Opc = BO->getOpcode();
          if (Opc == Instruction::Add || Opc == Instruction::Sub ||
              Opc == Instruction::And || Opc == Instruction::Or ||
              Opc == Instruction::Xor) {
            for (unsigned Op = 0; Op < 2; ++Op) {
              Value *OpV = BO->getOperand(Op);
              if (Vis.insert(OpV).second)
                WL.push_back(OpV);
            }
          }
        }
      }
      if (Ambiguous || !UniqueBase)
        continue;
      bool Dominates = false;
      if (isa<Argument>(UniqueBase))
        Dominates = true;
      else if (auto *BaseI = dyn_cast<Instruction>(UniqueBase))
        Dominates = DT2.dominates(BaseI, ITP);
      if (!Dominates)
        continue;
      IRBuilder<> B(ITP);
      Value *BaseRaw = B.CreateCall(RstOidFn, {UniqueBase}, "cd.p2i.raw");
      Value *BaseInt = B.CreatePtrToInt(BaseRaw, I64Ty);
      Value *Diff = B.CreateSub(ITP->getOperand(0), BaseInt, "cd.p2i.diff");
      Value *Rebased = B.CreateGEP(I8Ty, UniqueBase, Diff, "cd.p2i.ptr");
      ITP->replaceAllUsesWith(Rebased);
      ITP->eraseFromParent();
    }

    // ------------------------------------------------------------------
    // Step 5.5: PtrToInt ShadowReg Sanitization
    // Because ptrtoint is a GPR no-op in SelectionDAG, a DomPtr cast to i64
    // still carries ShadowReg V==1. If InstCombine/Reassociate turns
    // `posn + (ptr - buf)` into `(posn - buf) + ptr`, hardware ADD sees
    // V(posn-buf)==0 ^ V(ptr)==1 and leaks V==1 onto the integer result
    // (which later cancels V==1 when added to another pointer!).
    // Strip ShadowReg via rstoid whenever a 64-bit ptrtoint feeds any user
    // that can propagate V (Add, asymmetric Sub, Phi, Select, Ret, Call...).
    // ------------------------------------------------------------------
    SmallVector<std::pair<PtrToIntInst *, SmallVector<Use *, 4>>, 8> LeakyPTIUses;
    for (BasicBlock &BB : F) {
      for (Instruction &I : BB) {
        auto *PTI = dyn_cast<PtrToIntInst>(&I);
        if (!PTI || !PTI->getType()->isIntegerTy(64))
          continue;
        Value *PtrOp = PTI->getPointerOperand();
        if (isa<ConstantPointerNull>(PtrOp))
          continue;
        if (auto *CI = dyn_cast<IntrinsicInst>(PtrOp)) {
          if (CI->getIntrinsicID() == Intrinsic::riscv_crypdom_rstoid)
            continue;
        }
        SmallVector<Use *, 4> BadUses;
        for (Use &U : PTI->uses()) {
          const User *Usr = U.getUser();
          if (isa<ICmpInst>(Usr) || isa<SwitchInst>(Usr) ||
              isa<TruncInst>(Usr) || isa<SIToFPInst>(Usr) ||
              isa<UIToFPInst>(Usr) || isa<BitCastInst>(Usr))
            continue;
          if (const auto *SI = dyn_cast<StoreInst>(Usr)) {
            if (U.getOperandNo() == 0 && !SI->getMetadata("crypdom"))
              continue;
          }
          if (const auto *BO = dyn_cast<BinaryOperator>(Usr)) {
            unsigned Opc = BO->getOpcode();
            // Note: Do NOT skip Instruction::Or here — LLVM SelectionDAG
            // lowers `or disjoint` (and `or` with no common bits) to ADD/ADDI,
            // which propagates ShadowReg V==1 onto the integer result!
            if (Opc == Instruction::Xor || Opc == Instruction::Shl ||
                Opc == Instruction::LShr || Opc == Instruction::AShr ||
                Opc == Instruction::Mul || Opc == Instruction::UDiv ||
                Opc == Instruction::SDiv || Opc == Instruction::URem ||
                Opc == Instruction::SRem)
              continue;
            if (Opc == Instruction::Sub) {
              // cdPropagateSub(sr1, sr2) never propagates sr2 (operand 1).
              if (U.getOperandNo() == 1)
                continue;
              // Standard pointer difference `ptrtoint(p1) - ptrtoint(p2)`:
              // both PTI operands stay untouched so both have V==1 -> V_out==0.
              if (auto *OtherPTI = dyn_cast<PtrToIntInst>(BO->getOperand(1))) {
                Value *OtherPtr = OtherPTI->getPointerOperand();
                bool OtherIsRst = false;
                if (auto *OCI = dyn_cast<IntrinsicInst>(OtherPtr))
                  OtherIsRst = (OCI->getIntrinsicID() == Intrinsic::riscv_crypdom_rstoid);
                if (!isa<ConstantPointerNull>(OtherPtr) && !OtherIsRst)
                  continue;
              }
            }
          }
          BadUses.push_back(&U);
        }
        if (!BadUses.empty())
          LeakyPTIUses.push_back({PTI, std::move(BadUses)});
      }
    }
    for (auto &Entry : LeakyPTIUses) {
      PtrToIntInst *PTI = Entry.first;
      IRBuilder<> B(PTI);
      Value *RawP = B.CreateCall(RstOidFn, {PTI->getPointerOperand()}, "cd.p2i.san");
      if (Entry.second.size() == PTI->getNumUses()) {
        PTI->setOperand(0, RawP);
      } else {
        Value *SanI = B.CreatePtrToInt(RawP, I64Ty, "cd.p2i.i64");
        for (Use *U : Entry.second)
          U->set(SanI);
      }
    }

    // ------------------------------------------------------------------
    // Step 5.6: Compile-time Unmapped Sentinel Pointer Constants
    // Standard C/POSIX code passes/stores small unmapped sentinel pointers
    // like (void*)-1 (MAP_FAILED, ngx_sprintf unlimited bound), (void*)1
    // (SIG_IGN), or (sqlite3_mutex*)8. Because these are compile-time
    // integer literals in the unmapped guard/non-canonical range [-4096,4095],
    // tagging them with setoid lets sf.c/lf.c store/spill/reload them safely
    // without relaxing sf.c hardware checks or allowing dereference.
    // ------------------------------------------------------------------
    auto isSentinelIntToPtrConst = [](Value *V) -> bool {
      auto *CE = dyn_cast<ConstantExpr>(V);
      if (!CE || CE->getOpcode() != Instruction::IntToPtr)
        return false;
      auto *CI = dyn_cast<ConstantInt>(CE->getOperand(0));
      if (!CI)
        return false;
      int64_t Val = CI->getSExtValue();
      return Val != 0 && Val >= -4096 && Val <= 4095;
    };
    SmallVector<std::pair<Instruction *, unsigned>, 8> SentinelUses;
    for (BasicBlock &BB : F) {
      for (Instruction &I : BB) {
        if (isa<DbgInfoIntrinsic>(&I) || isa<ICmpInst>(&I) ||
            isa<PtrToIntInst>(&I) || isa<GetElementPtrInst>(&I))
          continue;
        if (auto *II = dyn_cast<IntrinsicInst>(&I)) {
          auto IID = II->getIntrinsicID();
          if (IID == Intrinsic::riscv_crypdom_setoid ||
              IID == Intrinsic::riscv_crypdom_rstoid)
            continue;
        }
        for (unsigned OpIdx = 0, E = I.getNumOperands(); OpIdx < E; ++OpIdx) {
          if (isSentinelIntToPtrConst(I.getOperand(OpIdx))) {
            // Skip callee operand of CallBase and pointer operand of non-crypdom store
            if (auto *CB = dyn_cast<CallBase>(&I)) {
              if (&I.getOperandUse(OpIdx) == &CB->getCalledOperandUse())
                continue;
            }
            SentinelUses.emplace_back(&I, OpIdx);
          }
        }
      }
    }
    for (auto [I, OpIdx] : SentinelUses) {
      Value *Op = I->getOperand(OpIdx);
      if (!isSentinelIntToPtrConst(Op))
        continue;
      Instruction *InsertPt = I;
      if (auto *PN = dyn_cast<PHINode>(I))
        InsertPt = PN->getIncomingBlock(OpIdx)->getTerminator();
      IRBuilder<> B(InsertPt);
      Value *Tagged = B.CreateCall(SetOidFn, {Op}, "cd.sentinel");
      I->setOperand(OpIdx, Tagged);
    }

  }

  // Emit .crypdom_meta entries for all generated @__crypdom_got.<GV> slots
  // and mid-end synthesized pointer lookup tables!
  if (!NewGotEntries.empty() || !SynthMetaRecords.empty()) {
    StructType *RecTy = StructType::get(
        Ctx, {PtrTy, PtrTy, PtrTy, I8Ty, I8Ty, I8Ty, I8Ty, I32Ty},
        /*isPacked=*/true);
    Constant *NullP = ConstantPointerNull::get(cast<PointerType>(PtrTy));
    SmallVector<Constant *, 32> Records(SynthMetaRecords.begin(),
                                        SynthMetaRecords.end());
    SmallVector<GlobalValue *, 32> UsedMetaGVs;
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
      Constant *Rec = ConstantStruct::get(RecTy, Fields);
      if (Comdat *C = Slot->getComdat()) {
        ArrayType *OneTy = ArrayType::get(RecTy, 1);
        auto *MetaSlot = new GlobalVariable(
            M, OneTy, /*isConstant=*/true, GlobalValue::LinkOnceODRLinkage,
            ConstantArray::get(OneTy, {Rec}),
            ("__crypdom_meta_got." + TargetGV->getName()).str());
        MetaSlot->setVisibility(GlobalValue::HiddenVisibility);
        MetaSlot->setComdat(C);
        MetaSlot->setSection(".crypdom_meta");
        MetaSlot->setAlignment(Align(8));
        UsedMetaGVs.push_back(MetaSlot);
      } else {
        Records.push_back(Rec);
      }
    }
    if (!Records.empty()) {
      ArrayType *ArrTy = ArrayType::get(RecTy, Records.size());
      auto *MetaGV = new GlobalVariable(
          M, ArrTy, /*isConstant=*/true, GlobalValue::InternalLinkage,
          ConstantArray::get(ArrTy, Records), "__crypdom_meta_got");
      MetaGV->setSection(".crypdom_meta");
      MetaGV->setAlignment(Align(8));
      UsedMetaGVs.push_back(MetaGV);
    }
    if (!UsedMetaGVs.empty())
      appendToCompilerUsed(M, UsedMetaGVs);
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

static bool sinkCrypDomConstantGEPs(Function &F) {
  Module &M = *F.getParent();
  if (!isCrypDomEnabled(M) || F.isDeclaration() || isRawFunction(F))
    return false;

  const DataLayout &DL = M.getDataLayout();
  LLVMContext &Ctx = F.getContext();
  Type *I8Ty = Type::getInt8Ty(Ctx);
  Type *I64Ty = Type::getInt64Ty(Ctx);
  bool Changed = false;

  for (unsigned Iter = 0; Iter < 3; ++Iter) {
    bool IterChanged = false;
    SmallVector<GetElementPtrInst *, 32> Worklist;
    for (BasicBlock &BB : F) {
      for (Instruction &I : BB) {
        if (auto *GEP = dyn_cast<GetElementPtrInst>(&I)) {
          APInt Off(64, 0);
          if (GEP->accumulateConstantOffset(DL, Off) && Off != 0)
            Worklist.push_back(GEP);
        }
      }
    }

    for (GetElementPtrInst *GEP : Worklist) {
      if (GEP->use_empty())
        continue;
      BasicBlock *DefBB = GEP->getParent();
      Value *Base = GEP->getPointerOperand();
      if (isa<Constant>(Base))
        continue;
      APInt Off(64, 0);
      if (!GEP->accumulateConstantOffset(DL, Off) || Off == 0)
        continue;

      SmallVector<Use *, 8> CrossBBUses;
      for (Use &U : GEP->uses()) {
        auto *UI = dyn_cast<Instruction>(U.getUser());
        if (!UI)
          continue;
        if (auto *PN = dyn_cast<PHINode>(UI)) {
          if (PN->getIncomingBlock(U) != DefBB)
            CrossBBUses.push_back(&U);
        } else if (UI->getParent() != DefBB) {
          CrossBBUses.push_back(&U);
        }
      }
      if (CrossBBUses.empty())
        continue;

      Constant *OffVal = ConstantInt::get(I64Ty, Off);
      DenseMap<BasicBlock *, GetElementPtrInst *> PerBBNonMem;
      DenseMap<BasicBlock *, GetElementPtrInst *> PerBBPhiTerm;

      auto isFoldableMemUser = [](Instruction *UI) -> bool {
        if (isa<LoadInst>(UI) || isa<StoreInst>(UI))
          return true;
        if (auto *II = dyn_cast<IntrinsicInst>(UI)) {
          Intrinsic::ID IID = II->getIntrinsicID();
          return IID == Intrinsic::riscv_crypdom_lf_c ||
                 IID == Intrinsic::riscv_crypdom_lf_d ||
                 IID == Intrinsic::riscv_crypdom_sf_c ||
                 IID == Intrinsic::riscv_crypdom_sf_d;
        }
        return false;
      };

      for (Use *U : CrossBBUses) {
        Instruction *UI = cast<Instruction>(U->getUser());
        if (auto *PN = dyn_cast<PHINode>(UI)) {
          BasicBlock *IncBB = PN->getIncomingBlock(*U);
          auto &Slot = PerBBPhiTerm[IncBB];
          if (!Slot) {
            Slot = GetElementPtrInst::Create(
                I8Ty, Base, {OffVal}, "cd.gep.sink",
                IncBB->getTerminator()->getIterator());
            Slot->setDebugLoc(GEP->getDebugLoc());
          }
          U->set(Slot);
          IterChanged = true;
        } else if (isFoldableMemUser(UI)) {
          // Place a dedicated clone right before the memory op so SelectionDAG
          // folds the constant offset directly into lf.c/sf.c/ld/sd imm(base).
          auto *Clone = GetElementPtrInst::Create(I8Ty, Base, {OffVal},
                                                  "cd.gep.fold",
                                                  UI->getIterator());
          Clone->setDebugLoc(UI->getDebugLoc());
          U->set(Clone);
          IterChanged = true;
        } else {
          BasicBlock *UBB = UI->getParent();
          auto &Slot = PerBBNonMem[UBB];
          if (!Slot) {
            // Insert before the earliest user in UBB (or first non-PHI).
            Instruction *InsPt = &*UBB->getFirstNonPHIIt();
            for (Instruction &Scan : *UBB) {
              if (&Scan == UI) {
                InsPt = UI;
                break;
              }
            }
            Slot = GetElementPtrInst::Create(I8Ty, Base, {OffVal},
                                             "cd.gep.sink",
                                             InsPt->getIterator());
            Slot->setDebugLoc(GEP->getDebugLoc());
          }
          // Ensure Slot dominates UI (if UI appears earlier than Slot in UBB).
          if (UI->comesBefore(Slot))
            Slot->moveBefore(UI->getIterator());
          U->set(Slot);
          IterChanged = true;
        }
      }

      if (GEP->use_empty())
        GEP->eraseFromParent();
    }

    if (!IterChanged)
      break;
    Changed = true;
  }

  return Changed;
}

namespace {
static bool sinkCrypDomEntrySetOids(Function &F) {
  if (F.isDeclaration() || F.size() <= 1)
    return false;
  Module &M = *F.getParent();
  if (!isCrypDomEnabled(M) || isRawFunction(F))
    return false;

  BasicBlock &EntryBB = F.getEntryBlock();
  SmallVector<CallInst *, 8> EntrySetOids;
  for (Instruction &I : EntryBB) {
    if (auto *II = dyn_cast<IntrinsicInst>(&I)) {
      if (II->getIntrinsicID() == Intrinsic::riscv_crypdom_setoid &&
          isa<AllocaInst>(II->getArgOperand(0))) {
        EntrySetOids.push_back(II);
      }
    }
  }
  if (EntrySetOids.empty())
    return false;

  DominatorTree DT(F);
  LoopInfo LI(DT);
  bool Changed = false;

  for (CallInst *CI : EntrySetOids) {
    if (CI->use_empty()) {
      CI->eraseFromParent();
      Changed = true;
      continue;
    }
    BasicBlock *NCD = nullptr;
    for (Use &U : CI->uses()) {
      auto *UI = dyn_cast<Instruction>(U.getUser());
      if (!UI) {
        NCD = &EntryBB;
        break;
      }
      BasicBlock *UseBB = UI->getParent();
      if (auto *PN = dyn_cast<PHINode>(UI))
        UseBB = PN->getIncomingBlock(U);
      if (!NCD)
        NCD = UseBB;
      else
        NCD = DT.findNearestCommonDominator(NCD, UseBB);
      if (!NCD || NCD == &EntryBB) {
        NCD = &EntryBB;
        break;
      }
    }
    while (NCD && NCD != &EntryBB && LI.getLoopDepth(NCD) > 0) {
      Loop *L = LI.getLoopFor(NCD);
      BasicBlock *PH = L ? L->getLoopPreheader() : nullptr;
      if (PH && DT.dominates(PH, NCD))
        NCD = PH;
      else if (auto *Node = DT.getNode(NCD); Node && Node->getIDom())
        NCD = Node->getIDom()->getBlock();
      else
        NCD = &EntryBB;
    }
    if (!NCD || NCD == &EntryBB)
      continue;

    Instruction *InsPt = NCD->getTerminator();
    for (Instruction &Scan : *NCD) {
      if (isa<PHINode>(&Scan))
        continue;
      bool UsesCI = false;
      for (const Use &Op : Scan.operands()) {
        if (Op.get() == CI) {
          UsesCI = true;
          break;
        }
      }
      if (UsesCI) {
        InsPt = &Scan;
        break;
      }
    }
    CI->moveBefore(InsPt->getIterator());
    Changed = true;
  }
  return Changed;
}

class RISCVCrypDomSinkGEPLegacyPass : public FunctionPass {
public:
  static char ID;
  RISCVCrypDomSinkGEPLegacyPass() : FunctionPass(ID) {}
  bool runOnFunction(Function &F) override {
    bool Changed = sinkCrypDomEntrySetOids(F);
    Changed |= sinkCrypDomConstantGEPs(F);
    return Changed;
  }
  StringRef getPassName() const override {
    return "RISCV CrypDom Constant-GEP Sink";
  }
};
char RISCVCrypDomSinkGEPLegacyPass::ID = 0;
} // namespace

FunctionPass *llvm::createRISCVCrypDomSinkGEPPass() {
  return new RISCVCrypDomSinkGEPLegacyPass();
}
