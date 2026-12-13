//===--- CGCrypDom.cpp - CrypDom CodeGen Helpers --------------------------===//
//
// Part of the CrypDom compiler (RISC-V cryptographic data ownership).
//
//===----------------------------------------------------------------------===//

#include "CGCrypDom.h"
#include "CodeGenFunction.h"
#include "CodeGenModule.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/CrypDomUtils.h"
#include "clang/AST/Expr.h"
#include "clang/AST/RecordLayout.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"

using namespace clang;
using namespace clang::CodeGen;

namespace clang::CodeGen::crypdom_cg {

namespace {

/// Compute (IsProtected, FormR, FID) for a single scalar QualType.
bool classifyScalar(CodeGenModule &CGM, QualType Ty, const Decl *D,
                    unsigned FieldIdxHint, uint32_t &FormR, uint32_t &FID) {
  const ASTContext &Ctx = CGM.getContext();
  llvm::StringRef FidMode = CGM.getCodeGenOpts().CrypDomFidMode;
  bool ProtectAll64 =
      (CGM.getCodeGenOpts().CrypDomProtectData == "all-64bit");

  if (crypdom::isProtectedPointer(Ty, D)) {
    FormR = 1;
    uint32_t BaseFID = Ty->isFunctionPointerType() ? crypdom::FID_CP
                                                   : crypdom::FID_DP;
    if (FidMode == "off")
      FID = 0;
    else if (FidMode == "per-field" && FieldIdxHint > 0)
      FID = ((FieldIdxHint * 3U + BaseFID) & 7U);
    else
      FID = BaseFID;
    return true;
  }

  if (crypdom::isProtectedData(Ctx, Ty, D, ProtectAll64)) {
    FormR = 0;
    if (FidMode == "off")
      FID = 0;
    else if (FidMode == "per-field" && FieldIdxHint > 0)
      FID = ((FieldIdxHint * 3U) & 7U);
    else
      FID = crypdom::FID_D;
    return true;
  }

  return false;
}

void attachCrypDomMD(llvm::Instruction *I, uint32_t FormR, uint32_t FID) {
  llvm::LLVMContext &Ctx = I->getContext();
  llvm::Type *I32Ty = llvm::Type::getInt32Ty(Ctx);
  llvm::Metadata *Ops[] = {
      llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(I32Ty, FormR)),
      llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(I32Ty, FID)),
  };
  I->setMetadata("crypdom", llvm::MDNode::get(Ctx, Ops));
}

/// Emit coalesced plain memcpy for gaps + tagged load/store for protected slots
/// of a single element of size ElemSize.
void emitElementCopy(CodeGenFunction &CGF, llvm::Value *DestI8,
                     llvm::Value *SrcI8, uint64_t ElemSize,
                     llvm::ArrayRef<ProtectedSlot> Slots, bool IsVolatile) {
  auto &Builder = CGF.Builder;
  llvm::Type *I8Ty = CGF.Int8Ty;
  uint64_t CurOff = 0;

  for (const ProtectedSlot &S : Slots) {
    if (S.ByteOffset > CurOff) {
      uint64_t Gap = S.ByteOffset - CurOff;
      llvm::Value *D =
          CurOff ? Builder.CreateConstInBoundsGEP1_64(I8Ty, DestI8, CurOff)
                 : DestI8;
      llvm::Value *SR =
          CurOff ? Builder.CreateConstInBoundsGEP1_64(I8Ty, SrcI8, CurOff)
                 : SrcI8;
      llvm::Align SpanAlign = llvm::commonAlignment(llvm::Align(8), CurOff);
      Builder.CreateMemCpy(D, SpanAlign, SR, SpanAlign, Gap, IsVolatile);
    }

    llvm::Value *DF =
        S.ByteOffset
            ? Builder.CreateConstInBoundsGEP1_64(I8Ty, DestI8, S.ByteOffset)
            : DestI8;
    llvm::Value *SF =
        S.ByteOffset
            ? Builder.CreateConstInBoundsGEP1_64(I8Ty, SrcI8, S.ByteOffset)
            : SrcI8;
    auto *LI = Builder.CreateAlignedLoad(S.IRTy, SF, llvm::Align(8), IsVolatile);
    attachCrypDomMD(LI, S.FormR, S.FID);
    auto *SI =
        Builder.CreateAlignedStore(LI, DF, llvm::Align(8), IsVolatile);
    attachCrypDomMD(SI, S.FormR, S.FID);
    CurOff = S.ByteOffset + 8;
  }

  if (ElemSize > CurOff) {
    uint64_t Tail = ElemSize - CurOff;
    llvm::Value *D =
        CurOff ? Builder.CreateConstInBoundsGEP1_64(I8Ty, DestI8, CurOff)
               : DestI8;
    llvm::Value *SR =
        CurOff ? Builder.CreateConstInBoundsGEP1_64(I8Ty, SrcI8, CurOff)
               : SrcI8;
    llvm::Align SpanAlign = llvm::commonAlignment(llvm::Align(8), CurOff);
    Builder.CreateMemCpy(D, SpanAlign, SR, SpanAlign, Tail, IsVolatile);
  }
}

/// Emit zero initialization for one element: plain memset(0) on plain spans +
/// tagged SF.C(null) / SF.D(0) on protected slots.
void emitElementZeroInit(CodeGenFunction &CGF, llvm::Value *DestI8,
                         uint64_t ElemSize,
                         llvm::ArrayRef<ProtectedSlot> Slots,
                         bool SkipPlainMemset = false) {
  auto &Builder = CGF.Builder;
  llvm::Type *I8Ty = CGF.Int8Ty;
  llvm::Value *ZeroI8 = llvm::ConstantInt::get(I8Ty, 0);
  uint64_t CurOff = 0;

  for (size_t Idx = 0; Idx < Slots.size();) {
    const ProtectedSlot &S = Slots[Idx];
    if (!SkipPlainMemset && S.ByteOffset > CurOff) {
      uint64_t Gap = S.ByteOffset - CurOff;
      llvm::Value *D =
          CurOff ? Builder.CreateConstInBoundsGEP1_64(I8Ty, DestI8, CurOff)
                 : DestI8;
      llvm::Align SpanAlign = llvm::commonAlignment(llvm::Align(8), CurOff);
      Builder.CreateMemSet(D, ZeroI8, Gap, SpanAlign);
    }

    // Coalesce contiguous runs of >= 64 identical 8-byte slots (e.g. struct
    // containing `void *table[256]`) into a compact loop to avoid .text bloat.
    size_t RunLen = 1;
    while (Idx + RunLen < Slots.size()) {
      const ProtectedSlot &N = Slots[Idx + RunLen];
      if (N.ByteOffset == S.ByteOffset + RunLen * 8 && N.FormR == S.FormR &&
          N.FID == S.FID && N.IRTy == S.IRTy)
        ++RunLen;
      else
        break;
    }

    if (RunLen >= 64) {
      llvm::Value *RunBase =
          S.ByteOffset
              ? Builder.CreateConstInBoundsGEP1_64(I8Ty, DestI8, S.ByteOffset)
              : DestI8;
      llvm::Value *RunCnt = llvm::ConstantInt::get(CGF.Int64Ty, RunLen);
      llvm::Value *Zero64 = llvm::ConstantInt::get(CGF.Int64Ty, 0);
      llvm::Value *One64 = llvm::ConstantInt::get(CGF.Int64Ty, 1);
      llvm::BasicBlock *PreBB = Builder.GetInsertBlock();
      llvm::BasicBlock *LoopBB = CGF.createBasicBlock("cd.run.loop");
      llvm::BasicBlock *EndBB = CGF.createBasicBlock("cd.run.end");
      Builder.CreateBr(LoopBB);
      CGF.EmitBlock(LoopBB);
      llvm::PHINode *K = Builder.CreatePHI(CGF.Int64Ty, 2, "cd.rk");
      K->addIncoming(Zero64, PreBB);
      llvm::Value *Off = Builder.CreateShl(K, llvm::ConstantInt::get(CGF.Int64Ty, 3));
      llvm::Value *DF = Builder.CreateInBoundsGEP(I8Ty, RunBase, Off);
      llvm::Constant *ZeroVal = llvm::Constant::getNullValue(S.IRTy);
      auto *SI = Builder.CreateAlignedStore(ZeroVal, DF, llvm::Align(8));
      attachCrypDomMD(SI, S.FormR, S.FID);
      llvm::Value *NextK = Builder.CreateAdd(K, One64);
      K->addIncoming(NextK, Builder.GetInsertBlock());
      Builder.CreateCondBr(Builder.CreateICmpULT(NextK, RunCnt), LoopBB, EndBB);
      CGF.EmitBlock(EndBB);
      CurOff = S.ByteOffset + RunLen * 8;
      Idx += RunLen;
      continue;
    }

    llvm::Value *DF =
        S.ByteOffset
            ? Builder.CreateConstInBoundsGEP1_64(I8Ty, DestI8, S.ByteOffset)
            : DestI8;
    llvm::Constant *ZeroVal = llvm::Constant::getNullValue(S.IRTy);
    auto *SI = Builder.CreateAlignedStore(ZeroVal, DF, llvm::Align(8));
    attachCrypDomMD(SI, S.FormR, S.FID);
    CurOff = S.ByteOffset + 8;
    ++Idx;
  }

  if (!SkipPlainMemset && ElemSize > CurOff) {
    uint64_t Tail = ElemSize - CurOff;
    llvm::Value *D =
        CurOff ? Builder.CreateConstInBoundsGEP1_64(I8Ty, DestI8, CurOff)
               : DestI8;
    llvm::Align SpanAlign = llvm::commonAlignment(llvm::Align(8), CurOff);
    Builder.CreateMemSet(D, ZeroI8, Tail, SpanAlign);
  }
}

/// Recover the concrete element QualType from a memcpy/memmove/memset argument
/// expression by stripping implicit casts (e.g. `struct Node *` -> `void *`).
QualType getMemOpElemType(const Expr *Arg, bool StripExplicitCasts = false) {
  if (!Arg)
    return QualType();
  auto Extract = [](QualType Ty) -> QualType {
    if (Ty->isArrayType()) {
      while (const auto *AT = Ty->getAsArrayTypeUnsafe())
        Ty = AT->getElementType();
    } else if (Ty->isPointerType()) {
      Ty = Ty->getPointeeType();
      while (const auto *AT = Ty->getAsArrayTypeUnsafe())
        Ty = AT->getElementType();
    } else {
      return QualType();
    }
    if (Ty.isNull() || Ty->isVoidType() || Ty->isIncompleteType() ||
        Ty->isCharType() || crypdom::hasCrypDomRawType(Ty))
      return QualType();
    return Ty;
  };
  const Expr *E = Arg->IgnoreParenImpCasts();
  if (QualType T = Extract(E->getType()); !T.isNull())
    return T;
  if (StripExplicitCasts) {
    while (const auto *CE = dyn_cast<CastExpr>(E)) {
      E = CE->getSubExpr()->IgnoreParenImpCasts();
      if (QualType T = Extract(E->getType()); !T.isNull())
        return T;
    }
  }
  return QualType();
}

/// Extract the llvm::Constant at a specific byte offset inside an initializer.
llvm::Constant *extractConstAtOffset(const llvm::DataLayout &DL,
                                     llvm::Constant *C, uint64_t Off) {
  if (!C || isa<llvm::UndefValue>(C) || isa<llvm::ConstantAggregateZero>(C))
    return nullptr;

  if (auto *CS = dyn_cast<llvm::ConstantStruct>(C)) {
    const llvm::StructLayout *SL = DL.getStructLayout(CS->getType());
    if (Off >= SL->getSizeInBytes())
      return nullptr;
    unsigned Idx = SL->getElementContainingOffset(Off);
    uint64_t ElemOff = SL->getElementOffset(Idx);
    return extractConstAtOffset(DL, CS->getOperand(Idx), Off - ElemOff);
  }
  if (auto *CA = dyn_cast<llvm::ConstantArray>(C)) {
    uint64_t ElemSz = DL.getTypeAllocSize(CA->getType()->getElementType());
    if (ElemSz == 0)
      return nullptr;
    uint64_t Idx = Off / ElemSz;
    if (Idx >= CA->getNumOperands())
      return nullptr;
    return extractConstAtOffset(DL, CA->getOperand(Idx), Off % ElemSz);
  }
  if (Off == 0)
    return C;
  return nullptr;
}

/// Strip GEPs and pointer casts on a Constant to find its base GlobalValue.
const llvm::GlobalValue *getUnderlyingGlobalValue(const llvm::Constant *C) {
  while (C) {
    if (const auto *GV = dyn_cast<llvm::GlobalValue>(C))
      return GV;
    if (const auto *CE = dyn_cast<llvm::ConstantExpr>(C)) {
      unsigned Op = CE->getOpcode();
      if (Op == llvm::Instruction::GetElementPtr ||
          Op == llvm::Instruction::BitCast ||
          Op == llvm::Instruction::AddrSpaceCast) {
        C = CE->getOperand(0);
        continue;
      }
    }
    break;
  }
  return nullptr;
}

} // namespace

bool isFunctionCrypDomSkipped(const CodeGenFunction &CGF) {
  if (!CGF.getLangOpts().CrypDom)
    return true;
  if (CGF.CurFuncDecl && CGF.CurFuncDecl->hasAttr<CrypDomRawAttr>())
    return true;
  return false;
}

QualType applyCrypDomDeclAttrs(const ASTContext &Ctx, QualType T,
                               const Decl *D) {
  if (!D || T.isNull())
    return T;
  bool IsRawDecl = D->hasAttr<CrypDomRawAttr>();
  if (!IsRawDecl) {
    if (const auto *VD = dyn_cast<VarDecl>(D))
      IsRawDecl = crypdom::isExternalRawGlobal(VD, Ctx.getSourceManager());
    else if (const auto *FD = dyn_cast<FieldDecl>(D)) {
      const RecordDecl *RD = FD->getParent();
      if (RD && (RD->hasAttr<CrypDomRawAttr>() ||
                 (RD->getLocation().isValid() &&
                  Ctx.getSourceManager().isInSystemHeader(RD->getLocation()))))
        IsRawDecl = true;
    }
  }
  if (IsRawDecl && !crypdom::hasCrypDomRawType(T))
    T = Ctx.getAttributedType(attr::CrypDomRaw, T, T);
  if (D->hasAttr<CrypDomRandAttr>() && !crypdom::hasCrypDomRandType(T))
    T = Ctx.getAttributedType(attr::CrypDomRand, T, T);
  return T;
}

void collectProtectedSlots(CodeGenModule &CGM, QualType Ty, uint64_t BaseOff,
                           llvm::SmallVectorImpl<ProtectedSlot> &Out,
                           unsigned FieldIdxHint) {
  if (Ty.isNull() || Ty->isIncompleteType() || crypdom::hasCrypDomRawType(Ty))
    return;

  const ASTContext &Ctx = CGM.getContext();

  // Arrays (constant size)
  if (const auto *CAT = Ctx.getAsConstantArrayType(Ty)) {
    uint64_t NumElts = CAT->getZExtSize();
    if (NumElts == 0)
      return;
    QualType ElemTy = CAT->getElementType();
    uint64_t ElemSize = Ctx.getTypeSizeInChars(ElemTy).getQuantity();
    // Probe one element first; if it has no protected slots, skip entire array!
    llvm::SmallVector<ProtectedSlot, 8> ElemSlots;
    collectProtectedSlots(CGM, ElemTy, 0, ElemSlots, FieldIdxHint);
    if (ElemSlots.empty())
      return;
    Out.reserve(Out.size() + NumElts * ElemSlots.size());
    for (uint64_t I = 0; I < NumElts; ++I) {
      for (const ProtectedSlot &S : ElemSlots) {
        Out.push_back(
            {BaseOff + I * ElemSize + S.ByteOffset, S.FormR, S.FID, S.IRTy});
      }
    }
    return;
  }

  // Records (struct / union)
  if (const auto *RD = Ty->getAsRecordDecl()) {
    if (!RD->isCompleteDefinition() || RD->hasAttr<CrypDomRawAttr>() ||
        (RD->getLocation().isValid() &&
         Ctx.getSourceManager().isInSystemHeader(RD->getLocation())))
      return;
    if (RD->isUnion()) {
      // For unions: only classify as protected if ALL non-bitfield members
      // agree on pointer type (e.g. union of typed pointers); otherwise keep
      // plain byte copy so active-member ambiguity does not corrupt data.
      bool HasMember = false;
      bool AllPtr = true;
      for (const FieldDecl *FD : RD->fields()) {
        if (FD->isBitField()) {
          AllPtr = false;
          break;
        }
        HasMember = true;
        if (!crypdom::isProtectedPointer(FD->getType(), FD)) {
          AllPtr = false;
          break;
        }
      }
      if (HasMember && AllPtr && (BaseOff % 8 == 0)) {
        llvm::Type *PtrTy = llvm::PointerType::getUnqual(CGM.getLLVMContext());
        uint32_t FID = (CGM.getCodeGenOpts().CrypDomFidMode == "off")
                           ? 0U
                           : static_cast<uint32_t>(crypdom::FID_DP);
        Out.push_back({BaseOff, 1, FID, PtrTy});
      }
      return;
    }

    const ASTRecordLayout &Layout = Ctx.getASTRecordLayout(RD);
    unsigned FIdx = 0;
    for (const FieldDecl *FD : RD->fields()) {
      uint64_t OffBits = Layout.getFieldOffset(FIdx);
      ++FIdx;
      if (FD->isBitField() || (OffBits % 8) != 0)
        continue;
      QualType FTy = applyCrypDomDeclAttrs(Ctx, FD->getType(), FD);
      collectProtectedSlots(CGM, FTy, BaseOff + (OffBits / 8), Out, FIdx);
    }
    return;
  }

  // Scalar leaf
  if ((BaseOff % 8) != 0)
    return;
  uint32_t FormR = 0, FID = 0;
  if (classifyScalar(CGM, Ty, nullptr, FieldIdxHint, FormR, FID)) {
    llvm::Type *IRTy =
        FormR ? static_cast<llvm::Type *>(
                    llvm::PointerType::getUnqual(CGM.getLLVMContext()))
              : CGM.getTypes().ConvertTypeForMem(Ty);
    if (!IRTy || (!IRTy->isPointerTy() &&
                  CGM.getDataLayout().getTypeSizeInBits(IRTy) != 64))
      IRTy = llvm::Type::getInt64Ty(CGM.getLLVMContext());
    Out.push_back({BaseOff, FormR, FID, IRTy});
  }
}

bool typeContainsProtectedSlots(CodeGenModule &CGM, QualType Ty) {
  if (Ty.isNull() || Ty->isIncompleteType() || crypdom::hasCrypDomRawType(Ty))
    return false;
  const ASTContext &Ctx = CGM.getContext();
  if (const auto *CAT = Ctx.getAsConstantArrayType(Ty))
    return CAT->getZExtSize() > 0 &&
           typeContainsProtectedSlots(CGM, CAT->getElementType());
  if (const auto *RD = Ty->getAsRecordDecl()) {
    if (!RD->isCompleteDefinition() || RD->hasAttr<CrypDomRawAttr>() ||
        (RD->getLocation().isValid() &&
         Ctx.getSourceManager().isInSystemHeader(RD->getLocation())))
      return false;
    if (RD->isUnion()) {
      bool HasMember = false;
      for (const FieldDecl *FD : RD->fields()) {
        if (FD->isBitField() || !crypdom::isProtectedPointer(FD->getType(), FD))
          return false;
        HasMember = true;
      }
      return HasMember;
    }
    for (const FieldDecl *FD : RD->fields()) {
      if (FD->isBitField())
        continue;
      QualType FTy = applyCrypDomDeclAttrs(Ctx, FD->getType(), FD);
      if (typeContainsProtectedSlots(CGM, FTy))
        return true;
    }
    return false;
  }
  uint32_t FormR = 0, FID = 0;
  return classifyScalar(CGM, Ty, nullptr, 0, FormR, FID);
}

void decorateCrypDomLoad(CodeGenFunction &CGF, llvm::LoadInst *LI,
                         QualType Ty) {
  if (!LI || isFunctionCrypDomSkipped(CGF))
    return;
  if (LI->getAlign().value() < 8)
    return;
  uint32_t FormR = 0, FID = 0;
  if (classifyScalar(CGF.CGM, Ty, nullptr, 0, FormR, FID))
    attachCrypDomMD(LI, FormR, FID);
}

void decorateCrypDomStore(CodeGenFunction &CGF, llvm::StoreInst *SI,
                          QualType Ty) {
  if (!SI || isFunctionCrypDomSkipped(CGF))
    return;
  if (SI->getAlign().value() < 8)
    return;
  uint32_t FormR = 0, FID = 0;
  if (classifyScalar(CGF.CGM, Ty, nullptr, 0, FormR, FID))
    attachCrypDomMD(SI, FormR, FID);
}

bool tryEmitCrypDomAggregateCopy(CodeGenFunction &CGF, LValue Dest, LValue Src,
                                 QualType Ty, bool IsVolatile) {
  if (isFunctionCrypDomSkipped(CGF) || crypdom::hasCrypDomRawType(Ty))
    return false;

  llvm::SmallVector<ProtectedSlot, 16> Slots;
  collectProtectedSlots(CGF.CGM, Ty, 0, Slots);
  if (Slots.empty())
    return false;

  uint64_t TotalSize = CGF.getContext().getTypeSizeInChars(Ty).getQuantity();
  llvm::Value *DestI8 = Dest.getAddress().emitRawPointer(CGF);
  llvm::Value *SrcI8 = Src.getAddress().emitRawPointer(CGF);
  emitElementCopy(CGF, DestI8, SrcI8, TotalSize, Slots, IsVolatile);
  return true;
}

bool tryEmitCrypDomNullInit(CodeGenFunction &CGF, Address DestPtr,
                            QualType Ty) {
  if (isFunctionCrypDomSkipped(CGF) || crypdom::hasCrypDomRawType(Ty))
    return false;
  if (Ty->isVariableArrayType() || Ty->isIncompleteType())
    return false;

  // For large constant arrays (e.g. `struct Node arr[1024] = {0};`), avoid
  // unrolling 1024 times: emit a clean loop over elements!
  const ASTContext &Ctx = CGF.getContext();
  if (const auto *CAT = Ctx.getAsConstantArrayType(Ty)) {
    uint64_t NumElts = CAT->getZExtSize();
    QualType ElemTy = CAT->getElementType();
    if (NumElts > 4 && typeContainsProtectedSlots(CGF.CGM, ElemTy)) {
      llvm::SmallVector<ProtectedSlot, 16> ElemSlots;
      collectProtectedSlots(CGF.CGM, ElemTy, 0, ElemSlots);
      uint64_t ElemSize = Ctx.getTypeSizeInChars(ElemTy).getQuantity();
      if (!ElemSlots.empty() && ElemSize > 0) {
        auto &Builder = CGF.Builder;
        llvm::Value *BaseI8 = DestPtr.emitRawPointer(CGF);
        llvm::BasicBlock *EntryBB = Builder.GetInsertBlock();
        llvm::BasicBlock *LoopBB = CGF.createBasicBlock("crypdom.zero.loop");
        llvm::BasicBlock *EndBB = CGF.createBasicBlock("crypdom.zero.end");
        Builder.CreateBr(LoopBB);
        CGF.EmitBlock(LoopBB);
        llvm::PHINode *Idx = Builder.CreatePHI(CGF.Int64Ty, 2, "cd.idx");
        Idx->addIncoming(llvm::ConstantInt::get(CGF.Int64Ty, 0), EntryBB);
        llvm::Value *ByteOff =
            Builder.CreateMul(Idx, llvm::ConstantInt::get(CGF.Int64Ty, ElemSize));
        llvm::Value *CurPtr = Builder.CreateInBoundsGEP(CGF.Int8Ty, BaseI8, ByteOff);
        emitElementZeroInit(CGF, CurPtr, ElemSize, ElemSlots);
        llvm::Value *NextIdx =
            Builder.CreateAdd(Idx, llvm::ConstantInt::get(CGF.Int64Ty, 1));
        Idx->addIncoming(NextIdx, Builder.GetInsertBlock());
        llvm::Value *Cond = Builder.CreateICmpULT(
            NextIdx, llvm::ConstantInt::get(CGF.Int64Ty, NumElts));
        Builder.CreateCondBr(Cond, LoopBB, EndBB);
        CGF.EmitBlock(EndBB);
        return true;
      }
    }
  }

  llvm::SmallVector<ProtectedSlot, 16> Slots;
  collectProtectedSlots(CGF.CGM, Ty, 0, Slots);
  if (Slots.empty())
    return false;

  uint64_t TotalSize = Ctx.getTypeSizeInChars(Ty).getQuantity();
  llvm::Value *DestI8 = DestPtr.emitRawPointer(CGF);
  emitElementZeroInit(CGF, DestI8, TotalSize, Slots);
  return true;
}

bool tryEmitCrypDomMemCopy(CodeGenFunction &CGF, const CallExpr *E,
                           Address Dest, Address Src, llvm::Value *SizeVal,
                           bool IsMove) {
  if (isFunctionCrypDomSkipped(CGF) || !E || E->getNumArgs() < 3)
    return false;

  QualType ElemTy = getMemOpElemType(E->getArg(0));
  if (ElemTy.isNull() || !typeContainsProtectedSlots(CGF.CGM, ElemTy))
    ElemTy = getMemOpElemType(E->getArg(1));
  if (ElemTy.isNull())
    return false;

  llvm::SmallVector<ProtectedSlot, 16> Slots;
  collectProtectedSlots(CGF.CGM, ElemTy, 0, Slots);
  if (Slots.empty())
    return false;

  uint64_t ElemSize = CGF.getContext().getTypeSizeInChars(ElemTy).getQuantity();
  if (ElemSize == 0)
    return false;

  auto &Builder = CGF.Builder;
  llvm::Value *DestI8 = Dest.emitRawPointer(CGF);
  llvm::Value *SrcI8 = Src.emitRawPointer(CGF);

  // Fast path: non-overlapping constant multiple <= 4 elements -> unroll!
  if (!IsMove) {
    if (auto *CI = dyn_cast<llvm::ConstantInt>(SizeVal)) {
      uint64_t Bytes = CI->getZExtValue();
      if (Bytes % ElemSize == 0 && (Bytes / ElemSize) <= 4) {
        uint64_t Count = Bytes / ElemSize;
        for (uint64_t K = 0; K < Count; ++K) {
          llvm::Value *D =
              K ? Builder.CreateConstInBoundsGEP1_64(CGF.Int8Ty, DestI8,
                                                     K * ElemSize)
                : DestI8;
          llvm::Value *S =
              K ? Builder.CreateConstInBoundsGEP1_64(CGF.Int8Ty, SrcI8,
                                                     K * ElemSize)
                : SrcI8;
          emitElementCopy(CGF, D, S, ElemSize, Slots, false);
        }
        return true;
      }
    }
  }

  llvm::Value *Size64 = Builder.CreateZExtOrTrunc(SizeVal, CGF.Int64Ty);
  llvm::Value *ElemSzV = llvm::ConstantInt::get(CGF.Int64Ty, ElemSize);
  llvm::Value *Count = Builder.CreateUDiv(Size64, ElemSzV, "cd.cnt");
  llvm::Value *CoveredBytes = Builder.CreateMul(Count, ElemSzV);
  llvm::Value *RemBytes = Builder.CreateSub(Size64, CoveredBytes);
  llvm::Value *Zero64 = llvm::ConstantInt::get(CGF.Int64Ty, 0);
  llvm::Value *One64 = llvm::ConstantInt::get(CGF.Int64Ty, 1);

  auto EmitFwdLoop = [&](llvm::BasicBlock *AfterBB) {
    llvm::BasicBlock *CheckBB = CGF.createBasicBlock("cd.mcpy.fwd.chk");
    llvm::BasicBlock *BodyBB = CGF.createBasicBlock("cd.mcpy.fwd.body");
    llvm::BasicBlock *PreBB = Builder.GetInsertBlock();
    Builder.CreateBr(CheckBB);
    CGF.EmitBlock(CheckBB);
    llvm::PHINode *I = Builder.CreatePHI(CGF.Int64Ty, 2, "cd.i");
    I->addIncoming(Zero64, PreBB);
    Builder.CreateCondBr(Builder.CreateICmpULT(I, Count), BodyBB, AfterBB);
    CGF.EmitBlock(BodyBB);
    llvm::Value *Off = Builder.CreateMul(I, ElemSzV);
    llvm::Value *DP = Builder.CreateInBoundsGEP(CGF.Int8Ty, DestI8, Off);
    llvm::Value *SP = Builder.CreateInBoundsGEP(CGF.Int8Ty, SrcI8, Off);
    emitElementCopy(CGF, DP, SP, ElemSize, Slots, false);
    llvm::Value *NextI = Builder.CreateAdd(I, One64);
    I->addIncoming(NextI, Builder.GetInsertBlock());
    Builder.CreateBr(CheckBB);
  };

  llvm::BasicBlock *TailBB = CGF.createBasicBlock("cd.mcpy.tail");
  if (!IsMove) {
    EmitFwdLoop(TailBB);
  } else {
    // memmove: choose backward loop if Dest > Src, else forward loop.
    llvm::Value *DInt = Builder.CreatePtrToInt(DestI8, CGF.Int64Ty);
    llvm::Value *SInt = Builder.CreatePtrToInt(SrcI8, CGF.Int64Ty);
    llvm::Value *NeedBwd = Builder.CreateICmpUGT(DInt, SInt);
    llvm::BasicBlock *FwdEntry = CGF.createBasicBlock("cd.mmove.fwd");
    llvm::BasicBlock *BwdEntry = CGF.createBasicBlock("cd.mmove.bwd");
    Builder.CreateCondBr(NeedBwd, BwdEntry, FwdEntry);

    CGF.EmitBlock(FwdEntry);
    EmitFwdLoop(TailBB);

    CGF.EmitBlock(BwdEntry);
    llvm::BasicBlock *BwdChk = CGF.createBasicBlock("cd.mmove.bwd.chk");
    llvm::BasicBlock *BwdBody = CGF.createBasicBlock("cd.mmove.bwd.body");
    Builder.CreateBr(BwdChk);
    CGF.EmitBlock(BwdChk);
    llvm::PHINode *J = Builder.CreatePHI(CGF.Int64Ty, 2, "cd.j");
    J->addIncoming(Count, BwdEntry);
    Builder.CreateCondBr(Builder.CreateICmpUGT(J, Zero64), BwdBody, TailBB);
    CGF.EmitBlock(BwdBody);
    llvm::Value *Idx = Builder.CreateSub(J, One64);
    llvm::Value *Off = Builder.CreateMul(Idx, ElemSzV);
    llvm::Value *DP = Builder.CreateInBoundsGEP(CGF.Int8Ty, DestI8, Off);
    llvm::Value *SP = Builder.CreateInBoundsGEP(CGF.Int8Ty, SrcI8, Off);
    emitElementCopy(CGF, DP, SP, ElemSize, Slots, false);
    J->addIncoming(Idx, Builder.GetInsertBlock());
    Builder.CreateBr(BwdChk);
  }

  CGF.EmitBlock(TailBB);
  llvm::BasicBlock *RemBB = CGF.createBasicBlock("cd.mcpy.rem");
  llvm::BasicBlock *DoneBB = CGF.createBasicBlock("cd.mcpy.done");
  Builder.CreateCondBr(Builder.CreateICmpNE(RemBytes, Zero64), RemBB, DoneBB);
  CGF.EmitBlock(RemBB);
  llvm::Value *DTail = Builder.CreateInBoundsGEP(CGF.Int8Ty, DestI8, CoveredBytes);
  llvm::Value *STail = Builder.CreateInBoundsGEP(CGF.Int8Ty, SrcI8, CoveredBytes);
  if (IsMove)
    Builder.CreateMemMove(DTail, llvm::MaybeAlign(1), STail,
                          llvm::MaybeAlign(1), RemBytes);
  else
    Builder.CreateMemCpy(DTail, llvm::MaybeAlign(1), STail, llvm::MaybeAlign(1),
                         RemBytes);
  Builder.CreateBr(DoneBB);
  CGF.EmitBlock(DoneBB);
  return true;
}

static bool isFlexibleArrayFieldType(const ASTContext &Ctx, QualType FTy) {
  if (FTy.isNull())
    return false;
  if (FTy->isIncompleteArrayType())
    return true;
  if (const auto *CAT = Ctx.getAsConstantArrayType(FTy))
    return CAT->getZExtSize() <= 1;
  if (const auto *RD = FTy->getAsRecordDecl()) {
    if (!RD->isCompleteDefinition())
      return false;
    if (RD->isUnion()) {
      bool Any = false;
      for (const FieldDecl *FD : RD->fields()) {
        Any = true;
        if (!isFlexibleArrayFieldType(Ctx, FD->getType()))
          return false;
      }
      return Any;
    }
  }
  return false;
}

static bool hasTrailingFlexibleArray(const ASTContext &Ctx, QualType Ty,
                                     uint64_t &HeaderEndOff) {
  const auto *RD = Ty->getAsRecordDecl();
  if (!RD || RD->isUnion() || !RD->isCompleteDefinition())
    return false;
  const FieldDecl *LastFD = nullptr;
  unsigned LastIdx = 0, Idx = 0;
  for (const FieldDecl *FD : RD->fields()) {
    LastFD = FD;
    LastIdx = Idx++;
  }
  if (!LastFD || !isFlexibleArrayFieldType(Ctx, LastFD->getType()))
    return false;
  const ASTRecordLayout &Layout = Ctx.getASTRecordLayout(RD);
  HeaderEndOff = Layout.getFieldOffset(LastIdx) / 8;
  return true;
}

bool tryEmitCrypDomMemSet(CodeGenFunction &CGF, const CallExpr *E, Address Dest,
                          llvm::Value *ByteVal, llvm::Value *SizeVal) {
  if (isFunctionCrypDomSkipped(CGF) || !E || E->getNumArgs() < 2)
    return false;

  // Only rewrite memset(..., 0, ...) / bzero(..., ...) into encrypted NULL / 0 stores.
  auto *ByteCI = dyn_cast<llvm::ConstantInt>(ByteVal);
  if (!ByteCI || !ByteCI->isZero())
    return false;

  QualType ElemTy = getMemOpElemType(E->getArg(0), /*StripExplicitCasts=*/false);
  if (ElemTy.isNull()) {
    QualType CandTy = getMemOpElemType(E->getArg(0), /*StripExplicitCasts=*/true);
    if (!CandTy.isNull()) {
      bool Safe = CandTy->isPointerType();
      if (!Safe) {
        if (auto *CI = dyn_cast<llvm::ConstantInt>(SizeVal)) {
          uint64_t MaxSz =
              CGF.getContext().getTypeSizeInChars(CandTy).getQuantity();
          // Also allow exact-or-smaller memset over a constant-size array (e.g.
          // memset((char *)struct_arr, 0, sizeof(struct_arr))).
          const Expr *RawArg = E->getArg(0)->IgnoreParenImpCasts();
          while (const auto *CE = dyn_cast<CastExpr>(RawArg)) {
            RawArg = CE->getSubExpr()->IgnoreParenImpCasts();
            if (RawArg->getType()->isConstantArrayType()) {
              uint64_t ArrSz =
                  CGF.getContext().getTypeSizeInChars(RawArg->getType()).getQuantity();
              if (ArrSz > MaxSz)
                MaxSz = ArrSz;
              break;
            }
          }
          if (MaxSz > 0 && CI->getZExtValue() <= MaxSz)
            Safe = true;
        }
      }
      if (Safe)
        ElemTy = CandTy;
    }
  }
  if (ElemTy.isNull())
    return false;

  llvm::SmallVector<ProtectedSlot, 16> Slots;
  collectProtectedSlots(CGF.CGM, ElemTy, 0, Slots);
  if (Slots.empty())
    return false;

  uint64_t ElemSize = CGF.getContext().getTypeSizeInChars(ElemTy).getQuantity();
  if (ElemSize == 0)
    return false;

  auto &Builder = CGF.Builder;
  llvm::Value *DestI8 = Dest.emitRawPointer(CGF);

  if (auto *CI = dyn_cast<llvm::ConstantInt>(SizeVal)) {
    uint64_t Bytes = CI->getZExtValue();
    if (Bytes < ElemSize) {
      llvm::SmallVector<ProtectedSlot, 16> PrefixSlots;
      for (const ProtectedSlot &S : Slots) {
        if (S.ByteOffset + 8 <= Bytes)
          PrefixSlots.push_back(S);
      }
      if (!PrefixSlots.empty()) {
        emitElementZeroInit(CGF, DestI8, Bytes, PrefixSlots);
        return true;
      }
    }
    if (Bytes % ElemSize == 0 && (Bytes / ElemSize) <= 4) {
      uint64_t Count = Bytes / ElemSize;
      for (uint64_t K = 0; K < Count; ++K) {
        llvm::Value *D =
            K ? Builder.CreateConstInBoundsGEP1_64(CGF.Int8Ty, DestI8,
                                                   K * ElemSize)
              : DestI8;
        emitElementZeroInit(CGF, D, ElemSize, Slots);
      }
      return true;
    }
  }

  llvm::Value *Size64 = Builder.CreateZExtOrTrunc(SizeVal, CGF.Int64Ty);
  llvm::Value *ElemSzV = llvm::ConstantInt::get(CGF.Int64Ty, ElemSize);
  llvm::Value *Count = Builder.CreateUDiv(Size64, ElemSzV, "cd.cnt");
  llvm::Value *CoveredBytes = Builder.CreateMul(Count, ElemSzV);
  llvm::Value *RemBytes = Builder.CreateSub(Size64, CoveredBytes);
  llvm::Value *Zero64 = llvm::ConstantInt::get(CGF.Int64Ty, 0);
  llvm::Value *One64 = llvm::ConstantInt::get(CGF.Int64Ty, 1);

  llvm::Value *StartI = Zero64;
  llvm::BasicBlock *PreBB = Builder.GetInsertBlock();
  llvm::BasicBlock *ChkBB = CGF.createBasicBlock("cd.mset.chk");
  llvm::BasicBlock *BodyBB = CGF.createBasicBlock("cd.mset.body");
  llvm::BasicBlock *TailBB = CGF.createBasicBlock("cd.mset.tail");
  Builder.CreateBr(ChkBB);
  CGF.EmitBlock(ChkBB);
  llvm::PHINode *I = Builder.CreatePHI(CGF.Int64Ty, 2, "cd.i");
  I->addIncoming(StartI, PreBB);
  Builder.CreateCondBr(Builder.CreateICmpULT(I, Count), BodyBB, TailBB);
  CGF.EmitBlock(BodyBB);
  llvm::Value *Off = Builder.CreateMul(I, ElemSzV);
  llvm::Value *DP = Builder.CreateInBoundsGEP(CGF.Int8Ty, DestI8, Off);
  emitElementZeroInit(CGF, DP, ElemSize, Slots);
  llvm::Value *NextI = Builder.CreateAdd(I, One64);
  I->addIncoming(NextI, Builder.GetInsertBlock());
  Builder.CreateBr(ChkBB);

  CGF.EmitBlock(TailBB);
  llvm::BasicBlock *RemBB = CGF.createBasicBlock("cd.mset.rem");
  llvm::BasicBlock *DoneBB = CGF.createBasicBlock("cd.mset.done");
  Builder.CreateCondBr(Builder.CreateICmpNE(RemBytes, Zero64), RemBB, DoneBB);
  CGF.EmitBlock(RemBB);
  llvm::Value *DTail = Builder.CreateInBoundsGEP(CGF.Int8Ty, DestI8, CoveredBytes);
  Builder.CreateMemSet(DTail, ByteVal, RemBytes, llvm::MaybeAlign(1));
  Builder.CreateBr(DoneBB);
  CGF.EmitBlock(DoneBB);
  return true;
}

llvm::Value *maybeEmitCrypDomCallocInit(CodeGenFunction &CGF,
                                        llvm::Value *PtrVal,
                                        QualType DestPtrTy) {
  if (isFunctionCrypDomSkipped(CGF) || !PtrVal || !DestPtrTy->isPointerType() ||
      crypdom::hasCrypDomRawType(DestPtrTy))
    return PtrVal;
  auto *CI = dyn_cast<llvm::CallInst>(PtrVal);
  if (!CI)
    return PtrVal;
  const llvm::Function *Callee = CI->getCalledFunction();
  if (!Callee)
    return PtrVal;

  // Determine total zeroed byte count from calloc / xcalloc or explicit
  // __attribute__((annotate("crypdom_zero_alloc:<arg_spec>"))) ("0", "1", "0,1").
  int SizeArg0 = -1, SizeArg1 = -1;
  llvm::StringRef Name = Callee->getName();
  if ((Name == "calloc" || Name == "xcalloc") && CI->arg_size() == 2) {
    SizeArg0 = 0;
    SizeArg1 = 1;
  } else if (Callee->hasFnAttribute("crypdom-zero-alloc")) {
    llvm::StringRef Spec =
        Callee->getFnAttribute("crypdom-zero-alloc").getValueAsString();
    if (Spec == "0" && CI->arg_size() >= 1) {
      SizeArg0 = 0;
    } else if (Spec == "1" && CI->arg_size() >= 2) {
      SizeArg0 = 1;
    } else if (Spec == "2" && CI->arg_size() >= 3) {
      SizeArg0 = 2;
    } else if (Spec == "0,1" && CI->arg_size() >= 2) {
      SizeArg0 = 0;
      SizeArg1 = 1;
    } else if (Spec == "1,2" && CI->arg_size() >= 3) {
      SizeArg0 = 1;
      SizeArg1 = 2;
    }
  }
  if (SizeArg0 < 0)
    return PtrVal;

  QualType ElemTy = DestPtrTy->getPointeeType();
  if (ElemTy.isNull() || ElemTy->isVoidType() || ElemTy->isIncompleteType() ||
      ElemTy->isCharType() || crypdom::hasCrypDomRawType(ElemTy))
    return PtrVal;

  llvm::SmallVector<ProtectedSlot, 16> Slots;
  collectProtectedSlots(CGF.CGM, ElemTy, 0, Slots);
  if (Slots.empty())
    return PtrVal;

  uint64_t ElemSize = CGF.getContext().getTypeSizeInChars(ElemTy).getQuantity();
  if (ElemSize == 0)
    return PtrVal;

  auto &Builder = CGF.Builder;
  llvm::Value *Arg0V = CI->getArgOperand(SizeArg0);
  llvm::Value *Arg1V = SizeArg1 >= 0 ? CI->getArgOperand(SizeArg1) : nullptr;

  // Single-pass optimization for pure 8-byte protected pointer/data arrays:
  // calloc(n, 8) / xcalloc(n, 8) normally runs libc memset(0) AND then we
  // immediately overwrite 100% of the buffer with SF.C(0)/SF.D(0). Replace
  // calloc/xcalloc with malloc/xmalloc so the buffer is written only ONCE!
  bool IsPure8BArray =
      (ElemSize == 8 && Slots.size() == 1 && Slots[0].ByteOffset == 0);
  bool ExactMult8 = false;
  if (IsPure8BArray && Arg1V) {
    if (auto *C1 = dyn_cast<llvm::ConstantInt>(Arg1V))
      ExactMult8 = (C1->getZExtValue() > 0 && (C1->getZExtValue() % 8) == 0);
    if (!ExactMult8) {
      if (auto *C0 = dyn_cast<llvm::ConstantInt>(Arg0V))
        ExactMult8 = (C0->getZExtValue() > 0 && (C0->getZExtValue() % 8) == 0);
    }
  }
  if (ExactMult8 && (Name == "calloc" || Name == "xcalloc")) {
    llvm::Module &M = CGF.CGM.getModule();
    llvm::FunctionCallee AllocFn;
    if (Name == "calloc") {
      auto *PtrTy = llvm::PointerType::getUnqual(CGF.getLLVMContext());
      auto *FTy = llvm::FunctionType::get(PtrTy, {CGF.Int64Ty}, false);
      AllocFn = M.getOrInsertFunction("malloc", FTy);
    } else if (auto *XMF = M.getFunction("xmalloc")) {
      auto *FTy = XMF->getFunctionType();
      if (FTy->getNumParams() == 1 && FTy->getReturnType()->isPointerTy() &&
          FTy->getParamType(0)->isIntegerTy())
        AllocFn = XMF;
    }
    if (AllocFn) {
      llvm::IRBuilder<> PreB(CI);
      llvm::Value *A0 = PreB.CreateZExtOrTrunc(Arg0V, CGF.Int64Ty);
      llvm::Value *A1 = PreB.CreateZExtOrTrunc(Arg1V, CGF.Int64Ty);
      llvm::Value *Tot = PreB.CreateMul(A0, A1);
      auto *ParamTy = AllocFn.getFunctionType()->getParamType(0);
      llvm::Value *TotArg =
          (Tot->getType() == ParamTy) ? Tot : PreB.CreateZExtOrTrunc(Tot, ParamTy);
      llvm::CallInst *NewCI = PreB.CreateCall(AllocFn, {TotArg});
      NewCI->setDebugLoc(CI->getDebugLoc());
      CI->replaceAllUsesWith(NewCI);
      CI->eraseFromParent();
      CI = NewCI;
      PtrVal = NewCI;
    }
  }

  llvm::Value *IsNotNull = Builder.CreateIsNotNull(PtrVal, "cd.calloc.nonnull");
  llvm::BasicBlock *InitBB = CGF.createBasicBlock("cd.calloc.init");
  llvm::BasicBlock *DoneBB = CGF.createBasicBlock("cd.calloc.done");
  Builder.CreateCondBr(IsNotNull, InitBB, DoneBB);

  CGF.EmitBlock(InitBB);
  // Variable-sized structs with a trailing flexible array (`[]`, `[0]`, `[1]`,
  // or union of `[1]` arrays like GCC varray_head_tag / reg_info_data) allocated
  // via `calloc(hdr + payload, 1)` or single-arg `alloc(hdr + payload)` represent
  // ONE header + trailing payload, NOT an array of `TotalBytes / ElemSize` structs!
  uint64_t FlexHeaderEnd = 0;
  bool IsExactElemArg1 = false;
  if (Arg1V) {
    if (auto *Sz1CI = dyn_cast<llvm::ConstantInt>(Arg1V))
      IsExactElemArg1 = (Sz1CI->getZExtValue() == ElemSize);
  }
  if (!IsExactElemArg1 &&
      hasTrailingFlexibleArray(CGF.getContext(), ElemTy, FlexHeaderEnd)) {
    llvm::SmallVector<ProtectedSlot, 16> HeaderSlots;
    for (const ProtectedSlot &S : Slots) {
      if (S.ByteOffset + 8 <= FlexHeaderEnd)
        HeaderSlots.push_back(S);
    }
    if (!HeaderSlots.empty())
      emitElementZeroInit(CGF, PtrVal, FlexHeaderEnd, HeaderSlots,
                          /*SkipPlainMemset=*/true);
    Builder.CreateBr(DoneBB);
    CGF.EmitBlock(DoneBB);
    return PtrVal;
  }

  llvm::Value *TotalBytes = Builder.CreateZExtOrTrunc(Arg0V, CGF.Int64Ty);
  if (Arg1V) {
    llvm::Value *Sz = Builder.CreateZExtOrTrunc(Arg1V, CGF.Int64Ty);
    TotalBytes = Builder.CreateMul(TotalBytes, Sz);
  }
  if (auto *TotCI = dyn_cast<llvm::ConstantInt>(TotalBytes)) {
    uint64_t CountC = TotCI->getZExtValue() / ElemSize;
    if (CountC <= 1) {
      for (uint64_t K = 0; K < CountC; ++K) {
        llvm::Value *DP =
            K ? Builder.CreateConstInBoundsGEP1_64(CGF.Int8Ty, PtrVal, K * ElemSize)
              : PtrVal;
        emitElementZeroInit(CGF, DP, ElemSize, Slots, /*SkipPlainMemset=*/true);
      }
      Builder.CreateBr(DoneBB);
      CGF.EmitBlock(DoneBB);
      return PtrVal;
    }
  }

  llvm::Value *ElemSzV = llvm::ConstantInt::get(CGF.Int64Ty, ElemSize);
  llvm::Value *Count = Builder.CreateUDiv(TotalBytes, ElemSzV);
  llvm::Value *Zero64 = llvm::ConstantInt::get(CGF.Int64Ty, 0);
  llvm::Value *One64 = llvm::ConstantInt::get(CGF.Int64Ty, 1);
  llvm::Value *StartI = Zero64;
  llvm::BasicBlock *PreBB = Builder.GetInsertBlock();
  llvm::BasicBlock *ChkBB = CGF.createBasicBlock("cd.calloc.chk");
  llvm::BasicBlock *BodyBB = CGF.createBasicBlock("cd.calloc.body");
  Builder.CreateBr(ChkBB);
  CGF.EmitBlock(ChkBB);
  llvm::PHINode *I = Builder.CreatePHI(CGF.Int64Ty, 2, "cd.ci");
  I->addIncoming(StartI, PreBB);
  Builder.CreateCondBr(Builder.CreateICmpULT(I, Count), BodyBB, DoneBB);
  CGF.EmitBlock(BodyBB);
  llvm::Value *Off = Builder.CreateMul(I, ElemSzV);
  llvm::Value *DP = Builder.CreateInBoundsGEP(CGF.Int8Ty, PtrVal, Off);
  emitElementZeroInit(CGF, DP, ElemSize, Slots, /*SkipPlainMemset=*/true);
  llvm::Value *NextI = Builder.CreateAdd(I, One64);
  I->addIncoming(NextI, Builder.GetInsertBlock());
  Builder.CreateBr(ChkBB);

  CGF.EmitBlock(DoneBB);
  return PtrVal;
}

static bool llvmTypeContainsPointer(llvm::Type *Ty) {
  if (!Ty)
    return false;
  if (Ty->isPointerTy())
    return true;
  if (auto *AT = dyn_cast<llvm::ArrayType>(Ty))
    return llvmTypeContainsPointer(AT->getElementType());
  if (auto *ST = dyn_cast<llvm::StructType>(Ty)) {
    for (llvm::Type *E : ST->elements())
      if (llvmTypeContainsPointer(E))
        return true;
    return false;
  }
  if (auto *VT = dyn_cast<llvm::VectorType>(Ty))
    return llvmTypeContainsPointer(VT->getElementType());
  return false;
}

static bool isCrypDomScalarPtrGlobal(const llvm::GlobalVariable *GV,
                                     bool ProtectAllData) {
  if (ProtectAllData || !GV || GV->isThreadLocal() ||
      GV->hasAttribute("crypdom-raw") ||
      GV->getName() == "__crypdom_environ")
    return false;
  llvm::StringRef Sec = GV->getSection();
  if (Sec == ".crypdom_got" || Sec == ".crypdom_meta" ||
      Sec == ".crypdom_header")
    return false;
  llvm::Type *VTy = GV->getValueType();
  return VTy && VTy->isPointerTy();
}

static bool isCrypDomConstPureDataGlobal(const llvm::GlobalVariable *GV,
                                         bool ProtectAllData) {
  if (ProtectAllData || !GV || !GV->isConstant() || GV->isThreadLocal() ||
      GV->hasAttribute("crypdom-raw"))
    return false;
  llvm::StringRef Sec = GV->getSection();
  if (Sec == ".crypdom_got" || Sec == ".crypdom_meta" ||
      Sec == ".crypdom_header")
    return false;
  llvm::Type *VTy = GV->getValueType();
  return VTy && VTy->isSized() && !llvmTypeContainsPointer(VTy);
}

void finalizeCrypDomModule(
    CodeGenModule &CGM,
    llvm::ArrayRef<std::pair<const VarDecl *, llvm::GlobalVariable *>> Globals) {
  if (!CGM.getLangOpts().CrypDom)
    return;

  llvm::Module &M = CGM.getModule();
  llvm::LLVMContext &Ctx = CGM.getLLVMContext();

  // Emit CrypDom module flags for mid-end & backend passes.
  if (!M.getModuleFlag("crypdom-enabled"))
    M.addModuleFlag(llvm::Module::Override, "crypdom-enabled", 1U);
  if (!M.getModuleFlag("crypdom-spill-mode"))
    M.addModuleFlag(llvm::Module::Override, "crypdom-spill-mode",
                    llvm::MDString::get(Ctx, CGM.getCodeGenOpts().CrypDomSpillMode));
  if (!M.getModuleFlag("crypdom-protect-data"))
    M.addModuleFlag(llvm::Module::Override, "crypdom-protect-data",
                    llvm::MDString::get(Ctx, CGM.getCodeGenOpts().CrypDomProtectData));
  if (!M.getModuleFlag("crypdom-fid-mode"))
    M.addModuleFlag(llvm::Module::Override, "crypdom-fid-mode",
                    llvm::MDString::get(Ctx, CGM.getCodeGenOpts().CrypDomFidMode));

  // Build 32-byte .crypdom_meta records matching LLD CrypDomSection::kInputEntrySize:
  //   struct { ptr field_addr, ptr owner_sym, ptr target_sym,
  //            i8 fid, i8 form_r, i8 owner_kind, i8 target_kind, i32 count }
  // owner_kind:  0=PC_GOT, 1=OBJ, 2=TLS
  // target_kind: 0=NONE,   1=OBJ, 2=FUNC, 3=RAW
  llvm::Type *PtrTy = llvm::PointerType::getUnqual(Ctx);
  llvm::Type *I8Ty = llvm::Type::getInt8Ty(Ctx);
  llvm::Type *I32Ty = llvm::Type::getInt32Ty(Ctx);
  llvm::Type *I64Ty = llvm::Type::getInt64Ty(Ctx);
  llvm::StructType *RecTy = llvm::StructType::get(
      Ctx, {PtrTy, PtrTy, PtrTy, I8Ty, I8Ty, I8Ty, I8Ty, I32Ty},
      /*isPacked=*/true);

  llvm::Constant *NullPtr = llvm::ConstantPointerNull::get(
      cast<llvm::PointerType>(PtrTy));
  const llvm::DataLayout &DL = M.getDataLayout();

  llvm::SmallVector<llvm::Constant *, 32> Records;
  llvm::DenseSet<llvm::GlobalVariable *> SeenGVs;

  auto PushRec = [&](llvm::Constant *FieldAddr, llvm::Constant *OwnerSym,
                     llvm::Constant *TargetSym, uint8_t FID, uint8_t FormR,
                     uint8_t OwnerKind, uint8_t TargetKind, uint32_t Count) {
    llvm::Constant *Fields[] = {
        FieldAddr,
        OwnerSym,
        TargetSym,
        llvm::ConstantInt::get(I8Ty, FID & 7U),
        llvm::ConstantInt::get(I8Ty, FormR ? 1U : 0U),
        llvm::ConstantInt::get(I8Ty, OwnerKind),
        llvm::ConstantInt::get(I8Ty, TargetKind),
        llvm::ConstantInt::get(I32Ty, Count),
    };
    Records.push_back(llvm::ConstantStruct::get(RecTy, Fields));
  };

  for (auto [VD, GV] : Globals) {
    if (!VD || !GV || !SeenGVs.insert(GV).second)
      continue;
    if (!GV->hasInitializer() || GV->hasAttribute("crypdom-raw"))
      continue;
    if (crypdom::isExternalRawGlobal(VD, CGM.getContext().getSourceManager()))
      continue;
    if (GV->getSection() == ".crypdom_meta" ||
        GV->getSection() == ".crypdom_header")
      continue;

    QualType VarTy = applyCrypDomDeclAttrs(CGM.getContext(), VD->getType(), VD);
    llvm::SmallVector<ProtectedSlot, 16> Slots;
    collectProtectedSlots(CGM, VarTy, 0, Slots);
    if (Slots.empty())
      continue;

    const bool ProtectAllData =
        (CGM.getCodeGenOpts().CrypDomProtectData == "all-64bit");
    const bool IsTLS = GV->isThreadLocal();
    const bool IsScalarPc = isCrypDomScalarPtrGlobal(GV, ProtectAllData);
    const uint8_t OwnerKind =
        IsTLS ? 2 : (IsScalarPc ? 0 : 1); // 2=TLS, 0=PC_GOT, 1=OBJ
    llvm::Constant *OwnerSym =
        (IsTLS || IsScalarPc) ? NullPtr : static_cast<llvm::Constant *>(GV);
    llvm::Constant *Init = GV->getInitializer();

    // Coalesce contiguous FormR==0 slots with identical FID into a single
    // record with count > 1 to keep .crypdom_meta compact for large arrays.
    for (size_t I = 0; I < Slots.size();) {
      const ProtectedSlot &S = Slots[I];
      llvm::Constant *FieldAddr =
          S.ByteOffset
              ? llvm::ConstantExpr::getGetElementPtr(
                    I8Ty, GV, llvm::ConstantInt::get(I64Ty, S.ByteOffset))
              : static_cast<llvm::Constant *>(GV);

      if (S.FormR == 0) {
        uint32_t RunCount = 1;
        while (I + RunCount < Slots.size() &&
               Slots[I + RunCount].FormR == 0 &&
               Slots[I + RunCount].FID == S.FID &&
               Slots[I + RunCount].ByteOffset ==
                   S.ByteOffset + (uint64_t)RunCount * 8U) {
          ++RunCount;
        }
        PushRec(FieldAddr, OwnerSym, NullPtr, static_cast<uint8_t>(S.FID), 0,
                OwnerKind, /*TargetKind=NONE*/ 0, RunCount);
        I += RunCount;
        continue;
      }

      // FormR == 1: Pointer slot
      llvm::Constant *FieldInit = extractConstAtOffset(DL, Init, S.ByteOffset);
      llvm::Constant *TargetSym = NullPtr;
      uint8_t TargetKind = 0; // NONE (NULL)

      if (FieldInit && !FieldInit->isNullValue()) {
        if (const llvm::GlobalValue *TargetGV =
                getUnderlyingGlobalValue(FieldInit)) {
          if (isa<llvm::Function>(TargetGV)) {
            TargetSym = const_cast<llvm::GlobalValue *>(TargetGV);
            TargetKind = 2; // FUNC (PC_OID)
          } else if (const auto *TGV = dyn_cast<llvm::GlobalVariable>(TargetGV)) {
            if (TGV->hasAttribute("crypdom-raw")) {
              TargetSym = NullPtr;
              TargetKind = 3; // RAW
            } else if (isCrypDomScalarPtrGlobal(TGV, ProtectAllData) ||
                       isCrypDomConstPureDataGlobal(TGV, ProtectAllData)) {
              TargetSym = NullPtr; // LLD ignores targetSym for TargetKind=2 (PC)
              TargetKind = 2; // PC (CD_PC_SR)
            } else {
              TargetSym = const_cast<llvm::GlobalVariable *>(TGV);
              TargetKind = 1; // OBJ
            }
          }
        } else if (isa<llvm::BlockAddress>(FieldInit)) {
          // Computed-goto jump table label (e.g. &&L_OP_MOVE in Lua).
          TargetSym = NullPtr;
          TargetKind = 2; // PC (CD_PC_SR)
        } else {
          // Non-null integer constant cast to pointer (e.g. (void*)0x1234).
          TargetSym = NullPtr;
          TargetKind = 3; // RAW
        }
      }

      // Coalesce contiguous NULL (TargetKind==0) or PC-tagged (TargetKind==2)
      // pointer slots (e.g. const char *tbl[] string tables and function tables).
      if (TargetKind == 0 || TargetKind == 2) {
        uint32_t RunCount = 1;
        while (I + RunCount < Slots.size() &&
               Slots[I + RunCount].FormR == 1 &&
               Slots[I + RunCount].FID == S.FID &&
               Slots[I + RunCount].ByteOffset ==
                   S.ByteOffset + (uint64_t)RunCount * 8U) {
          llvm::Constant *NextInit =
              extractConstAtOffset(DL, Init, Slots[I + RunCount].ByteOffset);
          uint8_t NextKind = 0;
          if (NextInit && !NextInit->isNullValue()) {
            if (const llvm::GlobalValue *NGV = getUnderlyingGlobalValue(NextInit)) {
              if (isa<llvm::Function>(NGV)) {
                NextKind = 2;
              } else if (const auto *NTGV = dyn_cast<llvm::GlobalVariable>(NGV)) {
                if (NTGV->hasAttribute("crypdom-raw"))
                  NextKind = 3;
                else if (isCrypDomScalarPtrGlobal(NTGV, ProtectAllData) ||
                         isCrypDomConstPureDataGlobal(NTGV, ProtectAllData))
                  NextKind = 2;
                else
                  NextKind = 1;
              }
            } else if (isa<llvm::BlockAddress>(NextInit)) {
              NextKind = 2;
            } else {
              NextKind = 3;
            }
          }
          if (NextKind != TargetKind)
            break;
          ++RunCount;
        }
        PushRec(FieldAddr, OwnerSym, NullPtr, static_cast<uint8_t>(S.FID), 1,
                OwnerKind, TargetKind, RunCount);
        I += RunCount;
        continue;
      }

      PushRec(FieldAddr, OwnerSym, TargetSym, static_cast<uint8_t>(S.FID), 1,
              OwnerKind, TargetKind, 1);
      ++I;
    }
  }

  // Also emit .crypdom_meta records for Clang-synthesized globals (e.g.
  // @__const.<fn>.<var> local array/struct initializers, @.compoundliteral*)
  // that contain pointers and are not tracked in the AST VarDecl Globals map.
  const uint8_t PtrFid =
      (CGM.getCodeGenOpts().CrypDomFidMode == "off") ? 0U : crypdom::FID_DP;
  const uint8_t FnPtrFid =
      (CGM.getCodeGenOpts().CrypDomFidMode == "off") ? 0U : crypdom::FID_CP;
  std::function<void(llvm::GlobalVariable &, llvm::Constant *, uint64_t, bool)>
      EmitSynthPtrSlots = [&](llvm::GlobalVariable &GV, llvm::Constant *C,
                              uint64_t BaseOff, bool ForceFnPtr) {
        if (!C)
          return;
        llvm::Type *CTy = C->getType();
        if (CTy->isPointerTy()) {
          if ((BaseOff & 7ULL) != 0)
            return;
          llvm::Constant *FieldAddr =
              BaseOff
                  ? llvm::ConstantExpr::getGetElementPtr(
                        I8Ty, &GV, llvm::ConstantInt::get(I64Ty, BaseOff))
                  : static_cast<llvm::Constant *>(&GV);
          const bool ProtectAllData =
              (CGM.getCodeGenOpts().CrypDomProtectData == "all-64bit");
          llvm::Constant *TargetSym = NullPtr;
          uint8_t TargetKind = 0; // NONE (NULL)
          bool IsFuncTarget = false;
          if (!C->isNullValue()) {
            if (const llvm::GlobalValue *TargetGV =
                    getUnderlyingGlobalValue(C)) {
              if (isa<llvm::Function>(TargetGV)) {
                TargetSym = const_cast<llvm::GlobalValue *>(TargetGV);
                TargetKind = 2; // FUNC
                IsFuncTarget = true;
              } else if (const auto *TGV =
                             dyn_cast<llvm::GlobalVariable>(TargetGV)) {
                if (TGV->hasAttribute("crypdom-raw")) {
                  TargetSym = NullPtr;
                  TargetKind = 3; // RAW
                } else if (isCrypDomScalarPtrGlobal(TGV, ProtectAllData) ||
                           isCrypDomConstPureDataGlobal(TGV, ProtectAllData)) {
                  TargetSym = NullPtr; // LLD ignores targetSym for TargetKind=2 (PC)
                  TargetKind = 2; // PC (CD_PC_SR)
                } else {
                  TargetSym = const_cast<llvm::GlobalVariable *>(TGV);
                  TargetKind = 1; // OBJ
                }
              }
            } else if (isa<llvm::BlockAddress>(C)) {
              TargetSym = NullPtr;
              TargetKind = 2; // PC (CD_PC_SR)
            } else {
              TargetSym = NullPtr;
              TargetKind = 3; // RAW
            }
          }
          const bool IsTLS = GV.isThreadLocal();
          const bool IsScalarPc = isCrypDomScalarPtrGlobal(&GV, ProtectAllData);
          const uint8_t OwnerKind = IsTLS ? 2 : (IsScalarPc ? 0 : 1);
          llvm::Constant *OwnerSym =
              (IsTLS || IsScalarPc) ? NullPtr : static_cast<llvm::Constant *>(&GV);
          const uint8_t SlotFid = (IsFuncTarget || ForceFnPtr) ? FnPtrFid : PtrFid;
          PushRec(FieldAddr, OwnerSym,
                  TargetSym, SlotFid, /*FormR=*/1, OwnerKind, TargetKind, 1);
          return;
        }
        if (auto *CS = dyn_cast<llvm::ConstantStruct>(C)) {
          const llvm::StructLayout *SL = DL.getStructLayout(CS->getType());
          for (unsigned I = 0, E = CS->getNumOperands(); I < E; ++I)
            EmitSynthPtrSlots(GV, CS->getOperand(I),
                              BaseOff + SL->getElementOffset(I), false);
          return;
        }
        if (auto *CA = dyn_cast<llvm::ConstantArray>(C)) {
          llvm::Type *ElemTy = CA->getType()->getElementType();
          uint64_t ElemSz = DL.getTypeAllocSize(ElemTy);
          bool ArrayHasFuncPtr = ForceFnPtr;
          if (!ArrayHasFuncPtr && ElemTy->isPointerTy()) {
            for (unsigned I = 0, E = CA->getNumOperands(); I < E; ++I) {
              if (const auto *GVOp = getUnderlyingGlobalValue(CA->getOperand(I))) {
                if (isa<llvm::Function>(GVOp)) {
                  ArrayHasFuncPtr = true;
                  break;
                }
              }
            }
          }
          for (unsigned I = 0, E = CA->getNumOperands(); I < E; ++I)
            EmitSynthPtrSlots(GV, CA->getOperand(I), BaseOff + I * ElemSz,
                              ArrayHasFuncPtr);
          return;
        }
        if (isa<llvm::ConstantAggregateZero>(C)) {
          // Walk aggregate type to find any zero-initialized pointer slots.
          std::function<void(llvm::Type *, uint64_t)> WalkZero =
              [&](llvm::Type *T, uint64_t Off) {
                if (T->isPointerTy()) {
                  if ((Off & 7ULL) == 0) {
                    llvm::Constant *FieldAddr =
                        Off ? llvm::ConstantExpr::getGetElementPtr(
                                  I8Ty, &GV, llvm::ConstantInt::get(I64Ty, Off))
                            : static_cast<llvm::Constant *>(&GV);
                    const bool ProtectAllData =
                        (CGM.getCodeGenOpts().CrypDomProtectData == "all-64bit");
                    const bool IsTLS = GV.isThreadLocal();
                    const bool IsScalarPc =
                        isCrypDomScalarPtrGlobal(&GV, ProtectAllData);
                    const uint8_t OwnerKind = IsTLS ? 2 : (IsScalarPc ? 0 : 1);
                    llvm::Constant *OwnerSym =
                        (IsTLS || IsScalarPc) ? NullPtr
                                              : static_cast<llvm::Constant *>(&GV);
                    PushRec(FieldAddr, OwnerSym,
                            NullPtr, PtrFid, /*FormR=*/1, OwnerKind,
                            /*TargetKind=NONE*/ 0, 1);
                  }
                } else if (auto *ST = dyn_cast<llvm::StructType>(T)) {
                  const llvm::StructLayout *SL = DL.getStructLayout(ST);
                  for (unsigned I = 0, E = ST->getNumElements(); I < E; ++I)
                    WalkZero(ST->getElementType(I), Off + SL->getElementOffset(I));
                } else if (auto *AT = dyn_cast<llvm::ArrayType>(T)) {
                  llvm::Type *ET = AT->getElementType();
                  uint64_t ESz = DL.getTypeAllocSize(ET);
                  for (uint64_t I = 0, E = AT->getNumElements(); I < E; ++I)
                    WalkZero(ET, Off + I * ESz);
                }
              };
          WalkZero(CTy, BaseOff);
        }
      };

  for (llvm::GlobalVariable &GV : M.globals()) {
    if (SeenGVs.contains(&GV) || !GV.hasInitializer() ||
        GV.hasAttribute("crypdom-raw"))
      continue;
    llvm::StringRef Sec = GV.getSection();
    if (Sec == ".crypdom_meta" || Sec == ".crypdom_header" ||
        Sec == ".crypdom_got" || Sec.starts_with(".init_array") ||
        Sec.starts_with(".fini_array"))
      continue;
    llvm::StringRef Name = GV.getName();
    if (Name.starts_with("llvm.") || Name.starts_with("__crypdom_"))
      continue;
    size_t Before = Records.size();
    EmitSynthPtrSlots(GV, GV.getInitializer(), 0, false);
    if (Records.size() > Before && GV.getAlign().valueOrOne() < llvm::Align(8))
      GV.setAlignment(llvm::Align(8));
  }

  if (Records.empty())
    return;

  llvm::ArrayType *ArrTy = llvm::ArrayType::get(RecTy, Records.size());
  llvm::Constant *InitArr = llvm::ConstantArray::get(ArrTy, Records);
  auto *MetaGV = new llvm::GlobalVariable(
      M, ArrTy, /*isConstant=*/true, llvm::GlobalValue::InternalLinkage,
      InitArr, "__crypdom_meta_cg");
  MetaGV->setSection(".crypdom_meta");
  MetaGV->setAlignment(llvm::Align(8));
  CGM.addCompilerUsedGlobal(MetaGV);
}

} // namespace clang::CodeGen::crypdom_cg
