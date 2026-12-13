//===--- CGCrypDom.h - CrypDom CodeGen Helpers ------------------*- C++ -*-===//
//
// Part of the CrypDom compiler (RISC-V cryptographic data ownership).
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_LIB_CODEGEN_CGCRYPDOM_H
#define LLVM_CLANG_LIB_CODEGEN_CGCRYPDOM_H

#include "Address.h"
#include "clang/AST/Type.h"
#include "llvm/ADT/SmallVector.h"

namespace llvm {
class CallInst;
class Constant;
class GlobalVariable;
class LoadInst;
class StoreInst;
class Type;
class Value;
} // namespace llvm

namespace clang {
class CallExpr;
class Decl;
class Expr;
class VarDecl;

namespace CodeGen {
class CodeGenFunction;
class CodeGenModule;
class LValue;

namespace crypdom_cg {

/// Description of one 8-byte CrypDom protected slot inside a Clang type.
struct ProtectedSlot {
  uint64_t ByteOffset;
  uint32_t FormR; // 1 = pointer (LF.C/SF.C), 0 = data/__rand (LF.D/SF.D)
  uint32_t FID;   // 3-bit Field ID (Paper Table 4)
  llvm::Type *IRTy;
};

/// Returns true if the current function in CGF is marked __raw (or CrypDom is off).
bool isFunctionCrypDomSkipped(const CodeGenFunction &CGF);

/// Apply declaration-level CrypDomRaw / CrypDomRand attributes onto QualType
/// so downstream scalar load/store emission sees them uniformly.
QualType applyCrypDomDeclAttrs(const ASTContext &Ctx, QualType T,
                               const Decl *D);

/// Collect all 8-byte protected slots in Ty (recursing into records & arrays).
void collectProtectedSlots(CodeGenModule &CGM, QualType Ty, uint64_t BaseOff,
                           llvm::SmallVectorImpl<ProtectedSlot> &Out,
                           unsigned FieldIdxHint = 0);

/// Returns true if Ty contains at least one CrypDom protected slot.
bool typeContainsProtectedSlots(CodeGenModule &CGM, QualType Ty);

/// Attach !crypdom !{i32 formR, i32 fid} metadata to a scalar LoadInst if Ty
/// is a protected pointer or protected data value.
void decorateCrypDomLoad(CodeGenFunction &CGF, llvm::LoadInst *LI, QualType Ty);

/// Attach !crypdom !{i32 formR, i32 fid} metadata to a scalar StoreInst if Ty
/// is a protected pointer or protected data value.
void decorateCrypDomStore(CodeGenFunction &CGF, llvm::StoreInst *SI,
                          QualType Ty);

/// Typed aggregate copy replacing plain llvm.memcpy when Ty has protected slots.
/// Returns true if handled.
bool tryEmitCrypDomAggregateCopy(CodeGenFunction &CGF, LValue Dest, LValue Src,
                                 QualType Ty, bool IsVolatile);

/// Typed null initialization (e.g. `struct S s = {0};`) when Ty has protected
/// slots. Returns true if handled.
bool tryEmitCrypDomNullInit(CodeGenFunction &CGF, Address DestPtr, QualType Ty);

/// Typed memcpy / memmove replacing raw byte copy when pointee AST type has
/// protected slots. Returns true if handled.
bool tryEmitCrypDomMemCopy(CodeGenFunction &CGF, const CallExpr *E,
                           Address Dest, Address Src, llvm::Value *SizeVal,
                           bool IsMove);

/// Typed memset replacing raw byte memset when pointee AST type has protected
/// slots and ByteVal is 0. Returns true if handled.
bool tryEmitCrypDomMemSet(CodeGenFunction &CGF, const CallExpr *E, Address Dest,
                          llvm::Value *ByteVal, llvm::Value *SizeVal);

/// Emit encrypted-NULL / encrypted-zero initialization for a calloc() result
/// cast to a pointer type whose pointee contains CrypDom protected slots.
llvm::Value *maybeEmitCrypDomCallocInit(CodeGenFunction &CGF,
                                        llvm::Value *PtrVal,
                                        QualType DestPtrTy);

/// Emit CrypDom module flags and the .crypdom_meta section for all recorded
/// defined global variables in CGM.
void finalizeCrypDomModule(
    CodeGenModule &CGM,
    llvm::ArrayRef<std::pair<const VarDecl *, llvm::GlobalVariable *>> Globals);

} // namespace crypdom_cg
} // namespace CodeGen
} // namespace clang

#endif // LLVM_CLANG_LIB_CODEGEN_CGCRYPDOM_H
